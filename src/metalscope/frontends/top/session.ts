/**
 * SESSION, the attention screen's left half (attention.ts attnColumns): the conversation the reply is in as the harness
 * shows it, from the reply's prompt (each token's kind: livestream.prompt_kinds) and the reply; an earlier reply opened,
 * from the session's newest (the frame), the earlier one's tokens in focus and what came after it faint. Turn rules, ❯ the user,
 * ✻ thinking, ● calls, ⎿ results; markdown on the grid (headings, bold and italic with their markers hidden and their
 * light on the next cell, lists with hanging indents, code on a raised band, tables). Long blocks (the system prompt, a
 * long result; never thinking, every reply's open) fold to a line: a heat strip of what the token in focus reads in it
 * and its share; a click or enter unfolds. What the token picked reads is lit amber (nothing picked: what the whole reply
 * reads, TOTALS'), the reply after it faint; z folds the whole to those reads ("⋯ n tok" between). A place hovered on
 * the right is scrolled to and pink (a band cell's: a bracket by its lines, its share beside); the token picked, or a
 * passage (AttnState.sel), pink. Laid out once a message and width,
 * drawn a screen at a time.
 */

import { type AttnState, HOVC, Line, READ_TOP, litA, litBg, litFg, passageOf, picked } from "./attnbase.ts";
import { COLOURS as C, type Rgb, sharePct, textWidth, wholeNum } from "./draw.ts";
import { STOPS, mix, rampAt } from "./lights.ts";
import { TOOL_OPENERS } from "./state.ts";

/** What the session reads of attention.ts's Doc: the tokens (TS), their kinds (TK: 0 template, 1 system, 2 user, 3 tool,
 * 4 a reply, 5 thinking), the prompt's length and the session laid out (kept on it). */
export interface SessDoc {
	TS: string[];
	TK: Uint8Array;
	CTX: number;
	NTOK: number;
	P: object;
	kinds: number;
	sess?: Sess;
}
/** What the token in focus reads (attention.ts readsOf): weight by source (a share of all its attention), the most, rank
 * from 1, [source, weight] by weight (the whole reply's: its heaviest only, rankOf for the rest). */
export interface Reads { m: Map<number, number>; max: number; rank: Map<number, number>; top: [number, number][] }
/** Source j's place in R (1 on: by share, ties in m's order) where R.top and R.rank hold only the heaviest (the whole
 * reply's reads): counted once, kept in R.rank. */
export function rankOf(R: Reads, j: number): number {
	let r = R.rank.get(j);
	if (r === undefined) {
		const v = R.m.get(j)!;
		let before = true;
		r = 1;
		for (const [k, w] of R.m) {
			if (k === j) before = false;
			else if (w > v || (before && w === v)) r++;
		}
		R.rank.set(j, r);
	}
	return r;
}
/** Tokens a..b-1 hovered on the right (`best` the heaviest, -1 none: scrolled to), or a fold's heat cell (`msg`, `bin`);
 * a band cell's with its share of the row (attention.ts cellLine's "reads"; 0 not read). */
export interface Hov { a: number; b: number; best: number; msg?: number; bin?: number; share?: number; key?: string }

// -- colours (the mockup's, from top's) ---------------------------------------------------------------------------------

const UNLIT = STOPS[0][1], WHITE = STOPS[STOPS.length - 1][1], THINKC = mix(C.accent, C.dim, 0.5);
const THINKT = mix(C.dim, C.accent, 0.22), TOOLT = mix(C.dim, C.good, 0.18), SYST = mix(C.dim, C.lens, 0.2);
const USERBAND: Rgb = [20, 24, 31], CODEBG: Rgb = [22, 26, 33], CODEFG = mix(C.good, C.text, 0.45), BOLDFG: Rgb = [242, 244, 248];

// -- the messages ---------------------------------------------------------------------------------------------------------

type Role = "sys" | "user" | "think" | "answer" | "call" | "result";
/** A message: its role, tokens t0..t1-1, turn (from 1: a user's message starts one) and reply (from 1; 0 the user's and
 * the system's); a call's name and arguments as the harness shows them. */
interface Msg { role: Role; t0: number; t1: number; turn: number; reply: number; name?: string; args?: string }
const ROLE: Record<Role, { g: string; gc: Rgb; fg: Rgb; band?: Rgb; name: string }> = {
	sys: { g: "◆ ", gc: C.lens, fg: SYST, name: "system" },
	user: { g: "❯ ", gc: C.help, fg: C.text, band: USERBAND, name: "user" },
	think: { g: "✻ ", gc: THINKC, fg: THINKT, name: "thinking" },
	answer: { g: "● ", gc: C.accent, fg: C.text, name: "answer" },
	call: { g: "● ", gc: C.good, fg: C.dim, name: "call" },
	result: { g: "  ⎿ ", gc: mix(C.good, C.dim, 0.4), fg: TOOLT, name: "result" },
};
const MODEL = new Set<Role>(["think", "answer", "call"]);
/** Where a parse is: the template's text since the last message, the turn and reply so far, a call under way (the reply's). */
interface At { gap: string; turn: number; reply: number; call: boolean }
const opens = (s: string) => TOOL_OPENERS.some((o) => s.includes(o));

/** Tokens j0..j1-1 into messages (appended to `out`): runs of one kind, broken at the template's tokens; a tool run a
 * call where the template before it opens one, else a result; system runs one message. In the reply a call starts at
 * an opener or <function= (Qwen's opener is a special token, not sent). A reply starts where thinking, an answer or a
 * call follows anything else; a turn at a user's message after anything else. */
function parse(TS: string[], TK: Uint8Array, j0: number, j1: number, ctx: number, at: At, out: Msg[]) {
	let cur = out[out.length - 1];
	for (let j = j0; j < j1; j++) {
		const k = TK[j], s = TS[j];
		let role: Role;
		if (j >= ctx && k && (at.call || opens(s) || s.trimStart().startsWith("<function="))) {
			if (!at.call && opens(s)) {
				at.call = true;
				at.gap = s;
				continue;
			}
			(at.call = true), (role = "call");
		} else if (!k) {
			at.gap = (at.gap + s).slice(-80);
			continue;
		} else if (k === 3) role = at.gap ? (opens(at.gap) ? "call" : "result") : cur?.role === "call" ? "call" : "result";
		else role = k === 1 ? "sys" : k === 2 ? "user" : k === 5 ? "think" : "answer";
		if (cur && cur.role === role && (!at.gap || role === "sys")) cur.t1 = j + 1;
		else {
			if (role === "user" && cur?.role !== "user") at.turn++;
			if (MODEL.has(role) && !(cur && MODEL.has(cur.role))) at.reply++;
			out.push((cur = { role, t0: j, t1: j + 1, turn: at.turn, reply: MODEL.has(role) || role === "result" ? at.reply : 0 }));
		}
		at.gap = "";
	}
}
/** Home folders as ~. */
const home = (s: string) => s.replace(/\/Users\/[^/\s]+/g, "~");
/** A call's name and arguments: Qwen's XML (<function=name>, <parameter=k>v</parameter>), else JSON's "name". */
function callOf(TS: string[], m: Msg) {
	const s = TS.slice(m.t0, m.t1).join(""), x = /<function=([^>\s]+)>/.exec(s) ?? /"name"\s*:\s*"([^"]+)"/.exec(s);
	const args = [...s.matchAll(/<parameter=([^>]+)>\n?([\s\S]*?)\n?<\/parameter>/g)].map(([, k, v]) => (k === "path" || k === "command" ? home(v.trim()).replace(/\s+/g, " ") : `${k} ${v.trim()}`));
	(m.name = x?.[1] ?? "call"), (m.args = args.join(", "));
}

/** A session laid out: its messages, the shown reply's number and turn, the layouts by message (the prompt's kept, the
 * reply's while it is the same length), the last full and folded lists. */
interface Sess {
	msgs: Msg[];
	n: number;
	kinds: number;
	shown: number;
	turn: number;
	lay: Map<string, TL[]>;
	rlay: Map<string, TL[]>;
	full?: { key: string; lines: TL[] };
	folded?: { key: string; lines: TL[] };
}
export type { Sess };
/** The prompt's messages and where the parse was at its end, worked out once a prompt. */
const promptMsgs = new WeakMap<object, { msgs: Msg[]; at: At }>();

function sessOf(D: SessDoc): Sess {
	const S0 = D.sess;
	if (S0 && S0.n === D.NTOK && S0.kinds === D.kinds) return S0;
	let p = promptMsgs.get(D.P);
	if (!p) {
		const at: At = { gap: "", turn: 0, reply: 0, call: false }, msgs: Msg[] = [];
		parse(D.TS, D.TK, 0, D.CTX, D.CTX, at, msgs);
		for (const m of msgs) if (m.role === "call") callOf(D.TS, m);
		promptMsgs.set(D.P, (p = { msgs, at }));
	}
	const at = { ...p.at }, msgs = p.msgs.slice(), np = msgs.length;
	if (np) msgs[np - 1] = { ...msgs[np - 1] };   // the reply may go on with it
	parse(D.TS, D.TK, D.CTX, D.NTOK, D.CTX, at, msgs);
	for (let k = Math.max(0, np - 1); k < msgs.length; k++) if (msgs[k].role === "call") callOf(D.TS, msgs[k]);
	const mine = msgs.find((m) => m.t0 >= D.CTX);
	return (D.sess = { msgs, n: D.NTOK, kinds: D.kinds, shown: mine?.reply ?? at.reply + 1, turn: mine?.turn ?? at.turn,
		lay: S0?.lay ?? new Map(), rlay: new Map() });
}
/** The message token j is in (-1: the template's); `last`: else the last before it. */
function msgAt(S: Sess, j: number, last = false) {
	let lo = 0, hi = S.msgs.length - 1, k = -1;
	while (lo <= hi) {
		const md = (lo + hi) >> 1;
		if (S.msgs[md].t0 <= j) (k = md), (lo = md + 1);
		else hi = md - 1;
	}
	return k >= 0 && (last || j < S.msgs[k].t1) ? k : -1;
}

// -- markdown on the grid -------------------------------------------------------------------------------------------------

/** A cell's look: bold, italic, inline code, headings, a quote, faint, a code block's, a list's number. */
const B = 1, IT = 2, CODE = 4, H1 = 8, H2 = 16, H3 = 32, QUO = 64, FNT = 128, CODEB = 256, NUM = 512;
/** A cell: its character, its token, its look. */
interface Cell { c: string; j: number; f: number }
/** A line of the session: text (its cells after its glyph `pre`, its message's role, `band` behind; `gh` the tokens a
 * hidden marker held, drawn on the cell at their column), a turn's rule, a blank, a fold, a call, a gap, a summary (an
 * unread message's first line; `head`: over its passages). `j0` the first token, by which lines are found; a gap's
 * tokens `r`. */
interface TL { k: "text" | "rule" | "blank" | "fold" | "call" | "gap" | "summary"; j0: number; m?: number; cells?: Cell[]; pre?: string; role?: Role; band?: Rgb; gh?: [number, number][]; open?: boolean; s?: string; ind?: number; head?: boolean; turn?: number; r?: [number, number] }
const cw = (c: string) => (c.charCodeAt(0) < 0x1100 ? 1 : textWidth(c));
const widthOf = (cells: Cell[]) => cells.reduce((a, z) => a + cw(z.c), 0);
/** A token's text a cell a character: tabs two spaces, zero-width ones dropped, wider than two a dot. */
function cellText(s: string) {
	let o = "";
	for (const ch of s) {
		if (ch === "\n") o += ch;
		else if (ch === "\t") o += "  ";
		else {
			const w = cw(ch);
			o += w === 0 ? "" : w > 2 ? "·" : ch;
		}
	}
	return o;
}
/** Inline markdown of one source line's characters `c` (tokens `t`) into `out`: ** bold, * italic, ` code; $…$ left
 * alone. Markers hidden: their tokens in `hid` at the cell after. */
function inline(c: string[], t: number[], f0: number, out: Cell[], hid: [number, number][]) {
	const after = (i: number, ok: (k: number) => boolean) => {
		for (let k = i; k < c.length; k++) if (ok(k)) return true;
		return false;
	};
	let f = f0, math = false;
	for (let i = 0; i < c.length;) {
		const ch = c[i];
		if (!(f & CODE) && ch === "$") math = !math;
		else if (!math && ch === "`" && (f & CODE || c.indexOf("`", i + 1) > i)) {
			hid.push([out.length, t[i]]), (f ^= CODE), i++;
			continue;
		} else if (!math && !(f & CODE) && ch === "*" && c[i + 1] === "*" && (f & B || after(i + 2, (k) => c[k] === "*" && c[k + 1] === "*"))) {
			hid.push([out.length, t[i]], [out.length, t[i + 1]]), (f ^= B), (i += 2);
			continue;
		} else if (!math && !(f & CODE) && ch === "*" && c[i + 1] === "*" && ((c[i + 2] ?? " ") !== " ") !== ((c[i - 1] ?? " ") !== " ")) {
			hid.push([out.length, t[i]], [out.length, t[i + 1]]), (i += 2);   // its partner outside a passage cut: hidden alone
			continue;
		} else if (!math && !(f & CODE) && ch === "*") {
			const open = !(f & IT) && !!c[i + 1] && c[i + 1] !== " " && (i === 0 || /[\s(\[“"]/.test(c[i - 1])) && after(i + 2, (k) => c[k] === "*" && !/[\s*]/.test(c[k - 1]));
			if (open || (f & IT && i > 0 && c[i - 1] !== " ")) {
				hid.push([out.length, t[i]]), (f ^= IT), i++;
				continue;
			}
		}
		out.push({ c: ch, j: t[i], f });
		i++;
	}
}
/** Tokens a..b-1's source lines: their characters, tokens, and the newline token that ends each. */
function sourceLines(TS: string[], a: number, b: number) {
	const src: { c: string[]; t: number[]; nl?: number }[] = [];
	let cur: { c: string[]; t: number[]; nl?: number } = { c: [], t: [] };
	for (let j = a; j < b; j++) for (const ch of cellText(TS[j])) {
		if (ch === "\n") (cur.nl = j), src.push(cur), (cur = { c: [], t: [] });
		else cur.c.push(ch), cur.t.push(j);
	}
	if (cur.c.length) src.push(cur);
	return src;
}
/** Cells wrapped at `tw` columns on spaces, continuation lines `hang` in: each row's [from, to) in `cells`. */
function wrapCells(cells: Cell[], tw: number, hang: number): [number, number][] {
	const out: [number, number][] = [];
	for (let s = 0, first = true; s < cells.length; first = false) {
		const room = Math.max(4, first ? tw : tw - hang);
		let x = s, w = 0;
		while (x < cells.length && w + cw(cells[x].c) <= room) w += cw(cells[x++].c);
		if (x >= cells.length) {
			out.push([s, x]);
			break;
		}
		let cut = -1;
		for (let y = x; y > s; y--) if (cells[y].c === " ") {
			cut = y;
			break;
		}
		if (cut <= s) out.push([s, Math.max(x, s + 1)]), (s = Math.max(x, s + 1));
		else out.push([s, cut]), (s = cut + 1);
	}
	if (!out.length) out.push([0, 0]);
	return out;
}
const HEAD = /^(\s*)(#{1,6})\s+/, BULLET = /^(\s*)([-*+])\s+/, NUMBERED = /^(\s*)(\d+[.)])\s+/, QUOTE = /^(\s*)>\s?/, RULE = /^\s*(---+|\*\*\*+|___+)\s*$/;

/** Message `k`'s tokens a..b-1 as markdown lines `tw` wide (`first`: its glyph on the first; `plain`: as written). */
function mdLines(D: SessDoc, S: Sess, k: number, a: number, b: number, tw: number, first: boolean, plain: boolean): TL[] {
	const m = S.msgs[k], R = ROLE[m.role], gw = R.g.length, out: TL[] = [], src = sourceLines(D.TS, a, b), room = tw - gw - 1;
	let code = false, blank = 0, lead = first;
	const emit = (cells: Cell[], hid: [number, number][], ind: number, hang: number, band: Rgb | undefined, nl?: number) => {
		// The newline that ends it: a space to light; the hidden markers whose cell went: drawn on the next.
		if (nl !== undefined && !D.TS[nl].trim() && cells.length) cells.push({ c: " ", j: nl, f: 0 });
		const seen = new Set(cells.map((z) => z.j)), gh = hid.filter(([, j]) => !seen.has(j));
		wrapCells(cells, room - ind, hang).forEach(([s, e], x) => {
			const pre = (lead && x === 0 ? R.g : " ".repeat(gw)) + " ".repeat(x === 0 ? ind : ind + hang);
			out.push({ k: "text", cells: cells.slice(s, e), pre, role: m.role, band: band ?? R.band, j0: e > s ? cells[s].j : a, m: k,
				gh: gh.filter(([c]) => c >= s && c < e).map(([c, j]) => [c - s, j]) });
		});
		lead = false;
	};
	const as = (L: { c: string[]; t: number[] }, f: number) => L.c.map((c, i) => ({ c, j: L.t[i], f }));
	// A message's first line, or a passage's cut mid-line, from its first word (a token's leading space).
	const cutIn = a === m.t0 || !D.TS[a - 1]?.endsWith("\n");
	for (let s0 = src[0]; s0 && cutIn && s0.c[0] === " ";) s0.c.shift(), s0.t.shift();
	for (let x = 0; x < src.length; x++) {
		const L = src[x], c = L.c.join("");
		if (!c.trim()) {
			if (!blank++ && out.length) out.push({ k: "blank", j0: L.t[0] ?? L.nl ?? a });
			continue;
		}
		blank = 0;
		if (plain) {
			emit(as(L, 0), [], 0, 0, undefined, L.nl);
			continue;
		}
		if (/^\s*```/.test(c)) {
			code = !code;
			emit(as(L, FNT), [], 0, 0, CODEBG, L.nl);
			continue;
		}
		if (code) {
			emit(as(L, CODEB), [], 2, 0, CODEBG, L.nl);
			continue;
		}
		// A table: this line and those after it starting with |.
		if (/^\s*\|/.test(c)) {
			const rows = [];
			let y = x;
			while (y < src.length && /^\s*\|/.test(src[y].c.join(""))) rows.push(src[y++]);
			x = y - 1;
			out.push(...tableLines(rows, room, m.role, k, lead, a));
			lead = false;
			continue;
		}
		let mt: RegExpExecArray | null, cells: Cell[] = [], ind = 0, hang = 0, f0 = 0, i0 = 0;
		const hid: [number, number][] = [];
		if ((mt = HEAD.exec(c))) {
			(f0 = B | (mt[2].length <= 1 ? H1 : mt[2].length === 2 ? H2 : H3)), (i0 = mt[0].length);
			for (let i = 0; i < i0; i++) hid.push([0, L.t[i]]);
		} else if ((mt = BULLET.exec(c)) && !RULE.test(c)) {
			(ind = Math.min(12, mt[1].length)), (i0 = mt[0].length), (hang = 2);
			const j = L.t[mt[1].length];
			cells.push({ c: "•", j, f: NUM }, { c: " ", j, f: 0 });
		} else if ((mt = NUMBERED.exec(c))) {
			(ind = Math.min(12, mt[1].length)), (i0 = mt[0].length), (hang = mt[2].length + 1);
			for (let i = mt[1].length; i < mt[1].length + mt[2].length; i++) cells.push({ c: L.c[i], j: L.t[i], f: NUM });
			cells.push({ c: " ", j: L.t[i0 - 1], f: 0 });
		} else if ((mt = QUOTE.exec(c))) {
			(i0 = mt[0].length), (f0 = QUO), (hang = 2);
			const j = L.t[mt[1].length];
			cells.push({ c: "▌", j, f: FNT }, { c: " ", j, f: 0 });
		} else if (RULE.test(c)) {
			const cs = L.c.filter((ch) => ch.trim()).map((_, i) => ({ c: "─", j: L.t[i], f: FNT }));
			while (cs.length < Math.min(room, 40)) cs.push({ c: "─", j: L.t[L.t.length - 1], f: FNT });
			emit(cs, [], 0, 0, undefined, L.nl);
			continue;
		} else if ((mt = /^(\s+)/.exec(c))) (ind = Math.min(12, mt[1].length)), (i0 = mt[0].length);
		inline(L.c.slice(i0), L.t.slice(i0), f0, cells, hid);
		emit(cells, hid, ind, hang, undefined, L.nl);
	}
	while (out.length && out[out.length - 1].k === "blank") out.pop();
	return out;
}
/** A markdown table aligned: │ between columns, the header bold, its rule ─┼─; columns cut to fit (…). */
function tableLines(rows: { c: string[]; t: number[] }[], room: number, role: Role, k: number, lead: boolean, a: number): TL[] {
	const R = ROLE[role];
	const parsed = rows.map((r) => {
		const cells: { c: string[]; t: number[]; bar: number }[] = [];
		let cur: (typeof cells)[number] | undefined;
		for (let i = 0; i < r.c.length; i++) {
			if (r.c[i] === "|" && r.c[i - 1] !== "\\") {
				if (cur) cells.push(cur);
				cur = { c: [], t: [], bar: r.t[i] };
			} else if (cur) cur.c.push(r.c[i]), cur.t.push(r.t[i]);
		}
		const dash = (x: { c: string[] }) => /^\s*:?-+:?\s*$/.test(x.c.join("")), sep = cells.some(dash) && cells.every((x) => dash(x) || !x.c.join("").trim());
		return { sep, j0: r.t[0] ?? a, cells: cells.map((x) => {
			const s = x.c.join(""), p = s.length - s.trimStart().length, e = Math.max(p, s.trimEnd().length), out: Cell[] = [];
			inline(x.c.slice(p, e), x.t.slice(p, e), 0, out, []);
			return { cells: out, bar: x.bar };
		}) };
	});
	const n = Math.max(1, ...parsed.map((p) => p.cells.length)), wd = new Array<number>(n).fill(1);
	parsed.forEach((p) => p.sep || p.cells.forEach((c, x) => (wd[x] = Math.max(wd[x], widthOf(c.cells)))));
	const avail = room - 3 * (n - 1) - 4;
	while (wd.reduce((x, y) => x + y, 0) > avail) {
		const mx = Math.max(...wd);
		if (mx <= 4) break;
		wd[wd.indexOf(mx)]--;
	}
	let head = true;
	return parsed.map((p, y) => {
		const cells: Cell[] = [];
		if (p.sep) {
			wd.forEach((w, x) => {
				const j = p.cells[x]?.bar ?? p.j0;
				for (let s = 0; s < w + 2; s++) cells.push({ c: "─", j, f: FNT });
				if (x < n - 1) cells.push({ c: "┼", j: p.cells[x + 1]?.bar ?? j, f: FNT });
			});
			head = false;
		} else wd.forEach((w, x) => {
			const c = p.cells[x]?.cells ?? [], bj = p.cells[x]?.bar ?? p.j0;
			let vis = c, vw = widthOf(c);
			if (vw > w) {
				(vis = []), (vw = 0);
				for (const z of c) {
					if (vw + cw(z.c) > w - 1) break;
					vis.push(z), (vw += cw(z.c));
				}
				vis.push({ c: "…", j: c[vis.length]?.j ?? bj, f: FNT }), vw++;
			}
			cells.push({ c: " ", j: bj, f: 0 });
			for (const z of vis) cells.push(head ? { ...z, f: z.f | B } : z);
			for (let s = vw; s < w; s++) cells.push({ c: " ", j: vis.length ? vis[vis.length - 1].j : bj, f: 0 });
			cells.push({ c: " ", j: bj, f: 0 });
			if (x < n - 1) cells.push({ c: "│", j: p.cells[x + 1]?.bar ?? bj, f: FNT });
		});
		return { k: "text", cells, pre: lead && y === 0 ? R.g : " ".repeat(R.g.length), role, j0: p.j0, m: k, gh: [] };
	});
}

// -- the session's lines: full, or folded to what the token reads ---------------------------------------------------------

/** A result longer than this many tokens folds. */
const LONG = 80;
/** Message k folds in the full session: the system's, a long result (thinking never: every reply's open). */
const folds = (S: Sess, k: number) => {
	const m = S.msgs[k];
	return m.role === "sys" || (m.role === "result" && m.t1 - m.t0 > LONG);
};
/** A result as written (bash's output). */
const plainOf = (S: Sess, k: number) => S.msgs[k].role === "result" && S.msgs[k - 1]?.name === "bash";
/** Message k's lines in the full session, `open` or not: a turn's rule over a user's, a blank between; laid out once a
 * width (the reply's again as it grows). */
function msgLines(D: SessDoc, S: Sess, k: number, tw: number, open: boolean): TL[] {
	const m = S.msgs[k], map = m.t1 <= D.CTX ? S.lay : S.rlay, key = `${k}/${tw}/${+open}`;
	let out = map.get(key);
	if (out) return out;
	out = [];
	if (m.role === "user" && S.msgs[k - 1]?.role !== "user") out.push({ k: "blank", j0: m.t0 }, { k: "rule", turn: m.turn, j0: m.t0 });
	else if (m.role !== "result" && k) out.push({ k: "blank", j0: m.t0 });
	if (m.role === "call") out.push({ k: "call", m: k, j0: m.t0 });
	else if (folds(S, k)) {
		out.push({ k: "fold", m: k, j0: m.t0, open });
		if (open) out.push(...mdLines(D, S, k, m.t0, m.t1, tw, false, plainOf(S, k)));
	} else out.push(...mdLines(D, S, k, m.t0, m.t1, tw, true, plainOf(S, k)));
	map.set(key, out);
	return out;
}
function fullLines(D: SessDoc, S: Sess, tw: number, open: Set<number>, peek: number): TL[] {
	const key = `${tw}/${[...open].join(",")}/${peek}`;
	if (S.full?.key === key) return S.full.lines;
	const lines: TL[] = [];
	S.msgs.forEach((m, k) => {
		for (const l of msgLines(D, S, k, tw, open.has(m.t0) || k === peek)) lines.push(l);
	});
	S.full = { key, lines };
	return lines;
}
/** The passages around a source read: this many tokens either side; the most passages; a message this short whole;
 * the message in focus: this many tokens whole either side of the token in focus (and the question's closing stretch). */
const CTXT = 6, SRCS = 24, SHORT = 30, NEAR = 160;
/** The session cut to what the token at `fp` (of turn `turn`) reads: its heaviest sources, a few tokens either side, a
 * hovered place's too; the message it is in whole for the stretch around it (NEAR; what is written after it stays,
 * dimmed); the question it answers whole up to 2 × NEAR tokens, longer its reads and its last NEAR tokens; unread
 * messages, and those after it, a faint first line; "⋯ n tok" between. Each passage on whole words (words), a part of
 * a line at its edge with no word in the gap (unword). */
function foldedLines(D: SessDoc, S: Sess, fp: number, turn: number, R: Reads, hov: Hov | undefined, tw: number, key: string): TL[] {
	if (S.folded?.key === key) return S.folded.lines;
	const runs = new Map<number, [number, number][]>(), srcs = new Set<number>(), add = (s: number, a: number, b: number) => {
		const k = msgAt(S, s);
		if (k < 0) return;
		const m = S.msgs[k];
		if (!runs.has(k)) runs.set(k, []);
		runs.get(k)!.push([Math.max(m.t0, a), Math.min(m.t1, b)]);
		srcs.add(s);
	};
	for (const [s, w] of R.top.slice(0, SRCS)) if (w >= R.max * 0.03) add(s, s - CTXT, s + CTXT + 1);
	if (hov && hov.best >= 0) add(hov.best, hov.best - 20, hov.best + 21);
	const fm = msgAt(S, fp, true), cm = S.msgs[fm], full0 = cm ? Math.max(cm.t0, fp - NEAR) : fp, out: TL[] = [];
	S.msgs.forEach((m, k) => {
		if (m.role === "user" && S.msgs[k - 1]?.role !== "user") out.push({ k: "blank", j0: m.t0 }, { k: "rule", turn: m.turn, j0: m.t0 });
		else if (m.role !== "result" && out.length) out.push({ k: "blank", j0: m.t0 });
		if (m.role === "call") return void out.push({ k: "call", m: k, j0: m.t0 });
		if (m.t0 > fp) return void out.push({ k: "summary", m: k, j0: m.t0 });
		let rs = (runs.get(k) ?? []).sort((x, y) => x[0] - y[0]);
		if (k === fm) rs = [...rs.filter((r) => r[1] <= full0), [full0, Math.min(m.t1, fp + 1 + NEAR)]];
		else if (m.role === "user" && m.turn === turn) rs = m.t1 - m.t0 <= 2 * NEAR ? [[m.t0, m.t1]] : [...rs.filter((r) => r[0] < m.t1 - NEAR), [m.t1 - NEAR, m.t1]];
		else if (m.t1 - m.t0 <= SHORT) rs = [[m.t0, m.t1]];
		const merged: [number, number][] = [];
		for (const r of rs.map((r) => words(D, m, r[0], r[1]))) {
			const p = merged[merged.length - 1];
			if (p && r[0] <= p[1] + CTXT) p[1] = Math.max(p[1], r[1]);
			else merged.push([r[0], r[1]]);
		}
		// A line's part without a word: to the gap, or (read, or the token) with the word before or after it.
		for (let x = merged.length - 1; x >= 0; x--) {
			const r = merged[x];
			unword(D.TS, r, merged[x - 1]?.[1] ?? m.t0, merged[x + 1]?.[0] ?? m.t1, (a, b) => !hasRange(srcs, a, b) && !(fp >= a && fp < b));
			if (r[0] >= r[1]) merged.splice(x, 1);
		}
		if (!merged.length) return void out.push({ k: "summary", m: k, j0: m.t0 });
		let at = m.t0, first = true;
		const ind = ROLE[m.role].g.length;
		if (m.role === "result" || m.role === "sys") out.push({ k: "summary", m: k, j0: m.t0, head: true }), (first = false);
		for (const [a, b] of merged) {
			if (a > at) out.push({ k: "gap", s: `${wholeNum(a - at)} tok`, ind, j0: a, r: [at, a] });
			out.push(...mdLines(D, S, k, a, b, tw, first, plainOf(S, k)));
			(first = false), (at = b);
		}
		// None where what is left has no text (the unsent </think>: an empty token).
		let rest = false;
		for (let j = at; j < m.t1 && !rest; j++) rest = D.TS[j] !== "";
		if (rest) out.push({ k: "gap", s: `${wholeNum(m.t1 - at)} tok`, ind, j0: at, r: [at, m.t1] });
	});
	S.folded = { key, lines: out };
	return out;
}
/** Token j goes on with the word token j - 1 ends (no space or punctuation between them). */
const goesOn = (TS: string[], j: number) => /^[\p{L}\p{N}_]/u.test(TS[j] ?? "") && /[\p{L}\p{N}_]$/u.test(TS[j - 1] ?? "");
/** Passage [a, b) of message m widened to whole words, at most CTXT tokens each side. */
function words(D: SessDoc, m: Sess["msgs"][number], a: number, b: number): [number, number] {
	for (let x = 0; x < CTXT && a > m.t0 && goesOn(D.TS, a); x++) a--;
	for (let x = 0; x < CTXT && b < m.t1 && goesOn(D.TS, b); x++) b++;
	return [a, b];
}
/** Passage `r` (within lo..hi) where its first line's part before its first newline, or its last line's after its
 * last, holds no letter or digit: without it where `drop` lets it go (a passage all such: emptied), else with the word
 * before it (after it, the last's) on its line, CTXT tokens at most. */
function unword(TS: string[], r: [number, number], lo: number, hi: number, drop: (a: number, b: number) => boolean) {
	const wordy = (a: number, b: number) => TS.slice(a, b).some((t) => /[\p{L}\p{N}]/u.test(t)), nl0 = (j: number) => j <= lo || TS[j - 1].endsWith("\n");
	const back = () => {   // from the word before r[0] on its line
		for (let x = 0; x < CTXT && !nl0(r[0]) && !wordy(r[0], r[0] + 1); x++) r[0]--;
		for (let x = 0; x < CTXT && r[0] > lo && goesOn(TS, r[0]); x++) r[0]--;
	};
	let nl = r[0];
	while (nl < r[1] && !TS[nl].includes("\n")) nl++;
	if (nl === r[1]) return void (!wordy(r[0], r[1]) && (drop(r[0], r[1]) ? (r[1] = r[0]) : back()));
	if (!nl0(r[0]) && !wordy(r[0], nl + 1)) drop(r[0], nl + 1) ? (r[0] = nl + 1) : back();
	let ln = r[1] - 1;
	while (ln >= r[0] && !TS[ln].includes("\n")) ln--;
	if (ln < r[1] - 1 && !wordy(ln + 1, r[1])) {
		if (drop(ln + 1, r[1])) r[1] = ln + 1;
		else for (let x = 0; x < CTXT && r[1] < hi && !TS[r[1] - 1].includes("\n") && !wordy(ln + 1, r[1]); x++) r[1]++;
	}
}
const hasRange = (s: Set<number>, a: number, b: number) => [...s].some((j) => j >= a && j < b);
/** The line showing token `pos` (the last line starting at or before it, else the one holding it). */
function lineOf(lines: TL[], pos: number) {
	let lo = 0, hi = lines.length - 1, best = 0;
	while (lo <= hi) {
		const md = (lo + hi) >> 1;
		if (lines[md].j0 <= pos) (best = md), (lo = md + 1);
		else hi = md - 1;
	}
	for (let x = best; x >= 0 && x > best - 400; x--) {
		const c = lines[x].cells;
		if (c?.some((z) => z.j === pos)) return x;
		if (c?.length && c[c.length - 1].j < pos && x < best) break;
	}
	return best;
}
/** The tokens line l stands for: a text line's, a gap's, a closed fold's, a call's, an unread message's (over its
 * passages: none, they stand for themselves). */
function spanOf(S: Sess, l: TL): [number, number] | undefined {
	if (l.k === "text") {
		const c = l.cells!;
		if (!c.length) return undefined;
		let a = c[0].j, b = c[c.length - 1].j;
		for (const [, j] of l.gh ?? []) (a = Math.min(a, j)), (b = Math.max(b, j));
		return [a, b + 1];
	}
	if (l.k === "gap") return l.r;
	const m = l.m === undefined ? undefined : S.msgs[l.m];
	return m && ((l.k === "fold" && !l.open) || l.k === "call" || (l.k === "summary" && !l.head)) ? [m.t0, m.t1] : undefined;
}

// -- drawing ---------------------------------------------------------------------------------------------------------

/** What a frame draws with: the session, the token in focus's place, the tokens of its reply ([a, b)), its turn and
 * reply number, its reads, the place hovered on the right. */
interface Ctx { D: SessDoc; S: Sess; fp: number; own: [number, number]; pre: (j: number) => boolean; turn: number; shown: number; R: Reads; hov?: Hov; sel?: [number, number]; pick: boolean }
/** A token's tag: of the reply in focus r:j (a click steps or pins there); a reply's p:j (a click opens its reply); a
 * prompt token with its row (`pre`) r:j. */
const replyTag = (j: number, X: Ctx) =>
	j >= X.own[0] && j < X.own[1] ? `r:${j}` : j >= X.D.CTX || X.D.TK[j] >= 4 ? `p:${j}` : X.pre(j) ? `r:${j}` : undefined;
/** A cell's look: its markdown, then what is read (Ctx.R: amber by weight up to READ_TOP, its top 5 bold), the token
 * picked solid pink, bold, underlined (and a passage's tokens: Ctx.sel; nothing picked, none), after it faint, the
 * place hovered pink (its reads and its heaviest whole, the rest a pink wash; over the selection pink text on the
 * wash, underlined; a head's source pink text underlined). Replies' tokens tagged (replyTag), other sources read s:j, the
 * rest t:j (a drag's: dock.ts). */
function cellStyle(z: Cell, line: TL, X: Ctx, ghost?: number) {
	const j = z.j, f = z.f, lf = ROLE[line.role!].fg, band = line.band, text = lf === C.text, it = !!(f & IT);
	let fg = lf, bg: Rgb | undefined = band, b = !!(f & B);
	if (f & (H1 | H2)) (fg = text ? C.accent : mix(lf, C.accent, 0.5)), (b = true);
	else if (f & (H3 | B)) (fg = text ? BOLDFG : mix(lf, WHITE, 0.3)), (b = true);
	if (f & (CODE | CODEB)) (fg = text ? CODEFG : mix(CODEFG, lf, 0.5)), (bg = CODEBG);
	if (f & QUO) fg = mix(fg, C.bg, 0.3);
	if (f & FNT) fg = C.faint;
	if (f & NUM) fg = mix(C.accent, lf, 0.4);
	const tag0 = replyTag(j, X), tag = tag0 ?? `t:${j}`, h = X.hov, pin = (k?: number) => k !== undefined && !!X.sel && k >= X.sel[0] && k <= X.sel[1];
	// The token picked, a passage's tokens: solid pink (the token in focus underlined); where a place hovered covers
	// them, pink text on the hover's wash, underlined.
	const fu = j === X.fp || ghost === X.fp, sel = pin(j) || pin(ghost) || (X.pick && fu);
	const w = X.R.m.get(j) || (ghost !== undefined ? X.R.m.get(ghost) : undefined);
	// A head's heaviest source (the heads grid's head hovered or pinned): pink text underlined, not the pin's block.
	if (h?.key?.startsWith("h:") && j >= h.a && j < h.b) return { fg: HOVC, bg, b: true, it, tag: sel ? tag : tag0 ?? `s:${j}`, ul: HOVC };
	if (h && h.msg === undefined && j >= h.a && j < h.b) {
		if (sel) return { fg: HOVC, bg: mix(band ?? C.bg, HOVC, 0.22), b: true, it, tag, ul: true };
		if (w || j === h.best || h.b - h.a <= 2) return { fg: C.bg, bg: HOVC, b: true, it, tag: tag0 ?? `s:${j}` };
		bg = mix(band ?? C.bg, HOVC, 0.16);
	}
	if (sel) return { fg: C.bg, bg: HOVC, b: true, it, tag, ul: fu };
	if (j > X.fp) return { fg: mix(fg, C.bg, 0.62), bg, b, it, tag };
	if (w) {
		const a = litA(Math.pow(w / X.R.max, 0.6), READ_TOP);
		return { fg: litFg(a), bg: litBg(a), b: b || X.R.rank.get(j)! <= 5, it, tag: tag0 ?? `s:${j}` };
	}
	return { fg, bg, b, it, tag };
}
function textLn(l: TL, w: number, X: Ctx) {
	const L = new Line().text(l.pre!, ROLE[l.role!].gc, false, l.band), gh = new Map(l.gh);
	l.cells!.forEach((z, x) => {
		const s = cellStyle(z, l, X, gh.get(x));
		L.text(z.c, s.fg, s.b, s.bg, s.tag, s.ul ?? false, s.it);
	});
	return L.fit(w, l.band);
}
/** A message's first words on a line. */
function firstLine(D: SessDoc, m: Msg) {
	let s = "";
	for (let j = m.t0; j < m.t1 && s.length < 240; j++) s += D.TS[j];
	return home(s.replace(/\s+/g, " ").trim());
}
const nameOf = (S: Sess, k: number) => (S.msgs[k].role === "result" ? S.msgs[k - 1]?.name ?? "result" : ROLE[S.msgs[k].role].name);
/** The share of the token's attention that falls in message m. */
const shareIn = (R: Reads, m: Msg) => {
	let v = 0;
	for (const [s, w] of R.m) if (s >= m.t0 && s < m.t1) v += w;
	return v;
};
/** The heat strip's cells. */
const NB = 40;
/** The columns always kept at the right for a band cell's bracket and share ("├ 0.47%"): one width whether hovered or not, so the
 * session never wraps again as the mouse moves. */
const BR = 7;
/** A fold: its glyph, name, length, ▸ (▾ open), a heat strip of the reads in it (each cell tagged fs:t0:b), their
 * share, its first words; tagged f:t0 (a click unfolds). */
function foldLn(l: TL, w: number, X: Ctx) {
	const k = l.m!, m = X.S.msgs[k], n = m.t1 - m.t0, R = ROLE[m.role], tag = `f:${m.t0}`, v = new Float64Array(NB);
	const L = new Line().text(R.g, R.gc, false, undefined, tag).text(`${nameOf(X.S, k)} `, m.role === "result" ? TOOLT : R.gc, false, undefined, tag)
		.text(`${wholeNum(n)} tok `, C.dim, false, undefined, tag).text(l.open ? "▾ " : "▸ ", C.faint, false, undefined, tag);
	for (const [s, ww] of X.R.m) if (s >= m.t0 && s < m.t1) v[Math.min(NB - 1, Math.floor(((s - m.t0) / n) * NB))] += ww;
	const mx = Math.max(...v), base = mix(UNLIT, R.gc, 0.22), hb = X.hov?.msg === k ? X.hov.bin : -1, sh = shareIn(X.R, m);
	for (let b = 0; b < NB; b++) {
		const f = 0.3 + 0.7 * Math.pow(v[b] / mx, 0.6), c = b === hb ? HOVC : v[b] > 0 ? rampAt(STOPS, f) : base;
		L.light(c, c, `fs:${m.t0}:${b}`);
	}
	L.text(" " + (sh > 0 ? sharePct(sh, 5) : "·").padStart(5), sh > 0 ? C.accent : C.faint, sh > 0);
	return L.text("  " + firstLine(X.D, m), l.open || m.t0 > X.fp ? C.faint : C.dim).fit(w);
}
/** A call: ● its name (lit by what is read in it), its arguments. */
function callLn(l: TL, w: number, X: Ctx) {
	const m = X.S.msgs[l.m!], after = m.t0 > X.fp, sh = shareIn(X.R, m), a = sh ? litA(Math.pow(Math.min(1, sh / X.R.max), 0.6), READ_TOP) : 0;
	return new Line().text("● ", after ? C.faint : C.good).text(m.name ?? "call", sh ? litFg(a) : after ? C.faint : C.good, true, sh ? litBg(a) : undefined)
		.text("(", C.faint).text(m.args ?? "", after ? C.faint : C.dim).text(")", C.faint).fit(w);
}
/** An unread message's first line (a reply's tagged as its first token: a click opens or steps there); over a passage
 * of a result or the system's (`head`), its share. */
function summaryLn(l: TL, w: number, X: Ctx) {
	const k = l.m!, m = X.S.msgs[k], R = ROLE[m.role], name = m.role === "answer" || m.role === "user" ? "" : `${nameOf(X.S, k)} `;
	const tag = MODEL.has(m.role) ? replyTag(m.t0, X) : undefined;
	const L = new Line().text(R.g, R.gc, false, undefined, tag).text(name, m.role === "result" ? TOOLT : R.gc, false, undefined, tag).text(`${wholeNum(m.t1 - m.t0)} tok`, C.dim, false, undefined, tag);
	if (l.head) return L.text(`  ·  ${sharePct(shareIn(X.R, m))} of its attention`, C.accent).fit(w);
	return L.text("  " + firstLine(X.D, m), C.faint, false, undefined, tag).fit(w);
}
function anyLn(l: TL, w: number, X: Ctx): Line {
	if (l.k === "blank") return new Line().fit(w);
	if (l.k === "rule") {
		const L = new Line().text("── ", C.rule).text(` turn ${l.turn} `, l.j0 > X.fp ? C.faint : C.dim, l.turn === X.turn);
		return L.text("─".repeat(Math.max(0, w - L.w)), C.rule).fit(w);
	}
	if (l.k === "fold") return foldLn(l, w, X);
	if (l.k === "call") return callLn(l, w, X);
	if (l.k === "summary") return summaryLn(l, w, X);
	if (l.k === "gap") return new Line().text(" ".repeat(l.ind ?? 4) + "⋯ " + l.s, C.faint).fit(w);
	return textLn(l, w, X);
}
/** For the attention screen's band labels and cell line: the system's first token (-1: none), each turn's first token
 * by its number, where token j is (as the title says it). */
export function sessionMarks(D: SessDoc) {
	const S = sessOf(D), turns: [number, number][] = [];
	for (const m of S.msgs) if (m.role === "user" && turns.at(-1)?.[0] !== m.turn) turns.push([m.turn, m.t0]);
	return { sys: S.msgs.find((m) => m.role === "sys")?.t0 ?? -1, turns, where: (j: number) => where(S, j, S.shown) };
}
/** Where token j is, in words (`shown`: the reply in focus's number). */
function where(S: Sess, j: number, shown: number) {
	const k = msgAt(S, j);
	if (k < 0) return "template";
	const m = S.msgs[k], th = m.role === "think" ? "thinking" : "answer";
	return m.role === "result" ? `${nameOf(S, k)} output` : m.role === "call" ? `${m.name ?? "a"} call` : m.role === "user" ? `turn ${m.turn} ❯`
		: m.role === "sys" ? "system" : m.reply === shown ? `this reply's ${th}` : `reply ${m.reply}'s ${th}`;
}

// -- the pane -----------------------------------------------------------------------------------------------------------

/** A fold's heat cell by its tag (fs:t0:b): its tokens, its heaviest read. */
function heatCell(S: Sess, R: Reads, tag: string): Hov | undefined {
	const x = /^fs:(\d+):(\d+)$/.exec(tag), k = x ? msgAt(S, +x[1]) : -1, m = S.msgs[k];
	if (!x || !m) return undefined;
	const bin = +x[2], n = m.t1 - m.t0, a = m.t0 + Math.floor((bin / NB) * n), b = m.t0 + Math.floor(((bin + 1) / NB) * n);
	let best = -1, bw = 0;
	for (const [s, w] of R.m) if (s >= a && s < b && w > bw) (bw = w), (best = s);
	return { a, b, best, msg: k, bin };
}

/** SESSION for the token at `fp` of D (of the reply in focus, its tokens `own`; its prompt's with a row `pre`), w by h: its title, then the session
 * (full, or S.fold: folded to its reads), the last column where in it the view is. Following, the token in focus kept in view (S.top kept; folded, two thirds
 * down); the wheel's (S.scroll) where it put it; a place hovered or pinned on the right (`hov`) scrolled to once when
 * out of view (S.peek, until the wheel or the place goes) and opened when folded; BR columns kept left of the last for a band cell's bracket and share (`hov.share`). Its tokens in view (`span`; each line's: `inView`) and its first fold in view (`fold`, its first token). */
export function sessionPane(D: SessDoc, St: AttnState, fp: number, own: [number, number], pre: (j: number) => boolean, R: Reads, hov: Hov | undefined, w: number, h: number) {
	const S = sessOf(D), rows = h - 1, open = St.open ?? new Set<number>(), tag = St.hover ?? "";
	const mine = own[0] < D.CTX ? S.msgs.find((m) => m.t0 >= own[0]) : undefined, turn = mine?.turn ?? S.turn, shown = mine?.reply ?? S.shown;
	const fs = heatCell(S, R, tag);
	if (fs) hov = fs;
	const br = BR, tw = w - 1 - br;
	const to = hov && hov.msg === undefined ? (hov.best >= 0 ? hov.best : hov.a) : -1, tk = to >= 0 ? msgAt(S, to) : -1;
	const peek = !St.fold && tk >= 0 && folds(S, tk) && !open.has(S.msgs[tk].t0) ? tk : -1;
	const lines = St.fold ? foldedLines(D, S, fp, turn, R, hov, tw, `${fp}/${tw}/${to}/${R.top.slice(0, SRCS).filter(([, v]) => v >= R.max * 0.03).map(([j]) => j).join(",")}`) : fullLines(D, S, tw, open, peek);
	const clamp = (t: number) => Math.max(0, Math.min(t, lines.length - rows));
	// A fold's heat cell clicked (dock.ts): opened, its heaviest read (else its first token) a third down.
	const jm = heatCell(S, R, St.jump ?? "");
	if (jm && !St.fold) St.scroll = clamp(lineOf(lines, jm.best >= 0 ? jm.best : jm.a) - Math.floor(rows / 3));
	St.jump = undefined;
	const fl = lineOf(lines, fp);
	let top = St.scroll ?? (St.fold ? fl - Math.floor(rows * 0.72) : St.top ?? -1);
	if (St.scroll === undefined && !St.fold && (top < 0 || fl < top + 3 || fl > top + rows - 4)) top = fl - Math.floor(rows * 0.6);
	top = clamp(top);
	// shift+←/→'s end (dock.ts) out of view: scrolled to, held there as the wheel holds it.
	const see = St.see === undefined ? -1 : lineOf(lines, St.see);
	if (see >= 0 && (see < top || see >= top + rows)) St.scroll = top = clamp(see - Math.floor(rows / 2));
	if (St.scroll !== undefined) St.scroll = top;
	(St.top = top), (St.see = undefined);
	// The place hovered or pinned: scrolled to once (out of view), when it comes or changes; the wheel then moves freely.
	const wk = to < 0 ? undefined : hov?.key ?? String(to);   // the place (a head's: the head, not each token's source)
	if (wk === undefined) St.peek = St.went = undefined;
	else if (St.went !== wk) {
		const t = lineOf(lines, to);
		(St.went = wk), (St.peek = t < top + 2 || t > top + rows - 3 ? clamp(t - Math.floor(rows / 2)) : undefined);
	}
	if (St.peek !== undefined) top = clamp(St.peek);
	St.view = top;
	// The title: where the reply is; what the mouse is over.
	const X: Ctx = { D, S, fp, own, pre, turn, shown, R, hov, sel: passageOf(St) ?? (St.pin ? [fp, fp] : undefined), pick: picked(St) }, head = new Line().text(" SESSION ", C.bg, true, C.accent).text(`  turn ${turn} · reply ${shown} · `, C.dim)
		.text(St.fold ? "folded to its reads" : "full", St.fold ? C.accent : C.text, !!St.fold);
	const tj = /^[srp]:(\d+)/.exec(tag), j = tj ? +tj[1] : to;
	let info = "";
	if (fs && hov) info = `${where(S, hov.a, shown)} · ${hov.best >= 0 ? `${sharePct(R.m.get(hov.best)!)} here` : "not read here"}`;
	else if (/^f:/.test(tag)) info = open.has(+tag.slice(2)) ? "click: fold" : "click: unfold";
	else if (/^p:/.test(tag)) info = `${where(S, j, shown)} · click: open it`;
	else if (j >= 0 && R.m.has(j)) info = `#${rankOf(R, j)} of ${R.m.size} · ${sharePct(R.m.get(j)!)} · ${where(S, j, shown)}`;
	else if (j >= 0) info = `${where(S, j, shown)} · token ${wholeNum(j)}`;
	if (info) head.text("   " + info, C.dim);
	// A band cell's tokens read: a bracket down the lines they are on (in view), its share (bold, ├ on a middle line) by
	// its heaviest token's line, else by the middle one in view.
	const mark = new Map<number, string>(), hb = hov;
	let ym = -1;
	if (hb?.share) {
		let f = -1, e = -1, lb = -1;
		lines.forEach((l, i) => {
			const s = spanOf(S, l);
			if (s && s[0] < hb.b && s[1] > hb.a) (f = f < 0 ? i : f), (e = i), (lb = lb < 0 && s[0] <= hb.best && hb.best < s[1] ? i : lb);
		});
		const y0 = Math.max(f, top), y1 = Math.min(e, top + rows - 1);
		ym = (lb >= y0 && lb <= y1 ? lb : (y0 + y1) >> 1) - top;
		if (f >= 0) for (let y = y0; y <= y1; y++) mark.set(y - top, f === e ? "]" : y === f ? "┐" : y === e ? "┘" : y - top === ym ? "├" : "│");
	}
	const out = [head.fit(w)], g0 = Math.floor((top / Math.max(1, lines.length)) * rows), g1 = Math.max(g0 + 1, Math.ceil(((top + rows) / Math.max(1, lines.length)) * rows));
	let fold: number | undefined;
	for (let y = 0; y < rows; y++) {
		const l = lines[top + y];
		if (l?.k === "fold" && fold === undefined) fold = S.msgs[l.m!].t0;
		const m = mark.get(y) ?? "", p = m && y === ym ? ` ${sharePct(hb!.share!, BR - 2)}` : "";
		out.push((l ? anyLn(l, tw, X) : new Line().fit(tw)).text(m, HOVC).text(p, HOVC, true).text(" ".repeat(br - m.length - p.length))
			.text(y >= g0 && y < g1 && lines.length > rows ? "▐" : " ", C.faint));
	}
	const span: [number, number] = [lines[top]?.j0 ?? 0, lines[top + rows]?.j0 ?? D.NTOK], inView: [number, number][] = [];
	for (let y = top; y < top + rows; y++) {
		const c = lines[y]?.cells;
		if (c?.length) inView.push([c[0].j, c[c.length - 1].j + 1]);
	}
	return { lines: out, span, fold, inView };
}
