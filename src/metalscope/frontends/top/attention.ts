/**
 * The attention screen (v): where the model looked while writing the reply, from each token's attention (state.ts
 * AttnStep, the layers' head means). Across the whole width under the header, the band (bandLines): every layer over
 * the context up to the selection, on one axis, twice: the reply so far over the panel's token (or the passage), one bar
 * scale and one step ladder for both. Under it, from WIDE_W text columns, two halves: on the left the SESSION the reply
 * is in, what the token picked reads lit amber in it (nothing picked: the whole reply's reads; session.ts); on the right A3's ATTENTION (the token's reads by region,
 * what was set aside), each head's share of a place where the reply has head weights (headsGrid), over the whole reply's TOTALS (each source's recorded weight summed
 * over all its tokens, a line each, by weight) and the token's own sources (a line each, by its weight at the layers
 * chosen). Narrower, the right half alone; too short for the band (bandFit), the single grid
 * (layerLines) in the right half instead. Every share is of all attention (pairs: the one base). The chat template is
 * left out of the picture (a: ranked), not the base: it takes much of the weight and says little. w looks only so far
 * back from each token (the band's axis then from there). All is as of the token in focus but TOTALS; the panel's own (the now line,
 * the band's lower block, the sources) of a reply token hovered (or a prompt token whose row the engine scored, Reply.promptAttn), unless pinned.
 * An earlier reply opened (top's openAt) is drawn inside the session's newest (the frame: Live.frame), what came after
 * it faint. The mouse (dock.ts handleMouse, attnColumns' tagAt) over a source row, a grid cell or the reading-from
 * strip: its tokens pink, the session scrolled to them. A passage marked in the session (AttnState.sel: a drag,
 * shift+←/→) is a pin of several tokens: the panel reads its tokens' rows as one (passageRow), pink in the session.
 */

import { type AttnState, type Col, HOVC, Line, cols, litA, litBg, litFg, passageOf, picked, term } from "./attnbase.ts";
import { spareCut } from "./board.ts";
import { COLOURS, RAMP, type Rgb, THINK_CLOSE, THINK_OPEN, finePct, finePctOr0, kNum, padLines, sharePct, type Think, thinkStep, wholeNum, wholePct } from "./draw.ts";
import { STOPS, type Stops, mix, rampAt } from "./lights.ts";
import { type Hov, type Reads, type Sess, sessionMarks, sessionPane } from "./session.ts";
import { type AttnStep, HWQ, HW_KEEP, type Prompt, type Reply, addHeads, headShares, lentAt, promptRow } from "./state.ts";

export { type AttnState, passageOf };

/** The panes the wheel scrolls (attnColumns' paneAt); undefined: it steps the token. */
export type AttnPane = "tally" | "reads" | "text" | undefined;
export const WINS = [0, 100000, 10000, 1000, 100, 50, 10];
/** The look-back after `win` (w): the next size under it that leaves a source out, after the smallest all. A window
 * leaves one out only where a row reads more tokens than it: the newest row reads `reach` (winReach). Its name. */
export const nextWin = (win: number, reach = Infinity) => WINS.find((s) => s && s < reach && (!win || s < win)) ?? 0;
const winName = (win: number) => (win ? `back ${win >= 1000 ? `${win / 1000}k` : win}` : "all");
/** The tokens reply `r`'s newest row reads (the row at its token's place less one: the context up to there). */
export const winReach = (r: Reply | undefined) => Math.max(0, (attnDoc(r, true)?.NTOK ?? 1) - 1);
/** The two halves from WIDE_W text columns; narrower, the right alone. */
export const WIDE_W = 220;
/** The layer grid's label and distance columns, each side of its cells; the reading-from strip's rows. */
const LAYW = 8;
/** The band's numbers column (≥1k, med); its lines besides the blocks' (the title, the caption or the cell hovered, the
 * region strip, its labels, the rule); the lines it leaves the halves at least. */
const NUMW = 12, BAND_FIXED = 6, BELOW = 16;

// -- colours ----------------------------------------------------------------------------------------------------------

const C = COLOURS, UNLIT = STOPS[0][1], WHITE = STOPS[STOPS.length - 1][1];
/** Region colours by kind: template (sinks), system, user, tool, reply, thinking (the reply's amber, darker). */
const KC: Rgb[] = [[120, 126, 140], C.lens, C.help, C.good, C.accent, mix(C.accent, C.faint, 0.4)];
const HEAT: Stops[] = KC.map((c) => [[0, mix(UNLIT, c, 0.25)], [0.5, c], [1, mix(c, WHITE, 0.75)]]);
/** The band's five steps' lower edges, a share of all attention at NREF cells (fitted on a 30k-token session at about
 * 130 tokens a cell, as shares of the weight then drawn, then × ~0.3: that weight of a row at a layer, its 10 heaviest
 * less the template and the 3 tokens before it, is 0.28 to 0.37 on twelve models' traces): with fewer cells each holds more, so they
 * rise as NREF / the cells the session fills. Their colours, one amber toward white, unlit under the first. */
const STEPS5 = [0.00006, 0.0002, 0.0005, 0.0015, 0.005], NREF = 232;
const LV: Rgb[] = [UNLIT, mix(UNLIT, C.accent, 0.55), mix(UNLIT, C.accent, 0.8), C.accent, mix(C.accent, WHITE, 0.5), mix(C.accent, WHITE, 0.92)];
/** The head shown's row (the heads grid's head hovered or pinned): pink by √ of the head's share of the cell, not the
 * steps (all of it: full pink), unlit under 0.5%. */
const headPink = (x: number) => (x >= 0.005 ? mix(UNLIT, HOVC, 0.12 + 0.88 * Math.sqrt(Math.min(1, x))) : UNLIT);
/** The bars' bottom line's track; the column hovered, tinted through both blocks. */
const TRACK = mix(C.bg, UNLIT, 0.6), TINT = 0.12;
/** The block the band's upper rows are (the reply so far), as the title's chip. */
const SOFARC = mix(C.dim, C.text, 0.45);
/** A list row's columns before its layer strip (rank, bar, %), the least its excerpt keeps; a strip cell whose layers
 * leave the source out. */
const ROWW = 19, EXMIN = 28, LAYOFF = mix(C.bg, UNLIT, 0.7);
/** A source's words by the context's kinds (vk): the prompt, the thinking, the reply (one amber, two strengths). */
const THINKC = mix(C.accent, C.dim, 0.5);
const REPLYC = mix(C.accent, WHITE, 0.4);
/** The words around a source, by kind; a newline in them; a cut. */
const CTXK: Rgb[] = [mix(C.dim, C.text, 0.3), mix(THINKC, C.bg, 0.15), mix(REPLYC, C.bg, 0.3)], NLC = mix(C.faint, C.bg, 0.2);

const T = (s: string, fg?: Col, bold = false) => new Line().text(s, fg, bold);
const blank = () => new Line();
const pad = (ls: Line[], h: number, w: number) => padLines(ls, Math.max(0, h), blank).map((l) => l.fit(w));
const title = (name: string, w: number, right?: Line, bg: Rgb = C.accent) => {
	const L = new Line().text(` ${name} `, C.bg, true, bg);
	if (right) L.text("  ").add(right);
	return L.fit(w);
};
const EIGHTHS = " ▏▎▍▌▋▊▉█";
const hbar = (v: number, max: number, w: number) => {
	const e = max > 0 ? Math.round((v / max) * w * 8) : 0;
	let s = "█".repeat(Math.floor(e / 8));
	if (e % 8) s += EIGHTHS[e % 8];
	return s.padEnd(w, " ");
};
const SPECIAL: Record<string, string> = { "<|im_start|>": "⟨start⟩", "<|im_end|>": "⟨end⟩", "<|endoftext|>": "⟨end⟩",
	...Object.fromEntries([...THINK_OPEN.map((m) => [m, "⟨think⟩"]), ...THINK_CLOSE.map((m) => [m, "⟨/think⟩"])]) };
/** A token on one line: specials by name, newlines ↵, tabs a space. */
const disp = (s: string) => SPECIAL[s] ?? s.replace(/\n/g, "↵").replace(/\t/g, " ");
/** A reply token's kind: the server's (TokenEvent.kind: livestream.template_text's rule, the one there is; none
 * sent, the reply's). A reply place with no token (one the server never sends: a special, as Qwen's </think>) is the
 * template's, as a special is in the prompt. Thinking's 5: update. */
const replyKind = (t: { kind?: number } | undefined) => (!t ? 0 : t.kind ?? 4);

// -- the reply as A3's data: the prompt's tokens then the reply's, their regions and segments --------------------------

interface Region { k: number; l: string | null; t0: number; t1: number }
/** A reply as the screen reads it, kept per reply (attnDoc) and brought up to date as its tokens come: the prompt's
 * tokens then the reply's (TS; DS as shown), their kinds and regions; `sinks` the prompt's template tokens; the tally so
 * far (the grid's and TOTALS'; `wtally` TOTALS' within w), the excerpts and the session (session.ts) drawn (dropped where a token already in changes); `id` its own (a Doc made again never meets an older one's cached shares). The typed arrays have room past
 * NTOK. */
interface Doc {
	TS: string[];
	DS: string[];
	TK: Uint8Array;
	CTX: number;
	NTOK: number;
	steps: (AttnStep | undefined)[];
	/** The reply: its prompt rows (Reply.promptAttn, Reply.rows: prompt token j's is row j - 1's, promptRow); whether it ended. */
	pre?: Pick<Reply, "promptAttn" | "rows" | "done" | "hwVer" | "hwRow" | "cached">;
	layers: number[];
	SEGS: Region[];
	TSEG: Int32Array;
	sinks: number[];
	P: Prompt;
	base: number;
	toks?: unknown[];
	ntoks: number;
	has: boolean;
	tally?: Tally;
	wtally?: Tally;
	/** The passage's row (passageRow), the rows it is the mean of and their tokens (i: a prompt token's negative). */
	pass?: { a: number; b: number; n: number; rows: AttnStep[]; is: number[]; st?: AttnStep; rd?: Map<AttnStep, { k: string; m: Map<number, number> }> };
	/** The band's lower block counted (Screen.selTally): one at a time, for the row (or passage) `o` at `key`. */
	selT?: { o: object; key: string; T: Tally };
	/** The heads' grids and reads (Screen.headGrid, headReads) for the rows and settings `k` (the lower block's rows
	 * `o`), the newest HC_KEPT (lru), and headReads' scratch array. */
	hc?: { k: string; o?: object; m: Map<string, unknown> };
	acc?: Float64Array;
	/** The reply so far's heads' sums (Screen.soFarGrid): for `k`, its first `n` rows (the last `last`). */
	hg0?: { k: string; n: number; last?: AttnStep; H: number; bad: boolean; s: Float64Array };
	/** What a row reads (Screen.readsOf) for its settings `k`, by the row: the newest RD_KEPT rows' (lru); a passage's
	 * mean row's on the passage (pass.rd), let go with it. */
	rd?: Map<AttnStep, { k: string; m: Map<number, number> }>;
	/** Bumped when a token already in changes kind (the shares and layouts are kept by it). */
	kinds: number;
	id: number;
	snips?: Map<string, Snip>;
	sess?: Sess;
	/** The thinking read so far (update): the next token `j`, the state before it (`st`), the reply token ending it
	 * (-1: none yet). Carried on while no token it read changed. */
	th?: { j: number; st: Think; end: number };
}
const LABEL = ["", "sys", "user", "tool", "reply", "think"];
/** Docs made, each its `id`. */
let docN = 0;
/** Token j's kind in the context view: the prompt (0), the thinking (1: the reply's template tokens too), the reply (2). */
const vkOf = (D: Pick<Doc, "CTX" | "TK">, j: number) => (j < D.CTX ? 0 : D.TK[j] === 4 ? 2 : 1);

/** Tokens j0..j1 of `D` into its regions (runs of one kind). */
function regions(D: Doc, j0: number, j1: number) {
	let s: Region | undefined;
	for (let j = j0; j < j1; j++) {
		const k = D.TK[j], l = k === 0 ? null : LABEL[k];
		if (!s || s.k !== k || s.l !== l) D.SEGS.push((s = { k, l, t0: j, t1: j }));
		s.t1 = j + 1;
		D.TSEG[j] = D.SEGS.length - 1;
	}
}
/** The prompt's last tokens where an opened (or opened and closed) think block decides whether the reply starts thinking. */
const THINK_TAIL = 8;
/** The prompt's part of a Doc, worked out once a prompt. */
const promptParts = new WeakMap<Prompt, Pick<Doc, "DS" | "TK" | "SEGS" | "TSEG" | "sinks">>();
const docs = new WeakMap<Reply, Doc>();
/** Map `m` as a cache of its newest `n` (a read moves one last): `k`'s value where it has one `ok` takes, else made by `f`. */
function lru<K, V>(m: Map<K, V>, k: K, n: number, f: () => V, ok: (v: V) => boolean = () => true): V {
	const has = m.has(k);
	let v = m.get(k) as V;
	m.delete(k);
	if (!has || !ok(v)) v = f();
	m.set(k, v);
	if (m.size > n) m.delete(m.keys().next().value as K);
	return v;
}
/** The heads' grids and reads a Doc keeps (D.hc); the rows' reads (D.rd). */
const HC_KEPT = 8, RD_KEPT = 64;
/** A row's reads (Screen.readsOf's) ranked (Reads), kept with them. */
const rankedReads = new WeakMap<Map<number, number>, Reads>();
/** What a token's 10 heaviest sources hold ("top 10 hold": the now line's and its sources list's). */
const top10 = (top: [number, number][]) => top.slice(0, 10).reduce((a, [, v]) => a + v, 0);
function ranked(m: Map<number, number>): Reads {
	let R = rankedReads.get(m);
	if (!R) {
		const top = [...m].sort((a, b) => b[1] - a[1]), rank = new Map<number, number>();
		top.forEach(([j], k) => rank.set(j, k + 1));
		rankedReads.set(m, (R = { m, max: top[0]?.[1] || 1, rank, top }));
	}
	return R;
}
/** The first `n` of the items put, in `ahead`'s order (ahead(a, b) > 0: a first; ties in the order put): what sorting
 * them all and keeping n gives, holding only n (each placed by halving), for the tens of thousands of sources a long
 * reply's TOTALS and whole reads weigh every frame. */
export function firstN<T>(n: number, ahead: (a: T, b: T) => number) {
	const top: T[] = [];
	const put = (x: T) => {
		if (top.length === n && (!n || ahead(x, top[n - 1]) <= 0)) return;
		let lo = 0, hi = top.length;   // the first place x goes ahead of
		while (lo < hi) {
			const mid = (lo + hi) >> 1;
			if (ahead(x, top[mid]) > 0) hi = mid;
			else lo = mid + 1;
		}
		if (top.length === n) top.pop();
		top.splice(lo, 0, x);
	};
	return { top, put };
}
/** Typed array `a` with room for `n`, its contents kept. */
function room<T extends Uint8Array | Uint16Array | Int32Array | Float64Array>(a: T, n: number): T {
	if (a.length >= n) return a;
	const b = new (a.constructor as new (n: number) => T)(Math.max(n, Math.ceil(a.length * 1.5)));
	b.set(a);
	return b;
}

/** Reply `r` as the screen reads it, undefined without a prompt or any token's attention (`any`: with none, as the
 * session draws a frame). Kept per reply, brought up to date when its tokens change (the reply's part only: the prompt's
 * is worked out once). */
export function attnDoc(r: Reply | undefined, any = false): Doc | undefined {
	const P = r?.prompt, layers = r?.attnLayers ?? NONE;
	if (!r || !P || !(layers.length || any)) return undefined;
	const base = r.from ?? 0;
	let D = docs.get(r);
	if (D?.P !== P || D.layers !== layers || D.base !== base) docs.set(r, (D = newDoc(P, layers, base)));
	if (D.toks !== r.tokens || D.ntoks !== r.tokens.length) update(D, r.tokens);
	D.pre = r;
	return D.has || any ? D : undefined;
}
const NONE: number[] = [];

function newDoc(P: Prompt, layers: number[], base: number): Doc {
	const CTX = P.text.length;
	let pp = promptParts.get(P);
	if (!pp) {
		const TK = Uint8Array.from(P.kind);
		// An earlier turn's thinking (a reply's or a tool call's, an opening to its end, thinkStep): thinking's kind.
		const st: Think = { open: false, prev: "" };
		for (let j = 0; j < CTX; j++) {
			const on = st.open;
			thinkStep(st, P.text[j]);
			if (on && st.open && (TK[j] === 3 || TK[j] === 4)) TK[j] = 5;
		}
		const D0 = { TS: P.text, TK, CTX, SEGS: [], TSEG: new Int32Array(CTX) } as unknown as Doc;
		regions(D0, 0, CTX);
		const sinks: number[] = [];
		for (let j = 0; j < CTX; j++) if (!TK[j]) sinks.push(j);
		pp = { DS: P.text.map(disp), TK, SEGS: D0.SEGS, TSEG: D0.TSEG, sinks };
		promptParts.set(P, pp);
	}
	return { TS: P.text.slice(), DS: pp.DS.slice(), TK: pp.TK.slice(), CTX, NTOK: CTX, steps: [], layers, SEGS: pp.SEGS.slice(), TSEG: pp.TSEG.slice(),
		sinks: pp.sinks, P, base, ntoks: 0, has: false, kinds: 0, id: ++docN };
}

/** Doc `D`'s reply part from the reply's tokens (its own: an edit's answer from `from`) at their places by i (one
 * adopted mid-reply has none before); its tally starts again where a token it counted changed kind or went. */
function update(D: Doc, toks: Reply["tokens"]) {
	const { CTX, base } = D, P = D.P;
	let at = 0;
	while (at < toks.length && toks[at].i < base) at++;
	const NGEN = at < toks.length ? toks[toks.length - 1].i - base + 1 : 0, NTOK = CTX + NGEN, old = D.NTOK;
	let again = NTOK < old, edited = again, gap = -1;
	for (const k of ["TK", "TSEG"] as const) (D as any)[k] = room(D[k], NTOK);
	D.TS.length = D.DS.length = NTOK;
	D.steps = new Array(NGEN);
	D.has = false;
	for (let g = 0, x = at; g < NGEN; g++) {
		const t = toks[x]?.i - base === g ? toks[x++] : undefined, s = t?.text ?? "", j = CTX + g, k = replyKind(t);
		if (!t && gap < 0 && x > at) gap = j;   // the first token not sent after one that was (a special: Qwen's </think>)
		D.steps[g] = t?.attn;
		D.has ||= !!t?.attn;
		if (j >= old || !D.TK[j] !== !k) (again ||= j < old), (D.TK[j] = k);
		if (j < old && D.TS[j] === s) continue;
		edited ||= j < old;
		D.TS[j] = s;
		D.DS[j] = disp(s);
	}
	D.NTOK = NTOK;
	D.toks = toks;
	D.ntoks = toks.length;
	const pp = promptParts.get(P)!;
	D.SEGS.length = pp.SEGS.length;
	// The reply thinks up to its thinking's end (else the first token not sent: the engines send no special token), or
	// throughout while it has neither and thinking is open (opened in it, or just before it in the prompt and not closed
	// there: an empty think block, thinking off, opens and closes it). An end mark ends only open thinking (thinkStep),
	// so an answer quoting one stays answer. Read on from the last update (D.th) while no token it read changed.
	const TS = D.TS;
	let th = D.th;
	if (!th || again || edited || th.j > NTOK) th = D.th = { j: Math.max(0, CTX - THINK_TAIL), st: { prev: "" }, end: -1 };
	for (; th.end < 0 && th.j < NTOK; th.j++) if (thinkStep(th.st, TS[th.j]) && th.j >= CTX) th.end = th.j;
	let end = th.end;
	const opened = th.st.open === true;
	if (end < 0 && opened && gap >= 0) end = gap;
	let flip = again;
	for (let j = CTX; j < NTOK; j++) {
		const k = (end >= 0 ? j <= end : opened) ? 5 : 4;
		if (D.TK[j] && D.TK[j] !== k) (flip ||= j < old), (D.TK[j] = k);
	}
	if (again) D.tally = D.wtally = undefined;
	if (flip) D.kinds++;
	if (edited) D.snips = D.sess = undefined;
	regions(D, CTX, NTOK);
}

/** Token i's attention: a reply token's, or (i < 0) prompt token CTX + i's row (Doc.pre; promptRow). */
const stepAt = (D: Doc, i: number) => (i >= 0 ? D.steps[i] : D.pre && promptRow(D.pre, D.CTX + i - 1));

/** A passage's rows (context positions a..b, those that have one: `n`) as one row, their mean by source at each
 * layer: the passage read as one token pinned is (Model.st; its shares and sources read the rows themselves, each from
 * its own token: Screen.rowsOf). One row: that row. Kept on the Doc while its rows are the same rows. */
function passageRow(D: Doc, a: number, b: number): NonNullable<Doc["pass"]> {
	const rows: AttnStep[] = [], is: number[] = [];
	for (let p = Math.max(1, a); p <= b && p < D.NTOK; p++) {
		const st = stepAt(D, p - D.CTX);
		if (st) rows.push(st), is.push(p - D.CTX);
	}
	const n = rows.length, was = D.pass;
	if (was && was.a === a && was.b === b && was.n === n && rows.every((r, x) => r === was.rows[x])) return was;
	let st = rows[0];
	if (n > 1) {
		// reads as a row's: exp of the mean entropy (a row's reads, exp of its layers' mean, averaged in the log)
		const NL = D.layers.length, L = D.layers.map(() => new Map<number, number>()), Lreads = new Float32Array(NL);
		const add = (m: Map<number, number>, j: number, v: number) => j >= 0 && m.set(j, (m.get(j) ?? 0) + v / n);
		const hsink = rows.every((r) => r.hsink) ? new Float32Array(NL) : undefined;
		let reads = 0;
		for (const r of rows) {
			for (let l = 0; l < NL; l++) {
				for (let x = l * r.A; x < (l + 1) * r.A; x++) add(L[l], r.src[x], r.w[x]);
				Lreads[l] += Math.log(r.Lreads[l]) / n;
				if (hsink) hsink[l] += r.hsink![l] / n;
			}
			reads += Math.log(r.reads) / n;
		}
		const A = Math.max(1, ...L.map((m) => m.size)), src = new Int32Array(NL * A).fill(-1), w = new Float32Array(NL * A);
		L.forEach((m, l) => [...m].sort((x, y) => y[1] - x[1]).forEach(([j, v], x) => ((src[l * A + x] = j), (w[l * A + x] = v))));
		st = { A, src, w, Lreads: Lreads.map(Math.exp), reads: Math.exp(reads), ...(hsink ? { hsink } : {}) };
	}
	return (D.pass = { a, b, n, rows, is, st });
}

// -- the tally: each layer's recorded sources of the counted tokens summed by source, kept as tokens come and go ------------------

/** Weights summed as whole multiples of 2^-32: adding a token then taking it away leaves exactly what was there. */
const Q = 2 ** 32;
/** Whether source j, weighing w in the row at place q, counts at all: in the row (0 ≤ j ≤ q) with weight. The one rule
 * the tally, a token's reads and its shares count by (livestream.counted has its 0 ≤ j ≤ q with top's template and w
 * rules; a weight of 0 adds nothing to the scripts' sums). */
const recorded = (j: number, q: number, w: number) => j >= 0 && j <= q && w > 0;
/** The one base of every share on the screen: the (row, layer) pairs `rows` rows make at layers Ls. A row's attention
 * at a layer (the heads' mean softmax) sums to 1, so a source's share of all attention is its weight summed over the
 * pairs over their number; nothing is left out of it (the template, w and the sources past those recorded only leave
 * the picture). */
const pairs = (rows: number, Ls: number[]) => rows * Ls.length;
/** A source's distance from its token binned (Tally.hist): exactly below 32, then 8 bins a doubling; a bin's distance
 * (its middle, within 4.4%); the distance counted far (≥1k). */
const DB = 160, dBin = (d: number) => (d < 32 ? d : Math.min(DB - 1, 32 + Math.floor(8 * Math.log2(d / 32)))), dOf = (b: number) => (b < 32 ? b : 32 * 2 ** ((b - 31.5) / 8));
const FAR = 1000;

/** The recorded weights of reply tokens 0..hi-1 summed by source position, per layer (L, template sources included, not
 * with `win` those further back than it from their token: only the sources counted, sparse) and over all of them (agg;
 * `merged` false: none, the band's selection); per layer the weight on sinks and all of it; the counted weight by
 * distance from its token (`hist`, DB bins) and that ≥FAR back (`far`), per layer, the template's apart (index L·2 + 1). `added`: the attention each counted token was counted with (sync takes it away when
 * that changes); `ver` bumped at each change; `rows` the TOTALS' (tallyRows). */
class Tally {
	L: Map<number, number>[];
	agg: Float64Array;
	sink: Float64Array;
	all: Float64Array;
	/** Per layer the weight on the heads' sinks (AttnStep.hsink), Q units: out of the base, as the recorded weight. */
	hsink: Float64Array;
	hist: Float64Array;
	far: Float64Array;
	added: (AttnStep | undefined)[] = [];
	hi = 0;
	counted = 0;
	ver = 0;
	rows?: { key: string; set: string; list: Row[]; base: number; settled: boolean };
	/** Every source's share as TOTALS gives it, ranked: the session's reads with nothing picked (Screen.reads). */
	whole?: { key: string; R: Reads };
	/** The grids' cells (Screen.binsOf), per layer: the weight on each cell of `per` tokens by its sources' kind (cell·6 +
	 * kind), `nb` cells over `len` tokens from `a0` (cellAt) with the Doc's kinds as at `kinds`. Kept up to date both
	 * ways as tokens are counted and taken away (whole Q units: exact); binned again when the cells or the kinds change. */
	bins?: { per: number; len: number; nb: number; a0: number; kinds: number; kw: Float64Array[] };
	constructor(D: Doc, public win = 0, merged = true) {
		const NL = D.layers.length;
		this.L = Array.from({ length: NL }, () => new Map<number, number>());
		this.agg = new Float64Array(merged ? D.TK.length : 0);
		this.sink = new Float64Array(NL);
		this.all = new Float64Array(NL);
		this.hsink = new Float64Array(NL);
		this.hist = new Float64Array(NL * 2 * DB);
		this.far = new Float64Array(NL * 2);
	}
	/** Rows `rows` of tokens `is` counted (the band's selection: a token's row, a passage's rows). */
	add(D: Doc, is: number[], rows: AttnStep[]) {
		rows.forEach((st, x) => this.count(D, is[x], st, 1));
		return this;
	}
	/** Counting reply tokens 0..n-1 of `D`: those leaving taken away, those coming added, any whose attention changed both. */
	sync(D: Doc, n: number) {
		if (this.agg.length < D.TK.length) this.agg = room(this.agg, D.TK.length);
		for (let i = 0, e = Math.max(this.hi, n); i < e; i++) {
			const want = i < n ? D.steps[i] : undefined, had = this.added[i];
			if (want === had) continue;
			if (had) this.count(D, i, had, -1);
			if (want) this.count(D, i, want, 1);
			this.added[i] = want;
		}
		this.hi = n;
	}
	private count(D: Doc, i: number, st: AttnStep, s: number) {
		const q = D.CTX + i - 1, A = st.A, TK = D.TK, agg = this.agg, merged = agg.length > 0, B = this.bins;
		for (let L = 0; L < this.L.length; L++) {
			const a = this.L[L];
			let all = 0, sink = 0;
			for (let x = L * A, e = x + A; x < e; x++) {
				const j = st.src[x], v = Math.round(st.w[x] * Q), w = v * s;
				if (!recorded(j, q, v)) continue;
				all += w;
				if (TK[j] === 0) sink += w;
				if (this.win && q - j >= this.win) continue;
				const v2 = (a.get(j) ?? 0) + w, h = L * 2 + (TK[j] === 0 ? 1 : 0);
				if (v2) a.set(j, v2);
				else a.delete(j);
				if (merged) agg[j] += w;
				this.hist[h * DB + dBin(q - j)] += w;
				if (q - j >= FAR) this.far[h] += w;
				const b = B ? cellAt(j, B.a0, B.per) : -1;
				if (B && b >= 0 && b < B.nb) B.kw[L][b * 6 + TK[j]] += w;
			}
			this.all[L] += all;
			this.sink[L] += sink;
			if (st.hsink) this.hsink[L] += Math.round(st.hsink[L] * Q) * s;
		}
		this.counted += s;
		this.ver++;
	}
}

/** A TOTALS row: its source, its weight (Q units out), its place (1 on). */
interface Row { j: number; v: number; rank: number }
/** TOTALS' most rows; the whole reads' heaviest ranked (the session takes its first 24 and marks its top 5). */
const HELDN = 128;

// -- what the screen shows at token `cur`: the tally, the panel's token's picks, the shares ------------------------------

/** What the screen shows at token `cur`: the reply's tokens 0..n-1 counted (`counted` of them with attention); the tally
 * of the layers chosen (`at`, by source, Q units, the template's sources in it); each layer's (perL, Q units, the
 * template's in it); the set-asides; the token in focus (`focus`: a prompt token pinned, else `cur`), the panel's
 * token (`me`: a token hovered, else `focus`), its tally (`sel`: its row's recorded sources, within the look-back; a passage's, its
 * rows' each from its own token: the band's lower block) and its shares (sh). A prompt token is a negative i (context
 * position CTX + i), its row the engine's (Screen.step). */
interface Model {
	n: number;
	known: number;
	cur: number;
	focus: number;
	me: number;
	Ls: number[];
	counted: number;
	/** The reply so far's pairs (the base of TOTALS and the set-asides). */
	base: number;
	at: (j: number) => number;
	perL: Map<number, number>[];
	aSink: number;
	all: number;
	/** The heads' sinks' share of the base (Tally.hsink). */
	hsink: number;
	sel?: Tally;
	sh?: number[];
	/** The panel's token's row (me's: a passage's, its mean row). */
	st?: AttnStep;
	T: Tally;
}

/** A token's shares of its reads ([sink, sys, user, tool, reply, think: by kind; earlier than the look-back]) by setting,
 * position and the Doc's kinds (Screen.shares). */
const shareCache = new WeakMap<AttnStep, Map<string, number[]>>();
/** The regions by their shares' place (a share's colour its kind's, KC), top to bottom as the reads stack. */
const REGS = [[1, "sys"], [2, "user"], [3, "tool"], [5, "think"], [4, "reply"]] as const, EARLIER = 6;

/** A source row's excerpt: the words before its source, the source, after, the padding. */
interface Snip { l: string; kw: string; r: string; pad: string }
const flat = (s: string) => s.replace(/[ \t]*\n\s*/g, " ↵ ").replace(/[ \t]+/g, " ");

/** What the mouse is over: a source (`z`: a source row's, the right half), a reply token (`z`: in the reading-from strip,
 * the right half), a grid cell (g:blk:row:b: the band's upper block, the reply so far, 0, or lower, the selection, 1;
 * the single grid's are 0; its row, -1 the bars; its layers Ls, its tokens a..e-1). */
type Hover = { t: "s"; j: number; z: boolean } | { t: "r"; j: number; z: boolean } | { t: "g"; blk: number; row: number; Ls: number[]; b: number; a: number; e: number };
/** A grid row over the cells (Screen.cells): each cell's weight (Q units), the region holding most of it and its weight
 * by region (`kw`: 6 a cell; the template's 0 where it is set aside), the base (pairs, Q units), the share ≥FAR back,
 * the weighted median distance of what it counted. */
interface Cells { v: Float64Array; k: Uint8Array; kw: Float64Array; tot: number; far: number; med: number }

/** The layer setting (l) for a reply of `NL` layers: one of them, else all (-1; one left from a reply with more). */
export const layerOf = (S: Pick<AttnState, "layer">, NL: number) => (S.layer >= 0 && S.layer < NL ? S.layer : -1);
/** The single grid's most rows in `h` lines (past them, several layers a row): the sources keep their room. */
const gridRows = (h: number) => Math.max(4, Math.min(12, Math.floor((h - 15) / 2)));
/** The band in `h` lines of the screen's middle for `NL` layers: its bars' lines (H) and layers a row (lpr; `rows`),
 * its `lines`; undefined where it does not fit (the single grid). It takes at most half the lines and 4 (the mock's
 * ten layers at 63 rows), leaving the halves `below` at least: fewer rows first (down to 4), then bars of 3 lines, of
 * 2, then rows down to one. */
export function bandFit(h: number, NL: number, below = BELOW) {
	const room = Math.min(Math.floor(h / 2) + 4, h - below);
	for (const [H, least] of [[4, Math.min(NL, 4)], [3, Math.min(NL, 4)], [2, 1]]) {
		const R = Math.min(NL, Math.floor((room - BAND_FIXED - 2 * H) / 2));
		if (R < least) continue;
		const lpr = Math.ceil(NL / R), rows = Math.ceil(NL / lpr);
		return { H, lpr, rows, lines: BAND_FIXED + 2 * (H + rows) };
	}
	return undefined;
}
/** The bars' full height: the 3rd-heaviest of `v` (shares) rounded up to 1, 1.5, 2, 3, 5 or 7.5 × 10^n (within the
 * weights' float32 precision); 0 without one (the band's scale then the other block's). */
export function barScale(v: Float64Array) {
	const x = [...v].sort((a, b) => b - a)[Math.min(3, v.length) - 1] || 0;
	if (!(x > 0)) return 0;
	const e = 10 ** Math.floor(Math.log10(x));
	for (const n of [1, 1.5, 2, 3, 5, 7.5]) if (n * e >= x * (1 - 1e-6)) return n * e;
	return 10 * e;
}
/** A stacked bar's kinds, bottom to top. */
const STACK = [4, 5, 3, 2, 1, 0];
/** A bar of `e` eighths over its cell's weights by kind (`kw`, `at` its first): each kind's eighths in proportion to
 * its weight (the eighths left over to the largest remainders, the heavier first), as [kind, the eighth its part ends
 * at], bottom to top (STACK). */
export function stackBar(kw: ArrayLike<number>, e: number, at = 0): [number, number][] {
	const parts = STACK.filter((z) => kw[at + z] > 0).map((z) => ({ z, w: kw[at + z], x: 0, n: 0 }));
	const tot = parts.reduce((a, p) => a + p.w, 0);
	if (!(e > 0) || !(tot > 0)) return [];
	let left = e;
	for (const p of parts) (p.x = (p.w / tot) * e), (left -= p.n = Math.floor(p.x));
	[...parts].sort((a, b) => b.x - b.n - (a.x - a.n) || b.w - a.w).slice(0, left).forEach((p) => p.n++);
	let top = 0;
	return parts.filter((p) => p.n).map((p) => [p.z, (top += p.n)]);
}
/** One character of a stacked bar (`st`: stackBar's), its `n` eighths from eighth `lo`: [the eighths drawn, their
 * kind, the kind behind them (-1: none)]. Two kinds filling the character: the lower as the block, the upper behind it
 * (a third there: the larger of those above). Two under the bar's top, where a character has no third colour: the
 * larger alone. */
export function barChar(st: [number, number][], lo: number, n: number): [number, number, number] {
	const hi = lo + n, here = st.map(([z, top], x) => [z, Math.min(top, hi) - Math.max(x ? st[x - 1][1] : 0, lo)] as const).filter(([, m]) => m > 0);
	if (here.length < 2) return [n, here[0]?.[0] ?? 0, -1];
	const [A, a] = here[0], B = here.slice(1).reduce((p, q) => (q[1] > p[1] ? q : p));
	return n === 8 ? [a, A, B[0]] : [n, a >= B[1] ? A : B[0], -1];
}
/** The length the layer grid bins: `n` rounded up to a sixteenth to an eighth of it, so its cells stay put as the
 * context grows (they move together only when it passes that). */
const binLen = (n: number) => {
	const step = 2 ** Math.max(0, Math.floor(Math.log2(Math.max(1, n))) - 3);
	return Math.ceil(n / step) * step;
};
/** Token j's cell on an axis from token a0, `per` tokens a cell (negative: left of it). */
const cellAt = (j: number, a0: number, per: number) => Math.floor((j - a0) / per);
/** `s` cut to `n` columns. */
const cutCols = (s: string, n: number) => {
	if (cols(s) <= n) return s;
	let out = "", c = 0;
	for (const ch of s) {
		if (c + cols(ch) > n - 1) break;
		out += ch;
		c += cols(ch);
	}
	return out + "…";
};

const range = (a: number, b: number) => Array.from({ length: b - a }, (_, x) => a + x);
/** A head's reads in a block (Screen.headReads): its sources and share of each, its heaviest, what its rows kept. */
type HeadReads = { js: number[]; v: Float64Array; best: number; kept: number; sink: number };

/** The heads grid (Screen.headsGrid): its mean column (" mean 100%"); a head's tile lit by √ of its share on the
 * band's ladder (LV's colours), slate (unlit) under 0.5%; its text dark. TILEW the widest a tile gets. */
const MEANW = 10, TILEW = 6, DENSE = 32, HEADRAMP: Stops = LV.slice(1).map((c, k) => [k / 4, c] as [number, Rgb]);
const headLit = (v: number) => (v >= 0.005 ? rampAt(HEADRAMP, Math.sqrt(v)) : UNLIT);
/** `s` centred on a tile `tw` wide (with a gap: and half the next column), `tw` columns. */
const mid = (s: string, tw: number, gap: number) => (" ".repeat(Math.max(0, Math.round((tw + gap / 2 - cols(s)) / 2))) + s).padEnd(tw).slice(0, Math.max(tw, cols(s)));
/** The heads grid's tiles in `w` columns and `h` lines for H heads over NL layers (the band grouping `blpr` a row): a
 * tile as wide as the room gives (up to TILEW columns; the share on it from 10% when 3 or more) and a gap column, its
 * left half the tile's; where 2 columns a head do not fit, 1 without the gap; more than DENSE heads, 2 columns a head
 * without the gap where they fit, else 1; `nh` heads shown (all that fit); a line a
 * layer, or short of lines `lpr` layers a line. */
export function headTiles(w: number, h: number, H: number, NL: number, blpr = 1) {
	const room = Math.max(1, w - LAYW - MEANW), p = Math.min(TILEW + 1, Math.floor(room / H)), [tw, gap] = H > DENSE ? [Math.max(1, Math.min(2, p)), 0] : p >= 2 ? [p - 1, 1] : [1, 0];
	return { tw, gap, nh: Math.min(H, Math.floor(room / (tw + gap))), lpr: h >= NL ? 1 : Math.max(blpr, Math.ceil(NL / Math.max(1, h))) };
}

class Screen {
	M: Model;
	/** The layer shown (layerOf: -1 all). */
	private layer: number;
	/** The grid's cells (`gw` wide: the band's the screen's width, the single grid's the right half's) and tokens a cell,
	 * binned over `len` (binLen of E - A0) from `A0` up to `E` (past the selection's last token: the axis ends there),
	 * its rows and layers a row; the band's steps (STEPS5 at the cells the axis fills). A0: 0; with w, the earliest token
	 * a row either block counts can read (each row reads w tokens back from its own: the reply's first, a prompt token's
	 * pinned or hovered, a passage's first row), so nothing left of it has weight. */
	private nb: number;
	private per: number;
	private len: number;
	private A0: number;
	private E: number;
	private rows: number;
	private lpr: number;
	private ST: number[];
	/** What the mouse is over (S.hover). */
	hv?: Hover;
	/** The hover the session, TOTALS and the heads grid follow: a band cell once the mouse rests on it (S.still while
	 * S.moving), the rest as hovered. */
	hs?: Hover;
	/** The session's tokens in view (session.ts: the grid's axis marks them). */
	span?: [number, number];
	/** The band's bar scale (and each block's own: up, lo), steps, axis and the bars' cells (Q units) as last drawn (the
	 * tests'). */
	drawn?: { scale: number; up: number; lo: number; steps: number[]; per: number; A0: number; E: number; cells: Float64Array[] };
	/** `fresh`: a tally of its own, counted from nothing; `fit`: the band's (bandFit), else the single grid. */
	constructor(private D: Doc, private S: AttnState, cur: number, gw: number, h = 60, fresh = false, private fit?: ReturnType<typeof bandFit>) {
		this.layer = layerOf(S, D.layers.length);
		this.nb = Math.max(1, gw - LAYW - (fit ? NUMW : LAYW));
		this.lpr = fit?.lpr ?? Math.ceil(this.NL / gridRows(h));
		this.rows = Math.ceil(this.NL / this.lpr);
		const ps = passageOf(S, D.NTOK);
		if (ps) (this.P = passageRow(D, ...ps)), (this.pe = ps[1] - D.CTX);
		this.hv = this.hoverOf(S.hover);
		const M = (this.M = this.model(cur, fresh));
		this.A0 = S.win ? Math.max(0, D.CTX + Math.min(0, this.P ? this.P.is[0] ?? 0 : M.me) - S.win) : 0;
		this.E = Math.min(D.NTOK, D.CTX + Math.max(cur, M.focus, M.me) + 1);
		this.len = binLen(this.E - this.A0);
		this.per = Math.max(1, Math.ceil(this.len / this.nb));
		this.ST = STEPS5.map((s) => (s * NREF) / Math.min(this.nb, Math.ceil((this.E - this.A0) / this.per)));
		if (S.hover?.startsWith("g:")) this.hv = this.gridHover(S.hover);
		this.hs = S.moving && this.hv?.t === "g" ? (S.still?.startsWith("g:") ? this.gridHover(S.still) : undefined) : this.hv;
	}
	/** Token j's cell on the axis (negative: left of it); cell b's first token (E or past: none). */
	private cellOf = (j: number) => cellAt(j, this.A0, this.per);
	private tokOf = (b: number) => this.A0 + b * this.per;
	/** The layers of the grid's row `row`: [first, past the last]. */
	private rowLayers(row: number): [number, number] {
		return [row * this.lpr, Math.min(this.NL, (row + 1) * this.lpr)];
	}
	private rowName(row: number) {
		return this.unitName(range(...this.rowLayers(row)));
	}
	private get NL() {
		return this.D.layers.length;
	}
	private layersSel = () => (this.layer < 0 ? [...Array(this.NL).keys()] : [this.layer]);
	private hoverOf(tag?: string): Hover | undefined {
		const p = tag?.split(":").map((x, i) => (i < 3 ? +x : NaN)) ?? [], k = tag?.[0], D = this.D;
		if ((k === "s" || k === "r") && p[1] >= 0 && p[1] < D.NTOK) return { t: k, j: p[1], z: /:[ta]$/.test(tag!) };
		// An earlier reply's prompt token (a click opens it) with its row: hovered as one of the reply's.
		if (k === "p" && p[1] > 0 && p[1] < D.CTX && this.step(p[1] - D.CTX)) return { t: "r", j: p[1], z: false };
		return undefined;
	}
	/** A grid cell's tag (g:blk:row:b; row -1 the bars) as the cell it names on this screen's axis. */
	private gridHover(tag?: string): Extract<Hover, { t: "g" }> | undefined {
		const x = /^g:([01]):(-?\d+):(\d+)$/.exec(tag ?? ""), blk = x ? +x[1] : 0, row = x ? +x[2] : -3, b = x ? +x[3] : 0, a = this.tokOf(b);
		// The single grid has one block (0): a lower block's cell left from the band is none of its cells.
		if (row < (this.fit ? -1 : 0) || (blk && !this.fit) || row >= this.rows || b >= this.nb || a >= this.E) return undefined;
		return { t: "g", blk, row, Ls: row < 0 ? this.M.Ls : range(...this.rowLayers(row)), b, a, e: Math.min(this.E, a + this.per) };
	}
	/** Token i's attention: a reply token's, or (i < 0) prompt token CTX + i's row (Doc.pre). */
	private step = (i: number) => stepAt(this.D, i);
	/** A passage (S.sel, passageRow): read as its last token (`pe`) pinned, its rows' mean the panel's row (M.st). */
	private P?: NonNullable<Doc["pass"]>;
	private pe?: number;
	/** fn(source, weight) for each source recorded for reply token i at layer L. */
	private picksOf(i: number, L: number, fn: (j: number, w: number) => void, st = this.step(i)) {
		if (!st || L >= this.NL) return;
		for (let x = 0; x < st.A; x++) {
			const j = st.src[L * st.A + x];
			if (j >= 0 && j < this.D.NTOK) fn(j, st.w[L * st.A + x]);
		}
	}
	/** fn(token, source, weight) for each source `rows` (each with its token) recorded at layers Ls that counts
	 * (recorded: in its row, with weight). */
	private eachRead(rows: [number, AttnStep][], Ls: number[], fn: (k: number, j: number, w: number) => void) {
		for (const [k, r] of rows) {
			const q = this.D.CTX + k - 1;
			for (const L of Ls) this.picksOf(k, L, (j, w) => recorded(j, q, w) && fn(k, j, w), r);
		}
	}
	/** Source j within the look-back (w) of reply token i: fewer than `win` tokens before it (its row's place: its
	 * distance from the token's own place in the whole context, the prompt's included). */
	private inWin = (i: number, j: number, win = this.S.win) => !win || this.D.CTX + i - 1 - j < win;
	/** Reply token i's reads by where they land (its sources' kinds, [6] those earlier than `win` back), its
	 * recorded sources at each layer chosen, as shares of all its attention there (pairs); null without its attention. */
	shares(i: number, win = this.S.win, st = this.step(i)): number[] | null {
		const key = `${this.D.id}/${this.layer}/${this.D.CTX + i - 1}/${this.D.kinds}/${win}`;
		if (!st) return null;
		let cache = shareCache.get(st);
		if (!cache) shareCache.set(st, (cache = new Map()));
		const v = cache.get(key);
		if (v) return v;
		const s = [0, 0, 0, 0, 0, 0, 0], TK = this.D.TK, Ls = this.layersSel(), rows = this.rowsOf(i, st), n = pairs(rows.length, Ls);
		this.eachRead(rows, Ls, (k, j, w) => void (s[TK[j] && !this.inWin(k, j, win) ? EARLIER : TK[j]] += w / n));
		cache.set(key, s);
		return s;
	}
	private model(cur: number, fresh: boolean): Model {
		const D = this.D, S = this.S, n = cur + 1, known = D.CTX + n, Ls = this.layersSel();
		// The tally kept as the cursor and the reply move (Tally.sync).
		let T = fresh ? undefined : D.tally;
		T ??= new Tally(D);
		if (!fresh) D.tally = T;
		T.sync(D, n);
		const lay = this.layer, one = lay >= 0, Lm = T.L[lay], agg = T.agg;
		const at = one ? (j: number) => Lm.get(j) ?? 0 : (j: number) => agg[j];
		const tot = (a: Float64Array) => (one ? a[lay] : a.reduce((x, y) => x + y, 0)) / Q;
		// The panel's token: a token hovered (with its attention; none while pinned), else the token in focus.
		// A passage pinned is the token in focus.
		const hv = this.hv, focus = this.pe ?? (S.pin && S.at !== undefined && this.step(S.at - D.CTX) ? S.at - D.CTX : cur);
		const me = !S.pin && !this.P && hv?.t === "r" && this.step(hv.j - D.CTX) ? hv.j - D.CTX : focus, st = this.P ? this.P.st : this.step(me);
		return { n, known, cur, focus, me, Ls, counted: T.counted, base: pairs(T.counted, Ls), at, perL: T.L, aSink: tot(T.sink), all: tot(T.all), hsink: tot(T.hsink),
			sel: st && this.selTally(me, st), sh: this.shares(me, S.win, st) ?? undefined, st, T };
	}
	/** The band's selection counted as the reply's tally is (Tally.add: each row's recorded sources, w from its own token):
	 * the panel's token's row, or a passage's rows; one kept on the Doc (D.selT), while its row (or passage), the setting
	 * and the token are the same (another replaces it: a tally's bins are a cell a column, so one a token would pile up). */
	private selTally(me: number, st: AttnStep) {
		const D = this.D, P = this.P, o: object = P ?? st, key = `${this.S.win}/${D.kinds}/${me}`, was = D.selT;
		if (was?.o === o && was.key === key) return was.T;
		const T = new Tally(D, this.S.win, false).add(D, P ? P.is : [me], P ? P.rows : [st]);
		D.selT = { o, key, T };
		return T;
	}
	/** The reply so far's tally as the grids and TOTALS count it: within w, one of its own (D.wtally: each token's sources
	 * within w before it). */
	private get WT(): Tally {
		const D = this.D, S = this.S, T = this.M.T;
		if (!S.win) return T;
		if (D.wtally?.win !== S.win) D.wtally = new Tally(D, S.win);
		D.wtally.sync(D, this.M.n);
		return D.wtally;
	}
	private show_ = (j: number) => this.D.DS[j];
	private layerName = () => (this.layer < 0 ? `${this.NL} layer${this.NL > 1 ? "s" : ""}` : `L${this.D.layers[this.layer]}`);
	private vk = (j: number) => vkOf(this.D, j);
	/** The rows token i's `st` stands for, each with its token: a passage's own rows (each read from its own place, as
	 * the band's lower block counts them), else its one row. */
	private rowsOf(i: number, st: AttnStep): [number, AttnStep][] {
		const P = this.P;
		return P && P.n > 1 && st === P.st ? P.rows.map((r, x) => [P.is[x], r]) : [[i, st]];
	}
	/** Reply token i's weight on each source within the look-back, the template left out unless a: each chosen layer's
	 * recorded weight over the pairs (shares' base), so a cell's share is the sum of its sources'. */
	private readsOf(i: number, st = this.step(i)): Map<number, number> {
		const D = this.D, m = new Map<number, number>(), sinks = this.S.sinks;
		if (!st) return m;
		const rows = this.rowsOf(i, st), Ls = this.layersSel(), n = pairs(rows.length, Ls);
		// Kept by the row and what it counts by: on the Doc, a passage's mean row's on the passage.
		const key = `${i}/${rows.length}/${Ls.join()}/${this.S.win}/${sinks}/${D.kinds}/${D.CTX}`, P = this.P;
		return lru(P && rows.length > 1 && st === P.st ? (P.rd ??= new Map()) : (D.rd ??= new Map()), st, RD_KEPT, () => {
			this.eachRead(rows, Ls, (k, j, w) => (sinks || D.TK[j] !== 0) && this.inWin(k, j) && m.set(j, (m.get(j) ?? 0) + w / n));
			return { k: key, m };
		}, (x) => x.k === key).m;
	}
	// -- ATTENTION: A3's column -------------------------------------------------------------------------------------

	/** The title; `mid` after the settings (the band's: what its blocks read). */
	panelHead(w: number, mid?: Line): Line {
		const r = new Line().text(this.layerName(), C.text);
		if (this.S.win) r.text(" · ", C.dim).text(winName(this.S.win), C.text);
		if (mid) r.text("    ").add(mid);
		if (w > 80 + (mid?.w ?? 0)) r.text(mid ? "    looked at, not used" : " · looked at, not used", C.faint);
		return title("ATTENTION", w, r);
	}
	/** A reply token's number as the board shows it: its place among the reply's tokens (an edit's answer counting the
	 * tokens it continues), not its i (Qwen's unsent </think> leaves a gap); one not among them, its i; a prompt
	 * token's, its place. */
	private no = (i: number) => {
		if (i < 0) return `token ${wholeNum(this.D.CTX + i)}`;
		const t = (this.D.toks ?? []) as { i: number }[], want = this.D.base + i;
		let lo = 0, hi = t.length - 1;
		while (lo < hi) {
			const m = (lo + hi) >> 1;
			if (t[m].i < want) lo = m + 1;
			else hi = m;
		}
		return `#${t[lo]?.i === want ? lo : want}`;
	};
	/** Token j's text on one line, its most 24 columns. */
	private tok = (j: number) => cutCols(this.show_(j).trim() || "␣", 24);
	/** The panel's token picked (a passage too) or hovered: its name pink, as in the session; nothing picked, the newest's amber. */
	private get hot() {
		return picked(this.S) || (this.hv?.t === "r" && this.M.me === this.hv.j - this.D.CTX);
	}
	/** The panel's token's sources drawn under the TOTALS: a reply token hovered (with its attention), the one pinned, a passage. */
	split = () => !!this.S.pin || !!this.P || (this.hv?.t === "r" && !!this.step(this.hv.j - this.D.CTX));
	/** The panel's token's text and number; a passage of more than one token its first and last, and how many of its
	 * tokens have a row of the whole. */
	private subj() {
		const D = this.D, i = this.M.me, P = this.P;
		if (P && this.gap) return { tok: P.a === P.b ? this.tok(P.a) : cutCols(`${this.tok(P.a)} … ${this.tok(P.b)}`, 40), no: P.a === P.b ? this.no(P.a - D.CTX) : `tokens ${wholeNum(P.a)}–${wholeNum(P.b)}` };
		if (!P || P.a === P.b) return { tok: this.tok(D.CTX + i), no: this.no(i) };
		return { tok: cutCols(`${this.tok(P.a)} … ${this.tok(P.b)}`, 40), no: `${this.no(P.a - D.CTX)}–${this.no(P.b - D.CTX)} · ${wholeNum(P.n)} of ${wholeNum(P.b - P.a + 1)} tokens` };
	}
	/** The selection's name: a passage of more than one token, else a token. */
	private get selName() {
		return this.P && this.P.a !== this.P.b ? "passage" : "token";
	}
	/** A prompt selection without a row (promptGap): why, said in its sources' title under TOTALS; "" else. */
	get gap() {
		const P = this.P;
		return (this.gp ??= P && !P.n && P.b < this.D.CTX && this.D.pre ? promptGap(this.D.pre, P.a, P.b) : "");
	}
	private gp?: string;
	/** The attention not recorded (1 less the share `kept` and the heads' sinks' `sink`): past each row's heaviest at
	 * each layer, so every share is a floor; the sinks' said beside it where the model has them. */
	private rest = (kept: number, sink = 0) => `${sink > 0 ? `sink ${wholePct(sink)} · ` : ""}not recorded ${wholePct(Math.max(0, 1 - kept - sink))}`;
	/** Token i's (a passage's: its mean row's) weight on the heads' sinks at the layers chosen, out of the pairs. */
	private sinkOf(st: AttnStep) {
		const Ls = this.layersSel();
		return st.hsink ? Ls.reduce((a, L) => a + st.hsink![L], 0) / Ls.length : 0;
	}
	/** The panel's token on one line: what it is, how far its reads spread, its template's share, (w) those further back
	 * (earlier) and what it did not record (where its reads land by region: the band's lower block, by colour). */
	nowLines(w: number): Line[] {
		const M = this.M, i = M.me, sh = M.sh, st = M.st, { tok, no } = this.subj();
		const L = new Line().text("now ", C.dim).text(` ${tok} `, C.bg, true, this.hot ? HOVC : C.accent).text(` ${no}`, C.dim);
		if (this.gap) return [L.fit(w)];   // its note under TOTALS
		if (!st || !sh) return [L.text("  no attention for this token", C.faint).fit(w)];
		const c10 = top10(ranked(this.readsOf(i, st)).top);
		return [L.text("  reads ~", C.dim).text(Number.isFinite(st.reads) ? wholeNum(st.reads) : "–", C.text).text(" tokens · top 10 hold ", C.dim).text(wholePct(c10), C.text)
			.text(` · template ${wholePct(sh[0])}${this.S.win ? ` · earlier ${wholePct(sh[EARLIER])}` : ""} · ${this.rest(sh.reduce((a, v) => a + v, 0), this.sinkOf(st))}`, C.faint).fit(w)];
	}
	// -- the grids: the band (and, too short for it, the single grid) ---------------------------------------------------

	/** Tally T's cells on this screen's axis (Tally.bins): binned again from its sources where the cells or the kinds
	 * changed; else kept up to date as it counts (Tally.count). */
	private binsOf(T: Tally) {
		const D = this.D, { per, len, nb, A0: a0 } = this;
		let B = T.bins;
		if (B?.per === per && B.len === len && B.nb === nb && B.a0 === a0 && B.kinds === D.kinds) return B;
		B = T.bins = { per, len, nb, a0, kinds: D.kinds, kw: T.L.map(() => new Float64Array(nb * 6)) };
		T.L.forEach((m, L) => {
			const kw = B!.kw[L];
			for (const [j, t] of m) {
				const b = cellAt(j, a0, per);
				if (b >= 0 && b < nb) kw[b * 6 + D.TK[j]] += t;
			}
		});
		return B;
	}
	/** Tally T's row of layers Ls over the cells (the template's left out but with a). */
	private cells(T: Tally | undefined, Ls: number[]): Cells {
		const nb = this.nb, v = new Float64Array(nb), k = new Uint8Array(nb), k0 = this.S.sinks ? 0 : 1;
		const kw = new Float64Array(nb * 6);
		if (!T) return { v, k, kw, tot: 0, far: NaN, med: NaN };
		const B = this.binsOf(T), hs = new Float64Array(DB), tot = pairs(T.counted, Ls) * Q;
		let far = 0, all = 0, med = NaN;
		for (const L of Ls) {
			const a = B.kw[L];
			for (let x = 0; x < kw.length; x++) kw[x] += a[x];
			for (let t = 0; t < 2 - k0; t++) {
				const o = (L * 2 + t) * DB;
				for (let d = 0; d < DB; d++) hs[d] += T.hist[o + d];
				far += T.far[L * 2 + t];
			}
		}
		for (let b = 0; b < nb; b++) {
			let bw = 0;
			if (k0) kw[b * 6] = 0;
			for (let z = k0; z < 6; z++) {
				const x = kw[b * 6 + z];
				v[b] += x;
				if (x > bw) (bw = x), (k[b] = z);
			}
		}
		for (let d = 0; d < DB; d++) all += hs[d];
		for (let d = 0, acc = 0; d < DB && all > 0; d++) if ((acc += hs[d]) >= all / 2) {
			med = dOf(d);
			break;
		}
		return { v, k, kw, tot, far: tot ? far / tot : NaN, med };
	}
	/** The heaviest source in tokens a..e-1 of Tally T at layers Ls (the template's left out but with a), its weight. */
	private heaviest(T: Tally | undefined, Ls: number[], a: number, e: number): [number, number] {
		let best = -1, bw = 0;
		if (T) for (let j = a; j < e; j++) {
			if (!this.S.sinks && !this.D.TK[j]) continue;
			let s = 0;
			for (const L of Ls) s += T.L[L].get(j) ?? 0;
			if (s > bw) (bw = s), (best = j);
		}
		return [best, bw];
	}
	/** A grid row's layers, as the cells' rows (`row`: the band's bars, -1, are the layers chosen). */
	private rowSel(row: number) {
		const [L0, L1] = this.rowLayers(row);
		return { Ls: range(L0, L1), sel: this.M.Ls.some((L) => L >= L0 && L < L1), mine: this.layer >= L0 && this.layer < L1 };
	}
	/** Each cell's region (`k`: most of its tokens; the template only where it has nothing else) and the region with
	 * the most after it (`k2`; 0: it holds one). */
	private cellKinds() {
		const TK = this.D.TK, nb = this.nb, n = new Uint32Array(nb * 6), k = new Uint8Array(nb), k2 = new Uint8Array(nb);
		for (let j = this.A0; j < this.E; j++) n[this.cellOf(j) * 6 + TK[j]]++;
		for (let b = 0; b < nb; b++) {
			let best = 0, next = 0;
			for (let z = 1; z < 6; z++) if (n[b * 6 + z] > n[b * 6 + best] || (best === 0 && n[b * 6 + z])) best = z;
			for (let z = 1; z < 6; z++) if (z !== best && n[b * 6 + z] > (next ? n[b * 6 + next] : 0)) next = z;
			(k[b] = best), (k2[b] = next);
		}
		return { k, k2 };
	}
	/** Where the axis starts, where w moved it from the session's first token. */
	private from = () => (this.A0 ? ` · tokens ${wholeNum(this.A0)}–${wholeNum(this.E - 1)} (${wholeNum(this.E - this.A0)})` : ` · ${wholeNum(this.E)} tok`);
	/** A grid cell's share of its row (0: not read) and its heaviest source with that source's weight: the hover line's
	 * and the session's bracket's. */
	private cellRead(g: Extract<Hover, { t: "g" }>) {
		if (this.cr?.g === g) return this.cr.r;   // once a frame: hov() and cellLine() both ask
		const T0 = g.blk ? this.M.sel : this.WT, c = this.cells(T0, g.Ls), v = c.tot ? c.v[g.b] / c.tot : 0, [j, bw] = this.heaviest(T0, g.Ls, g.a, g.e);
		return (this.cr = { g, r: { v: v > 0 && j >= 0 ? v : 0, j, bw, tot: c.tot } }).r;
	}
	private cr?: { g: Extract<Hover, { t: "g" }>; r: { v: number; j: number; bw: number; tot: number } };
	/** The cell hovered (the band's caption, the single grid's head): its block and row, its tokens and regions, its share
	 * of the row (the band: its step), its heaviest source, that source's share, how far back from the block's token and
	 * where it is. */
	private cellLine(w: number, g: Extract<Hover, { t: "g" }>): Line {
		const D = this.D, M = this.M, { v, j, bw, tot } = this.cellRead(g), regs = new Map<string, Rgb>();
		const name = g.row >= 0 ? this.rowName(g.row) : this.layer < 0 ? "all" : `L${D.layers[this.layer]}`;
		const R = new Line().text(`${g.blk ? this.selName : "so far"} · ${name}`, HOVC, true).text(` · tokens ${wholeNum(g.a)}–${wholeNum(g.e - 1)}`, C.dim);
		for (let j = g.a; j < g.e; j++) if (D.TK[j] && !regs.has(D.SEGS[D.TSEG[j]].l!)) regs.set(D.SEGS[D.TSEG[j]].l!, KC[D.TK[j]]);
		if (!regs.size) R.text(" template", KC[0]);
		for (const [l, col] of regs) R.text(" " + l, col);
		if (!(v > 0)) return R.text(" · not read", C.faint).fit(w);
		R.text(" · reads ", C.dim).text(sharePct(v), C.text);
		if (this.fit) {
			const lv = this.ST.filter((s) => v >= s).length;
			R.text(` step ${lv}`, lv ? LV[lv] : C.faint);
		}
		return R.text(" · heaviest ", C.dim).text(` ${this.tok(j)} `, C.bg, true, HOVC).text(` ${sharePct(bw / tot)}`, C.text)
			.text(` · ${wholeNum(D.CTX + (g.blk ? M.me : M.cur) - 1 - j)} back · ${sessionMarks(D).where(j)}`, C.dim).fit(w);
	}
	/** The region strip under a grid: each cell its region's colour, a cell of two the second's beneath, ▲ the
	 * selection's (the panel's token, a passage's), pink a source hovered, the session's span in view (where drawn:
	 * span) lit underneath (a cell of two there: underlined). */
	private stripLine(w: number): Line {
		const D = this.D, c = this.cellOf, P = this.P, hv = this.hv, sp = this.span, { k: kind, k2 } = this.cellKinds(), ax = T(" ".repeat(LAYW));
		const m0 = c(P ? P.a : D.CTX + this.M.me), m1 = c(P ? P.b : D.CTX + this.M.me), hs = hv?.t === "s" ? c(hv.j) : -1;
		const s0 = sp ? c(sp[0]) : 1, s1 = sp ? c(sp[1] - 1) : 0;
		for (let b = 0; b < this.nb; b++) {
			if (this.tokOf(b) >= this.E) ax.text(" ");
			else if (b >= m0 && b <= m1) ax.text("▲", WHITE, true);
			else if (b === hs) ax.light(HOVC, HOVC);
			else if (!k2[b]) ax.light(mix(UNLIT, KC[kind[b]], 0.6), b >= s0 && b <= s1 ? C.dim : null);
			else if (b >= s0 && b <= s1) ax.text("▀", mix(UNLIT, KC[kind[b]], 0.6), false, mix(UNLIT, KC[k2[b]], 0.6), undefined, C.text);
			else ax.light(mix(UNLIT, KC[kind[b]], 0.6), mix(UNLIT, KC[k2[b]], 0.6));
		}
		return ax.fit(w);
	}
	/** The strip's labels: sys, each turn (t1, t2 …) where it starts (one that starts left of the axis at its first cell,
	 * while its region is in view), the reply's start ("reply"; where that collides, a ▸ on its own cell, a word on it
	 * moved left where there is room). */
	private labelLine(w: number): Line {
		const D = this.D, c = this.cellOf, A0 = this.A0, n = Math.min(this.nb, Math.ceil((this.E - A0) / this.per)), lab = new Array<string>(n).fill(" "), { sys, turns } = sessionMarks(D);
		const free = (x: number, m: number) => lab.slice(Math.max(0, x - 1), x + m + 1).every((c) => c === " ");
		// A label past the last cell moved left (`left`), the reply's never: left of its cell it would sit in the turn before.
		const put = (x: number, s: string, left = true) => {
			if (left) x = Math.min(x, n - s.length);
			if (x < 0 || x + s.length > n || !free(x, s.length)) return false;
			for (let q = 0; q < s.length; q++) lab[x + q] = s[q];
			return true;
		};
		const marks = [...(sys >= 0 ? [[sys, "sys"] as const] : []), ...turns.map(([t, j]) => [j, `t${t}`] as const)];
		marks.forEach(([j, s], x) => j < this.E && (j >= A0 || (marks[x + 1]?.[0] ?? D.CTX) > A0) && put(c(Math.max(j, A0)), s));
		const rx = c(D.CTX), word = (q: number) => /[a-z0-9]/.test(lab[q] ?? "");
		if (D.CTX < this.E && !put(rx, "reply", false)) {
			if (word(rx)) {
				let s0 = rx, s1 = rx;
				while (word(s0 - 1)) s0--;
				while (word(s1 + 1)) s1++;
				const sh = s1 - rx + 1, wd = lab.slice(s0, s1 + 1);
				if (s0 - sh >= 0 && lab.slice(Math.max(0, s0 - sh - 1), s0).every((c) => c === " ")) lab.fill(" ", s0, s1 + 1), wd.forEach((ch, x) => (lab[s0 - sh + x] = ch));
			}
			lab[rx] = "▸";
		}
		const L = T(" ".repeat(LAYW));
		for (const ch of lab) L.text(ch, ch === "▸" ? C.accent : C.dim, ch === "▸");
		return L.fit(w);
	}
	/** The axis's token numbers, under the strip's labels: its first token in the label column, its last after the cells, between
	 * them the number, from its cell, at each multiple of a round step (1, 2 or 5 × 10^n tokens, the smallest whose numbers keep
	 * two columns apart). */
	private tickLine(w: number): Line {
		const A0 = this.A0, per = this.per, n = Math.min(this.nb, Math.ceil((this.E - A0) / per)), lab = new Array<string>(n).fill(" ");
		const end = (j: number, m: number) => (wholeNum(j).length <= m ? wholeNum(j) : kNum(j)), need = (wholeNum(this.E - 1).length + 3) * per;
		let step = 1;
		for (let e = 1; step < need; e *= 10) step = [1, 2, 5, 10].map((m) => m * e).find((s) => s >= need) ?? step;
		for (let j = (Math.floor(A0 / step) + 1) * step; j < this.E; j += step) {
			const s = wholeNum(j), x = this.cellOf(j);
			if (x + s.length <= n) for (let q = 0; q < s.length; q++) lab[x + q] = s[q];
		}
		return T(end(A0, LAYW - 1).padStart(LAYW - 1) + " " + lab.join("") + " " + end(this.E - 1, NUMW - 1), C.dim).fit(w);
	}
	/** A grid row's numbers (the band's): the share ≥1k back, the weighted median distance. */
	private nums(L: Line, c: Cells, on: boolean) {
		const f = (s: string, n: number) => s.padStart(n);
		return L.fit(LAYW + this.nb).text(f(c.tot ? finePctOr0(c.far) : "–", 5) + f(Number.isFinite(c.med) ? kNum(Math.round(c.med)) : "–", 6) + " ", on ? C.text : C.faint);
	}
	/** The band (bandFit), `w` wide (the halves' rule under it with its ┬ at lw + 1; the right alone, lw -1): the title and
	 * what the blocks read; the caption (tokens a cell, the steps, the bars' colours), or the cell hovered (cellLine);
	 * the upper block, the reply so far (WT), and the lower, the panel's token or passage (M.sel), each its merged row
	 * (the layers chosen, l) as bars H lines of eighths stacked by region (stackBar), √ of its share of the row against one
	 * scale for both (the larger of the blocks' barScale; ticks at the left: the weight at each line's top), then a row a
	 * group of layers in five steps of one ladder (ST), each with its numbers (nums). The region strip and its labels, the
	 * rule. The column hovered tinted through both blocks, a source hovered its cell pink, a cell hovered its row's label.
	 * Each cell tagged g:blk:row:b. */
	bandLines(w: number, lw: number): Line[] {
		const F = this.fit!, M = this.M, H = F.H, nb = this.nb, per = this.per, hv = this.hv, g = hv?.t === "g" ? hv : undefined, ST = this.ST;
		const hs = hv?.t === "s" ? this.cellOf(hv.j) : -1, live = (b: number) => this.tokOf(b) < this.E, Ts = [this.WT, M.sel];
		const bars = Ts.map((T0) => this.cells(T0, M.Ls)), share = bars.map((c) => c.v.map((x) => x / (c.tot || 1)));
		const [up, lo] = share.map(barScale), scale = Math.max(up, lo) || 0.01;
		this.drawn = { scale, up, lo, steps: ST, per, A0: this.A0, E: this.E, cells: bars.map((c) => c.v) };
		const barE = (v: number) => (v > 0 ? Math.max(v >= ST[0] ? 1 : 0, Math.min(8 * H, Math.round(Math.sqrt(v / scale) * 8 * H))) : 0);
		const on = (blk: number, row: number, b: number) => g?.blk === blk && g.row === row && g.b === b;
		const tint = (base: Col, b: number) => (g?.b === b ? mix(base ?? C.bg, HOVC, TINT) : base);
		// The title: the blocks' chips, what the lower reads.
		const chip = (s: string, bg: Rgb) => new Line().text(` ${s} `, C.bg, true, bg), { tok, no } = this.subj();
		const out = [this.panelHead(w, chip("reply so far", SOFARC).text(" ").add(chip(this.selName, this.hot ? HOVC : C.accent)).text(`  ${tok}`, C.text, true).text(`  ${no}`, C.dim))];
		// The caption: its parts while they fit over the cells.
		const steps = T("   steps", C.faint), regs = T("   bars √ height ", C.faint), cap = T(" ".repeat(LAYW)).text(`${wholeNum(per)} tok a cell${this.from()}`, C.dim);
		ST.forEach((s, k) => steps.text(" ▇", LV[k + 1]).text(` ≥${sharePct(s)}`, C.dim));
		REGS.forEach(([k, nm]) => regs.text(" ▄", KC[k]).text(` ${nm}`, C.dim));
		for (const p of [steps.text(" of a row", C.faint), regs, T("   hover a cell", C.faint)]) if (cap.w + p.w <= LAYW + nb) cap.add(p);
		out.push(g ? this.cellLine(w, g) : cap.fit(LAYW + nb).text("≥1k".padStart(5) + "med".padStart(6) + " ", C.faint).fit(w));
		// The labels left of the bars: the upper's ticks and name, the lower's name and its token or length.
		const tick = (y: number) => T(`${sharePct(scale * ((H - y) / H) ** 2, LAYW - 2)} ${y ? "┤" : "┐"}`.padStart(LAYW).slice(-LAYW), C.faint);
		const name = (s: string, c: Rgb, end = "│") => T(cutCols(s, LAYW - 1).padEnd(LAYW - 1), c, true).text(end, C.faint);
		// Under the name "token": a reply token's #, a prompt token's place (the "token N" of the title, without the word).
		// None of a prompt selection's rows recorded (gap): "no rows" (or "loading") under it.
		const lc = this.hot ? HOVC : C.accent, P = this.P, ny = this.gap ? Math.min(2, H - 1) : -1, note = this.gap.endsWith("loading") ? "loading" : "no rows";
		const low = P && P.a !== P.b ? `${kNum(P.b - P.a + 1)} tok` : P ? wholeNum(P.a) : M.me < 0 ? wholeNum(this.D.CTX + M.me) : this.no(M.me);
		const lab = (y: number, s: string, c: Rgb) => T(cutCols(s, LAYW - 1).padEnd(LAYW - 1), c).text(y === H - 1 ? "┘" : "│", C.faint);
		const labs = [range(0, H).map((y) => (y === 1 ? name("so far", SOFARC) : tick(y))),
			range(0, H).map((y) => (y === 0 ? name(this.selName, lc) : y === ny ? lab(y, note, C.faint) : y === 1 ? lab(y, low, lc) : lab(y, "", C.faint)))];
		[0, 1].forEach((blk) => {
			const c = bars[blk], s = share[blk], st = range(0, nb).map((b) => stackBar(c.kw, barE(s[b]), b * 6));
			labs[blk].forEach((L, y) => {
				for (let b = 0; b < nb; b++) {
					if (!live(b)) {
						L.text(" ");
						continue;
					}
					// The bar stacked by region (stackBar); pink (hovered, a source hovered's cell) in one piece.
					const lo = (H - 1 - y) * 8, n = Math.max(0, Math.min(8, barE(s[b]) - lo)), hit = on(blk, -1, b), pink = hit || b === hs;
					const [m, ka, kb] = pink ? [n, 0, -1] : barChar(st[b], lo, n), col = (k: number) => (y === 0 && s[b] > scale ? mix(KC[k], WHITE, 0.6) : KC[k]);
					L.text(RAMP[m], pink ? HOVC : col(ka), false, hit ? mix(C.bg, HOVC, 0.22) : kb >= 0 ? col(kb) : tint(y === H - 1 ? TRACK : undefined, b), `g:${blk}:-1:${b}`);
				}
				out.push(y === 0 ? this.nums(L, c, true).fit(w) : L.fit(w));
			});
			for (let row = 0; row < this.rows; row++) {
				const { Ls, sel, mine } = this.rowSel(row), hr = this.headRow(w, blk, row);
				if (hr) {
					out.push(hr);
					continue;
				}
				const r = this.cells(Ts[blk], Ls), R = T(this.rowName(row).padEnd(LAYW), g?.blk === blk && g.row === row ? HOVC : sel ? (mine ? C.accent : C.text) : C.faint, mine);
				this.stepCells(R, (b) => (r.tot ? r.v[b] / r.tot : 0), blk, row, sel);
				out.push(this.nums(R, r, sel).fit(w));
			}
		});
		out.push(this.stripLine(w), this.labelLine(w), this.tickLine(w));
		out.push(lw >= 0 ? T("─".repeat(lw + 1), C.rule).text("┬", C.rule).text("─".repeat(Math.max(0, w - lw - 2)), C.rule) : T("─".repeat(w), C.rule));
		return out;
	}
	/** A band row's cells: cell b lit in the steps (ST) by its share v(b), in LV's colours (`pal`: its own colour for a
	 * share instead), faded but `sel`; the cell hovered pink, a source hovered's cell toward it, the column hovered
	 * tinted. Tagged g:blk:row:b. */
	private stepCells(R: Line, v: (b: number) => number, blk: number, row: number, sel: boolean, pal?: (x: number) => Rgb) {
		const hv = this.hv, g = hv?.t === "g" ? hv : undefined, hs = hv?.t === "s" ? this.cellOf(hv.j) : -1;
		for (let b = 0; b < this.nb; b++) {
			if (this.tokOf(b) >= this.E) {
				R.text(" ");
				continue;
			}
			const x = v(b), lv = this.ST.filter((s) => x >= s).length, hit = g?.blk === blk && g.row === row && g.b === b;
			const c = pal ? pal(x) : LV[lv], fg = hit ? HOVC : b === hs ? mix(c, HOVC, 0.7) : g?.b === b && !lv ? mix(UNLIT, HOVC, TINT) : c;
			R.text("▇", sel || hit ? fg : mix(fg, C.bg, 0.45), false, hit ? mix(C.bg, HOVC, 0.22) : g?.b === b ? mix(C.bg, HOVC, TINT) : undefined, `g:${blk}:${row}:${b}`);
		}
	}
	/** Too short for the band: a row a group of layers over the context up to the selection, the right half's width: ▀
	 * the reply so far there (each cell's weight against the row's heaviest, in its main region's colour), ▄ where the
	 * panel's token (or passage) reads; right, its median distance. The region strip under them. Tagged g:0:row:b. */
	layerLines(w: number): Line[] {
		const M = this.M, nb = this.nb, per = this.per, hv = this.hv, g = hv?.t === "g" ? hv : undefined, out: Line[] = [];
		const rowsOf = this.lpr > 1 ? ` · ${this.lpr} layers a row` : "";
		const head = new Line().text("layers", C.accent, true).text(`  ${per} token${per > 1 ? "s" : ""} a cell${this.from()}${rowsOf} · ▀ the reply so far · ▄ this token's reads · its median distance`, C.dim);
		const short = new Line().text("layers", C.accent, true).text(`  ${per} tok a cell${this.from()}${rowsOf} · ▀ so far · ▄ this token · distance`, C.dim);
		out.push(g ? this.cellLine(w, g) : (head.w + 15 <= w ? head.text(" · hover a cell", C.dim) : head.w <= w ? head : short).fit(w));
		const hs = hv?.t === "s" ? this.cellOf(hv.j) : -1;
		for (let row = 0; row < this.rows; row++) {
			const { Ls, sel, mine } = this.rowSel(row), up = this.cells(this.WT, Ls), lo = this.cells(M.sel, Ls), mx = Math.max(0, ...up.v);
			const R = T(this.rowName(row).padEnd(LAYW), g?.row === row ? HOVC : sel ? (mine ? C.accent : C.text) : C.faint, mine);
			for (let b = 0; b < nb; b++) {
				const tag = `g:0:${row}:${b}`;
				if (this.tokOf(b) >= this.E) R.text(" ");
				else if (g?.row === row && g.b === b) R.light(HOVC, HOVC, tag);
				else R.light(up.v[b] > 0 ? rampAt(HEAT[up.k[b]], Math.pow(up.v[b] / mx, 0.6) * (sel ? 1 : 0.55)) : UNLIT, b === hs ? HOVC : lo.v[b] > 0 ? (sel ? WHITE : C.dim) : UNLIT, tag);
			}
			R.text((Number.isFinite(lo.med) ? wholeNum(lo.med) : "–").padStart(LAYW - 1) + " ", sel ? C.text : C.faint);
			out.push(R.fit(w));
		}
		out.push(this.stripLine(w));
		return out;
	}
	/** The regions' colours (under the single grid: the band's caption has them). */
	legendLine(w: number): Line {
		const small = w < 60, L = T("".padEnd(small ? 0 : 6));
		REGS.forEach(([k, nm]) =>
			L.text("▄", KC[k]).text(small ? `${nm} ` : ` ${nm}  `, C.dim));
		return L.fit(w);
	}
	asideLine(w: number): Line {
		const M = this.M, L = new Line().text(this.S.sinks ? "template ranked" : "set aside", C.dim);
		if (!M.base) return L.fit(w);
		// With a the template is in TOTALS: here only what is not, so the two still make 100%.
		if (this.S.sinks) return L.text(` · ${this.rest(M.all / M.base, M.hsink / M.base)} of all`, C.dim).fit(w);
		L.text(` · template ${wholePct(M.aSink / M.base)}`, KC[0]);
		const top = this.D.sinks.filter((j) => M.at(j) > 0).sort((a, b) => M.at(b) - M.at(a));
		L.text(` · ${this.rest(M.all / M.base, M.hsink / M.base)} of all · `, C.dim);
		top.slice(0, 3).forEach((j, x) => L.text(`${x ? ", " : ""}${this.show_(j)} in ${wholePct(Math.min(1, M.at(j) / Q / M.base))}`, C.dim));
		return L.fit(w);
	}
	/** The right half's top: the token in focus (under the band; without it, the head before it and the single grid
	 * after, the regions' colours under that), what was set aside. */
	attnTop(w: number): Line[] {
		const now = this.nowLines(w), mid = this.fit ? now : [this.panelHead(w), ...now, ...this.layerLines(w), this.legendLine(w)];
		return [...mid, this.asideLine(w)];
	}

	// -- the heads grid: each head's weight on a place ------------------------------------------------------------------

	/** A band block's rows, each with its token, as its tally counts them: 0 the reply so far's (WT), 1 the panel's
	 * token's or a passage's (M.sel). Once a frame. */
	private blockRows(blk: number): [number, AttnStep][] {
		const P = this.P, st = this.M.st, out: [number, AttnStep][] = [];
		if (this.br[blk]) return this.br[blk];
		if (blk) return (this.br[1] = P ? P.rows.map((r, x) => [P.is[x], r]) : st ? [[this.M.me, st]] : []);
		for (let i = 0; i < this.M.n; i++) if (this.D.steps[i]) out.push([i, this.D.steps[i]!]);
		return (this.br[0] = out);
	}
	private br: [number, AttnStep][][] = [];
	/** Whether block `blk`'s row x counts source j as the band does (Tally: up to the row's own place, within w, the
	 * template but with a). */
	private counts(rows: [number, AttnStep][]) {
		const D = this.D, sinks = this.S.sinks;
		return (j: number, x: number) => j <= D.CTX + rows[x][0] - 1 && (sinks || D.TK[j] !== 0) && this.inWin(rows[x][0], j);
	}
	/** Each head's share ([L][h], headShares: of all attention, a row a pair) of tokens a..e-1 in block blk; their mean
	 * over the heads is the band's cell at that layer. Undefined where a row has no heads. */
	private headGrid(blk: number, a: number, e: number): Float64Array[] | undefined {
		return lru(this.heads() as Map<string, Float64Array[] | undefined>, `g/${blk}/${a}/${e}`, HC_KEPT, () => {
			if (!blk) return this.soFarGrid(a, e);
			const rows = this.blockRows(blk), ok = this.counts(rows), sts = rows.map((r) => r[1]);
			let out: Float64Array[] | undefined = [];
			for (let L = 0; L < this.NL && out; L++) {
				const h = headShares(sts, L, (j, x) => j >= a && j < e && ok(j, x));
				if (h) out.push(h);
				else out = undefined;
			}
			return out;
		});
	}
	/** headGrid of the reply so far (block 0): its sums kept on the Doc (D.hg0) for tokens a..e-1 and the settings,
	 * each row added once as the reply grows (streaming, each frame one row more); none while a row has no heads (let
	 * go since: summed again once all have). */
	private soFarGrid(a: number, e: number): Float64Array[] | undefined {
		const D = this.D, S = this.S, rows = this.blockRows(0), ok = this.counts(rows), NL = this.NL, k = `${S.win}/${S.sinks}/${D.kinds}/${D.CTX}/${a}/${e}`;
		if (!rows.length || rows.some(([, st]) => !st.hw)) return undefined;
		let g = D.hg0;
		if (!g || g.bad || g.k !== k || g.n > rows.length || (g.n && rows[g.n - 1][1] !== g.last)) g = D.hg0 = { k, n: 0, H: 0, bad: false, s: new Float64Array(0) };
		for (let x = g.n; x < rows.length; x++) {
			const st = rows[x][1], H = st.H ?? 0, hw = st.hw;
			if (!hw || !H || (g.H && H !== g.H)) {
				g.bad = true;
				continue;
			}
			if (!g.H) (g.H = H), (g.s = new Float64Array(NL * H));
			for (let L = 0; L < NL; L++) addHeads(g.s, L * H, st, L, (j) => j >= a && j < e && ok(j, x));
		}
		(g.n = rows.length), (g.last = rows[rows.length - 1]?.[1]);
		const H = g.H, s = g.s;
		if (g.bad || !H) return undefined;   // heads of another number
		return range(0, NL).map((L) => Float64Array.from({ length: H }, (_, h) => s[L * H + h] / (HWQ * rows.length)));
	}
	/** The Doc's cache of the heads' grids and reads (D.hc): kept while the rows (the reply so far's, the lower block's),
	 * the head weights held (Reply.hwVer) and the settings they count by are. */
	private heads() {
		const D = this.D, S = this.S, k = `${this.M.n}/${S.win}/${S.sinks}/${D.kinds}/${D.CTX}/${D.pre?.hwVer ?? 0}/${D.pre?.rows?.got.size ?? 0}/${D.pre?.promptAttn?.steps.length ?? 0}`, o = this.P ?? this.M.st;
		if (D.hc?.k !== k || D.hc.o !== o) D.hc = { k, o, m: new Map() };
		return D.hc.m;
	}
	/** Head h of layer L in block blk: its share of each source it read (`js`, `v`: as headGrid's), its heaviest source,
	 * what its rows kept (the mean of each row's sum over its layer's kept sources, recorded's rule: the rest is not
	 * recorded) and its sink's (the mean of its rows' `hs`). Summed
	 * in a scratch array a source (a Map is too slow over thousands of rows: the Doc's); kept on the Doc (heads). */
	headReads(blk: number, L: number, h: number): HeadReads {
		return lru(this.heads() as Map<string, HeadReads>, `r/${blk}/${L}/${h}`, HC_KEPT, () => this.headSum(blk, L, h));
	}
	private headSum(blk: number, L: number, h: number): HeadReads {
		const rows = this.blockRows(blk), ok = this.counts(rows), n = rows.length || 1, js: number[] = [];
		const D = this.D, acc = D.acc && D.acc.length >= D.NTOK ? D.acc : (D.acc = new Float64Array(Math.ceil(D.NTOK * 1.5)));   // room as the reply grows
		let kept = 0, sink = 0, best = -1;
		rows.forEach(([i, st], x) => {
			const A = st.A, H = st.H ?? 0, q = D.CTX + i - 1;
			if (!st.hw || h >= H) return;
			if (st.hs) sink += st.hs[L * H + h] / HWQ / n;
			for (let y = 0; y < A; y++) {
				const j = st.src[L * A + y], v = st.hw[(L * H + h) * A + y] / HWQ / n;
				if (!recorded(j, q, v)) continue;
				kept += v;
				if (!ok(j, x)) continue;
				if (!acc[j]) js.push(j);
				acc[j] += v;
			}
		});
		const v = Float64Array.from(js, (j) => acc[j]);
		js.forEach((j, x) => (best < 0 || v[x] > acc[best]) && (best = j));
		for (const j of js) acc[j] = 0;
		return { js, v, best, kept, sink };
	}
	/** The heads grid's place, the band cell hovered (or last hovered: S.cell), else the panel's token's heaviest cell (its bars');
	 * its grid (headGrid) and the head shown: hovered (h:L:h), else pinned (S.head), else the place's strongest (`mine`
	 * false). Once a frame. */
	headsAt() {
		if (this.hd) return this.hd;
		const at = this.hs?.t === "g" ? this.hs : this.gridHover(this.S.cell), g = at ?? this.tokenPlace(), grid = g && this.headGrid(g.blk, g.a, g.e), H = grid?.[0]?.length ?? 0;
		const tag = (t?: string) => {   // h:L:h, or a compact tile's h:L:h:L2 (L the stronger, L2 the other layer)
			const x = /^h:(\d+):(\d+)(?::(\d+))?$/.exec(t ?? "");
			return x && +x[1] < this.NL && +x[2] < H ? ([+x[1], +x[2], x[3] ? +x[3] : -1] as const) : undefined;
		};
		const hv = tag(this.S.hover), t = hv ?? tag(this.S.head);
		let show = t && ([t[0], t[1]] as [number, number]);
		const mine = !!show;
		if (!show && grid) for (let L = 0; L < this.NL; L++) for (let h = 0; h < H; h++) if (!show || grid[L][h] > grid[show[0]][show[1]]) show = [L, h];
		const pair = hv && hv[2] >= 0 && hv[2] < this.NL ? hv[2] : undefined;
		return (this.hd = { g, grid, H, show, mine, pair, pinned: !!show && this.S.head === `h:${show[0]}:${show[1]}`, rest: !at });
	}
	private hd?: { g?: Extract<Hover, { t: "g" }>; grid?: Float64Array[]; H: number; show?: [number, number]; mine: boolean; pair?: number; pinned: boolean; rest: boolean };
	/** The panel's token's heaviest cell (its bars'): the heads grid's place at rest. */
	private tokenPlace(): Extract<Hover, { t: "g" }> | undefined {
		const c = this.cells(this.M.sel, this.M.Ls);
		let b = -1;
		for (let x = 0; x < this.nb; x++) if (c.v[x] > (b < 0 ? 0 : c.v[b])) b = x;
		const a = this.tokOf(b);
		return b < 0 ? undefined : { t: "g", blk: 1, row: -1, Ls: this.M.Ls, b, a, e: Math.min(this.E, a + this.per) };
	}
	private headName = (L: number, h: number) => `L${this.D.layers[L]}·h${h}`;
	/** A head hovered or pinned in the heads grid, drawn in place of its layer's row (the group's holding it) in its place's
	 * block: its name, its share of each cell as the band's rows' (stepCells, pink), its share of the place at the right.
	 * Undefined for any other row and at rest (the row is the layer's then). */
	private headRow(w: number, blk: number, row: number): Line | undefined {
		const d = this.headsAt(), sh = d.show, [L0, L1] = this.rowLayers(row);
		if (!d.mine || !sh || !d.g || !d.grid || d.g.blk !== blk || sh[0] < L0 || sh[0] >= L1) return undefined;
		const { js, v: hv } = this.headReads(blk, ...sh), v = new Float64Array(this.nb);
		js.forEach((j, x) => {
			const b = this.cellOf(j);
			if (b >= 0 && b < this.nb) v[b] += hv[x];
		});
		const R = T(this.headName(...sh).padEnd(LAYW), HOVC, true);
		this.stepCells(R, (b) => v[b], blk, row, true, headPink);
		return R.fit(LAYW + this.nb).text(sharePct(d.grid[sh[0]][sh[1]]).padStart(5), HOVC).fit(w);
	}
	/** The grid's rows in headTiles' geometry `G`: a line a layer (or G.lpr of them, their mean), a tile a head lit by
	 * its share, the whole number on tiles of 3 columns or more from 10 (the head line's rounding, sharePct, without its
	 * %), tagged h:L:h (a group's, its heaviest layer's). The gap column's right eighth (▕) and each tile's underline in the
	 * ground colour part the tiles. `sh` the head hovered or pinned: pink round it (the halves either side, its underline
	 * and the one over it; its text bold; a column a head, pink); the row's mean at its end (the band's cell). */
	private tileRows(w: number, grid: Float64Array[], H: number, G: ReturnType<typeof headTiles>, sh: [number, number] | undefined, units: number[][]): Line[] {
		const { tw, gap, nh } = G, out: Line[] = [], at = (Ls?: number[]) => (sh && Ls?.includes(sh[0]) ? sh[1] : -1);
		for (const [x, Ls] of units.entries()) {
			const name = this.unitName(Ls), v = this.unitMean(grid, Ls, H), pick = at(Ls), under = at(units[x + 1]);
			const R = T(name.padEnd(LAYW - gap), pick >= 0 ? HOVC : C.text, pick >= 0);
			if (gap) pick === 0 ? R.text("▐", HOVC) : R.text(" ");
			for (let k = 0; k < nh; k++) {
				const tag = `h:${this.topLayer(grid, Ls, k)}:${k}`, bg = headLit(v[k]), s = sharePct(v[k]), ul = k === pick || k === under ? HOVC : true;
				if (!gap && k === pick) R.text("▇".repeat(tw), HOVC, false, undefined, tag, ul);
				else R.text(tw >= 3 && /^\d{2,3}%$/.test(s) ? mid(s.slice(0, -1), tw, gap) : " ".repeat(tw), C.bg, k === pick, bg, tag, ul);
				if (gap) k === pick || k + 1 === pick ? R.text("▐", HOVC, false, bg, tag, k === pick ? ul : term.ulc && C.bg) : R.text("▕", C.bg, false, bg, tag, ul);
			}
			out.push(R.text(" mean ", C.faint).text(sharePct(this.placeMean(Ls)), C.text).fit(w));
		}
		return out;
	}
	/** The compact grid's rows: two of `units` a line, a head's two tiles one cell (▀: the upper's colour over the
	 * lower's; the head shown's half pink, both halves of a tile hovered), tagged h:L:h:L2 (L the stronger of the two,
	 * L2 the other: a click pins L); the pair's mean at the end. */
	private pairRows(w: number, grid: Float64Array[], H: number, G: ReturnType<typeof headTiles>, sh: [number, number] | undefined, units: number[][]): Line[] {
		const { tw, gap, nh } = G, out: Line[] = [], pr = this.headsAt().pair, on = (Ls?: number[]) => (sh && Ls && (Ls.includes(sh[0]) || (pr !== undefined && Ls.includes(pr))) ? sh[1] : -1);
		for (let x = 0; x < units.length; x += 2) {
			const up = units[x], lo = units[x + 1], both = lo ? [...up, ...lo] : up, vu = this.unitMean(grid, up, H), vl = lo && this.unitMean(grid, lo, H);
			const pu = on(up), pl = on(lo);
			const R = T(this.unitName(both).slice(0, LAYW - 1).padEnd(LAYW), pu >= 0 || pl >= 0 ? HOVC : C.text, pu >= 0 || pl >= 0);
			for (let k = 0; k < nh; k++) {
				const hu = this.topLayer(grid, up, k), hl = lo && this.topLayer(grid, lo, k);
				const tag = hl === undefined ? `h:${hu}:${k}` : vl![k] > vu[k] ? `h:${hl}:${k}:${hu}` : `h:${hu}:${k}:${hl}`;
				const cu = k === pu ? HOVC : headLit(vu[k]), cl = vl ? (k === pl ? HOVC : headLit(vl[k])) : null;
				for (let c = 0; c < tw; c++) R.light(cu, cl, tag);
				if (gap) R.text(" ", undefined, false, undefined, tag);
			}
			out.push(R.text(" mean ", C.faint).text(sharePct(this.placeMean(both)), C.text).fit(w));
		}
		return out;
	}
	/** The band's cell at the heads grid's place for layers Ls (its block's tally, its bin: cellRead's share): a grid
	 * row's mean, one definition with the band (the heads' float16s only near it). */
	private placeMean(Ls: number[]) {
		const g = this.headsAt().g!, c = this.cells(g.blk ? this.M.sel : this.WT, Ls);
		return c.tot ? c.v[g.b] / c.tot : 0;
	}
	/** Layers Ls by name (L3, or L3-15); their heads' mean share; the heaviest of them for head k. */
	private unitName = (Ls: number[]) => (Ls.length > 1 ? `L${this.D.layers[Ls[0]]}-${this.D.layers[Ls[Ls.length - 1]]}` : `L${this.D.layers[Ls[0]]}`);
	private unitMean = (grid: Float64Array[], Ls: number[], H: number) => range(0, H).map((k) => Ls.reduce((a, L) => a + grid[L][k], 0) / Ls.length);
	private topLayer = (grid: Float64Array[], Ls: number[], k: number) => Ls.reduce((a, L) => (grid[L][k] > grid[a][k] ? L : a), Ls[0]);
	/** The head hovered or pinned (pink; ▣ pinned): its share of the place, its sink's and what it did not record; a compact tile
	 * hovered, both its layers' shares. */
	private headText() {
		const d = this.headsAt(), sh = d.show!, g = d.g!, grid = d.grid!;
		if (d.pair !== undefined) {
			const [a, b] = [sh[0], d.pair].sort((x, y) => x - y), R = T("", HOVC);
			return R.text(this.headName(a, sh[1]), HOVC, true).text(` ${sharePct(grid[a][sh[1]])} · `, C.text).text(this.headName(b, sh[1]), HOVC, true).text(` ${sharePct(grid[b][sh[1]])}`, C.text);
		}
		const { kept, sink } = this.headReads(g.blk, ...sh);
		return T(`${d.pinned ? "▣ " : ""}${this.headName(...sh)}`, HOVC, true).text(` reads ${sharePct(grid[sh[0]][sh[1]])} here`, C.text)
			.text(` · ${this.rest(kept, sink)}`, C.faint);
	}
	/** The head numbers over G's tiles, each centred (where too narrow for all, every few); +n those not shown; `top`
	 * the head whose tile under it is hovered or pinned, underlined pink (its tile's top). */
	private headNums(w: number, H: number, G: ReturnType<typeof headTiles>, top = -1) {
		const { tw, gap, nh } = G, p = tw + gap, step = Math.max(1, Math.ceil((String(nh - 1).length + 1) / p)), head = T(" ".repeat(LAYW));
		for (let k = 0; k < nh; k += step) {
			const n = String(k), room = Math.min(step, nh - k) * p, x = mid(n, tw, gap).search(/\S/);
			head.text((n.length <= room - x ? " ".repeat(x) + n : "").padEnd(room), C.faint, false, undefined, undefined, k === top && step === 1 ? HOVC : false);
		}
		return head.fit(LAYW + nh * p).text(nh < H ? ` +${H - nh}` : "", C.faint).fit(w);
	}
	/** The heads grid, over TOTALS, in at most `h` lines of the column's `col`, in one of three forms (S.heads, else full
	 * where a line a layer fits in half the column, else compact; drawn: S.hdrawn): folded, one line (the layers' means,
	 * a click unfolds); compact, two layers a line (pairRows); full, a line a layer (tileRows). Over the tiles a line naming
	 * the place (the head hovered or pinned: headText) and the head numbers. A layer chosen (l): its row alone, full. Short
	 * of lines, layers grouped as the band groups them; none where that would not fit or the reply has no head weights;
	 * one line where only the place's rows have none (why: let go past HW_KEEP, else never sent). */
	headsGrid(w: number, h: number, col = h): Line[] {
		const d = this.headsAt(), g = d.g, grid = d.grid, H = d.H, blpr = this.fit ? this.lpr : 1, NL = this.NL, S = this.S;
		S.hdrawn = undefined;
		if (g && !grid && h > 0 && this.D.steps.some((st) => st?.hw || st?.hwCut)) {
			const cut = this.blockRows(g.blk).some(([, st]) => st.hwCut), n = Math.floor(HW_KEEP / (this.D.pre?.hwRow || HW_KEEP));
			return [T("heads", C.accent, true).text(cut ? `  head weights kept on the newest ${wholeNum(n)} tokens` : "  no head weights for these rows", C.dim).fit(w)];
		}
		const n = h - 2, units = (lpr: number) => range(0, Math.ceil(NL / lpr)).map((u) => range(u * lpr, Math.min(NL, (u + 1) * lpr)));
		let form = S.heads ?? (NL + 2 <= Math.min(h, Math.floor(col / 2)) ? 2 : 1);
		if (form === 2 && n < Math.ceil(NL / blpr)) form = 1;
		if (!g || !grid || !H || !d.show || (form > 0 && 2 * n < Math.ceil(NL / blpr)) || h < 1) return [];
		const sh = d.mine ? d.show : undefined, place = T(`share on tokens ${wholeNum(g.a)}–${wholeNum(g.e - 1)} · ${d.rest ? "the token's heaviest cell" : "the cell hovered"}`, C.dim);
		S.hdrawn = form;
		if (form === 0) {   // folded: a cell a layer (or a group) lit by its heads' mean
			const lpc = Math.ceil(NL / Math.max(1, Math.min(NL, Math.floor(w / 2)))), R = T("heads ", C.accent, true);
			for (const Ls of units(lpc)) {
				const c = headLit(this.placeMean(Ls));
				R.light(c, c, "h:f");
			}
			return [R.text("  ").add(d.mine ? this.headText() : place).fit(w)];
		}
		const one = this.layer >= 0 && this.layer < NL, G = headTiles(w, n, H, one ? 1 : NL, blpr), us = one ? [[this.layer]] : units(form === 2 ? G.lpr : 2 * n >= NL ? 1 : Math.max(blpr, Math.ceil(NL / (2 * n))));
		const head = (d.mine ? this.headText() : T("heads", C.accent, true).text("  ").add(place)).fit(w);
		const top = one || form === 2 ? (sh && us[0].includes(sh[0]) ? sh[1] : -1) : -1;
		return [head, this.headNums(w, H, G, top), ...(one || form === 2 ? this.tileRows(w, grid, H, G, sh, us) : this.pairRows(w, grid, H, G, sh, us))];
	}

	// -- the panel's token's sources ------------------------------------------------------------------------------------

	/** A fixed-width excerpt (a source row's): the source, the words either side from its own region up to the panel's
	 * token (`upTo`; TOTALS', the token in focus: nothing written after it), cut at word boundaries to fill sw columns exactly; newlines a faint ↵. The left
	 * side fixed first, so the source keeps its column; a region the token is still in (one that grows while following)
	 * pads on the right, one that ended before it gives the left the room its text leaves. */
	private snipParts(j: number, sw: number, upTo = this.M.me): Snip {
		const D = this.D, g = D.SEGS[D.TSEG[j]], cut = D.CTX + upTo + 1, open = g.t1 >= cut, e = Math.min(g.t1, cut, D.NTOK);
		const key = `${j}/${sw}/${e}/${D.kinds}`, cache = (D.snips ??= new Map());
		let P = cache.get(key);
		if (P) return P;
		const tx = (x: number) => SPECIAL[D.TS[x]] ?? D.TS[x], raw = tx(j), KWMAX = Math.max(3, Math.min(18, sw - 6));
		let kw = flat(raw.trim()), lead = /^\s/.test(raw) ? " " : "", trail = /\s$/.test(raw) ? " " : "";
		if (!raw.trim()) (kw = raw.includes("\n") ? "↵" : "␣"), (lead = trail = "");
		kw = cutCols(kw, KWMAX);
		let lt0 = "", x = j - 1;
		for (; x >= g.t0 && lt0.length < sw * 2; x--) lt0 = tx(x) + lt0;
		const lAll = x < g.t0, lt = [...flat(lt0 + lead)];
		let rt0 = "", y = j + 1;
		for (; y < e && rt0.length < sw * 2; y++) rt0 += tx(y);
		const rAll = y >= e, rt = [...flat(trail + rt0)];
		// Columns: lc[p] those of lt from p on, rc[p] those of rt before p.
		const lc = new Array<number>(lt.length + 1).fill(0), rc = new Array<number>(rt.length + 1).fill(0);
		for (let p = lt.length - 1; p >= 0; p--) lc[p] = lc[p + 1] + cols(lt[p]);
		for (let p = 0; p < rt.length; p++) rc[p + 1] = rc[p] + cols(rt[p]);
		const left = (room: number) => {   // the longest run of whole words before the source within room columns
			for (let p = 0; p <= lt.length; p++) if (lc[p] <= room && ((p === 0 && lAll) || lt[p - 1] === " ")) return lt.slice(p).join("").replace(/^(↵ ?)+/, "");
			return "";
		};
		const right = (room: number) => {
			for (let p = rt.length; p >= 0; p--) if (rc[p] <= room && ((p === rt.length && rAll) || rt[p] === " " || p === 0)) return rt.slice(0, p).join("").replace(/( ?↵)+ *$/, "").replace(/\s+$/, "");
			return "";
		};
		const room = sw - cols(kw);
		let l = left(Math.floor(room * 0.42));
		const r = right(room - cols(l));
		if (rAll && !open) l = left(room - cols(r));   // the region ends soon after, before the token in focus: the left takes the room
		P = { l, kw, r, pad: " ".repeat(Math.max(0, room - cols(l) - cols(r))) };
		if (cache.size > 4000) cache.clear();
		cache.set(key, P);
		return P;
	}
	/** An excerpt drawn: the words quiet, ↵ faint, the source in its own light. */
	private snipDraw(L: Line, P: Snip, bg: Col, fg: Col, bold: boolean, tag: string | undefined, ctxC: Rgb) {
		const ctx = (s: string) => {
			for (const part of s.split(/(↵)/)) if (part) L.text(part, part === "↵" ? NLC : ctxC, false, undefined, tag);
		};
		ctx(P.l);
		L.text(P.kw, fg, bold, bg, tag);
		ctx(P.r);
		if (P.pad) L.text(P.pad, undefined, false, undefined, tag);
		return L;
	}
	/** A row's layer strip in `w` columns: a cell and a gap a layer from ROWW on, the excerpt keeping EXMIN; narrower,
	 * several layers a cell (their most). [layers a cell, cells]. */
	private stripFit(w: number): [number, number] {
		const lpc = Math.ceil(this.NL / Math.max(1, Math.floor((w - ROWW - EXMIN) / 2)));
		return [lpc, Math.ceil(this.NL / lpc)];
	}
	/** A row's layer strip: each cell lit by `v` against `mx` (brighter by it), LAYOFF where 0 or none; a gap after each. */
	private strip(L: Line, v: Float32Array | undefined, mx: number, tag: string, nc = v?.length ?? 0) {
		for (let y = 0; y < nc; y++) {
			const c = v?.[y] ? rampAt(STOPS, 0.3 + 0.7 * Math.pow(v[y] / (mx || 1), 0.6)) : LAYOFF;
			L.light(c, c, tag).text(" ", undefined, false, undefined, tag);
		}
	}
	/** The panel's token's sources (readsOf: within w), h lines: its title (the token, pink, hovered or ▣
	 * pinned: the two look alike; how many of its top it lists), a row each by its weight from row S.sub (the wheel's; kept within them): its
	 * rank (the top 5 marked), a bar and its share of the token's whole attention (not renormalised within w), a cell a
	 * layer (lit where that layer's own top has it, brighter by its weight there), the excerpt lit amber by the weight (against
	 * the first row's: a row draws the same wherever the wheel put it; the one hovered pink); what they hold. Tagged
	 * s:j:t. */
	readsLines(w: number, h: number): Line[] {
		const i = this.M.me, st = this.M.st, n = Math.max(0, h - 2), { tok, no } = this.subj();
		if (this.gap) return pad([title(`▣ ${tok}`, w, T(no, C.dim).text(` · ${this.gap}`, C.faint), this.hot ? HOVC : C.accent)], h, w);
		if (!st) return pad([], h, w);
		const src = ranked(this.readsOf(i, st)).top, mx = src[0]?.[1] || 1;
		const off = (this.S.sub = Math.max(0, Math.min(this.S.sub ?? 0, src.length - n))), rows = src.slice(off, off + n);
		const R = T(no, C.dim).text(` · ${src.length} sources read${this.S.win ? ` · ${winName(this.S.win)}` : ""}`, C.faint);
		if (src.length > n && rows.length) R.text(` · rows ${off + 1}-${off + rows.length}`, C.faint);
		const lc = this.hot ? HOVC : C.accent, out = [title(`${this.S.pin || this.P ? "▣ " : ""}${tok}`, w, R, lc)];
		// Each source's weight in each layer's own top A (picksOf, as the grid's), against the heaviest of them.
		const [lpc, nc] = this.stripFit(w), byL = new Map<number, Float32Array>(rows.map(([j]) => [j, new Float32Array(nc)]));
		let lmx = 0;
		for (let L = 0; L < this.NL; L++) this.picksOf(i, L, (j, v) => {
			const a = byL.get(j), y = Math.floor(L / lpc);
			if (a) a[y] = Math.max(a[y], v);
			lmx = Math.max(lmx, v);
		}, st);
		rows.forEach(([j, v], x) => {
			const rk = off + x + 1, tag = `s:${j}:t`, f = v / mx, top = rk <= 5, on = this.hv?.t === "s" && this.hv.j === j;
			const bg = on ? HOVC : mix(C.bg, C.accent, 0.3 + 0.7 * f), fg = on || f >= 0.5 ? C.bg : WHITE;
			const L = new Line().text(String(rk).padStart(4) + " ", top ? C.accent : C.faint, top, undefined, tag)
				.text(hbar(v, mx, 6), bg, false, UNLIT, tag).text(finePct(v).padStart(6) + "  ", C.text, false, undefined, tag);
			this.strip(L, byL.get(j), lmx, tag, nc);
			out.push(this.snipDraw(L, this.snipParts(j, w - L.w), bg, fg, top, tag, CTXK[this.vk(j)]).fit(w));
		});
		while (out.length < h - 1) out.push(blank());
		const sum = src.reduce((a, [, v]) => a + v, 0), c10 = top10(src);
		out.push(T(`${src.length} sources hold ${wholePct(sum)} of its weight · top 10 ${wholePct(c10)}`, C.dim));
		return pad(out, h, w);
	}

	// -- TOTALS: the reply's so far ----------------------------------------------------------------------------------

	/** The tally of the reply so far (the grid's, Tally; within w one of its own, D.wtally: each token's sources within w
	 * before it), its heaviest HELDN rows by weight (ties by place) and their base (pairs). While the reply streams and
	 * the cursor is on its newest token, from the order drawn before, each row a place at most a draw toward its own
	 * (they overtake one another as the tokens come); else in order at once. Kept by setting and count: hover and pin
	 * never touch it. */
	tallyRows(): NonNullable<Tally["rows"]> & { T: Tally } {
		const D = this.D, S = this.S, lay = this.layer, one = lay >= 0, T = this.WT;
		const set = `${lay}/${S.sinks}/${D.kinds}`, key = `${T.ver}/${set}`, live = !!D.pre && !D.pre.done && this.M.n === D.NTOK - D.CTX;
		if (T.rows?.key === key && T.rows.settled) return { ...T.rows, T };
		const Lm = T.L[lay], v = (j: number) => (S.sinks || D.TK[j] !== 0 ? (one ? Lm.get(j) ?? 0 : T.agg[j]) : 0);
		const ahead = (a: number, b: number) => v(a) - v(b) || b - a, { top, put } = firstN(HELDN, ahead);
		for (let j = 0; j < D.NTOK; j++) if (v(j) > 0) put(j);
		const inTop = new Set(top);
		let order = top;
		if (live && T.rows?.set === set) {
			const was = T.rows.list.map((r) => r.j).filter((j) => inTop.has(j)), had = new Set(was);
			order = [...was, ...top.filter((j) => !had.has(j))];
			for (let x = 1; x < order.length; x++) if (ahead(order[x], order[x - 1]) > 0) [order[x - 1], order[x]] = [order[x], order[x - 1]], x++;
		}
		T.rows = { key, set, list: order.map((j, x) => ({ j, v: v(j) / Q, rank: x + 1 })), base: pairs(T.counted, this.M.Ls), settled: order.every((j, x) => j === top[x]) };
		return { ...T.rows, T };
	}
	/** The TOTALS, h lines: its title (its tokens and sources, the rows shown), a row each in tallyRows' order from row
	 * S.tally (the wheel's; kept within the rows): ● read by the token in focus, its rank (the top 5 marked), its share of
	 * all the tokens' attention (a bar and %), its excerpt, the source amber by it (against the whole list's range: a row
	 * draws the same wherever the wheel put it); what the mouse is over marked pink (a source; a reply token's reads, by
	 * its weight, the rest faded; a grid cell's tokens). Tagged s:j:t. */
	tallyLines(w: number, h: number): Line[] {
		const { list, base, T: Ty } = this.tallyRows(), n = Math.max(0, h - 1), R = picked(this.S) ? this.reads() : undefined;
		const off = (this.S.tally = Math.max(0, Math.min(this.S.tally ?? 0, list.length - n))), rows = list.slice(off, off + n);
		const head = T(`${wholeNum(Ty.counted)} tokens · ${list.length} sources`, C.faint);
		if (list.length > n && rows.length) head.text(` · rows ${off + 1}-${off + rows.length}`, C.faint);
		const out = [title("TOTALS", w, head)];
		let max = 0, min = Infinity;
		for (const r of list) (max = Math.max(max, r.v)), (min = Math.min(min, r.v));
		if (list.length < 2) min = 0;
		const hv = this.hs, m = hv?.t === "r" ? this.readsOf(hv.j - this.D.CTX) : undefined, mx = m ? ranked(m).max : 1;
		const on = (j: number) => (hv?.t === "s" ? hv.j === j : hv?.t === "g" ? j >= hv.a && j < hv.e : !!m?.has(j)), quiet = !!hv && hv.t !== "s" && rows.some((r) => on(r.j));
		for (const r of rows) {
			const j = r.j, tag = `s:${j}:t`, s = R ? (R.m.get(j) ?? 0) / R.max : 0, a = litA((r.v - min) / Math.max(1e-12, max - min)), top = r.rank <= 5;
			const L = new Line().text(s ? "●" : " ", mix(UNLIT, WHITE, 0.3 + 0.7 * s), false, undefined, tag).text(String(r.rank).padStart(3) + " ", top ? C.accent : C.faint, top, undefined, tag)
				.text(hbar(r.v, max, 6), litBg(a), false, UNLIT, tag).text(finePct(r.v / (base || 1)).padStart(6) + "  ", C.text, false, undefined, tag);
			let bg = litBg(a), fg = litFg(a), bold = top;
			if (on(j) && m) {
				const f = (m.get(j) ?? 0) / mx;
				(bg = mix(C.bg, HOVC, 0.3 + 0.7 * f)), (fg = f >= 0.5 ? C.bg : WHITE);
			} else if (on(j)) (bg = HOVC), (fg = C.bg), (bold = true);
			this.snipDraw(L, this.snipParts(j, w - L.w, this.M.cur), bg, fg, bold, tag, on(j) ? C.text : CTXK[this.vk(j)]);
			if (quiet && !on(j)) L.fade(0.55);
			out.push(L.fit(w));
		}
		if (!rows.length) out.push(T("  nothing yet", C.faint));
		return pad(out, h, w);
	}

	// -- SESSION: what session.ts lights and scrolls to --------------------------------------------------------------

	/** What the session lights, by source, the most, rank from 1: what the token picked reads (readsOf: within w; shares
	 * of all its attention); nothing picked (picked), the whole reply's reads, TOTALS' shares from its tally. */
	reads(): Reads {
		const M = this.M;
		return (this.R ??= picked(this.S) ? ranked(this.readsOf(M.focus, M.focus === M.me ? M.st : undefined)) : this.wholeReads());
	}
	private wholeReads(): Reads {
		const D = this.D, S = this.S, T = this.WT, lay = this.layer, Lm = T.L[lay], key = `${T.ver}/${lay}/${S.sinks}/${D.kinds}/${D.NTOK}`;
		if (T.whole?.key !== key) {
			// Ranked as ranked() ranks (by share, ties by place), its heaviest HELDN kept: the rest's places only for a source
			// hovered (session.ts rankOf).
			const m = new Map<number, number>(), base = (pairs(T.counted, this.M.Ls) || 1) * Q, { top, put } = firstN<number>(HELDN, (a, b) => m.get(a)! - m.get(b)!);
			for (let j = 0; j < D.NTOK; j++) {
				const v = S.sinks || D.TK[j] !== 0 ? (lay >= 0 ? Lm.get(j) ?? 0 : T.agg[j]) : 0;
				if (v > 0) m.set(j, v / base), put(j);
			}
			const R: Reads = { m, max: m.get(top[0]) || 1, rank: new Map(top.map((j, k) => [j, k + 1])), top: top.map((j) => [j, m.get(j)!]) };
			T.whole = { key, R };
		}
		return T.whole.R;
	}
	private R?: Reads;
	/** The right half's (and the band's) hovered as the session marks it: a source row's source, a reading-from column's
	 * token, a grid cell's tokens (its block's heaviest source there at its row's layers and its share: cellLine's). */
	hov(): Hov | undefined {
		const hv = this.hs;
		if ((hv?.t === "s" || hv?.t === "r") && hv.z) return { a: hv.j, b: hv.j + 1, best: hv.j };
		if (hv?.t !== "g") {   // the heads grid's head hovered or pinned: its heaviest source
			const d = this.headsAt(), j = d.mine && d.g ? this.headReads(d.g.blk, ...d.show!).best : -1;
			return j >= 0 ? { a: j, b: j + 1, best: j, key: `h:${d.show}@${this.S.cell ?? ""}` } : undefined;
		}
		const { v, j } = this.cellRead(hv);
		return { a: hv.a, b: hv.e, best: j, share: v };
	}
}

/** The lines TOTALS keeps under the heads grid (its title and 5 rows; split, a token's sources as many). */
const TALLY_MIN = 6;

/** The screen's middle for reply `r` at its token `cur` (its i less the reply's `from`), `w` by `h`: the band across
 * the width where it fits in `h0` lines (bandFit; the middle under the key line alone, so ? never trades the band for
 * the single grid: in the fewer lines ? leaves, a band from the same order, the halves the rest; `band`, lines of
 * exactly w), under it from WIDE_W columns the session (session.ts;
 * drawn from `frame`, a later reply whose context begins with r's whole, where given) beside the right (A3's attention
 * over the panel's token's sources), else the right alone; each as lines of exactly their widths (left undefined where
 * not drawn); `tagAt` the tag at a column and line of the middle (the band's lines first; under them the right half
 * from lw + 3), `paneAt` the pane the wheel scrolls there (the session, the sources); `fold` the session's first fold in
 * view (enter opens it); `grid` the band's scale and steps as drawn. Undefined without attention to show (attnDoc). */
export function attnColumns(r: Reply | undefined, cur: number, S: AttnState, w: number, h: number, mode: "truecolor" | "256color", frame?: Reply, h0 = h):
	{ band: string[]; left?: string[]; right: string[]; lw: number; rw: number; tagAt: (x: number, y: number) => string | undefined; paneAt: (x: number, y: number) => AttnPane; fold?: number; shown?: [number, number][]; heads?: [number, number]; grid?: Screen["drawn"] } | undefined {
	const D = attnDoc(r);
	if (!D) return undefined;
	const NL = D.layers.length, fit = bandFit(h0, NL) && (bandFit(h, NL) ?? bandFit(h, NL, BELOW - Math.max(0, h0 - h)));
	const wide = w >= WIDE_W, lw = wide ? Math.floor((w - 3) / 2) : 0, rw = wide ? w - 3 - lw : w, hb = fit?.lines ?? 0, hh = h - hb;
	const X = new Screen(D, S, Math.max(0, Math.min(cur, D.NTOK - D.CTX - 1)), fit ? w : rw, h, false, fit);
	const F = frame && frame !== r ? attnDoc(frame, true) : undefined, SD = F && F.CTX >= D.NTOK - 1 ? F : D;
	const pre = (j: number) => j > 0 && j < D.CTX && !!r && !!promptRow(r, j - 1);
	const sess = wide ? sessionPane(SD, S, D.CTX + X.M.focus, [D.CTX, D.NTOK], pre, X.reads(), X.hov(), lw, hh) : undefined;   // before the grids, which mark what it shows
	X.span = sess?.span;
	const band = fit ? X.bandLines(w, wide ? lw : -1) : [];
	// Under the panel's top (and the heads grid where the lines allow) the TOTALS; a token hovered or pinned, its sources in the lower half.
	// (A prompt selection with no rows: its sources' title alone, TOTALS the rest.)
	const two = X.split() && !X.gap, at = X.attnTop(rw), top = [...at, ...X.headsGrid(rw, hh - at.length - TALLY_MIN * (two ? 2 : 1) - (X.gap ? 1 : 0), hh)];
	const th = X.gap ? hh - 1 : two ? top.length + Math.ceil((hh - top.length) / 2) : hh;
	const right = pad([...top, ...X.tallyLines(rw, th - top.length), ...(th < hh ? X.readsLines(rw, hh - th) : [])], hh, rw);
	const left = sess && pad(sess.lines, hh, lw);
	const B = band.map((l) => l.tags()), L = left?.map((l) => l.tags()), Rt = right.map((l) => l.tags()), x0 = left ? lw + 3 : 0;
	const tagAt = (x: number, y: number) => {
		const yy = y - hb, runs = y < hb ? B[y] : L && x < lw ? L[yy] : x >= x0 ? Rt[yy] : undefined, u = y < hb || (L && x < lw) ? x : x - x0;
		return runs?.find(([a, b]) => u >= a && u < b)?.[2];
	};
	const paneAt = (x: number, y: number): AttnPane => {
		const yy = y - hb;
		return yy < 0 ? undefined : x >= x0 && yy >= top.length && yy < hh ? (yy < th ? "tally" : "reads") : left && x < lw && yy < hh ? "text" : undefined;
	};
	// The prompt rows to ask for (top's fillRows): those in view, then a passage's in the prompt (all of them: the now line says how
	// many have come); with their heads' weights (`heads`) the passage's,
	// else a prompt token pinned's: those the heads grid shows.
	const ps = passageOf(S, D.NTOK), pe = ps ? Math.min(ps[1] + 1, D.CTX) : 0, pass = ps && ps[0] < pe ? [ps[0], pe] as [number, number] : undefined;
	const shown = pass ? [...(sess?.inView ?? []), pass] : sess?.inView;
	const heads = pass ?? (!ps && S.pin && S.at !== undefined && S.at < D.CTX ? [S.at, S.at + 1] as [number, number] : undefined);
	return { band: band.map((l) => l.ansi(mode)), left: left?.map((l) => l.ansi(mode)), right: right.map((l) => l.ansi(mode)), lw, rw, tagAt, paneAt, fold: sess?.fold, shown, heads, grid: X.drawn };
}

/** What the screen counts for reply `r` at token `cur` (attnColumns): the tally, the panel's token's; `fresh`:
 * counted from nothing (the screen's own tally is kept as the cursor and the reply move). */
export function attnModel(r: Reply | undefined, cur: number, S: AttnState, fresh = false) {
	const D = attnDoc(r);
	return D && new Screen(D, S, cur, 100, 60, fresh).M;
}
/** The heads grid's place, grid and head shown (headsAt) on the band `w` wide, and a head's reads there (headReads), for the tests. */
export function attnHeads(r: Reply | undefined, cur: number, S: AttnState, w = 252) {
	const D = attnDoc(r), X = D && new Screen(D, S, cur, w, 60, true, bandFit(60, D.layers.length));
	return X && { ...X.headsAt(), reads: (blk: number, L: number, h: number) => X.headReads(blk, L, h) };
}
/** Why the passage (or the prompt token pinned) has no rows: a prompt token in it read from the prompt cache (Reply.cached)
 * whose row no trace lends; else "". */
export function cacheNote(r: Reply | undefined, S: AttnState): string {
	const c = r?.cached, [a, b] = passageOf(S) ?? (S.pin && S.at !== undefined ? [S.at, S.at] : [0, -1]);
	for (let j = Math.max(1, a); c && j <= Math.min(b, c.from); j++) if (!promptRow(r!, j - 1) && !lentAt(c.lenders, j - 1)) return `prompt read from cache: no row before ${wholeNum(c.from)}`;
	return "";
}
/** Prompt tokens a..b with no row (each token's row the one before it; the first token has none): "prompt attention not
 * recorded" where every row's answer came without one (the trace's range read, the live prompt_attn event, or a prompt
 * cache's rows no trace lends), else "prompt attention loading". */
export function promptGap(r: Pick<Reply, "promptAttn" | "rows" | "cached">, a: number, b: number): string {
	const pa = r.promptAttn, kept = [...(r.rows?.kept.values() ?? [])], c = r.cached;
	for (let q = Math.max(0, a - 1); q < b; q++) {
		const came = (pa && q >= pa.at && q < pa.at + pa.steps.length) || kept.some(([x, y]) => q >= x && q < y) || (c && q < c.from && !lentAt(c.lenders, q));
		if (!came) return "prompt attention loading";
	}
	return "prompt attention not recorded";
}
/** TOTALS' rows and the whole they are shares of (tallyRows), for the tests. */
export function attnTotals(r: Reply | undefined, cur: number, S: AttnState) {
	const D = attnDoc(r);
	return D && new Screen(D, S, cur, 100, 60, true).tallyRows();
}

/** The heads grid's forms by S.heads (h steps through them). */
const HEADFORMS = ["folded", "compact", "full"];

/** The screen's key line, `w` wide: l, w, a, z, h name what they switch to (w: within `reach`, nextWin; h where the
 * heads grid is drawn); esc names the head pinned; `fg` draws each; `sessions`: o, the session picker. Too wide, whole
 * keys go (board.ts spareCut): o, z, h, a, w, l, then ⇧←/→; v, the token keys and ? stay. */
export function attnKeys(S: AttnState, layers: number[], held: boolean, fg = (s: string) => s, sessions = false, w = Infinity, reach = Infinity) {
	const at = layerOf(S, layers.length), hd = /^h:(\d+):(\d+)$/.exec(S.head ?? ""), hf = S.heads ?? S.hdrawn;
	const keys = ["v board", "←/→ token", "⇧←/→ passage", hd ? `esc unpin L${layers[+hd[1]] ?? hd[1]}·h${hd[2]}` : picked(S) ? "esc whole reply" : "", held ? "f live" : "",
		`l ${at < 0 ? `L${layers[0] ?? ""}` : at >= layers.length - 1 ? "all layers" : `L${layers[at + 1]}`}`,
		`w ${winName(nextWin(S.win, reach))}`, `a ${S.sinks ? "template aside" : "rank template"}`, `z ${S.fold ? "full" : "folded"}`,
		hf === undefined ? "" : `h heads ${HEADFORMS[(hf + 1) % 3]}`, sessions ? "o sessions" : "", "? explain"]
		.filter(Boolean);
	return spareCut(keys, keys.filter((k) => /^[ozhawl] /.test(k) || k.startsWith("⇧")).sort((a, b) => "ozhawl⇧".indexOf(a[0]) - "ozhawl⇧".indexOf(b[0])), w)
		.split(" · ").map(fg).join(fg(" · "));
}
