/**
 * The attention screen (v): where the model looked while writing the reply, from each token's attention (state.ts
 * AttnStep, the layers' head means). Ported from the design experiments/attn_ctx_blind/B (v5), with A3's attention column
 * (experiments/attn_blind/A3). From WIDE_W text columns, two halves: on the left the REPLY over the CONTEXT as the token in
 * focus reads it (its sources, as many of the heaviest as fit, each with a few words either side, in reading order); on the
 * right A3's ATTENTION (the token's reads by region, every layer over the whole context, the reads of the last tokens, what
 * was set aside) over the TALLY (each source's top-K weight summed over the window, a line each, in a held order).
 * Narrower, the right half alone. The chat template and the last 3 tokens before a token ("near") are set aside: they take
 * much of the weight and say little. All is as of the token in focus; the reply after it stays, faint. The mouse
 * (dock.ts handleMouse, attnColumns' tagAt) over a reply token, a source, a tally row or a layer-grid cell: a card with its
 * text and numbers, its tokens pink in every panel.
 */

import { COLOURS, type Rgb, colourCode, textWidth } from "./draw.ts";
import { STOPS, type Stops, mix, rampAt } from "./lights.ts";
import type { AttnStep, Prompt, Reply } from "./state.ts";

/** The screen's settings (its keys): k the top K of each layer counted, l one layer or all (-1), w the last `win` reply
 * tokens (0: the whole reply; w cycles WINS), a the template's tokens (sinks) ranked too, o the context's rows packed;
 * `hover` the tag under the mouse in the last frame (attnColumns' tagAt); `top` the reply's first row shown. */
export interface AttnState {
	K: number;
	layer: number;
	win: number;
	sinks: boolean;
	packed?: boolean;
	hover?: string;
	top?: number;
}
export const KS = [10, 25], WINS = [0, 1000, 100, 50, 10];
/** The window after `win` (w); its name. */
export const nextWin = (win: number) => WINS[(WINS.indexOf(win) + 1) % WINS.length];
const winName = (win: number) => (win ? `last ${win}` : "whole reply");
/** The two halves from WIDE_W text columns; narrower, the right alone. */
export const WIDE_W = 220;
/** The layer grid's label and distance columns, each side of its cells; the reading-from strip's rows. */
const LAYW = 8, TLH = 4;

// -- colours ----------------------------------------------------------------------------------------------------------

const C = COLOURS, UNLIT = STOPS[0][1], WHITE = STOPS[STOPS.length - 1][1];
/** Region colours by kind: template (sinks), system, user, tool, reply, thinking (the reply's amber, darker). */
const KC: Rgb[] = [[120, 126, 140], C.lens, C.help, C.good, C.accent, mix(C.accent, C.faint, 0.4)], NEARC: Rgb = [62, 68, 80];
const HEAT: Stops[] = KC.map((c) => [[0, mix(UNLIT, c, 0.25)], [0.5, c], [1, mix(c, WHITE, 0.75)]]);
const nowC = (s: number) => mix(UNLIT, WHITE, 0.3 + 0.7 * s);
const nowBg = (s: number) => mix(C.bg, WHITE, 0.2 + 0.65 * s);
/** The hovered and its tokens (A3's); the grid's cells after the token in focus. */
const HOVC: Rgb = [255, 105, 180], AFTER = mix(C.bg, UNLIT, 0.5);
/** The left half and the tally by the context's kinds (vk): the prompt, the thinking, the reply (one amber, two strengths). */
const THINKC = mix(C.accent, C.dim, 0.5), REPLYC = mix(C.accent, WHITE, 0.4);
const VKN = ["prompt", "think", "reply"], VKC: Rgb[] = [C.dim, THINKC, REPLYC];
/** The words around a source, by kind; a newline in them; a cut. */
const CTXK: Rgb[] = [mix(C.dim, C.text, 0.3), mix(THINKC, C.bg, 0.15), mix(REPLYC, C.bg, 0.3)], NLC = mix(C.faint, C.bg, 0.2);
/** A source lit amber in six steps, dimmest to brightest. */
const LITFG = mix(C.text, C.accent, 0.4);
const litA = (f: number) => 0.18 + (0.82 * Math.round(Math.max(0, Math.min(1, f)) * 6)) / 6;
const litBg = (a: number) => mix(C.bg, C.accent, a), litFg = (a: number) => (a >= 0.66 ? C.bg : LITFG);
/** Read by the token in focus (the card's passage): white by weight. */
const snipNow = (s: number) => mix(C.bg, WHITE, 0.55 + 0.4 * s);

// -- a line of cells: text runs and lights (▀: upper light as fg, lower as bg), each maybe tagged for the mouse ----------

type Col = Rgb | null | undefined;
type Seg = { k: "t"; s: string; n: number; fg: Col; bold: boolean; bg: Col; tag?: string; ul?: boolean } | { k: "l"; u: Col; lo: Col; n: number; tag?: string };
const same = (a: Col, b: Col) => a === b || (!!a && !!b && a[0] === b[0] && a[1] === b[1] && a[2] === b[2]);
/** Columns `s` takes. */
const cols = (s: string) => textWidth(s);

class Line {
	seg: Seg[] = [];
	w = 0;
	text(s: string, fg?: Col, bold = false, bg?: Col, tag?: string, ul = false): this {
		if (!s) return this;
		const n = cols(s), l = this.seg[this.seg.length - 1];
		if (l?.k === "t" && same(l.fg, fg) && l.bold === bold && same(l.bg, bg) && l.tag === tag && !!l.ul === ul) (l.s += s), (l.n += n);
		else this.seg.push({ k: "t", s, n, fg, bold, bg, tag, ul });
		this.w += n;
		return this;
	}
	light(u: Col, lo: Col, tag?: string): this {
		const l = this.seg[this.seg.length - 1];
		if (l?.k === "l" && same(l.u, u) && same(l.lo, lo) && l.tag === tag) l.n++;
		else this.seg.push({ k: "l", u, lo, n: 1, tag });
		this.w++;
		return this;
	}
	add(o: Line): this {
		for (const s of o.seg) this.seg.push({ ...s });
		this.w += o.w;
		return this;
	}
	/** Cut or padded to exactly `w` columns. */
	fit(w: number): this {
		if (this.w > w) {
			let left = w;
			const out: Seg[] = [];
			for (const s of this.seg) {
				if (left <= 0) break;
				if (s.n <= left) out.push(s);
				else if (s.k === "l") out.push({ ...s, n: left });
				else {
					let t = "", n = 0;
					for (const ch of s.s) {
						const c = cols(ch);
						if (n + c > left) break;
						t += ch;
						n += c;
					}
					out.push({ ...s, s: t + " ".repeat(left - n), n: left });
				}
				left -= Math.min(s.n, left);
			}
			this.seg = out;
			this.w = w;
		}
		if (this.w < w) this.text(" ".repeat(w - this.w));
		return this;
	}
	/** Its untagged cells tagged `tag`. */
	tagAll(tag: string): this {
		for (const s of this.seg) s.tag ??= tag;
		return this;
	}
	/** Its text faded toward the background by `t`, not bold. */
	fade(t: number): this {
		for (const s of this.seg) {
			if (s.k !== "t") continue;
			s.fg = mix(s.fg || C.text, C.bg, t);
			if (s.bg) s.bg = mix(s.bg, C.bg, t);
			s.bold = false;
		}
		return this;
	}
	ansi(mode: "truecolor" | "256color"): string {
		const f = (c: Rgb) => colourCode(c, mode), b = (c: Rgb) => colourCode(c, mode, true);
		return this.seg.map((s) => {
			if (s.k === "t") {
				const t = s.bold ? `\x1b[1m${s.s}\x1b[22m` : s.s;
				return (s.fg ? f(s.fg) : "") + (s.bg ? b(s.bg) : "") + (s.ul ? `\x1b[4m${t}\x1b[24m` : t) + (s.bg ? "\x1b[49m" : "") + (s.fg ? "\x1b[39m" : "");
			}
			if (!s.u && !s.lo) return " ".repeat(s.n);
			if (!s.u) return `${f(s.lo!)}${"▄".repeat(s.n)}\x1b[39m`;
			return `${f(s.u)}${s.lo ? b(s.lo) : ""}${"▀".repeat(s.n)}${s.lo ? "\x1b[49m" : ""}\x1b[39m`;
		}).join("");
	}
	/** Its tagged cells: [from, to, tag] by column. */
	tags(): [number, number, string][] {
		const out: [number, number, string][] = [];
		let x = 0;
		for (const s of this.seg) {
			if (s.tag) out.push([x, x + s.n, s.tag]);
			x += s.n;
		}
		return out;
	}
}
const T = (s: string, fg?: Col, bold = false) => new Line().text(s, fg, bold);
const blank = () => new Line();
const pad = (ls: Line[], h: number, w: number) => {
	ls = ls.slice(0, Math.max(0, h));
	while (ls.length < h) ls.push(blank());
	return ls.map((l) => l.fit(w));
};
const title = (name: string, w: number, right?: Line) => {
	const L = new Line().text(` ${name} `, C.bg, true, C.accent);
	if (right) L.text("  ").add(right);
	return L.fit(w);
};
const EIGHTHS = " ▏▎▍▌▋▊▉█", SPARK = " ▁▂▃▄▅▆▇█";
const hbar = (v: number, max: number, w: number) => {
	const e = max > 0 ? Math.round((v / max) * w * 8) : 0;
	let s = "█".repeat(Math.floor(e / 8));
	if (e % 8) s += EIGHTHS[e % 8];
	return s.padEnd(w, " ");
};
const num = (n: number) => Math.round(n).toLocaleString("en");
const pc = (v: number) => `${Math.round(v * 100)}%`;
const pc1 = (v: number) => (v >= 0.1 ? pc(v) : `${(v * 100).toFixed(1)}%`);
const pct2 = (v: number) => (v >= 0.1 ? `${(v * 100).toFixed(1)}%` : `${(v * 100).toFixed(2)}%`);
const SPECIAL: Record<string, string> = { "<|im_start|>": "⟨start⟩", "<|im_end|>": "⟨end⟩", "<think>": "⟨think⟩", "</think>": "⟨/think⟩", "<|endoftext|>": "⟨end⟩" };
/** A token on one line: specials by name, newlines ↵, tabs a space. */
const disp = (s: string) => SPECIAL[s] ?? s.replace(/\n/g, "↵").replace(/\t/g, " ");
/** A reply token's kind: the template's (0) or the reply's (4; thinking's 5: update). */
const replyKind = (s: string) => (SPECIAL[s] !== undefined || s.startsWith("<|") ? 0 : 4);

// -- the reply as A3's data: the prompt's tokens then the reply's, their regions, segments and lines --------------------

interface Region { k: number; l: string | null; t0: number; t1: number }
/** The reply's rows wrapped at `tw` (REPLY), kept as tokens come: a token never moves once drawn. */
interface Strip { tw: number; upto: number; rows: { j0: number; cells: { j: number; s: string }[]; w: number }[] }
/** A reply as the screen reads it, kept per reply (attnDoc) and brought up to date as its tokens come: the prompt's
 * tokens then the reply's (TS; DS as shown, DW its width, FL: 1 a newline in it, 2 nothing but newlines), their kinds,
 * regions and lines (a line ends at a newline and where the context's kind, vk, changes); `sinks` the prompt's template
 * tokens; the tally so far, the tally's held order and the layouts drawn (dropped where a token already in changes);
 * `id` its own (a Doc made again never meets an older one's cached shares). The typed arrays have room past NTOK. */
interface Doc {
	TS: string[];
	DS: string[];
	DW: Uint16Array;
	FL: Uint8Array;
	TK: Uint8Array;
	CTX: number;
	NTOK: number;
	steps: (AttnStep | undefined)[];
	layers: number[];
	SEGS: Region[];
	TSEG: Int32Array;
	LINES: { t0: number; t1: number }[];
	LN: Int32Array;
	sinks: number[];
	P: Prompt;
	base: number;
	toks?: unknown[];
	ntoks: number;
	has: boolean;
	tally?: Tally;
	held?: Held;
	/** Bumped when a token already in changes kind (the shares and layouts are kept by it). */
	kinds: number;
	id: number;
	ctx?: Map<string, View>;
	snips?: Map<string, Snip>;
	strip?: Strip;
}
const LABEL = ["", "sys", "user", "tool", "reply", "think"];
const flags = (s: string) => (s.includes("\n") ? 1 : 0) | (/^\n+$/.test(s) ? 2 : 0);
/** Docs made, each its `id`. */
let docN = 0;
/** Token j's kind in the context view: the prompt (0), the thinking (1: the reply's template tokens too), the reply (2). */
const vkOf = (D: Pick<Doc, "CTX" | "TK">, j: number) => (j < D.CTX ? 0 : D.TK[j] === 4 ? 2 : 1);

/** Tokens j0..j1 of `D` into its regions (runs of one kind) and lines. */
function regions(D: Doc, j0: number, j1: number) {
	let s: Region | undefined, ln: { t0: number; t1: number } | undefined;
	for (let j = j0; j < j1; j++) {
		const k = D.TK[j], l = k === 0 ? null : LABEL[k];
		if (!s || s.k !== k || s.l !== l) D.SEGS.push((s = { k, l, t0: j, t1: j }));
		s.t1 = j + 1;
		D.TSEG[j] = D.SEGS.length - 1;
		if (!ln || vkOf(D, j) !== vkOf(D, ln.t0)) D.LINES.push((ln = { t0: j, t1: j }));
		D.LN[j] = D.LINES.length - 1;
		ln.t1 = j + 1;
		if (D.TS[j].includes("\n")) ln = undefined;
	}
}
/** The prompt's last tokens where an opened (or opened and closed) think block decides whether the reply starts thinking. */
const THINK_TAIL = 8;
/** The prompt's part of a Doc, worked out once a prompt. */
const promptParts = new WeakMap<Prompt, Pick<Doc, "DS" | "DW" | "FL" | "TK" | "SEGS" | "TSEG" | "LINES" | "LN" | "sinks">>();
const docs = new WeakMap<Reply, Doc>();
/** Typed array `a` with room for `n`, its contents kept. */
function room<T extends Uint8Array | Uint16Array | Int32Array | Float64Array>(a: T, n: number): T {
	if (a.length >= n) return a;
	const b = new (a.constructor as new (n: number) => T)(Math.max(n, Math.ceil(a.length * 1.5)));
	b.set(a);
	return b;
}

/** Reply `r` as the screen reads it, undefined without a prompt or any token's attention. Kept per reply, brought up to
 * date when its tokens change (the reply's part only: the prompt's is worked out once). */
export function attnDoc(r: Reply | undefined): Doc | undefined {
	const P = r?.prompt, layers = r?.attnLayers;
	if (!r || !P || !layers?.length) return undefined;
	const base = r.from ?? 0;
	let D = docs.get(r);
	if (D?.P !== P || D.layers !== layers || D.base !== base) docs.set(r, (D = newDoc(P, layers, base)));
	if (D.toks !== r.tokens || D.ntoks !== r.tokens.length) update(D, r.tokens);
	return D.has ? D : undefined;
}

function newDoc(P: Prompt, layers: number[], base: number): Doc {
	const CTX = P.text.length;
	let pp = promptParts.get(P);
	if (!pp) {
		const TK = Uint8Array.from(P.kind);
		// An earlier turn's thinking (a reply's or a tool call's, <think> to </think>): thinking's kind.
		for (let j = 0, on = false; j < CTX; j++) {
			if (P.text[j] === "<think>") on = true;
			else if (P.text[j].includes("</think>")) on = false;
			else if (on && (TK[j] === 3 || TK[j] === 4)) TK[j] = 5;
		}
		const DS = P.text.map(disp), D0 = { TS: P.text, TK, CTX, SEGS: [], TSEG: new Int32Array(CTX), LINES: [], LN: new Int32Array(CTX) } as unknown as Doc;
		regions(D0, 0, CTX);
		const sinks: number[] = [];
		for (let j = 0; j < CTX; j++) if (!TK[j]) sinks.push(j);
		pp = { DS, DW: Uint16Array.from(DS, cols), FL: Uint8Array.from(P.text, flags), TK, SEGS: D0.SEGS, TSEG: D0.TSEG, LINES: D0.LINES, LN: D0.LN, sinks };
		promptParts.set(P, pp);
	}
	return { TS: P.text.slice(), DS: pp.DS.slice(), DW: pp.DW.slice(), FL: pp.FL.slice(), TK: pp.TK.slice(), CTX, NTOK: CTX, steps: [], layers, SEGS: pp.SEGS.slice(), TSEG: pp.TSEG.slice(),
		LINES: pp.LINES.slice(), LN: pp.LN.slice(), sinks: pp.sinks, P, base, ntoks: 0, has: false, kinds: 0, id: ++docN };
}

/** Doc `D`'s reply part from the reply's tokens (its own: an edit's answer from `from`) at their places by i (one
 * adopted mid-reply has none before); its tally starts again where a token it counted changed kind or went. */
function update(D: Doc, toks: Reply["tokens"]) {
	const { CTX, base } = D, P = D.P;
	let at = 0;
	while (at < toks.length && toks[at].i < base) at++;
	const NGEN = at < toks.length ? toks[toks.length - 1].i - base + 1 : 0, NTOK = CTX + NGEN, old = D.NTOK;
	let again = NTOK < old, edited = again;
	for (const k of ["DW", "FL", "TK", "TSEG", "LN"] as const) (D as any)[k] = room(D[k], NTOK);
	D.TS.length = D.DS.length = NTOK;
	D.steps = new Array(NGEN);
	D.has = false;
	for (let g = 0, x = at; g < NGEN; g++) {
		const t = toks[x]?.i - base === g ? toks[x++] : undefined, s = t?.text ?? "", j = CTX + g, k = replyKind(s);
		D.steps[g] = t?.attn;
		D.has ||= !!t?.attn;
		if (j >= old || !D.TK[j] !== !k) (again ||= j < old), (D.TK[j] = k);
		if (j < old && D.TS[j] === s) continue;
		edited ||= j < old;
		D.TS[j] = s;
		D.DS[j] = disp(s);
		D.DW[j] = cols(D.DS[j]);
		D.FL[j] = flags(s);
	}
	D.NTOK = NTOK;
	D.toks = toks;
	D.ntoks = toks.length;
	const pp = promptParts.get(P)!;
	D.SEGS.length = pp.SEGS.length;
	D.LINES.length = pp.LINES.length;
	// The reply thinks up to its </think>, or throughout while it has none and thinking began (<think> in it, or just
	// before it in the prompt and not closed there: an empty think block, thinking off, opens and closes it).
	const TS = D.TS;
	let end = -1, opened = false;
	for (let j = Math.max(0, CTX - THINK_TAIL); j < NTOK; j++) {
		if (TS[j] === "<think>") opened = true;
		else if (TS[j].includes("</think>")) {
			if (j < CTX) opened = false;
			else {
				end = j;
				break;
			}
		}
	}
	let flip = again;
	for (let j = CTX; j < NTOK; j++) {
		const k = (end >= 0 ? j <= end : opened) ? 5 : 4;
		if (D.TK[j] && D.TK[j] !== k) (flip ||= j < old), (D.TK[j] = k);
	}
	if (again) D.tally = D.held = undefined;
	if (flip) D.kinds++;
	if (edited) D.ctx = D.snips = D.strip = undefined;
	regions(D, CTX, NTOK);
}

// -- the tally: each layer's top K of the counted tokens summed by source, kept as tokens come and go ------------------

/** Weights summed as whole multiples of 2^-32: adding a token then taking it away leaves exactly what was there. */
const Q = 2 ** 32;

/** The top K weights of reply tokens lo..hi-1 summed by source position, per layer (L, template sources included, near
 * ones not: only the sources counted, sparse) and over all of them (agg); per layer the weight on sinks, on near sources
 * and all of it. `added`: the attention each counted token was counted with (sync takes it away when that changes). */
class Tally {
	L: Map<number, number>[];
	agg: Float64Array;
	sink: Float64Array;
	near: Float64Array;
	all: Float64Array;
	added: (AttnStep | undefined)[] = [];
	lo = 0;
	hi = 0;
	counted = 0;
	/** The layer grid's cells (layerLines), per layer: the most a source (not the template's) got in each cell of `per`
	 * tokens and that source's kind, binned at `per` over `len` tokens with the Doc's kinds as at `kinds`. Kept up to date
	 * as tokens are counted; one taken away (the window sliding, the cursor going back) drops them (binned again). */
	bins?: { per: number; len: number; kinds: number; v: Float64Array[]; k: Uint8Array[] };
	constructor(D: Doc, public K: number) {
		const NL = D.layers.length, n = D.TK.length;
		this.L = Array.from({ length: NL }, () => new Map<number, number>());
		this.agg = new Float64Array(n);
		this.sink = new Float64Array(NL);
		this.near = new Float64Array(NL);
		this.all = new Float64Array(NL);
	}
	/** Counting reply tokens from..n-1 of `D`: those leaving taken away, those coming added, any whose attention changed both. */
	sync(D: Doc, from: number, n: number) {
		if (this.agg.length < D.TK.length) this.agg = room(this.agg, D.TK.length);
		for (let i = Math.min(this.lo, from), e = Math.max(this.hi, n); i < e; i++) {
			const want = i >= from && i < n ? D.steps[i] : undefined, had = this.added[i];
			if (want === had) continue;
			if (had) this.count(D, i, had, -1);
			if (want) this.count(D, i, want, 1);
			this.added[i] = want;
		}
		this.lo = from;
		this.hi = n;
	}
	private count(D: Doc, i: number, st: AttnStep, s: number) {
		const q = D.CTX + i - 1, A = st.A, k = Math.min(this.K, A), TK = D.TK, agg = this.agg, B = s > 0 ? this.bins : undefined;
		if (s < 0) this.bins = undefined;
		for (let L = 0; L < this.L.length; L++) {
			const a = this.L[L];
			let all = 0, near = 0, sink = 0;
			for (let x = L * A, e = x + k; x < e; x++) {
				const j = st.src[x], v = Math.round(st.w[x] * Q), w = v * s;
				if (!(j >= 0 && j <= q && v > 0)) continue;
				all += w;
				if (TK[j] === 0) sink += w;
				else if (q - j < 3) {
					near += w;
					continue;
				}
				const v2 = (a.get(j) ?? 0) + w;
				if (v2) a.set(j, v2);
				else a.delete(j);
				agg[j] += w;
				if (B && TK[j] !== 0) {
					const b = Math.floor(j / B.per);
					if (v2 > B.v[L][b]) (B.v[L][b] = v2), (B.k[L][b] = TK[j]);
				}
			}
			this.all[L] += all;
			this.near[L] += near;
			this.sink[L] += sink;
		}
		this.counted += s;
	}
}

/** The tally's order, held: a row passes the one above only when ahead of it by EPS. Worked out from the reply's first
 * token on, a token at a time, so stepping back shows what following showed: the first TOPC sources at each token
 * (`ids`, `cnt`), from an order of the HELDN heaviest kept as tokens come (a source enters it once ahead of its last by
 * EPS). One per setting (`key`); again from the start where a token counted changes its attention. */
const EPS = 0.1, TOPC = 64, HELDN = 128;
class Held {
	at: Float64Array;
	inO: Uint8Array;
	mark: Int32Array;
	order: number[] = [];
	ids = new Int32Array(TOPC * 256);
	cnt = new Uint8Array(256);
	seen: (AttnStep | undefined)[] = [];
	built = 0;
	private touched: number[] = [];
	constructor(D: Doc, public key: string, private K: number, private Ls: number[], private win: number, private sinks: boolean) {
		const n = D.TK.length;
		this.at = new Float64Array(n);
		this.inO = new Uint8Array(n);
		this.mark = new Int32Array(n);
	}
	/** A token counted has other attention now (a late one; one dropped is kept as counted). */
	stale(D: Doc) {
		for (let i = 0; i < this.built; i++) {
			const s = D.steps[i];
			if (s && s !== this.seen[i]) return true;
		}
		return false;
	}
	private add(D: Doc, i: number, st: AttnStep, sgn: number, stamp: number) {
		const q = D.CTX + i - 1, A = st.A, k = Math.min(this.K, A), TK = D.TK, at = this.at;
		for (const L of this.Ls) for (let x = L * A, e = x + k; x < e; x++) {
			const j = st.src[x], v = Math.round(st.w[x] * Q);
			if (!(j >= 0 && j <= q && v > 0) || q - j < 3 || (TK[j] === 0 && !this.sinks)) continue;
			at[j] += sgn * v;
			if (this.mark[j] !== stamp) (this.mark[j] = stamp), this.touched.push(j);
		}
	}
	/** Brought up to reply token n-1. */
	run(D: Doc, n: number) {
		if (this.at.length < D.TK.length) (this.at = room(this.at, D.TK.length)), (this.inO = room(this.inO, D.TK.length)), (this.mark = room(this.mark, D.TK.length));
		if (n > this.cnt.length) (this.cnt = room(this.cnt, n)), (this.ids = room(this.ids, this.cnt.length * TOPC));
		const { at, order, inO } = this;
		for (let i = this.built; i < n; i++) {
			const st = D.steps[i];
			this.seen[i] = st;
			this.touched.length = 0;
			if (st) this.add(D, i, st, 1, i + 1);
			const old = this.win && i >= this.win ? this.seen[i - this.win] : undefined;
			if (old) this.add(D, i - this.win, old, -1, i + 1);
			for (const j of this.touched) if (!inO[j] && at[j] > 0 && (order.length < HELDN || at[j] > at[order[order.length - 1]] * (1 + EPS))) (inO[j] = 1), order.push(j);
			for (let x = 1; x < order.length; x++) {
				const j = order[x];
				let y = x;
				while (y > 0 && at[j] > at[order[y - 1]] * (1 + EPS)) (order[y] = order[y - 1]), y--;
				order[y] = j;
			}
			while (order.length > HELDN) inO[order.pop()!] = 0;
			let c = 0;
			for (let x = 0; x < order.length && c < TOPC; x++) if (at[order[x]] > 0) this.ids[i * TOPC + c++] = order[x];
			this.cnt[i] = c;
		}
		this.built = Math.max(this.built, n);
	}
}

// -- what the screen shows at token `cur`: the tally, this token's picks, the shares -----------------------------------

/** A tally row: its source, its share of the tally (Q units out), its place in the held order (1 on). */
interface Row { j: number; v: number; rank: number }
/** What the screen shows at token `cur`: the counted tokens from..n-1 (`counted` of them with attention; `win` the
 * window in effect, 0 where it is not shorter than the tokens so far: the whole reply); the tally of the layers chosen
 * (`tally`, by source; `at` in Q units, the template's sources in it); each layer's (perL, Q units, the template's in it:
 * layerLines leaves them out); the set-asides; this token's picks; the tally's rows in the held order (`list`, `rankOf`)
 * and all they share (`tsum`). */
interface Model {
	n: number;
	known: number;
	cur: number;
	K: number;
	Ls: number[];
	from: number;
	win: number;
	counted: number;
	at: (j: number) => number;
	tally: (j: number) => number;
	perL: Map<number, number>[];
	aSink: number;
	aNear: number;
	all: number;
	curSet: Map<number, number>;
	curL: Set<number>[];
	reach: number[];
	sh?: number[];
	list: Row[];
	rankOf: Map<number, Row>;
	tsum: number;
	T: Tally;
}

/** A token's shares of its reads ([sink, near, sys, user, tool, reply, think]) by setting, position and the Doc's kinds
 * (Screen.shares). */
const shareCache = new WeakMap<AttnStep, Map<string, number[]>>();
/** The shares' colours, and the regions by their shares' place, top to bottom as the reads stack. */
const SHC: Rgb[] = [KC[0], NEARC, ...KC.slice(1)], REGS = [[2, "sys"], [3, "user"], [4, "tool"], [6, "think"], [5, "reply"]] as const;

// -- the context view's parts: a source's window, the snippets, their rows -------------------------------------------

/** ~SIDE characters of whole words either side of a source; gaps of up to MERGE characters merged; the label column. */
const SIDE = 20, MERGE = 4, GW = 7;
/** A cell of the context view: a cut (0), words around a source (1, `own` the source whose they are) or a source (2). */
interface Cell { s: string; t: 0 | 1 | 2; j: number; own: number; end?: boolean }
interface VLine { lab: string; cells: Cell[]; l: number }
interface Win { j: number; r: number; a: number; e: number; l: number }
/** Reply token i's view: its sources (m, by weight; mx the heaviest; rank from 0), the first N drawn; the snippets; the
 * rows (a line of the original each, wrapped) and where each line goes (`view`, h of them). */
interface View { N: number; tot: number; m: Map<number, number>; mx: number; rank: Map<number, number>; snips: { a: number; e: number }[]; rows: { l: number; lines: VLine[] }[]; view: (VLine | null)[] }
/** A tally row's excerpt: the words before its source, the source, after, the padding. */
interface Snip { l: string; kw: string; r: string; pad: string }
const flat = (s: string) => s.replace(/[ \t]*\n\s*/g, " ↵ ").replace(/[ \t]+/g, " ");

/** What the mouse is over: a source (`z`: a tally row's, the right half), a reply token (`z`: in the reading-from strip,
 * the right half), a layer-grid cell (its row's layers L0..L1-1, its tokens a..e-1). */
type Hover = { t: "s"; j: number; z: boolean } | { t: "r"; j: number; z: boolean } | { t: "g"; row: number; L0: number; L1: number; b: number; a: number; e: number };

/** The layer setting (l) for a reply of `NL` layers: one of them, else all (-1; one left from a reply with more). */
export const layerOf = (S: Pick<AttnState, "layer">, NL: number) => (S.layer >= 0 && S.layer < NL ? S.layer : -1);
/** The layer grid's most rows in `h` lines (past them, several layers a row): the tally keeps its room. */
const gridRows = (h: number) => Math.max(4, Math.min(12, Math.floor((h - 15) / 2)));
/** The length the layer grid bins: `n` rounded up to a sixteenth to an eighth of it, so its cells stay put as the
 * context grows (they move together only when it passes that). */
const binLen = (n: number) => {
	const step = 2 ** Math.max(0, Math.floor(Math.log2(Math.max(1, n))) - 3);
	return Math.ceil(n / step) * step;
};
/** The now line on one line from this many columns; narrower, two (decided by the width alone: nothing under it moves). */
const NOW_ONE = 160;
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

class Screen {
	M: Model;
	/** The layer shown (layerOf: -1 all). */
	private layer: number;
	/** The layer grid's cells and tokens a cell (in the right half, `rw` wide), its rows and layers a row. */
	private nb: number;
	private per: number;
	private rows: number;
	private lpr: number;
	/** What the mouse is over (S.hover). */
	hv?: Hover;
	/** The tally's rows shown (tallyLines). */
	private show = 0;
	/** `held`: stepped (the reply's view keeps its place); `fresh`: a tally of its own, counted from nothing. */
	constructor(private D: Doc, private S: AttnState, cur: number, rw: number, h = 60, private held = false, fresh = false) {
		this.layer = layerOf(S, D.layers.length);
		this.M = this.model(cur, fresh);
		this.nb = Math.max(1, rw - 2 * LAYW);
		this.per = Math.max(1, Math.ceil(binLen(D.NTOK) / this.nb));
		this.lpr = Math.ceil(this.NL / gridRows(h));
		this.rows = Math.ceil(this.NL / this.lpr);
		this.hv = this.hoverOf(S.hover);
	}
	/** The layers of the grid's row `row`: [first, past the last]. */
	private rowLayers(row: number): [number, number] {
		return [row * this.lpr, Math.min(this.NL, (row + 1) * this.lpr)];
	}
	private rowName(row: number) {
		const [a, e] = this.rowLayers(row), ls = this.D.layers;
		return e - a > 1 ? `L${ls[a]}-${ls[e - 1]}` : `L${ls[a]}`;
	}
	private get NL() {
		return this.D.layers.length;
	}
	private layersSel = () => (this.layer < 0 ? [...Array(this.NL).keys()] : [this.layer]);
	private hoverOf(tag?: string): Hover | undefined {
		const p = tag?.split(":").map((x, i) => (i < 3 ? +x : NaN)) ?? [], k = tag?.[0], D = this.D;
		if ((k === "s" || k === "r") && p[1] >= 0 && p[1] < D.NTOK) return { t: k, j: p[1], z: /:[ta]$/.test(tag!) };
		if (k === "g" && p[1] >= 0 && p[1] < this.rows && p[2] >= 0 && p[2] < this.nb && p[2] * this.per < D.NTOK) {
			const [L0, L1] = this.rowLayers(p[1]);
			return { t: "g", row: p[1], L0, L1, b: p[2], a: p[2] * this.per, e: Math.min(D.NTOK, (p[2] + 1) * this.per) };
		}
		return undefined;
	}
	/** fn(source, weight) for each source in reply token i's top K at layer L. */
	private picksOf(i: number, L: number, K: number, fn: (j: number, w: number) => void) {
		const st = this.D.steps[i];
		if (!st || L >= this.NL) return;
		for (let x = 0; x < Math.min(K, st.A); x++) {
			const j = st.src[L * st.A + x];
			if (j >= 0 && j < this.D.NTOK) fn(j, st.w[L * st.A + x]);
		}
	}
	/** Reply token i's reads by where they land ([sink, near, sys, user, tool, reply, think]); null without its attention. */
	shares(i: number): number[] | null {
		const st = this.D.steps[i], q = this.D.CTX + i - 1, key = `${this.D.id}/${this.S.K}/${this.layer}/${q}/${this.D.kinds}`;
		if (!st) return null;
		let cache = shareCache.get(st);
		if (!cache) shareCache.set(st, (cache = new Map()));
		const v = cache.get(key);
		if (v) return v;
		const s = [0, 0, 0, 0, 0, 0, 0], TK = this.D.TK;
		let tot = 0;
		for (const L of this.layersSel()) this.picksOf(i, L, KS[this.S.K], (j, w) => {
			s[TK[j] === 0 ? 0 : q - j < 3 ? 1 : TK[j] + 1] += w;
			tot += w;
		});
		for (let k = 0; k < s.length; k++) s[k] /= tot || 1;
		cache.set(key, s);
		return s;
	}
	private model(cur: number, fresh: boolean): Model {
		const D = this.D, S = this.S, TK = D.TK, n = cur + 1, known = D.CTX + n, K = KS[S.K], Ls = this.layersSel(), NL = this.NL;
		const from = S.win ? Math.max(0, n - S.win) : 0;
		// The tally kept as the cursor and the reply move (Tally.sync), from nothing when k changes.
		let T = fresh ? undefined : D.tally;
		if (T?.K !== K) T = new Tally(D, K);
		if (!fresh) D.tally = T;
		T.sync(D, from, n);
		const lay = this.layer, one = lay >= 0, Lm = T.L[lay], agg = T.agg, sinks = S.sinks;
		const at = one ? (j: number) => Lm.get(j) ?? 0 : (j: number) => agg[j];
		const tot = (a: Float64Array) => (one ? a[lay] : a.reduce((x, y) => x + y, 0)) / Q;
		const tally = (j: number) => (sinks || TK[j] !== 0 ? at(j) / Q : 0);
		// The held order, worked out up to this token (Held), its rows valued by this token's tally.
		const key = `${K}/${lay}/${S.win}/${sinks}/${D.kinds}`;
		let H = fresh ? undefined : D.held;
		if (H?.key !== key || H.stale(D)) H = new Held(D, key, K, Ls, S.win, sinks);
		if (!fresh) D.held = H;
		H.run(D, n);
		const list: Row[] = [], rankOf = new Map<number, Row>();
		for (let x = 0; x < H.cnt[cur]; x++) {
			const j = H.ids[cur * TOPC + x], v = tally(j);
			if (!(v > 0)) continue;
			const r = { j, v, rank: list.length + 1 };
			list.push(r);
			rankOf.set(j, r);
		}
		const curSet = new Map<number, number>(), curL = Array.from({ length: NL }, () => new Set<number>()), reach = new Array(NL).fill(NaN);
		let sh: number[] | undefined;
		const st = D.steps[cur];
		if (st) {
			const q = D.CTX + cur - 1;
			for (let L = 0; L < NL; L++) {
				const ds: number[] = [];
				this.picksOf(cur, L, K, (j) => {
					if (TK[j] !== 0 && q - j >= 3) curL[L].add(j), ds.push(q - j);
				});
				ds.sort((a, b) => a - b);
				if (ds.length) reach[L] = ds[ds.length >> 1];
			}
			// This token's weight on each source, the brightest 1: the mean row's, or the one layer's.
			const m = this.readsOf(cur);
			let mx = 0;
			for (const w of m.values()) mx = Math.max(mx, w);
			for (const [j, w] of m) curSet.set(j, w / (mx || 1));
			sh = this.shares(cur) ?? undefined;
		}
		const aSink = tot(T.sink), aNear = tot(T.near), all = tot(T.all);
		return { n, known, cur, K, Ls, from, win: from ? S.win : 0, counted: T.counted, at, tally, perL: T.L, aSink, aNear, all, curSet, curL, reach, sh,
			list, rankOf, tsum: all - aNear - (sinks ? 0 : aSink), T };
	}
	private nowS = (j: number) => this.M.curSet.get(j) ?? 0;
	private show_ = (j: number) => this.D.DS[j];
	private layerName = () => (this.layer < 0 ? `${this.NL} layer${this.NL > 1 ? "s" : ""}` : `L${this.D.layers[this.layer]}`);
	private vk = (j: number) => vkOf(this.D, j);
	/** A reply token's colour by its region: thinking's, the reply's, else dim. */
	private regC = (j: number) => {
		const l = this.D.SEGS[this.D.TSEG[j]].l;
		return l === "think" ? THINKC : l === "reply" ? REPLYC : C.dim;
	};
	private tokName = (j: number) => `"${this.D.DS[j].replace(/^ +$/, "␣")}"`;
	/** Reply token i's weight on each source (its attention row: the mean row's, or the one layer's), the template and
	 * the last 3 left out. */
	private readsOf(i: number): Map<number, number> {
		const D = this.D, st = D.steps[i], q = D.CTX + i - 1, m = new Map<number, number>();
		if (!st) return m;
		const add = (j: number, w: number) => j >= 0 && j <= q && D.TK[j] !== 0 && q - j >= 3 && m.set(j, w);
		if (this.layer < 0) st.top.forEach((j, x) => add(j, st.topW[x]));
		else for (let x = 0; x < st.A; x++) add(st.src[this.layer * st.A + x], st.w[this.layer * st.A + x]);
		return m;
	}
	/** The same, wider, for the token's view: every source in any layer's top A, weighted by its mean over the layers (0
	 * where a layer did not pick it). */
	private readsWide(i: number): Map<number, number> {
		const D = this.D, st = D.steps[i], q = D.CTX + i - 1, m = new Map<number, number>(), NL = this.NL;
		if (!st || this.layer >= 0) return this.readsOf(i);
		for (let x = 0; x < st.src.length; x++) {
			const j = st.src[x];
			if (j >= 0 && j <= q && D.TK[j] !== 0 && q - j >= 3) m.set(j, (m.get(j) ?? 0) + st.w[x] / NL);
		}
		return m;
	}
	/** Reply token i's part in source j's tally: its top-K weight on j at the layers shown, their mean (0: in no top K). */
	private tallyOf(i: number, j: number) {
		const st = this.D.steps[i], q = this.D.CTX + i - 1, Ls = this.M.Ls;
		if (!st || q - j < 3) return 0;
		let v = 0;
		for (const L of Ls) for (let x = L * st.A, e = x + Math.min(this.M.K, st.A); x < e; x++) if (st.src[x] === j) v += st.w[x];
		return v / Ls.length;
	}
	/** Who read source j over the window, up to the token in focus: each reply token's tallyOf, how many, the most and the first. */
	private rd?: { j: number; ws: Float64Array; n: number; mx: number; im: number; first: number };
	private readers(j: number) {
		if (this.rd?.j === j) return this.rd;
		const M = this.M, ws = new Float64Array(M.n);
		let mx = 0, im = -1, first = -1, n = 0;
		for (let i = M.from; i < M.n; i++) {
			const v = (ws[i] = this.tallyOf(i, j));
			if (!v) continue;
			n++;
			if (first < 0) first = i;
			if (v > mx) (mx = v), (im = i);
		}
		return (this.rd = { j, ws, n, mx, im, first });
	}
	/** The grid's cell hovered: its tokens. */
	private inHover = (j: number) => this.hv?.t === "g" && j >= this.hv.a && j < this.hv.e;
	/** What the mouse marks in the tally and the reply: the source hovered, a reply token's sources (by its weight), a cell's tokens. */
	private marks(): { has: (j: number) => boolean; w?: (j: number) => number; n: number } | undefined {
		const hv = this.hv, shown = this.M.list.slice(0, this.show);
		if (hv?.t === "s") return { has: (j) => j === hv.j, n: 0 };
		if (hv?.t === "r") {
			const m = this.readsOf(hv.j - this.D.CTX);
			let mx = 0;
			for (const v of m.values()) mx = Math.max(mx, v);
			return { has: (j) => m.has(j), w: (j) => (m.get(j) ?? 0) / (mx || 1), n: shown.filter((r) => m.has(r.j)).length };
		}
		if (hv?.t === "g") return { has: this.inHover, n: shown.filter((r) => this.inHover(r.j)).length };
		return undefined;
	}

	// -- ATTENTION: A3's column -------------------------------------------------------------------------------------

	panelHead(w: number): Line {
		// A window not shorter than the tokens so far: faint, the whole reply.
		const r = new Line().text(`top-${this.M.K}`, C.text).text(` · ${this.layerName()} · `, C.dim).text(winName(this.S.win), this.S.win && !this.M.win ? C.faint : C.dim);
		if (w > 80) r.text(" · looked at, not used", C.faint);
		return title("ATTENTION", w, r);
	}
	/** A reply token's number as the board shows it (from 0, an edit's answer counting the tokens it continues). */
	private no = (i: number) => `#${this.D.base + i}`;
	/** The token in focus: what it is, where its reads come from; on two lines below NOW_ONE columns (the width alone
	 * decides, so nothing under it moves from token to token). */
	nowLines(w: number): Line[] {
		const M = this.M, D = this.D, i = M.cur, sh = M.sh, two = w < NOW_ONE;
		const L = new Line().text("now ", C.dim).text(` ${cutCols(this.show_(D.CTX + i).trim() || "␣", 24)} `, C.bg, true, C.accent).text(` ${this.no(i)}`, C.dim);
		const st = D.steps[i];
		if (!st || !sh) return pad([L.text("  no attention for this token", C.faint)], two ? 2 : 1, w);
		const parts = REGS.map(([k, nm]) => [nm, sh[k], SHC[k]] as const).sort((a, b) => b[1] - a[1]);
		const R = new Line().text("from ", C.dim);
		parts.forEach(([nm, v, c], x) => {
			if (x) R.text(" ", C.dim);
			R.text(`${nm} ${pc(v)}`, c);
		});
		R.text(` · near ${pc(sh[1])} · sinks ${pc(sh[0])}`, C.faint);
		const q = D.CTX + i - 1;
		let c10 = 0, nc = 0;
		st.top.forEach((j, x) => {
			if (j >= 0 && D.TK[j] !== 0 && q - j >= 3 && nc < 10) (c10 += st.topW[x]), nc++;
		});
		const X = new Line().text("reads ~", C.dim).text(Number.isFinite(st.reads) ? num(st.reads) : "–", C.text).text(" tokens · top 10 hold ", C.dim).text(pc(c10), C.text);
		if (two) return [L.text("  ").add(X).fit(w), R.fit(w)];
		return [L.text("  ").add(R).text("  ").add(X).fit(w)];
	}
	/** A grid cell's numbers (its row's layers' mean): the tally on its tokens (the template's left out), this token's
	 * weight there, its regions and text. */
	private cellNums(hv: Extract<Hover, { t: "g" }>) {
		const { L0, L1, a, e } = hv, M = this.M, D = this.D, regs = new Map<string, Rgb>(), n = L1 - L0;
		let tal = 0, now = 0, txt = "";
		for (let j = a; j < e; j++) {
			txt += this.show_(j);
			if (!D.TK[j]) continue;
			for (let L = L0; L < L1; L++) tal += (M.perL[L].get(j) ?? 0) / Q;
			const l = D.SEGS[D.TSEG[j]].l!;
			if (!regs.has(l)) regs.set(l, KC[D.TK[j]]);
		}
		for (let L = L0; L < L1; L++) this.picksOf(M.cur, L, M.K, (j, v) => j >= a && j < e && (now += v));
		return { name: this.rowName(hv.row), tal: tal / n, now: now / n, regs, txt };
	}
	/** The hovered cell: its layers, tokens and regions, the tally there, this token's weight there, the text. */
	private hoverLine(w: number): Line {
		const hv = this.hv as Extract<Hover, { t: "g" }>, c = this.cellNums(hv);
		const R = new Line().text(c.name, HOVC, true).text(` · tokens ${num(hv.a)}–${num(hv.e - 1)}`, C.dim);
		if (!c.regs.size) R.text(" template", KC[0]);
		for (const [l, col] of c.regs) R.text(" " + l, col);
		return R.text(" · tally ", C.dim).text(c.tal.toFixed(2), C.text).text(" · this token ", C.dim).text(pc(c.now), C.text).text(`  "${c.txt.trim()}"`, C.dim).fit(w);
	}
	/** Every layer over the whole context (several a row past gridRows: their most): ▀ the tally at the layer, ▄ this
	 * token's top K at it; right, the picks' median distance. The cells after the token in focus a fainter track; the one
	 * hovered and the line over them its; the source hovered's cells pink underneath. Each cell tagged g:row:b. Only the
	 * sources a layer counted are binned (the tally is sparse). */
	layerLines(w: number): Line[] {
		const M = this.M, D = this.D, LW = LAYW, RW = LAYW, nb = this.nb, per = this.per, out: Line[] = [], hv = this.hv, known = Math.min(M.known, D.NTOK);
		const rowsOf = this.lpr > 1 ? ` · ${this.lpr} layers a row` : "";
		const head = new Line().text("layers", C.accent, true).text(`  ${per} token${per > 1 ? "s" : ""} a cell${rowsOf} · ▀ tally at the layer · ▄ this token's top K · its median distance`, C.dim);
		const short = new Line().text("layers", C.accent, true).text(`  ${per} tok a cell${rowsOf} · ▀ tally · ▄ this token · distance`, C.dim);
		out.push(hv?.t === "g" ? this.hoverLine(w) : (head.w + 15 <= w ? head.text(" · hover a cell", C.dim) : head.w <= w ? head : short).fit(w));
		const src = hv?.t === "s" ? Math.floor(hv.j / per) : -1, kind0 = new Uint8Array(nb);
		for (let b = 0; b < nb; b++) kind0[b] = D.TK[Math.min(D.NTOK - 1, b * per)];
		// Each layer's cells (Tally.bins): binned again from its sources only where the cells or the kinds changed, or a
		// token was taken away.
		const len = binLen(D.NTOK);
		let B = M.T.bins;
		if (!B || B.per !== per || B.len !== len || B.kinds !== D.kinds) {
			const n = Math.ceil(len / per) + 1;
			B = { per, len, kinds: D.kinds, v: M.perL.map(() => new Float64Array(n)), k: M.perL.map(() => new Uint8Array(n)) };
			M.perL.forEach((m, L) => {
				const v = B!.v[L], k = B!.k[L];
				for (const [j, t] of m) {
					if (j >= known || !(t > 0) || D.TK[j] === 0) continue;
					const b = Math.floor(j / per);
					if (t > v[b]) (v[b] = t), (k[b] = D.TK[j]);
				}
			});
			M.T.bins = B;
		}
		for (let row = 0; row < this.rows; row++) {
			const [L0, L1] = this.rowLayers(row), sel = M.Ls.some((L) => L >= L0 && L < L1), mine = this.layer >= L0 && this.layer < L1;
			const v = new Float64Array(nb), kind = kind0.slice(), pick = new Uint8Array(nb), ds: number[] = [];
			let mx = 0;
			for (let L = L0; L < L1; L++) {
				const bv = B.v[L], bk = B.k[L];
				for (let b = 0; b < nb; b++) if (bv[b] > v[b]) (v[b] = bv[b]), (kind[b] = bk[b]);
				for (const j of M.curL[L]) pick[Math.floor(j / per)] = 1;
				if (Number.isFinite(M.reach[L])) ds.push(M.reach[L]);
			}
			for (let b = 0; b < nb; b++) if (v[b] > mx) mx = v[b];
			const R = T(this.rowName(row).padEnd(LW), sel ? (mine ? C.accent : C.text) : C.faint, mine);
			for (let b = 0; b < nb; b++) {
				const a = b * per, tag = `g:${row}:${b}`;
				if (hv?.t === "g" && hv.row === row && hv.b === b) R.light(HOVC, HOVC, tag);
				else if (a >= D.NTOK) R.text(" ");
				else if (a >= M.known) R.light(AFTER, b === src ? HOVC : AFTER, tag);
				else R.light(v[b] > 0 ? rampAt(HEAT[kind[b]], Math.pow(v[b] / mx, 0.6) * (sel ? 1 : 0.55)) : UNLIT, b === src ? HOVC : pick[b] ? (sel ? WHITE : C.dim) : UNLIT, tag);
			}
			ds.sort((a, b) => a - b);
			R.text((ds.length ? num(ds[ds.length >> 1]) : "–").padStart(RW - 1) + " ", sel ? C.text : C.faint);
			out.push(R.fit(w));
		}
		// Where each region sits on that axis, its label where it fits.
		const ax = T(" ".repeat(LW)), lab = new Array(nb).fill(" ");
		for (let b = 0; b < nb; b++) {
			if (b * per >= D.NTOK) ax.text(" ");
			else ax.light(mix(UNLIT, KC[kind0[b]], 0.6), null);
		}
		// Labels go left to right: a region starting in a cell a label already took (or the one after it) is passed over
		// at once (a prompt can have many regions).
		let free = 0;
		for (const g of D.SEGS) if (g.l) {
			const b = Math.floor(g.t0 / per), n = g.l.length;
			if (b < free || b + n > nb) continue;
			if (lab.slice(Math.max(0, b - 1), b + n + 1).every((c) => c === " ")) [...g.l].forEach((ch, x) => (lab[b + x] = ch)), (free = b + n + 1);
		}
		out.push(ax.fit(w), T(" ".repeat(LW)).text(lab.join(""), C.dim).fit(w));
		return out;
	}
	/** The reads of the last tokens, a column each (tagged as its token, r:j:a), stacked by where they land (sinks left out:
	 * their share is in the now line). */
	timeLines(w: number, h: number): Line[] {
		const ORDER = [1, ...REGS.map(([k]) => k).reverse()];   // bottom to top: near, reply, think, tool, user, sys
		const LW = 6, n = this.M.n, from = Math.max(0, n - (w - LW - 1)), H2 = h * 2, colLights: (Rgb | null)[][] = [];
		for (let i = from; i < n; i++) {
			const s = this.shares(i), lights = new Array<Rgb | null>(H2).fill(null);
			if (s) {
				const rest = 1 - s[0] || 1;
				let acc = 0, k = 0;
				const cum = ORDER.map((x) => (acc += s[x] / rest));
				for (let y = 0; y < H2; y++) {
					const v = (y + 0.5) / H2;
					while (k < ORDER.length - 1 && v > cum[k]) k++;
					lights[y] = SHC[ORDER[k]];
				}
			}
			colLights.push(lights);
		}
		const out: Line[] = [], CTX = this.D.CTX;
		for (let r = 0; r < h; r++) {
			const L = T((r === 0 ? "100%" : r === h - 1 ? "reads" : "").padStart(LW - 1) + " ", C.dim);
			colLights.forEach((lights, x) => L.light(lights[(h - 1 - r) * 2 + 1] ?? UNLIT, lights[(h - 1 - r) * 2] ?? UNLIT, `r:${CTX + from + x}:a`));
			out.push(L);
		}
		const ax = T(" ".repeat(LW)), lab = `← ${colLights.length} tokens`;
		ax.text(lab.padEnd(Math.max(lab.length, colLights.length - 1)), C.dim).text("▲", WHITE);
		out.push(ax);
		return out.map((l) => l.fit(w));
	}
	legendLine(w: number): Line {
		const small = w < 60, L = T("".padEnd(small ? 0 : 6));
		[...REGS, [1, small ? "near" : "near ≤3 back"] as const].forEach(([k, nm]) =>
			L.text("▄", SHC[k]).text(small ? `${nm} ` : ` ${nm}  `, C.dim));
		return L.fit(w);
	}
	asideLine(w: number): Line {
		const M = this.M, L = new Line().text(this.S.sinks ? "sinks ranked" : "set aside", C.dim);
		if (!M.all) return L.fit(w);
		L.text(` · sinks ${pc(M.aSink / M.all)}`, KC[0]).text(` · near ${pc(M.aNear / M.all)}`, NEARC.map((x) => x + 40) as Rgb);
		const top = this.D.sinks.filter((j) => M.at(j) > 0).sort((a, b) => M.at(b) - M.at(a));
		L.text(" of weight · ", C.dim);
		top.slice(0, 3).forEach((j, x) => L.text(`${x ? ", " : ""}${this.show_(j)} in ${pc(Math.min(1, M.at(j) / Q / (M.counted * M.Ls.length)))}`, C.dim));
		return L.fit(w);
	}
	/** The right half's top: the head, the token in focus, the layers, the reads of the last tokens, what was set aside. */
	attnTop(w: number): Line[] {
		const read = new Line().text("reading from", C.accent, true), long = "  each column a reply token, its weight by where it lands, template left out";
		read.text(read.w + long.length <= w ? long : "  template left out", C.dim);
		return [this.panelHead(w), ...this.nowLines(w), ...this.layerLines(w), read.fit(w), ...this.timeLines(w, TLH), this.legendLine(w), this.asideLine(w)];
	}

	// -- TALLY ------------------------------------------------------------------------------------------------------

	/** A fixed-width excerpt (a tally row's): the source, the words either side from its own region up to the token in
	 * focus (nothing written after it), cut at word boundaries to fill sw columns exactly; newlines a faint ↵. The left
	 * side fixed first, so the source keeps its column; a region the token in focus is still in (one that grows while
	 * following) pads on the right, one that ended before it gives the left the room its text leaves. */
	private snipParts(j: number, sw: number): Snip {
		const D = this.D, g = D.SEGS[D.TSEG[j]], cut = D.CTX + this.M.cur + 1, open = g.t1 >= cut, e = Math.min(g.t1, cut, D.NTOK);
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
	tallyTitle(w: number): Line {
		const faint = this.S.win && !this.M.win;   // the window not shorter than the reply so far: the whole reply
		return title("TALLY", w, T(winName(this.S.win), faint ? C.faint : C.text).text(` · top-${this.M.K} · ${this.layerName()}`, C.faint));
	}
	/** The tally, a row each in the held order: ● read by the token in focus, its rank (the top 5 marked), its share (a
	 * bar and %), its excerpt, the source amber by its share (from the last shown's to the first's); tagged s:j:t. */
	tallyLines(w: number, h: number): Line[] {
		const M = this.M, rows = M.list.slice(0, Math.max(0, h));
		this.show = rows.length;
		if (!rows.length) return pad([T("  nothing yet", C.faint)], h, w);
		let max = 0, min = Infinity;
		for (const r of rows) (max = Math.max(max, r.v)), (min = Math.min(min, r.v));
		if (rows.length < 2) min = 0;
		const H = this.marks(), quiet = H && (H.w || H.n), tsum = M.tsum || 1, out: Line[] = [];
		for (const r of rows) {
			const j = r.j, tag = `s:${j}:t`, s = this.nowS(j), on = H?.has(j), a = litA((r.v - min) / Math.max(1e-12, max - min));
			const L = new Line().text(s ? "●" : " ", nowC(s), false, undefined, tag).text(String(r.rank).padStart(3) + " ", r.rank <= 5 ? C.accent : C.faint, r.rank <= 5, undefined, tag)
				.text(hbar(r.v, max, 6), litBg(a), false, UNLIT, tag).text(pc1(r.v / tsum).padStart(6) + "  ", C.text, false, undefined, tag);
			let bg = litBg(a), fg = litFg(a), bold = r.rank <= 5;
			if (on && H!.w) {
				const v = H!.w(j);
				(bg = mix(C.bg, HOVC, 0.3 + 0.7 * v)), (fg = v >= 0.5 ? C.bg : WHITE);
			} else if (on) (bg = HOVC), (fg = C.bg), (bold = true);
			this.snipDraw(L, this.snipParts(j, w - L.w), bg, fg, bold, tag, on ? C.text : CTXK[this.vk(j)]);
			if (quiet && !on) L.fade(0.55);
			out.push(L.fit(w));
		}
		return pad(out, h, w);
	}

	// -- REPLY ------------------------------------------------------------------------------------------------------

	/** Token j in running text: as shown (disp), nothing but newlines one ↵. */
	private rowText = (j: number) => (this.D.FL[j] & 2 ? "↵" : this.D.DS[j]);
	/** The reply's rows wrapped at tw, kept and extended as tokens come (a word cut at the edge goes down whole, if short). */
	private stripRows(tw: number) {
		const D = this.D;
		let P = D.strip;
		if (!P || P.tw !== tw || P.upto > D.NTOK) P = D.strip = { tw, upto: D.CTX, rows: [{ j0: D.CTX, cells: [], w: 0 }] };
		const rows = P.rows;
		for (let j = P.upto; j < D.NTOK; j++) {
			let row = rows[rows.length - 1];
			const s = D.TS[j];
			let str = this.rowText(j);
			if (row.w === 0) str = str.replace(/^ /, "");
			if (row.w && row.w + cols(str) > tw) {
				let k = row.cells.length;
				if (!/^\s/.test(str)) while (k > 1 && !/^\s/.test(D.TS[row.cells[k - 1].j])) k--;
				const mv = k > 1 && !/^\s/.test(str) ? row.cells.splice(k - 1) : [], mw = mv.reduce((a, c) => a + cols(c.s), 0);
				if (mw > 24) row.cells.push(...mv.splice(0));
				else row.w -= mw;
				row = { j0: mv.length ? mv[0].j : j, cells: mv.map((c, x) => (x ? c : { ...c, s: c.s.replace(/^ /, "") })), w: 0 };
				rows.push(row);
				row.w = row.cells.reduce((a, c) => a + cols(c.s), 0);
				if (!row.w) str = str.replace(/^ /, "");
			}
			row.cells.push({ j, s: str });
			row.w += cols(str);
			if (s.includes("\n")) rows.push({ j0: j + 1, cells: [], w: 0 });
		}
		P.upto = D.NTOK;
		return rows;
	}
	/** The reply as text, h rows: the token in focus amber, the reply after it faint; following, the newest at the foot;
	 * stepped, the view kept, moving a row at a time to keep the token in view. Tokens tagged r:j; the tally's sources
	 * underlined; those this token read lit (no hover), the source hovered's readers pink by weight. */
	stripLines(w: number, h: number): Line[] {
		const D = this.D, M = this.M, LW = 6, rows = this.stripRows(w - LW), curTok = D.CTX + M.cur, hv = this.hv;
		const nr = rows.length > 1 && !rows[rows.length - 1].cells.length ? rows.length - 1 : rows.length;
		let lo = 0, hi = nr - 1;
		while (lo < hi) {
			const m = (lo + hi + 1) >> 1;
			if (rows[m].j0 <= curTok) lo = m;
			else hi = m - 1;
		}
		const cr = lo;
		let top = this.S.top ?? -1;
		if (!this.held) top = cr - h + 1;
		else if (top < 0) top = cr - Math.floor((h * 2) / 3);
		if (cr < top) top = cr;
		if (cr > top + h - 1) top = cr - h + 1;
		top = Math.max(0, Math.min(top, nr - 1));
		this.S.top = top;
		const H = this.marks(), rdr = hv?.t === "s" ? this.readers(hv.j) : undefined, out: Line[] = [];
		for (let x = top; x < Math.min(nr, top + h); x++) {
			const r = rows[x], first = r.cells.find((c) => D.TK[c.j] !== 0) ?? r.cells[0];
			const segStart = r.cells.some((c) => D.SEGS[D.TSEG[c.j]].t0 === c.j && D.SEGS[D.TSEG[c.j]].l);
			const lab = first ? D.SEGS[D.TSEG[first.j]].l ?? "tmpl" : "";
			const L = T((x === top || segStart ? lab : "").padEnd(LW), first ? (segStart ? this.regC(first.j) : mix(this.regC(first.j), C.bg, 0.4)) : C.dim);
			for (const { j, s } of r.cells) {
				const n = this.nowS(j), after = j > curTok, rk = M.rankOf.get(j), mem = !!rk && rk.rank <= this.show && !after, tag = `r:${j}`;
				let fg: Rgb = D.TK[j] === 0 ? C.faint : this.regC(j), bg: Col, bold = false;
				const rv = rdr && j - D.CTX < rdr.ws.length ? rdr.ws[j - D.CTX] : 0;
				if (hv?.t === "r" && hv.j === j) (bg = HOVC), (fg = C.bg), (bold = true);
				else if (j === curTok) (bg = C.accent), (fg = C.bg), (bold = true);
				else if (rv > 0) {
					const v = rv / rdr!.mx;
					(bg = mix(C.bg, HOVC, 0.25 + 0.6 * v)), (fg = v > 0.5 ? C.bg : WHITE);
				} else if (this.inHover(j)) (bg = HOVC), (fg = C.bg);
				else if (after) fg = mix(fg, C.bg, 0.6);
				else if (n > 0 && !H) (bg = nowBg(n)), (fg = n >= 0.5 ? C.bg : WHITE);
				L.text(s, fg, bold, bg, tag, mem);
			}
			out.push(L.fit(w));
		}
		return pad(out, h, w);
	}
	stripTitle(w: number): Line {
		return title("REPLY", w);
	}

	// -- CONTEXT: the token in focus's view ---------------------------------------------------------------------------

	/** Token x as the view shows it: specials by name, newlines gone, tabs a space; its width. */
	private vt = (x: number) => (this.D.FL[x] & 1 ? this.D.DS[x].replace(/↵/g, "") : this.D.DS[x]);
	private vw = (x: number) => (this.D.FL[x] & 1 ? cols(this.vt(x)) : this.D.DW[x]);
	/** Line l's first word's token; the token after its last word's. */
	private LF(l: number) {
		const { t0, t1 } = this.D.LINES[l];
		for (let x = t0; x < t1; x++) if (this.vt(x).trim()) return x;
		return t1;
	}
	private LE(l: number) {
		const { t0, t1 } = this.D.LINES[l];
		for (let x = t1 - 1; x >= t0; x--) if (this.vt(x).trim()) return x + 1;
		return t0;
	}
	/** Token j starts a word. */
	private wstart(j: number) {
		const TS = this.D.TS;
		return j === this.D.LINES[this.D.LN[j]].t0 || /^\s/.test(TS[j]) || /\s$/.test(TS[j - 1]) || SPECIAL[TS[j]] !== undefined || SPECIAL[TS[j - 1]] !== undefined;
	}
	/** The tokens around source j: whole words, SIDE characters either side, inside its line and before `lim`. */
	private winOf(j: number, lim: number): [number, number] {
		const ln = this.D.LINES[this.D.LN[j]], lo = ln.t0, hi = Math.min(ln.t1, lim);
		let a = j;
		while (a > lo && !this.wstart(a)) a--;
		for (let c = 0; a > lo && c < SIDE;) {
			a--;
			c += this.vw(a);
			while (a > lo && !this.wstart(a)) a--, (c += this.vw(a));
		}
		let e = j + 1;
		while (e < hi && !this.wstart(e)) e++;
		for (let c = 0; e < hi && c < SIDE;) {
			c += this.vw(e);
			e++;
			while (e < hi && !this.wstart(e)) e++;
		}
		return [a, Math.max(e, j + 1)];
	}
	/** A source as the view shows it: ↵ a newline, ␣ a space. */
	private srcText = (j: number) => {
		const s = this.vt(j);
		return s.trim() ? s : this.D.TS[j].includes("\n") ? "↵" : "␣";
	};
	/** A row's cells into lines of tw, broken before a word where it can. */
	private wrapCells(cells: Cell[], tw: number): Cell[][] {
		const out: Cell[][] = [], brk = (c: Cell) => c.t === 0 || /^\s/.test(c.s);
		let cur: Cell[] = [], cw = 0;
		for (const c of cells) {
			const n = cols(c.s);
			if (cw + n > tw && cur.length) {
				let k = cur.length;
				if (!brk(c) || c.end) for (let x = cur.length - 1; x > 0; x--) if (brk(cur[x])) {   // a closing … takes the last word
					k = x;
					break;
				}
				out.push(cur.slice(0, k));
				cur = cur.slice(k);
				cw = cur.reduce((s, c2) => s + cols(c2.s), 0);
			}
			cur.push(c);
			cw += n;
		}
		if (cur.length) out.push(cur);
		return out.map((ln, x) => (x && ln.length ? [{ ...ln[0], s: ln[0].s.replace(/^\s+/, "") }, ...ln.slice(1)] : ln));
	}
	/** The snippets of `wins` (in context order) and the rows they draw, tw wide: windows that overlap or touch merged, the
	 * rest cut "…"; a row a line of the original, its kind where it changes, ⋯ where lines were skipped. */
	private ctxBuild(wins: Win[], tw: number) {
		const D = this.D, snips: { a: number; e: number; l: number; src: Win[] }[] = [];
		for (const W of wins) {
			const s = snips[snips.length - 1];
			let gap = Infinity;
			if (s && s.l === W.l) {
				gap = 0;
				for (let x = s.e; x < W.a && gap <= MERGE; x++) gap += this.vw(x);
			}
			if (gap <= MERGE) (s.e = Math.max(s.e, W.e)), s.src.push(W);
			else snips.push({ a: W.a, e: W.e, l: W.l, src: [W] });
		}
		const lines: VLine[] = [], rows: View["rows"] = [];
		let prevL = -1, prevKd = -1;
		for (let x = 0; x < snips.length;) {
			const l = snips[x].l;
			let y = x;
			while (y < snips.length && snips[y].l === l) y++;
			const cells: Cell[] = [];
			let atStart = true;
			const sep = (s: string) => {
				const p = cells[cells.length - 1];
				if (p && p.t !== 0) p.s = p.s.replace(/\s+$/, "");
				cells.push({ s, t: 0, j: -1, own: -1 });
				atStart = true;
			};
			const tok = (s: string, t: 1 | 2, j: number, own: number) => {
				if (atStart) s = s.replace(/^\s+/, "");
				if (!s) return;
				atStart = false;
				cells.push({ s, t, j, own });
			};
			if (snips[x].a > this.LF(l)) sep("… ");
			for (let k = x; k < y; k++) {
				const sn = snips[k], srcs = new Set(sn.src.map((W) => W.j));
				if (k > x) sep(" … ");
				for (let t = sn.a; t < sn.e; t++) {
					let own = -1, best = Infinity, near = Infinity;   // the source whose window holds it (the heaviest), else the nearest
					for (const W of sn.src) if (t >= W.a && t < W.e && W.r < best) (best = W.r), (own = W.j);
					if (own < 0) for (const W of sn.src) if (Math.abs(W.j - t) < near) (near = Math.abs(W.j - t)), (own = W.j);
					if (srcs.has(t)) {
						const raw = this.srcText(t), lead = /^\s*/.exec(raw)![0], body = raw.slice(lead.length), tail = /\s*$/.exec(body)![0];
						if (lead) tok(lead, 1, t, t);
						tok(body.slice(0, body.length - tail.length), 2, t, t);
						if (tail) tok(tail, 1, t, t);
					} else tok(this.vt(t), 1, t, own);
				}
			}
			if (snips[y - 1].e < this.LE(l)) sep(" …"), (cells[cells.length - 1].end = true);
			const kd = vkOf(D, D.LINES[l].t0);
			let lab = kd !== prevKd ? VKN[kd] : "";
			if (!lab) for (let z = prevL + 1; z < l; z++) if (this.LE(z) > this.LF(z)) {
				lab = "⋯";
				break;
			}
			const row = { l, lines: this.wrapCells(cells, tw).map((cs, z) => ({ lab: z ? "" : lab, cells: cs, l })) };
			rows.push(row);
			lines.push(...row.lines);
			prevL = l;
			prevKd = kd;
			x = y;
		}
		return { snips: snips.map((s) => ({ a: s.a, e: s.e })), lines, rows };
	}
	/** Where the rows go (o): placed, each at its place in the context so far (its line's start over the tokens known,
	 * down the panel), pushed down then up only where rows would overlap; or packed, one under the other. */
	private place(rows: View["rows"], h: number, lim: number) {
		const y: number[] = [];
		let end = 0;
		rows.forEach((r, k) => {
			y[k] = Math.max(end, this.S.packed ? 0 : Math.floor((this.D.LINES[r.l].t0 / lim) * h));
			end = y[k] + r.lines.length;
		});
		for (let k = rows.length - 1, top = h; k >= 0; k--) top = y[k] = Math.min(y[k], top - rows[k].lines.length);
		const view = new Array<VLine | null>(h).fill(null);
		rows.forEach((r, k) => r.lines.forEach((ln, z) => (view[y[k] + z] = ln)));
		return view;
	}
	/** Reply token i's view, w by h: as many of its heaviest sources as fit (by rank, no threshold). Kept per token. */
	view(i: number, w: number, h: number): View {
		const D = this.D, key = `${i}/${w}/${h}/${this.layer}/${!!this.S.packed}/${D.kinds}`, cache = (D.ctx ??= new Map());
		let V = cache.get(key);
		if (V) return V;
		const m = this.readsWide(i), src = [...m].sort((a, b) => b[1] - a[1] || a[0] - b[0]), lim = D.CTX + i, tw = w - GW;
		const wins = src.map(([j], r) => {
			const [a, e] = this.winOf(j, lim);
			return { j, r, a, e, l: D.LN[j] };
		});
		const build = (N: number) => this.ctxBuild(wins.filter((W) => W.r < N).sort((x, y) => x.a - y.a || x.e - y.e), tw);
		// The most that fit (more sources never draw fewer lines: a binary search).
		let lo = 0, hi = src.length;
		while (lo < hi) {
			const mid = (lo + hi + 1) >> 1;
			if (build(mid).lines.length <= h) lo = mid;
			else hi = mid - 1;
		}
		const R = build(lo);
		V = { N: lo, tot: src.length, m, mx: src.length ? src[0][1] : 1, rank: new Map(src.map(([j], r) => [j, r])), snips: R.snips, rows: R.rows, view: this.place(R.rows, h, lim) };
		if (cache.size >= 16) cache.delete(cache.keys().next().value!);
		cache.set(key, V);
		return V;
	}
	/** The context as the token in focus reads it: each source lit amber by its weight (sqrt, six steps), its top 5 bold,
	 * the words around it quiet by kind; the source hovered and a cell's tokens pink. Cells tagged s:<their source>. */
	ctxLines(w: number, h: number): Line[] {
		const M = this.M, hv = this.hv;
		if (!this.D.steps[M.cur]) return pad([T("".padEnd(GW)).text("no attention for this token", C.faint)], h, w);
		const V = this.view(M.cur, w, h), pink = (j: number) => (hv?.t === "s" && hv.j === j) || this.inHover(j);
		return V.view.map((ln) => {
			if (!ln) return blank().fit(w);
			const L = T(ln.lab.padEnd(GW), ln.lab === "⋯" ? C.faint : VKC[VKN.indexOf(ln.lab)] ?? C.dim);
			for (const c of ln.cells) {
				const tag = `s:${c.own}`;
				if (c.t === 0) L.text(c.s, C.faint);
				else if (pink(c.j) && (c.t === 2 || c.s.trim())) L.text(c.s, C.bg, true, HOVC, tag);
				else if (c.t === 2) {
					const a = litA(Math.sqrt(V.m.get(c.j)! / V.mx));
					L.text(c.s, litFg(a), V.rank.get(c.j)! < 5, litBg(a), tag);
				} else L.text(c.s, CTXK[this.vk(c.j)], false, undefined, tag);
			}
			return L.fit(w);
		});
	}
	ctxTitle(w: number, h: number): Line {
		const M = this.M, R = T("read by ", C.dim).text(` ${this.show_(this.D.CTX + M.cur).trim() || "␣"} `, C.bg, true, C.accent);
		if (this.D.steps[M.cur]) {
			const V = this.view(M.cur, w, h);
			R.text(V.N < V.tot ? `  ${V.N} of ${V.tot} sources  ` : `  ${V.N} sources  `, C.faint);
		}
		return title("CONTEXT", w, R.text(" less ", litFg(litA(0)), false, litBg(litA(0))).text(" more ", litFg(1), true, litBg(1)));
	}

	// -- the card: where in the whole context (▼), the passage with the hovered pink, the numbers -----------------------

	/** The whole context in a row, the prompt grey, the reply amber; ▼ the tokens marked, ┃ the token in focus. */
	private mapRows(iw: number, marks: Iterable<number>): Line[] {
		const D = this.D, NT = D.NTOK, per = NT / iw, mk = new Uint8Array(iw), here = Math.floor((D.CTX + this.M.cur) / per), top = new Line(), lab = new Array(iw).fill(" ");
		for (const j of marks) mk[Math.min(iw - 1, Math.floor(j / per))] = 1;
		for (let b = 0; b < iw; b++) {
			if (mk[b]) top.text("▼", C.bg, true, HOVC);
			else top.text(b === here ? "┃" : " ", C.accent, true, mix(C.bg, Math.floor(b * per) >= D.CTX ? C.accent : C.dim, 0.3));
		}
		for (const [s, j] of [["prompt", 0], ["reply", D.CTX]] as const) {
			const b = Math.floor(j / per);
			if (b + s.length <= iw) [...s].forEach((ch, x) => (lab[b + x] = ch));
		}
		return [top, T(lab.join(""), C.faint)];
	}
	/** The text around tokens a..e-1, h rows: a few lines either side, wrapped; the marked pink, the token in focus amber,
	 * what it read white by weight, the reply after it faint. */
	private passageRows(iw: number, h: number, a: number, e: number, has: (j: number) => boolean): Line[] {
		const D = this.D, TS = D.TS, curTok = D.CTX + this.M.cur, nb = Math.ceil(h / 2) + 1, na = h + 1;
		let s = a, nl = 0;
		while (s > 0 && a - s < 400) {
			if (TS[s - 1].includes("\n") && ++nl > nb) break;
			s--;
		}
		let t = e, nl2 = 0;
		while (t < D.NTOK && t - e < 400) {
			t++;
			if (TS[t - 1].includes("\n") && ++nl2 >= na) break;
		}
		const rows: { cells: { j: number; s: string }[]; w: number }[] = [{ cells: [], w: 0 }];
		for (let j = s; j < t; j++) {
			let row = rows[rows.length - 1];
			const str0 = TS[j];
			let str = this.rowText(j);
			if (row.w === 0) str = str.replace(/^ /, "");
			if (row.w && row.w + cols(str) > iw) rows.push((row = { cells: [], w: 0 })), (str = str.replace(/^ /, ""));
			row.cells.push({ j, s: str });
			row.w += cols(str);
			if (str0.includes("\n") && j + 1 < t) rows.push({ cells: [], w: 0 });
		}
		const hit = rows.map((r) => r.cells.some((c) => c.j >= a && c.j < e)), ta = hit.indexOf(true), te = hit.lastIndexOf(true), span = te - ta + 1;
		const start = span >= h ? ta : Math.max(0, Math.min(rows.length - h, ta - Math.floor((h - span) / 2)));
		const out: Line[] = [];
		for (let x = start; x < Math.min(rows.length, start + h); x++) {
			const L = new Line();
			for (const { j, s: str } of rows[x].cells) {
				const n = this.nowS(j);
				if (has(j)) L.text(str, C.bg, true, HOVC);
				else if (j === curTok) L.text(str, C.bg, true, C.accent);
				else if (n > 0) L.text(str, C.bg, false, snipNow(n));
				else L.text(str, str === "↵" || D.TK[j] === 0 || j > curTok ? C.faint : j >= D.CTX ? this.regC(j) : C.text);
			}
			out.push(L);
		}
		return out;
	}
	/** When the reply read source j: each reply token's weight on it over the window, a spark a column; the most and the first. */
	private readRows(iw: number, j: number): Line[] {
		const M = this.M, D = this.D, R = this.readers(j), n = M.n, lab = "read ", per = Math.max(1, Math.ceil(n / (iw - lab.length))), L = T(lab, C.dim);
		for (let b = Math.floor(M.from / per); b * per < n; b++) {
			let v = 0;
			for (let i = Math.max(M.from, b * per); i < Math.min(n, (b + 1) * per); i++) v = Math.max(v, R.ws[i]);
			L.text(v ? SPARK[Math.max(1, Math.ceil((v / R.mx) * 8))] : "·", v ? this.regC(D.CTX + b * per) : C.rule);
		}
		const F = new Line();
		if (R.im < 0) F.text("in no top K", C.faint);
		else F.text("most by ", C.dim).text(`${this.no(R.im)} ${this.tokName(D.CTX + R.im)}`, REPLYC).text(` ${pc1(R.mx)}`, C.text).text(` · first by ${this.no(R.first)}`, C.dim);
		return [L, F];
	}
	private boxed(w: number, h: number, head: Line, body: Line[]): Line[] {
		const iw = w - 4, out: Line[] = [], t = new Line().text("┌─ ", HOVC).add(head.fit(Math.min(head.w, w - 6))).text(" ");
		out.push(t.text("─".repeat(Math.max(0, w - 1 - t.w)), HOVC).text("┐", HOVC));
		for (let x = 0; x < h - 2; x++) out.push(new Line().text("│ ", HOVC).add((body[x] ?? blank()).fit(iw)).text(" │", HOVC));
		out.push(T("└" + "─".repeat(w - 2) + "┘", HOVC));
		return out.map((l) => l.fit(w).tagAll("k"));
	}
	/** The card for what the mouse is over, w by h (tagged k: over it, the hover stays): a source's tally numbers, this
	 * token's weight on it and who read it; a reply token's sources; a grid cell's tokens. */
	cardLines(w: number, h: number): Line[] | undefined {
		const hv = this.hv, M = this.M, D = this.D, iw = w - 4, inner = h - 2;
		if (!hv || h < 6 || w < 20) return undefined;
		if (hv.t === "s") {
			const j = hv.j, r = M.rankOf.get(j), H = new Line(), now = this.readsOf(M.cur).get(j);
			if (r) H.text(`#${r.rank} `, C.accent, true);
			H.text(this.tokName(j), WHITE, true);
			if (r) H.text(` · ${pct2(r.v / (M.tsum || 1))} of the tally · read by ${this.readers(j).n}`, C.text);
			if (now) H.text(` · now ${pct2(now)}`, C.text);
			H.text(j < D.CTX ? ` · prompt #${num(j)}` : ` · ${VKN[this.vk(j)]} ${this.no(j - D.CTX)}`, C.dim);
			const map = this.mapRows(iw, [j]), foot = this.readRows(iw, j);
			return this.boxed(w, h, H, [...map, ...this.passageRows(iw, inner - map.length - foot.length, j, j + 1, (x) => x === j), ...foot]);
		}
		if (hv.t === "r") {
			const j = hv.j, i = j - D.CTX, st = D.steps[i], m = this.readsOf(i);
			const H = new Line().text(`reply ${this.no(i)} `, C.accent, true).text(this.tokName(j), WHITE, true).text(` · ${D.SEGS[D.TSEG[j]].l ?? "tmpl"}`, C.dim);
			if (st && Number.isFinite(st.reads)) H.text(` · reads ~${num(st.reads)} tokens`, C.dim);
			const map = this.mapRows(iw, m.keys()), src = [...m].sort((a, b) => b[1] - a[1]), mx = src.length ? src[0][1] : 1, body = [...map];
			let c10 = 0;
			src.slice(0, 10).forEach(([, v]) => (c10 += v));
			for (const [s, v] of src.slice(0, Math.max(0, inner - map.length - 1))) {
				const rk = M.rankOf.get(s), L = new Line().text(pct2(v).padStart(6) + " ", C.text).text(hbar(v, mx, 6), C.accent).text((rk ? `#${rk.rank}` : "").padStart(5) + "  ", C.accent);
				body.push(this.snipDraw(L, this.snipParts(s, iw - L.w), HOVC, C.bg, true, undefined, CTXK[this.vk(s)]));
			}
			while (body.length < inner - 1) body.push(blank());
			body.push(st ? T(`top 10 hold ${pc(c10)} · ${src.filter(([s]) => M.rankOf.has(s)).length} of its ${src.length} sources in the tally`, C.dim) : T("no attention for this token", C.faint));
			return this.boxed(w, h, H, body);
		}
		const { a, e } = hv, c = this.cellNums(hv);
		const H = new Line().text(c.name, HOVC, true).text(` · tokens ${num(a)}–${num(e - 1)}`, C.dim).text(` · tally ${c.tal.toFixed(2)} · this token ${pc(c.now)}`, C.text);
		const ins = M.list.filter((r) => r.j >= a && r.j < e), F = new Line(), range = { *[Symbol.iterator]() { for (let j = a; j < e; j++) yield j; } };
		if (ins.length) F.text("in the tally: ", C.dim), ins.forEach((r, x) => F.text(`${x ? " · " : ""}#${r.rank} `, C.accent).text(this.tokName(r.j), WHITE));
		else F.text("none in the tally", C.faint);
		const map = this.mapRows(iw, range);
		return this.boxed(w, h, H, [...map, ...this.passageRows(iw, inner - map.length - 1, a, e, this.inHover), F]);
	}
}

/** The screen's middle for reply `r` at its token `cur` (its i less the reply's `from`), `w` by `h`, `held` where stepped:
 * from WIDE_W columns the left half (the reply over the context as the token reads it) beside the right (A3's attention
 * over the tally), else the right alone; each as lines of exactly their widths (left undefined where not drawn); the card
 * for what the mouse is over where it never covers it (the other half's foot; the right alone, above or below it); `tagAt` the
 * tag at a column and line of the middle (the right half from lw + 3). Undefined without attention to show (attnDoc). */
export function attnColumns(r: Reply | undefined, cur: number, S: AttnState, w: number, h: number, mode: "truecolor" | "256color", held = false):
	{ left?: string[]; right: string[]; lw: number; rw: number; tagAt: (x: number, y: number) => string | undefined } | undefined {
	const D = attnDoc(r);
	if (!D) return undefined;
	const wide = w >= WIDE_W, lw = wide ? Math.floor((w - 3) / 2) : 0, rw = wide ? w - 3 - lw : w;
	const X = new Screen(D, S, Math.max(0, Math.min(cur, D.NTOK - D.CTX - 1)), rw, h, held);
	const top = X.attnTop(rw);
	let right = pad([...top, X.tallyTitle(rw), ...X.tallyLines(rw, h - top.length - 1)], h, rw), left: Line[] | undefined;
	// The card never covers what it is for (the mouse would be over the card, and the hover stay): in the half the
	// hovered is not in (a tally row, the reading-from strip and the grid are the right's); the right alone, above or
	// below the lines the hovered is on, where there is more room.
	const R = Math.round(h * 0.3), hv = X.hv, inRight = hv?.t === "g" || !!(hv && hv.z);
	if (wide) {
		const ch = Math.max(0, h - (1 + R) - 2);
		left = pad([X.stripTitle(lw), ...X.stripLines(lw, R), blank(), X.ctxTitle(lw, ch), ...X.ctxLines(lw, ch)], h, lw);
		const cardH = Math.min(26, h - R - 2), card = X.cardLines(inRight ? lw : rw, cardH);
		if (card && inRight) left = [...left.slice(0, h - cardH), ...card];
		else if (card) right = [...right.slice(0, h - cardH), ...card];
	} else if (hv) {
		const ys = right.flatMap((l, y) => (l.tags().some(([, , t]) => t === S.hover) ? [y] : []));
		const above = ys.length ? ys[0] : 0, below = ys.length ? h - 1 - ys[ys.length - 1] : h;
		const cardH = Math.min(26, Math.max(above, below)), card = X.cardLines(rw, cardH), y0 = below >= above ? h - cardH : 0;
		if (card) right = [...right.slice(0, y0), ...card, ...right.slice(y0 + cardH)];
	}
	const L = left?.map((l) => l.tags()), Rt = right.map((l) => l.tags()), x0 = left ? lw + 3 : 0;
	const tagAt = (x: number, y: number) => {
		const runs = L && x < lw ? L[y] : x >= x0 ? Rt[y] : undefined, u = L && x < lw ? x : x - x0;
		return runs?.find(([a, b]) => u >= a && u < b)?.[2];
	};
	return { left: left?.map((l) => l.ansi(mode)), right: right.map((l) => l.ansi(mode)), lw, rw, tagAt };
}

/** What the screen counts for reply `r` at token `cur` (attnColumns): the tally, its rows, this token's picks; `fresh`:
 * counted from nothing (the screen's own tally and order are kept as the cursor and the reply move). */
export function attnModel(r: Reply | undefined, cur: number, S: AttnState, fresh = false) {
	const D = attnDoc(r);
	return D && new Screen(D, S, cur, 100, 60, false, fresh).M;
}

/** The context view of reply `r` at token `cur`, w by h (attnColumns' left half: its width): its sources (`N` of `tot`
 * drawn, `srcs`), snippets and where each line of the original goes (y, in n lines), with its text. */
export function attnView(r: Reply | undefined, cur: number, S: AttnState, w: number, h: number) {
	const D = attnDoc(r);
	if (!D) return undefined;
	const X = new Screen(D, S, cur, 100), V = X.view(cur, w, h), rows: { l: number; y: number; n: number; text: string }[] = [];
	V.view.forEach((ln, y) => {
		if (!ln) return;
		const text = ln.cells.map((c) => c.s).join(""), p = rows.find((x) => x.l === ln.l);
		if (p) (p.text += " " + text), p.n++;
		else rows.push({ l: ln.l, y, n: 1, text });
	});
	return { N: V.N, tot: V.tot, snips: V.snips, rows, srcs: [...V.rank].filter(([, k]) => k < V.N).map(([j]) => j) };
}

/** The screen's key line: k, l, w, a, o name what they switch to; `fg` draws each, faint (true) w's window where it is
 * not shorter than the `n` tokens so far (the whole reply). */
export function attnKeys(S: AttnState, layers: number[], held: boolean, n = Infinity, fg = (s: string, _faint: boolean) => s) {
	const w = nextWin(S.win), at = layerOf(S, layers.length);
	return ["v board", "←/→ token", held ? "f live" : "", `k top-${KS[(S.K + 1) % KS.length]}`,
		`l ${at < 0 ? `L${layers[0] ?? ""}` : at >= layers.length - 1 ? "all layers" : `L${layers[at + 1]}`}`,
		`w ${winName(w)}`, `a ${S.sinks ? "sinks aside" : "rank sinks"}`, `o ${S.packed ? "placed" : "packed"}`].filter(Boolean).map((s) => fg(s, w >= n && s[0] === "w")).join(fg(" · ", false));
}
