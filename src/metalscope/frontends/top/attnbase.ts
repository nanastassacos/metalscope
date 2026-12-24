/**
 * What both halves of the attention screen draw with (attention.ts, session.ts): its settings (AttnState) and the
 * passage pinned, the hover's and a lit source's colours, and a line of cells (Line).
 */

import { COLOURS as C, type Rgb, colourCode, textWidth } from "./draw.ts";
import { mix } from "./lights.ts";

/** The screen's settings (its keys): l one layer or all (-1), w a token's sources
 * only those within `win` tokens before it (0: all; w cycles WINS), a the template's tokens (sinks) among them; `hover`
 * the tag under the mouse in the last frame (attnColumns' tagAt); `pin` the panel kept on the token in focus (a click
 * pins it; hovering another leaves the panel; esc or a click on it again unpins), or on the prompt token at `at` (the
 * token in focus then: the session lights its reads); `sub` the sources' first row shown, `tally`
 * TOTALS' (the wheels'). The
 * session (session.ts): z `fold`ed to what the token reads, the messages `open` (by their first token), its first line
 * shown (`top`; `view` as drawn), that line while the wheel holds it (`scroll`: undefined, it follows the token), a place
 * on the right scrolled to (`peek`, the line; `went`, the place: once a place), a fold's heat cell
 * clicked (`jump`, its tag). `sel` a passage, context positions [anchor, end] (a drag in the session, shift+←/→ from
 * the token in focus): pinned as one token (passageRow); `see` a place the session scrolls to once (shift+←/→'s end).
 * The heads grid: `head` the head pinned (its tag h:L:h, a click), `cell` the band cell last hovered (its g: tag: the
 * grid's place while the mouse is on its way to it). `moving` the mouse going over the band, `still` the cell it last
 * rested on: the session, TOTALS and the grid follow that one (the band the hover). */
export interface AttnState {
	layer: number;
	win: number;
	sinks: boolean;
	hover?: string;
	pin?: boolean;
	at?: number;
	sub?: number;
	tally?: number;
	fold?: boolean;
	open?: Set<number>;
	top?: number;
	view?: number;
	peek?: number;
	went?: string;
	scroll?: number;
	jump?: string;
	sel?: [number, number];
	see?: number;
	head?: string;
	heads?: number;    // the heads grid's form (h): 0 folded, 1 compact, 2 full; undefined: as it fits
	follow?: boolean;  // the dock's cursor on the newest, nothing stepped to (picked)
	hdrawn?: number;   // the form last drawn (undefined: no grid)
	cell?: string;
	moving?: boolean;
	still?: string;
}
/** The passage `S.sel` in order, [first, last], within a Doc of `n` tokens; undefined without one. */
export const passageOf = (S: Pick<AttnState, "sel">, n = Infinity): [number, number] | undefined =>
	S.sel && [Math.max(0, Math.min(n - 1, ...S.sel)), Math.max(0, Math.min(n - 1, Math.max(...S.sel)))];
/** The hovered and its tokens (A3's). */
export const HOVC: Rgb = [255, 105, 180];
/** A token or passage picked: one pinned, a passage, or the cursor stepped off the newest (S.follow false or unset).
 * Nothing picked, the session is lit by the whole reply's reads (TOTALS'), else by the token's. */
export const picked = (S: Pick<AttnState, "follow" | "pin" | "sel">) => !S.follow || !!S.pin || !!S.sel;
/** A source lit amber in six steps, dimmest to brightest (`top` the brightest: the session's reads READ_TOP). */
const LITFG = mix(C.text, C.accent, 0.4);
export const litA = (f: number, top = 1) => 0.18 + ((top - 0.18) * Math.round(Math.max(0, Math.min(1, f)) * 6)) / 6;
/** The session's reads at most this amber: none solid (a read and the pink selection or hover never alike). */
export const READ_TOP = 0.75;
export const litBg = (a: number) => mix(C.bg, C.accent, a);
export const litFg = (a: number) => (a >= 0.66 ? C.bg : LITFG);

// -- a line of cells: text runs and lights (▀: upper light as fg, lower as bg), each maybe tagged for the mouse ----------

export type Col = Rgb | null | undefined;
type Ul = boolean | Rgb;
type Seg = { k: "t"; s: string; n: number; fg: Col; bold: boolean; bg: Col; tag?: string; ul?: Ul; it?: boolean } | { k: "l"; u: Col; lo: Col; n: number; tag?: string };
const same = (a: Col, b: Col) => a === b || (!!a && !!b && a[0] === b[0] && a[1] === b[1] && a[2] === b[2]);
/** The terminal draws an underline in its own colour (SGR 58): those known to, outside tmux, screen and zellij (tmux
 * passes it on in a form some terminals misread). Elsewhere an underline takes its text's colour. */
const tp = process.env.TERM_PROGRAM ?? "";
export const term = { ulc: !process.env.TMUX && !process.env.STY && !process.env.ZELLIJ && !/^screen/.test(process.env.TERM ?? "") && (/^(iTerm\.app|WezTerm|ghostty)$/.test(tp) || /kitty|ghostty/.test(process.env.TERM ?? "")) };
const sameUl = (a?: Ul, b?: Ul) => (typeof a === "object" || typeof b === "object" ? typeof a === typeof b && same(a as Rgb, b as Rgb) : !!a === !!b);
/** Columns `s` takes. */
export const cols = (s: string) => textWidth(s);

export class Line {
	seg: Seg[] = [];
	w = 0;
	/** A run of text; `ul` underlined (a colour: in it, where the terminal takes 24-bit colour and term.ulc; else the
	 * text's). */
	text(s: string, fg?: Col, bold = false, bg?: Col, tag?: string, ul: Ul = false, it = false): this {
		if (!s) return this;
		const n = cols(s), l = this.seg[this.seg.length - 1];
		if (l?.k === "t" && same(l.fg, fg) && l.bold === bold && same(l.bg, bg) && l.tag === tag && sameUl(l.ul, ul) && !!l.it === it) (l.s += s), (l.n += n);
		else this.seg.push({ k: "t", s, n, fg, bold, bg, tag, ul, it });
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
	/** Cut or padded (on `bg`) to exactly `w` columns. */
	fit(w: number, bg?: Col): this {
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
		if (this.w < w) this.text(" ".repeat(w - this.w), undefined, false, bg);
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
		// Text runs of one look drawn as one, whatever their tags (the session tags each token).
		const seg: Seg[] = [];
		for (const s of this.seg) {
			const l = seg[seg.length - 1];
			if (s.k === "t" && l?.k === "t" && same(l.fg, s.fg) && l.bold === s.bold && same(l.bg, s.bg) && sameUl(l.ul, s.ul) && !!l.it === !!s.it) seg[seg.length - 1] = { ...l, s: l.s + s.s };
			else seg.push(s);
		}
		return seg.map((s) => {
			if (s.k === "t") {
				const bd = s.bold ? `\x1b[1m${s.s}\x1b[22m` : s.s, t = s.it ? `\x1b[3m${bd}\x1b[23m` : bd;
				return (s.fg ? f(s.fg) : "") + (s.bg ? b(s.bg) : "") + (s.ul ? `\x1b[4m${typeof s.ul === "object" && mode === "truecolor" && term.ulc ? `\x1b[58:2::${s.ul.join(":")}m${t}\x1b[59m` : t}\x1b[24m` : t) + (s.bg ? "\x1b[49m" : "") + (s.fg ? "\x1b[39m" : "");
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
