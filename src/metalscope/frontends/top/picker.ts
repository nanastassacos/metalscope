/**
 * The session picker (top's o): the server's chats, one a session (GET /scope/api/sessions: web.py), in a box over the
 * screen: the live ones, then the saved, each its first message, client, when, turns, replies, tokens written, context
 * and model, the one shown marked.
 */

import { compositeTuiLine } from "@earendil-works/pi-tui";
import { type DockTheme, ansiInverse, cut, fit, kNum, lpadTo, padTo, tint } from "./draw.ts";

/** A session as /scope/api/sessions lists it (store.py sessions). */
export interface Session {
	id: string;              // its conversation
	client: string | null;
	title: string;
	first: number;           // its first and last replies' start, s
	last: number;
	turns: number;
	replies: number;
	written: number;
	context: number | null;
	model: string | null;
	live: boolean;
	trace: string | null;    // its newest reply the server can rebuild (none: not listed)
}

/** The picker: the sessions (undefined: asked for), the cursor, what went wrong or is under way. */
export interface Picker { list?: Session[]; at: number; note?: string }

/** The sessions the picker lists of the route's: those the server can open, the live first. */
export const listed = (all: Session[]) => {
	const ok = all.filter((s) => s.trace);
	return [...ok.filter((s) => s.live), ...ok.filter((s) => !s.live)];
};

/** Whether `s` is the session of reply `r` (its client, its conversation). */
export const isOf = (s: Session, r?: { client?: string; conversation?: string }) => !!r && s.id === r.conversation && (s.client ?? undefined) === r.client;

const two = (n: number) => String(n).padStart(2, "0");
const MONTHS = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split(" ");
/** When a session ran, local time: "Dec 5 23:16–23:42" (one time where it began and ended in the same minute). */
export function when(first: number, last: number): string {
	const a = new Date(first * 1000), b = new Date(last * 1000), hm = (d: Date) => `${two(d.getHours())}:${two(d.getMinutes())}`;
	return `${MONTHS[a.getMonth()]} ${a.getDate()} ${hm(a)}${hm(a) === hm(b) && a.getDate() === b.getDate() ? "" : `–${hm(b)}`}`;
}
/** A served model's name without its quantisation and engine: "Qwen4-35B-A3B-oQ8e-mtp" "Qwen4-35B-A3B". */
const modelName = (m: string | null) => (m ?? "").split("/").pop()!.replace(/-(oQ|MLX|IQ\d|ds4|q\d).*$/, "");

/** The box in a screen `w` by `h`: its width, the sessions it lists at most, its first line. */
export const pickerAt = (w: number, h: number, n: number) => {
	const rows = Math.max(1, Math.min(30, h - 10, n + 1)), bw = Math.min(176, w);
	return { bw, rows, y: Math.max(2, Math.floor((h - rows - 5) / 3)) };
};

/** The picker's box `w` wide, `rows` sessions about the cursor and their groups' lines, `shown` the session of the reply
 * shown (◂). Narrow, the client and the model go. Every line `w` wide on the dock's panel. */
export function pickerBox(th: Pick<DockTheme, "fg" | "bg" | "bold"> & Partial<Pick<DockTheme, "ink">>, p: Picker, w: number, rows: number, shown?: { client?: string; conversation?: string }): string[] {
	const iw = w - 4, all = p.list ?? [], wide = iw >= 120;
	const cols = (mark: string, title: string, client: string, at: string, turns: string, replies: string, written: string, ctx: string, model: string, tw: number) =>
		padTo(mark, 3) + padTo(title, tw) + " " + (wide ? padTo(client, 12) + " " : "") + padTo(at, 18) + lpadTo(turns, 6) + lpadTo(replies, 8)
		+ lpadTo(written, 8) + lpadTo(ctx, 8) + (wide ? "   " + padTo(model, 22) : "");
	const tw = Math.max(8, iw - cols("", "", "", "", "", "", "", "", "", 0).length - 8);   // 8: " ◂ shown"
	const row = (s: string) => th.fg("rule", "│ ") + fit(s, iw) + th.fg("rule", " │");
	const edge = (l: string, text: string, r: string) => th.fg("rule", l + "─ ") + fit(text + " " + th.fg("rule", "─".repeat(w)), w - 4) + th.fg("rule", r);
	const out = [edge("╭", th.fg("accent", th.bold("SESSIONS")) + " " + th.fg("dim", p.note ?? (p.list ? `${all.length} on this server` : "asking the server…")), "╮"),
		row(th.fg("dim", cols("", "first message", "client", "when", "turns", "replies", "written", "context", "model", tw)))];
	const off = Math.max(0, Math.min(p.at - Math.floor(rows / 2), all.length - rows));
	let group: boolean | undefined;
	for (let k = off; k < Math.min(all.length, off + rows); k++) {
		const s = all[k], here = isOf(s, shown);
		if (s.live !== group) out.push(row(th.fg(s.live ? "accent" : "dim", s.live ? "live " : "saved ") + th.fg("rule", "─".repeat(iw)))), (group = s.live);
		const line = cols(s.live ? " ●" : "", cut(s.title.replace(/\s+/g, " ").trim() || "-", tw), s.client ?? "", when(s.first, s.last), `${s.turns}`, `${s.replies}`,
			kNum(s.written), s.context === null ? "" : kNum(s.context), cut(modelName(s.model), 22), tw) + (here ? " ◂ shown" : "");
		out.push(row(k === p.at ? ansiInverse(fit(line, iw)) : th.fg(here ? "text" : "dim", line)));
	}
	if (p.list && !all.length) out.push(row(th.fg("dim", "none this server can open")));
	out.push(edge("╰", th.fg("dim", "↑/↓ · enter open · esc close"), "╯"));
	return out.map((l) => tint(th, l, w));
}

/** `box` (lines `bw` wide) over the screen's `lines` (each `width` wide), from column `x` and line `y`. */
export const overlay = (lines: string[], box: string[], x: number, y: number, bw: number, width: number) =>
	lines.map((l, k) => (k >= y && k < y + box.length ? compositeTuiLine(l, box[k - y], x, Math.min(bw, width - x), width) : l));
