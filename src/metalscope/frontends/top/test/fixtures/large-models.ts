/** The models the large-layout tests draw (large.test.ts, spread.test.ts): their tokens and a dock on a finished reply;
 * and the frames that must not change with the large layout (boardFrames: the board under its size, the mini dock,
 * the full-size EXPERTS pages, a model without experts), as hashes of their lines. */

import { createHash } from "node:crypto";
import { Dock } from "../../dock.ts";
import { type Live, onEvent } from "../../state.ts";

export const tick = () => new Promise((r) => setTimeout(r, 0));
const piTheme = { fg: (_c: string, s: string) => s, bg: (_c: string, s: string) => s, bold: (s: string) => s };

export interface Model { name: string; L: number; E: number; k: number; layers: number; read: number; streams: number; shares: boolean; moe: boolean }
export const HC: Model = { name: "hc", L: 12, E: 256, k: 4, layers: 48, read: 24, streams: 4, shares: true, moe: true };          // V4-like: 4 streams, grids 32 by 8
export const NEXT: Model = { name: "next", L: 48, E: 512, k: 10, layers: 48, read: 16, streams: 1, shares: true, moe: true };     // Flash Next-like: 1 stream, grids 32 by 16
export const DENSE: Model = { name: "dense", L: 0, E: 0, k: 0, layers: 24, read: 8, streams: 1, shares: false, moe: false };      // no experts, one view

/** The model layer of each of `m`'s MoE layers, evenly through its depth, the last its last: HC's every fourth (dense
 * layers between), NEXT's every one. */
export const moeLayersOf = (m: Model) => Array.from({ length: m.L }, (_, l) => Math.round(((l + 1) * m.layers) / m.L) - 1);

/** Reply token `i` of model `m`: both lenses over `m.read` layers, routed at every MoE layer, its writes. */
export function tok(m: Model, i: number): any {
	const experts: number[] = [], w: number[] = [];
	for (let l = 0; l < m.L; l++) for (let j = 0; j < m.k; j++) { experts.push((i * 7 + l * 13 + j * 31) % m.E); w.push(j ? 20 : 120); }
	const at = Array.from({ length: m.read }, (_, j) => Math.round(((j + 1) * m.layers) / m.read) - 1);
	const lens = (from: number) => at.map((l) => [l, l >= from ? 100 + i : 7, l >= from ? ` w${i}` : " the"]);
	const writes: number[] = [], shares: number[] = [];
	for (let l = 0; l < m.layers; l++) {
		for (let s = 0; s < m.streams; s++) writes.push(1 + ((i * 3 + l + s) % 7) / 10);
		shares.push(l ? 0.05 + ((i + l) % 5) / 50 : 0);
	}
	return { type: "token", rid: "r", i, id: 100 + i, text: ` w${i}`, p: i % 5 ? 0.95 : 0.3, entropy: 0.5,
		alts: Array.from({ length: 9 }, (_, a) => [` a${a}`, 0.04 - a * 0.004]), n_layers: m.layers,
		lens: lens(m.layers - 12), lens_by: "jlens", lens_logit: lens(m.layers - 4),
		...(m.moe ? { experts, expert_w: w, expert_k: m.k, expert_layers: moeLayersOf(m) } : {}), writes, write_k: m.streams, ...(m.shares ? { shares } : {}) };
}

/** A dock on a finished reply of `n` tokens of `m`; `conversation` its session's, `fetch` answering the server's routes
 * but the grid (undefined: none). */
export function dockFor(m: Model, rows: number, n = 60, opts: { conversation?: string; fetch?: (url: string) => any } = {}) {
	const live: Live = { base: "http://h", clientId: "", level: "on", connected: true, experts: true, lens: true, writes: true };
	onEvent(live, { type: "start", rid: "r", model: m.name, ...(opts.conversation ? { conversation: opts.conversation } : {}) });
	for (let i = 0; i < n; i++) onEvent(live, tok(m, i));
	onEvent(live, { type: "end", rid: "r", n_tokens: n, trace_id: "T" });
	const grid = { cols: 32, rows: m.E / 32, pos: Array.from({ length: m.E }, (_, e) => e), num_experts: m.E, n_layers: m.layers };
	const host: any = { live, captions: false, fetchJson: async (url: string) => (url.includes("/experts/grid") ? grid : opts.fetch?.(url) ?? null), steerModel: () => m.name };
	const d = new Dock({ terminal: { rows }, requestRender() {} }, piTheme, host);
	return { d, host, live };
}

const hash = (lines: readonly string[]) => createHash("sha256").update(lines.join("\n")).digest("hex").slice(0, 16);

/** The frames the large layout's panels leave as they were, by name: each a hash of the dock's lines. The board under
 * the large layout's size at each panel in focus (? on the last), the one-panel board, the mini dock, the full-size
 * EXPERTS and its layer page at 255 by 63, and a model without experts in the large layout. */
export async function boardFrames(): Promise<Record<string, string>> {
	const out: Record<string, string> = {};
	const shot = async (name: string, m: Model, width: number, rows: number, ...ks: string[]) => {
		const { d, host } = dockFor(m, rows);
		d.render(width);
		await tick();
		for (const [i, k] of ks.entries()) {
			if (k === "?") host.captions = true;
			else d.handleInput(k);
			out[`${name} ${i}`] = hash(d.render(width));
		}
		out[name] = hash(d.render(width));
	};
	for (const m of [HC, NEXT]) {
		for (const [w, h] of [[222, 60], [223, 59], [130, 51], [100, 36]] as const) await shot(`${m.name} ${w}x${h}`, m, w, h, "\t", "\t", "\t", "\t", "\t", "?");
		await shot(`${m.name} one-panel`, m, 80, 30, "\t", "\t");
		await shot(`${m.name} mini`, m, 130, 51, "m", "]");
		await shot(`${m.name} experts full`, m, 255, 63, "4", "\x1b[B", "\r", "\r");
	}
	await shot("dense large", DENSE, 255, 63, "\t", "\t", "?");
	await shot("dense 130x51", DENSE, 130, 51, "\t", "?");
	return out;
}
