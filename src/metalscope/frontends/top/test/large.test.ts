import assert from "node:assert/strict";
import { test } from "node:test";
import { visibleWidth } from "@earendil-works/pi-tui";
import { LARGE_ROWS, LARGE_W, PAIR_NOTE, type StreamView, largeFits, streamPair } from "../board.ts";
import { Dock } from "../dock.ts";
import { type Live, onEvent } from "../state.ts";

// The large layout (board.ts largeFits): a terminal of 223 by 60 or more. Every frame the dock's lines exactly, each its
// width; under the size, the board as ever; SETTLING through both lenses; RESIDUAL STREAM's two views, each with its
// own focus.

const plain = (s: string) => s.replace(/\x1b\[[0-9;]*m/g, "");
const text = (lines: string[]) => lines.map((l) => plain(l).replace(/^  /, "").trimEnd());
const tick = () => new Promise((r) => setTimeout(r, 0));
const piTheme = { fg: (_c: string, s: string) => s, bg: (_c: string, s: string) => s, bold: (s: string) => s };

interface Model { name: string; L: number; E: number; k: number; layers: number; read: number; streams: number; shares: boolean; moe: boolean }
const HC: Model = { name: "hc", L: 12, E: 256, k: 4, layers: 48, read: 24, streams: 4, shares: true, moe: true };          // V4-like: 4 streams, grids 32 by 8
const NEXT: Model = { name: "next", L: 48, E: 512, k: 10, layers: 48, read: 16, streams: 1, shares: true, moe: true };     // Flash Next-like: 1 stream, grids 32 by 16
const DENSE: Model = { name: "dense", L: 0, E: 0, k: 0, layers: 24, read: 8, streams: 1, shares: false, moe: false };      // no experts, one view

/** Reply token `i` of model `m`: both lenses over `m.read` layers, routed at every MoE layer, its writes. */
function tok(m: Model, i: number): any {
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
		...(m.moe ? { experts, expert_w: w, expert_k: m.k } : {}), writes, write_k: m.streams, ...(m.shares ? { shares } : {}) };
}

function dockFor(m: Model, rows: number, n = 60) {
	const live: Live = { base: "http://h", clientId: "", level: "on", connected: true, experts: true, lens: true, writes: true };
	onEvent(live, { type: "start", rid: "r", model: m.name });
	for (let i = 0; i < n; i++) onEvent(live, tok(m, i));
	onEvent(live, { type: "end", rid: "r", n_tokens: n, trace_id: "T" });
	const grid = { cols: 32, rows: m.E / 32, pos: Array.from({ length: m.E }, (_, e) => e), num_experts: m.E, n_layers: m.layers };
	const host: any = { live, captions: false, close() {}, unfocus() {}, fetchJson: async (url: string) => (url.includes("/experts/grid") ? grid : null), steerModel: () => m.name };
	const d = new Dock({ terminal: { rows }, requestRender() {} }, piTheme, host);
	d.stepIn(-1);
	return { d, host, live };
}

function framed(out: string[], rows: number, width: number, at: string): string[] {
	assert.equal(out.length, rows, `${at}: ${out.length} lines`);
	for (const l of out) assert.equal(visibleWidth(l), width, `${at}: ${plain(l)}`);
	const failed = text(out).find((l) => l.includes("the dock: "));
	assert.equal(failed, undefined, `${at}: ${failed}`);
	return text(out);
}
/** Whether a frame is the large layout: MAP's title on TOKENS' line. */
const isLarge = (lines: string[]) => lines.some((l) => /^ ?TOKENS .*│  ?MAP /.test(l));
const keys = (d: Dock, ...ks: string[]) => ks.forEach((k) => d.handleInput(k));
const TAB = "\t";

test("large layout: from 223 by 60 up, every model, each panel in focus, with and without ?: the dock's lines exactly, each its width", async () => {
	for (const m of [HC, NEXT, DENSE]) for (const rows of [60, 63, 90]) for (const width of [223, 255, 320]) {
		const { d, host } = dockFor(m, rows);
		d.render(width);
		await tick();
		for (let i = 0; i < 7; i++) {
			for (const captions of [false, true]) {
				host.captions = captions;
				const lines = framed(d.render(width), rows, width, `${m.name} ${width}x${rows} tab ${i}${captions ? " ?" : ""}`);
				assert.ok(isLarge(lines), `${m.name} ${width}x${rows} tab ${i}: the large layout`);
			}
			host.captions = false;
			keys(d, TAB);
		}
	}
});

test("large layout: a column or a line under its size, the board as ever; a panel full size and back", async () => {
	assert.ok(largeFits(LARGE_W, LARGE_ROWS) && !largeFits(LARGE_W - 1, LARGE_ROWS) && !largeFits(LARGE_W, LARGE_ROWS - 1));
	for (const [width, rows, large] of [[223, 60, true], [222, 60, false], [223, 59, false], [130, 51, false]] as const) {
		const { d } = dockFor(HC, rows);
		d.render(width);
		await tick();
		assert.equal(isLarge(framed(d.render(width), rows, width, `${width}x${rows}`)), large, `${width}x${rows}`);
	}
	const { d } = dockFor(HC, 63);
	d.render(255);
	await tick();
	keys(d, "3");   // LENS full size
	assert.ok(!isLarge(framed(d.render(255), 63, 255, "LENS full")));
	keys(d, "3");
	assert.ok(isLarge(framed(d.render(255), 63, 255, "back")));
});

test("large layout, SETTLING: the lens in use over the other; a layer a line each where the lines hold both, else the other shares lines; s changes their places", async () => {
	const heads = (lines: string[]) => lines.flatMap((l) => l.match(/SETTLING {2}(J-lens|logit lens)( · layers share lines)?/)?.[0] ?? []);
	const a = dockFor(NEXT, 63);   // 16 layers a lens: both a line each
	a.d.render(255);
	await tick();
	assert.deepEqual(heads(text(a.d.render(255))), ["SETTLING  J-lens", "SETTLING  logit lens"]);
	const b = dockFor(HC, 63);     // 24 layers a lens: the one in use a line each
	b.d.render(255);
	await tick();
	const lines = text(b.d.render(255));
	assert.deepEqual(heads(lines), ["SETTLING  J-lens", "SETTLING  logit lens · layers share lines"]);
	const from = lines.findIndex((l) => l.includes("SETTLING  J-lens")), to = lines.findIndex((l) => l.includes("SETTLING  logit lens"));
	assert.equal(to - from, 1 + 24, "the J-lens: its heading and 24 layers, a line each");
	keys(b.d, "s");
	(b.d as any).stopSwap();   // the swap's animation over
	assert.deepEqual(heads(text(b.d.render(255))), ["SETTLING  logit lens", "SETTLING  J-lens · layers share lines"]);
});

test("streamPair: spikes by stream beside largest (layers) where the model has them; the stored ones where it has both and they differ; one view alone", () => {
	const all: StreamView[] = ["spikes (hc)", "largest (hc)", "spikes (layers)", "largest (layers)"];
	assert.deepEqual(streamPair(undefined, all), ["spikes (hc)", "largest (layers)"]);
	assert.deepEqual(streamPair(undefined, ["spikes (layers)", "largest (layers)"]), ["spikes (layers)", "largest (layers)"]);
	assert.deepEqual(streamPair(undefined, ["spikes (layers)", "spikes (reads)"]), ["spikes (layers)", "spikes (reads)"]);
	assert.deepEqual(streamPair(["largest (hc)", "spikes (layers)"], all), ["largest (hc)", "spikes (layers)"]);
	assert.deepEqual(streamPair(["largest (layers)", "largest (layers)"], all), ["largest (layers)", "spikes (hc)"], "never the same view twice");
	assert.deepEqual(streamPair(["spikes (reads)", undefined], all), ["spikes (hc)", "largest (layers)"], "a view the model has not");
	assert.deepEqual(streamPair(undefined, ["spikes (layers)"]), ["spikes (layers)"]);
	assert.deepEqual(streamPair(undefined, []), []);
});

test("large layout, RESIDUAL STREAM: two views side by side; tab stops on each; s changes the one in focus alone, never to the other's view", async () => {
	const { d, host } = dockFor(HC, 63);
	d.render(255);
	await tick();
	const pair = () => text(d.render(255)).find((l) => l.includes(PAIR_NOTE["spikes (hc)"]) || /(spikes|largest) \((hc|layers)\) {2}/.test(l)) ?? "";
	const names = () => [...pair().matchAll(/(spikes|largest) \((hc|layers)\)/g)].map((x) => x[0]);
	const foot = () => text(d.render(255)).at(-1)!;
	assert.deepEqual(names(), ["spikes (hc)", "largest (layers)"]);
	keys(d, TAB, TAB);   // LENS, EXPERTS, STREAM: its left view
	assert.match(foot(), /^tab stream · .*s view/, "the next stop is STREAM's other view");
	keys(d, "s");
	assert.deepEqual(names(), ["largest (hc)", "largest (layers)"]);
	assert.deepEqual(host.streamPair, ["largest (hc)", "largest (layers)"]);
	keys(d, "s", "s");   // spikes (layers), then past the other's view to spikes (hc)
	assert.deepEqual(names(), ["spikes (hc)", "largest (layers)"]);
	keys(d, TAB);        // the right view
	assert.match(foot(), /^tab tokens · /);
	keys(d, "s");
	assert.deepEqual(names(), ["spikes (hc)", "largest (hc)"]);
	keys(d, TAB);
	assert.equal(host.panel, "TOKENS");
	keys(d, "\x1b[Z");   // shift+tab: back into STREAM by its right view
	assert.equal(host.panel, "STREAM");
	keys(d, "s");
	assert.deepEqual(names(), ["spikes (hc)", "spikes (layers)"]);
	keys(d, "\x1b[Z", "s");
	assert.deepEqual(names(), ["largest (hc)", "spikes (layers)"]);
	keys(d, "\x1b[Z");
	assert.equal(host.panel, "EXPERTS");
});

test("large layout, RESIDUAL STREAM: a model with one view draws it alone, the column's width", async () => {
	const { d, host } = dockFor(DENSE, 63);
	d.render(255);
	await tick();
	const lines = text(d.render(255));
	assert.ok(lines.some((l) => /RESIDUAL STREAM {2}1 residual stream · tracking spikes/.test(l)), lines.find((l) => l.includes("RESIDUAL STREAM")) ?? "no RESIDUAL STREAM");
	assert.ok(!lines.some((l) => l.includes("EXPERTS")), "no EXPERTS on a model without experts");
	keys(d, TAB);   // LENS, then STREAM: one stop
	assert.equal(host.panel, "STREAM");
	keys(d, TAB);
	assert.equal(host.panel, "TOKENS");
});

test("large layout, EXPERTS: two rows of grids, the token's experts and the legend, the same lines for every token; ↑/↓ its layer; enter opens it full size on the layer page", async () => {
	const { d, host } = dockFor(HC, 63);
	d.render(255);
	await tick();
	const lines = text(d.render(255)), col = (l: string) => l.split(" │ ").at(-1)!;
	const head = lines.findIndex((l) => /layers \d+-\d+ of 12/.test(l));
	assert.match(col(lines[head]), /^layers \d+-\d+ of 12 · 256 experts/, "six layers");
	assert.equal(col(lines[head]).match(/layers (\d+)-(\d+)/)!.slice(1).map(Number).reduce((a, b) => b - a), 5, "six layers");
	assert.ok(lines.some((l) => col(l).startsWith("EXPERTS FOR")) && lines.some((l) => col(l).startsWith("bright:")), "the list and the legend");
	keys(d, TAB);   // EXPERTS
	const layer = () => text(d.render(255)).map(col).find((l) => l.includes("▸ layer"))!.match(/▸ layer (\d+)/)![1];
	const was = layer();
	keys(d, "\x1b[B");
	assert.equal(+layer(), +was + 1, "↓ the next layer");
	keys(d, "\r");
	const page = framed(d.render(255), 63, 255, "the layer page");
	assert.ok(!isLarge(page) && page.some((l) => /^EXPERTS › layer/.test(l)), "enter: full size, the layer page");
	assert.equal(host.panel, "EXPERTS");
});
