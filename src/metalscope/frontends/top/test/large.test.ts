import assert from "node:assert/strict";
import { test } from "node:test";
import { visibleWidth } from "@earendil-works/pi-tui";
import { LARGE_ROWS, LARGE_W, PAIR_GAP, PAIR_NOTE, pairFit, streamCap, type StreamView, largeFits, largeLeft, largeLens, RIGHT_L, SCOPE_L, streamPair } from "../board.ts";
import { type Dock } from "../dock.ts";
import { DENSE, HC, NEXT, dockFor, tick } from "./fixtures/large-models.ts";
import { RECIPE, capLines } from "../draw.ts";

// The large layout (board.ts largeFits): a terminal of 223 by 60 or more. Every frame the dock's lines exactly, each its
// width; under the size, the board as ever; SETTLING through both lenses; RESIDUAL STREAM's two views, each with its
// own focus (under MAP on a model with experts, ROUTING SPREAD AND USAGE in its place: spread.test.ts).

const plain = (s: string) => s.replace(/\x1b\[[0-9;]*m/g, "");
const text = (lines: string[]) => lines.map((l) => plain(l).replace(/^  /, "").trimEnd());
function framed(out: string[], rows: number, width: number, at: string): string[] {
	assert.equal(out.length, rows, `${at}: ${out.length} lines`);
	for (const l of out) assert.equal(visibleWidth(l), width, `${at}: ${plain(l)}`);
	const failed = text(out).find((l) => /(?<![\w-])top: (?!its )/.test(l));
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

test("large layout: the right column from the header's rule down, REPLY over the left two columns, taller; under 223 by 60 REPLY the whole width", async () => {
	for (const [width, rows] of [[223, 60], [255, 63], [300, 80]] as const) {
		const { d } = dockFor(HC, rows, 400);
		d.render(width);
		await tick();
		const lines = framed(d.render(width), rows, width, `${width}x${rows}`), reply = lines.findIndex((l) => l.startsWith("REPLY"));
		assert.equal(reply, 2, "REPLY under the header's rule");
		assert.match(lines[reply], /│ EXPERTS/, `${width}x${rows}: EXPERTS beside REPLY`);
		const rule = lines.findIndex((l, i) => i > reply && l.startsWith("────"));
		assert.ok(rule - reply - 1 > 6, `${width}x${rows}: the reply ${rule - reply - 1} lines`);
		assert.ok(lines.slice(reply, -2).every((l) => l.includes("│")), `${width}x${rows}: the right column every line`);
	}
	const { d } = dockFor(HC, 60);
	d.render(222);
	await tick();
	const lines = framed(d.render(222), 60, 222, "222x60");
	assert.ok(lines[2].startsWith("REPLY") && !lines[2].includes("│"), "the board as ever: REPLY the whole width");
});

test("large layout, SETTLING: one grid, the lens in view's, under LENS in its column; s swaps it; under MAP RESIDUAL STREAM (experts), else blank", async () => {
	const { d } = dockFor(HC, 63);
	d.render(255);
	await tick();
	const lines = text(d.render(255));
	const lens = lines.findIndex((l) => /^ ?LENS /.test(l)), settle = lines.findIndex((l) => l.startsWith("SETTLING"));
	assert.ok(lens > 0 && settle > lens, "SETTLING under LENS, at the column's left");
	assert.equal(lines.filter((l) => l.includes("SETTLING")).length, 1, "one grid");
	const under = (ls: string[]) => ls.map((l) => l.slice(SCOPE_L + 3, 255 - 2 - 3 - RIGHT_L).trim());
	assert.match(under(lines)[lens], /^RESIDUAL STREAM/, "under MAP: RESIDUAL STREAM, on LENS's line");
	const dense = dockFor(DENSE, 63);
	dense.d.render(255);
	await tick();
	const dl = text(dense.d.render(255)), dlens = dl.findIndex((l) => /^ ?LENS /.test(l));
	assert.ok(dlens > 0 && under(dl.slice(dlens, -2)).every((l) => !l), "without experts: blank under MAP");
	const grid = () => d.render(255).slice(settle + 1, settle + 4);   // its colours: the lens in view's
	const was = grid();
	keys(d, "s");
	(d as any).stopSwap();   // the swap's animation over
	assert.notDeepEqual(grid(), was, "s: the other lens's grid");
	assert.ok(text(d.render(255))[settle].startsWith("SETTLING"), "in the same place");
});

test("largeLeft, largeLens: the reply as much text as the full-width strip, giving way to LENS's least, past it where LENS has its most; ? off the reply first", () => {
	assert.deepEqual(largeLeft(59, 253, 149, 21, 60), { reply: 10, room: 34 });
	assert.deepEqual(largeLeft(54, 253, 149, 21, 60, 5), { reply: 6, room: 33 }, "? takes the reply's lines (to REPLY_ROWS) first");
	assert.deepEqual(largeLeft(40, 253, 149, 21, 60), { reply: 6, room: 19 }, "LENS under its least: the reply at REPLY_ROWS");
	assert.deepEqual(largeLeft(100, 253, 149, 21, 60), { reply: 25, room: 60 }, "LENS at its most: the rest to the reply");
	assert.deepEqual(largeLens(33, [15, 27], 6), [26, 6], "SETTLING the board's most, the telescope the rest up to its most");
	assert.deepEqual(largeLens(50, [15, 27], 6), [27, 22], "past the telescope's most, SETTLING");
	assert.deepEqual(largeLens(18, [15, 27], 6), [15, 2], "the telescope keeps its least");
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

test("large layout, EXPERTS: rows of grids to EXPERTS_SHARE of the column (all 12 layers here), the token's experts and the legend, the same lines for every token; ↑/↓ its layer; enter opens it full size on the layer page", async () => {
	const { d, host } = dockFor(HC, 63);
	d.render(255);
	await tick();
	const lines = text(d.render(255)), col = (l: string) => l.split(" │ ").at(-1)!;
	const head = lines.findIndex((l) => /L\d+-L\d+ · 12 MoE layers/.test(l));
	assert.match(col(lines[head]), /^L3-L47 · 12 MoE layers · 256 experts/, "the model's layers (every fourth routed), from 0");
	assert.ok(col(lines[head]).match(/L(\d+)-L(\d+)/)!.slice(1).map(Number).reduce((a, b) => b - a) > 5 * 4, "more than two rows of three");
	const spread = lines.findIndex((l) => col(l).startsWith("ROUTING SPREAD AND USAGE"));
	assert.equal(spread, 2 + 2 + 4 * 5 + 8 + 1, "EXPERTS: its 12 layers in four rows of three (fewer than EXPERTS_SHARE holds), the list of 4, the legend, its rule");
	assert.ok(lines.some((l) => col(l).startsWith("EXPERTS FOR")) && lines.some((l) => col(l).startsWith("bright:")), "the list and the legend");
	keys(d, TAB);   // EXPERTS
	const layer = () => text(d.render(255)).map(col).find((l) => l.includes("▸ L"))!.match(/▸ L(\d+)/)![1];
	const was = layer();
	keys(d, "\x1b[B");
	assert.equal(+layer(), +was + 4, "↓ the next MoE layer, four model layers on");
	keys(d, "\r");
	const page = framed(d.render(255), 63, 255, "the layer page");
	assert.ok(!isLarge(page) && page.some((l) => /^EXPERTS › L\d+ /.test(l)), "enter: full size, the layer page");
	assert.equal(host.panel, "EXPERTS");
});

test("? on a panel full size (its number): its recipe over the layout's keys, up to 6 lines, the panel the rest; every line whole from 100 by 36", async () => {
	const said = (lines: string[]) => { const at = lines.map((l) => /^─{20}/.test(l)).lastIndexOf(true); return lines.slice(at + 1); };
	for (const [width, rows] of [[100, 36], [223, 60]] as const) {
		const { d, host } = dockFor(HC, rows);
		d.render(width);
		await tick();
		for (const [key, name] of [["1", "TOKENS"], ["2", "MAP"], ["3", "LENS"], ["4", "EXPERTS"], ["5", "STREAM"]] as const) {
			keys(d, key);
			host.captions = true;
			const at = `${name} at ${width}x${rows}`, lines = framed(d.render(width), rows, width, at), foot = said(lines);
			const want = capLines(RECIPE[name], width - 3, 6);
			assert.deepEqual(foot.slice(0, want.length), want.map((l) => l.trimEnd()), at);
			assert.ok(foot.length === want.length + 1 && /panel/.test(foot.at(-1)!), `${at}: the layout's keys under it`);
			assert.ok(RECIPE[name].split("\n").every((l) => lines.includes(l)), `${at}: every line whole`);
			host.captions = false;
			keys(d, key);   // the board again
		}
	}
});

test("large layout, RESIDUAL STREAM: on a very wide terminal a view keeps the board's width (streamCap), the columns past it blank", async () => {
	const { d } = dockFor(HC, 130);
	d.render(640);
	await tick();
	const marks = framed(d.render(640), 130, 640, "640x130").find((l) => /│ +L0 .* L0 /.test(l)) ?? "";
	const [a, b] = [...marks.matchAll(/L0 /g)].map((x) => x.index);
	assert.equal(b - a, streamCap(HC.layers) + PAIR_GAP, marks);
});

test("large layout, RESIDUAL STREAM: a very wide terminal shows every view the model has, none twice; tab stops on each; s changes none while all show", async () => {
	const { d, host } = dockFor(HC, 130);
	d.render(640);
	await tick();
	const names = () => [...(text(d.render(640)).find((l) => /spikes \(hc\) {2}/.test(l)) ?? "").matchAll(/(spikes|largest) \((hc|layers)\)/g)].map((x) => x[0]);
	assert.deepEqual(names(), ["spikes (hc)", "largest (layers)", "largest (hc)", "spikes (layers)"]);
	keys(d, TAB, TAB, TAB, TAB, TAB);   // LENS, EXPERTS, then STREAM's four views
	assert.equal(host.panel, "STREAM");
	keys(d, "s");
	assert.deepEqual(names(), ["spikes (hc)", "largest (layers)", "largest (hc)", "spikes (layers)"]);
	keys(d, TAB);
	assert.equal(host.panel, "TOKENS");
	keys(d, "\x1b[Z", "\x1b[Z", "\x1b[Z", "\x1b[Z");
	assert.equal(host.panel, "STREAM");
	keys(d, "\x1b[Z");
	assert.equal(host.panel, "EXPERTS");
	// Narrower again: the first two, as before.
	assert.equal([...(text(d.render(255)).find((l) => /spikes \(hc\) {2}/.test(l)) ?? "").matchAll(/(spikes|largest) \((hc|layers)\)/g)].length, 2);
});

test("large layout, RESIDUAL STREAM: as many views as fit (pairFit), at its boundary; a model of 64 or 100 layers a column a layer each (streamCap)", async () => {
	assert.ok(pairFit(155, 48) === 2 && pairFit(156, 48) === 3 && pairFit(0, 48) === 2, "two at least, a third from 3 × 50 + 2 gaps");
	const shown = (lines: string[]) => [...(lines.find((l) => /spikes \(hc\) {2}/.test(l)) ?? "").matchAll(/(spikes|largest) \((hc|layers)\)/g)].length;
	for (const [width, n] of [[327, 2], [328, 3]] as const) {
		const { d } = dockFor(HC, 130);
		d.render(width);
		await tick();
		assert.equal(shown(framed(d.render(width), 130, width, `${width}x130`)), n, `${width} columns: ${n} views`);
	}
	for (const layers of [64, 100]) {
		const m = { ...HC, name: `hc${layers}`, layers, read: layers / 4 }, { d } = dockFor(m, 130);
		d.render(640);
		await tick();
		const lines = framed(d.render(640), 130, 640, `${layers} layers`), marks = lines.find((l) => /│ +L0 .* L0 /.test(l)) ?? "";
		const at = [...marks.matchAll(/L0 /g)].map((x) => x.index);
		assert.ok(streamCap(layers) === layers && at.length === shown(lines) && at.length >= 2, `${layers} layers: ${at.length} views`);
		assert.ok(at.slice(1).every((x, i) => x - at[i] === layers + PAIR_GAP), `${layers} layers: a view ${layers} wide: ${at}`);
	}
});

test("large layout, RESIDUAL STREAM: after a resize the same frame's key line and ? are about the views now shown (pairN of this frame, not the last); s view only while a view is not shown", async () => {
	const { d, host } = dockFor(HC, 130), term = (d as any).tui.terminal;
	d.render(640);
	await tick();
	const foot = (lines: string[]) => text(lines).at(-1)!;
	keys(d, TAB, TAB, TAB);   // LENS, EXPERTS, STREAM's second of four views
	assert.match(foot(d.render(640)), /^tab stream · /, "640: a view after it");
	assert.doesNotMatch(foot(d.render(640)), /s view/, "640: every view shown, s changes none: not offered");
	term.rows = 63;
	assert.match(foot(d.render(255)), /^tab tokens · .*s view/, "narrowed to 255: the second the last of two, the first frame; two of four shown, s offered");
	// ? on the fourth view at 640, narrowed: the first frame explains the view now in focus (the second of two).
	const e = dockFor(HC, 130), et = (e.d as any).tui.terminal;
	e.d.render(640);
	await tick();
	keys(e.d, TAB, TAB, TAB, TAB, TAB);
	e.host.captions = true;
	const said = (lines: string[]) => text(lines).slice(-6).join("\n");
	const wide = said(e.d.render(640));
	et.rows = 63;
	const first = said(e.d.render(255)), second = said(e.d.render(255));
	assert.ok(first === second && first !== wide, `the first frame's ?: ${first.slice(0, 80)} / ${second.slice(0, 80)}`);
	assert.equal(host.panel, "STREAM");
});

test("mini dock at a large terminal size: s changes STREAM's view (the large layout's views are not the mini's)", async () => {
	for (const [w, h] of [[255, 63], [200, 63]] as const) {
		const { d, host } = dockFor(HC, h);
		d.render(w);
		await tick();
		d.render(w);
		keys(d, "m");
		const title = () => text(d.render(w)).find((l) => /RESIDUAL STREAM/.test(l)) ?? "";
		assert.match(title(), /tracking spikes \(hc\)/, `${w}x${h}`);
		keys(d, "s");
		assert.match(title(), /tracking largest \(hc\)/, `${w}x${h}: s the next view`);
		assert.ok(host.stream === "largest (hc)" && host.streamPair === undefined, `${w}x${h}: ${host.stream} ${JSON.stringify(host.streamPair)}`);
	}
});
