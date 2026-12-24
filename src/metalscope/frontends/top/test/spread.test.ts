import assert from "node:assert/strict";
import { test } from "node:test";
import { visibleWidth } from "@earendil-works/pi-tui";
import { RIGHT_L, type SpreadView, spreadList, spreadPanel, spreadRowAt } from "../board.ts";
import { COLOURS, EXPLAIN, LABELS, RECIPE, colourCode, dockTheme } from "../draw.ts";
import { USAGE_BINS, Usage, binOf, gridShape, sharedBy } from "../lights.ts";
import frames from "./fixtures/board-frames.json" with { type: "json" };
import { HC, type Model, NEXT, boardFrames, dockFor, moeLayersOf, tick, tok } from "./fixtures/large-models.ts";

// ROUTING SPREAD AND USAGE (the large layout on a model with experts, under EXPERTS; RESIDUAL STREAM under MAP): the
// tally (lights.ts Usage), the panel's lines (board.ts spreadPanel), the layout, and the frames it must leave as they were.

const plain = (s: string) => s.replace(/\x1b\[[0-9;]*m/g, "");
/** The dock's own theme (24-bit), and its accent bold as it starts a piece of text. */
const tagged = dockTheme(), bare = plain, ACCENT = colourCode(COLOURS.accent, "truecolor") + "\x1b[1m";
/** A token routed at each of `L` layers: [ids, weights] a layer, `k` each. */
const routed = (...layers: [number[], number[]][]) => ({ experts: Uint16Array.from(layers.flatMap(([ids]) => ids)),
	expert_w: Uint8Array.from(layers.flatMap(([, w]) => w)), expert_k: layers[0][0].length });

test("binOf, sharedBy: the bins' edges; exp of the entropy of the shares", () => {
	assert.deepEqual([0, 0.0009999, 0.001, 0.00999, 0.01, 0.0499, 0.05, 0.9].map(binOf), [0, 1, 2, 2, 3, 3, 4, 4]);
	assert.equal(sharedBy([1, 1, 1, 1]), 4);
	assert.equal(sharedBy([3, 0, 0]), 1);
	assert.ok(Number.isNaN(sharedBy([0, 0])));
	assert.ok(Math.abs(sharedBy([0, 2, 2, 9, 9], 1, 2) - 2) < 1e-12, "a slice");
});

test("Usage: each token's weights renormalised over its chosen experts, summed, over the tokens; shared by and bins by hand", () => {
	const toks = [routed([[0, 1, 2], [254, 254, 1]]), routed([[0, 3, 4], [200, 10, 45]]), routed([[5, 1, 0], [100, 100, 55]]), routed([[6, 0, 1], [5, 125, 125]])];
	const u = new Usage(1, 8).to(toks, 3);
	const want = [(254 / 509 + 200 / 255 + 55 / 255 + 125 / 255) / 4, (254 / 509 + 100 / 255 + 125 / 255) / 4, 1 / 509 / 4, 10 / 255 / 4, 45 / 255 / 4, 100 / 255 / 4, 5 / 255 / 4, 0];
	want.forEach((x, e) => assert.ok(Math.abs(u.share(0, e) - x) < 1e-12, `expert ${e}: ${u.share(0, e)} not ${x}`));
	assert.equal(u.n, 4);
	assert.ok(Math.abs(u.spread()[0] - 3.1743220013311073) < 1e-9, `shared by ${u.spread()[0]}`);
	assert.deepEqual([...u.bins(0)], [4, 4, 1, 2, 3, 4, 2, 0], "≥5% ≥5% <.1% <1% <5% ≥5% <1% none");
	// The token in focus 1: the first two tokens only.
	u.to(toks, 1);
	assert.ok(Math.abs(u.share(0, 0) - (254 / 509 + 200 / 255) / 2) < 1e-12 && u.share(0, 5) === 0 && u.share(0, 6) === 0, "back: tokens 2 and 3 out, exactly 0 where never chosen");
});

test("Usage: moved a token at a time either way, the same as worked out afresh; a token that lost its routing: afresh; the same token again: nothing done", () => {
	const L = 3, E = 16;   // two experts a token at each layer
	const toks: any[] = Array.from({ length: 50 }, (_, i) => routed(...Array.from({ length: L }, (_, l): [number[], number[]] => [[(i * 5 + l) % E, (i * 3 + l * 7 + 1) % E], [1 + ((i * 37 + l) % 250), 1 + ((i * 11) % 200)]])));
	toks[7] = { text: "no routing" };
	const u = new Usage(L, E), same = (i: number) => {
		const f = new Usage(L, E).to(toks, i);
		assert.equal(u.n, f.n, `token ${i}: n`);
		for (let l = 0; l < L; l++) for (let e = 0; e < E; e++) assert.ok(Math.abs(u.share(l, e) - f.share(l, e)) < 1e-12, `token ${i}, layer ${l}, expert ${e}`);
		assert.deepEqual(u.spread().map((x) => x.toFixed(9)), f.spread().map((x) => x.toFixed(9)));
	};
	for (const i of [49, 10, 30, 0, 49]) same((u.to(toks, i), i));
	assert.equal(u.n, 49, "the token without routing left out");
	const s = u.spread();
	assert.equal(u.to(toks, 49).spread(), s, "the same token: the same answer, nothing worked out");
	delete toks[20].experts;   // a token's routing gone
	same((u.to(toks, 15), 15));
});

test("Usage: a layer routed on some of the tokens: its shares are over those; one routed on none: no bins, no spread; a session's sums the same", () => {
	// Layer 0 routed on all 100 tokens, 1 on 10 (experts 0 and 1 by turns), 2 on none: shares 0, as the stream sends a layer not recorded.
	const toks = Array.from({ length: 100 }, (_, i) => routed([[i % 2], [255]], [[i % 2], [i < 10 ? 255 : 0]], [[0], [0]]));
	const u = new Usage(3, 2).to(toks, 99), saved = new Usage(3, 2).plus({ sum: Float32Array.from(u.sum), hits: u.hits, n: u.n, L: 3, E: 2 });
	for (const x of [u, saved, u.plus(saved)]) {
		assert.deepEqual([0, 1, 2].map((l) => [x.share(l, 0), x.share(l, 1)]), [[0.5, 0.5], [0.5, 0.5], [0, 0]]);
		assert.deepEqual([0, 1, 2].map((l) => [...x.bins(l)]), [[4, 4], [4, 4], []]);
		assert.ok(Math.abs(x.spread()[1] - 2) < 1e-12 && Number.isNaN(x.spread()[2]));
	}
	assert.equal(u.n, 100, "the tokens routed at some layer");
	assert.deepEqual([u.to(toks, 4).share(1, 0), u.to(toks, 0).share(1, 0)], [3 / 5, 1], "stepped back");
});

test("spreadPanel: the focus layer with no routing: a dash over each bin, no lights; the mean names the layers it is over", () => {
	const v = view(40, 256, 20, [18, 27]), t = spreadPanel(tagged, { ...v, spread: v.spread.map((x, l) => (l === 20 ? NaN : x)), bins: [] }, RIGHT_L, 29).map(bare);
	assert.ok(t.some((l) => /^( {2,3}– +){5}$/.test(l.slice(61))), "no counts");
	assert.ok(!t.some((l) => l.slice(61).includes("▀")), "its grid blank");
	assert.ok(t.some((l) => l.includes("mean of 39 MoE layers")));
});

/** The panel's view: `L` layers of `E` (every model layer a MoE one: L0 on), each layer's shared by 20 + its number, the
 * focus `layer`, EXPERTS' `window`. */
function view(L: number, E: number, layer: number, window: [number, number]): SpreadView {
	return { L, E, ids: Array.from({ length: L }, (_, l) => l), layer, window, spread: Array.from({ length: L }, (_, l) => 20 + l), bins: Uint8Array.from({ length: E }, (_, e) => (e < E / 2 ? 0 : e % 5)),
		shape: gridShape(E), counted: "reply · 301 tok" };
}
const ROW_BG = "\x1b[48;2;26;31;39m", WIN_BG = "\x1b[48;2;16;19;24m";
/** The counts over the histogram's bars: the numbers in its columns between its two heading lines and its rule. */
function counts(lines: string[], hx: number): number[] {
	const rule = lines.findIndex((l) => bare(l).slice(hx).startsWith("────"));
	return lines.slice(3, rule).flatMap((l) => [...bare(l).slice(hx).matchAll(/\d+/g)].map((m) => +m[0]));
}

test("spreadPanel at 101 by 29, 40 layers of 256: two columns of 20 from L0, the focus row in accent, EXPERTS' layers shaded, all, the histogram and grid", () => {
	const v = view(40, 256, 20, [18, 27]), lines = spreadPanel(tagged, v, RIGHT_L, 29), t = lines.map(bare);
	assert.equal(lines.length, 29);
	for (const l of lines) assert.equal(visibleWidth(bare(l)), RIGHT_L, bare(l));
	assert.match(t[0], /^ROUTING SPREAD AND USAGE {2}weight shared by, a layer · reply · 301 tok/);
	assert.match(t[1], /^ {4}0 {7}128 {19}0 {7}128 +▸ L20 · 256 experts/);
	assert.equal(t[2].slice(0, 4), "L0  ");
	assert.equal(t[2].slice(30, 34), "L20 ");
	assert.equal(t[21].slice(0, 4) + t[21].slice(30, 34), "L19 L39 ");
	assert.match(t[2], /^L0  .{11}  ~20 of 256 {3}L20 .{11}  ~40 of 256/);
	assert.match(t[2], /weight shared by ~40 of 256/, "the focus layer's beside the list");
	assert.equal(t[22].slice(0, 61).trim(), "");
	assert.match(t[23], /^all .{11}  ~40 of 256 mean of 40 MoE layers/, "the mean of 20..59");
	assert.ok(lines[2].includes(`${ACCENT}L20`) && lines[2].includes(`${ACCENT} ~40 of 256`) && !lines[2].includes(`${ACCENT}L0`), "the focus row in accent");
	assert.ok(lines[2].includes(ROW_BG) && !lines[2].slice(0, lines[2].indexOf("L20")).includes(WIN_BG), "the focus row's ground; L0 not shaded");
	assert.ok([18, 19].every((l) => lines[2 + (l % 20)].slice(0, 200).includes(WIN_BG)), "L18, L19 shaded (EXPERTS' window)");
	assert.ok(!lines[12].includes(WIN_BG) && !lines[12].includes(ROW_BG), "L10, L30: neither");
	const n = counts(lines, 61);
	assert.equal(n.reduce((a, b) => a + b, 0), 256, `the counts ${n} make the layer's experts`);
	assert.deepEqual(n.slice().sort((a, b) => a - b), [25, 25, 26, 26, 154], "none (128 and every fifth), then the rest by bin");
	assert.match(t[17].slice(61), /^ none {4}<\.1% {4}<1% {5}<5% {5}≥5%/);
	assert.match(t[18].slice(61), /^share of router weight · even 0\.39%/);
	assert.match(t[20].slice(61), /^L20 · experts by id, 32 a row/);
	assert.ok(t.slice(21, 25).every((l) => l.slice(61, 93) === "▀".repeat(32)), "its grid, 32 a row, 4 lines");
	assert.equal(USAGE_BINS.length, 5);
});

test("spreadPanel: fewer lines, the list round EXPERTS' window (the focus in it), the bars shorter, then no grid; 48 layers of 512; odd layers; no routing", () => {
	assert.deepEqual(spreadList(40, 256, RIGHT_L, 29, 20, [18, 27], view(40, 256, 20, [18, 27]).ids), { n: 20, first: 0, top: 2, compact: false, cw: 27, x2: 30, lw: 3, bw: 11, nw: 10 + 1 });
	assert.equal(spreadList(40, 256, RIGHT_L, 29, 20, [18, 27]).lw, 6, "an older server: \"MoE 40\" the widest");
	assert.deepEqual([24, 23, 21].map((rows) => spreadList(40, 256, RIGHT_L, rows, 20, [18, 27]).compact), [false, true, true], "full from 20 + 4 lines");
	const part = spreadList(40, 256, RIGHT_L, 20, 20, [18, 27]);
	assert.deepEqual([part.n, part.first, part.top], [19, 2, 1], "compact, 38 of 40: layers 3-40, EXPERTS' 19-27 among them");
	assert.equal(spreadList(40, 256, RIGHT_L, 16, 39, [36, 40]).first, 10, "the last layers");
	assert.equal(spreadList(40, 256, RIGHT_L, 16, 0, [0, 9]).first, 0);
	const short = spreadPanel(tagged, view(40, 256, 20, [18, 27]), RIGHT_L, 20).map(bare);
	assert.equal(short.length, 20);
	assert.equal(short[1].slice(0, 3) + short[1].slice(30, 33), "L2 L21");
	assert.ok(short.some((l) => l.includes("experts by id")), "the grid, the bars shorter");
	const tiny = spreadPanel(tagged, view(40, 256, 20, [18, 27]), RIGHT_L, 12);
	assert.ok(!tiny.some((l) => bare(l).includes("experts by id")) && tiny.some((l) => bare(l).includes("share of router weight")), "no grid; the bars");
	assert.equal(counts(tiny, 61).reduce((a, b) => a + b, 0), 256);
	const big = spreadPanel(tagged, view(48, 512, 30, [27, 36]), RIGHT_L, 33), bt = big.map(bare);
	assert.equal(bt[2].slice(30, 33), "L24");
	assert.ok(bt.some((l) => l.slice(30).startsWith("L47")) && bt.some((l) => l.includes("~67 of 512")), "all 48, of 512");
	assert.equal(counts(big, 61).reduce((a, b) => a + b, 0), 512);
	assert.ok(bt.some((l) => l.includes("even 0.20%")) && bt.filter((l) => l.slice(61, 93) === "▀".repeat(32)).length === 8, "512 experts: 16 rows of lights");
	assert.equal(spreadRowAt(41, 256, RIGHT_L, 29, 0, [0, 9], 30, 22), undefined, "41 layers: the right column one short");
	assert.equal(spreadRowAt(41, 256, RIGHT_L, 29, 0, [0, 9], 30, 21), 40);
	const none = { ...view(40, 256, 20, [18, 27]), spread: Array(40).fill(NaN), bins: new Uint8Array(256) };
	assert.match(bare(spreadPanel(tagged, none, RIGHT_L, 29)[2]), /^L0 +– +L20 +– /, "no routing: no bar, a dash");
	assert.equal(bare(spreadPanel(tagged, { ...none, reason: "loading this reply's experts" }, RIGHT_L, 29)[1]).trim(), "loading this reply's experts");
	const all = spreadPanel(tagged, { ...none, counted: "all chats", reason: LABELS.allNone }, RIGHT_L, 29).map(bare);
	assert.deepEqual(all.slice(0, 2).map((l) => l.trimEnd()), ["ROUTING SPREAD AND USAGE  all chats", "not counted · metalscope experts tally --rebuild"], "none counted over all chats: said in one line, nothing drawn");
	assert.ok(all.slice(2).every((l) => !l.trim()));
});

test("spreadPanel compact (short of the full form's lines, enough for every layer): the scale and the mean in the title, the list from line 1, 40 layers in 21 lines; the bars shorter, the grid kept", () => {
	const lines = spreadPanel(tagged, view(40, 256, 20, [18, 27]), RIGHT_L, 21), t = lines.map(bare);
	assert.equal(lines.length, 21);
	for (const l of t) assert.equal(visibleWidth(l), RIGHT_L, l);
	assert.equal(t[0].trimEnd(), "ROUTING SPREAD AND USAGE  weight shared by (bars 0-128) · reply · 301 tok · mean ~40 of 256");
	assert.match(t[1], /^L0  .{11}  ~20 of 256 {3}L20 .{11}  ~40 of 256 +▸ L20 · 256 experts/);
	assert.equal(t[20].slice(0, 4) + t[20].slice(30, 34), "L19 L39 ");
	assert.ok(!t.some((l) => /^all |mean of/.test(l)), "no all row");
	assert.equal(counts(lines, 61).reduce((a, b) => a + b, 0), 256);
	assert.match(t[16].slice(61), /^L20 · experts by id, 32 a row/);
	assert.ok(t.slice(17, 21).every((l) => l.slice(61, 93) === "▀".repeat(32)), "the grid at the foot");
	const big = spreadPanel(tagged, view(48, 512, 30, [27, 36]), RIGHT_L, 25).map(bare);
	assert.ok(big[1].startsWith("L0 ") && big[24].slice(30).startsWith("L47") && /mean ~44 of 512/.test(big[0]), "48 layers in 25 lines");
	const many = spreadPanel(tagged, { ...view(40, 256, 20, [18, 27]), counted: "session · 12 replies · 12,345 tok" }, RIGHT_L, 21).map(bare)[0];
	assert.equal(many.trimEnd(), "ROUTING SPREAD AND USAGE  bars 0-128 · session · 12 replies · 12,345 tok · mean ~40 of 256", "shorter where it would not fit");
});

test("spreadRowAt: a row of either column its layer; the gap, the scale and all none; compact from line 1", () => {
	const at = (x: number, y: number) => spreadRowAt(40, 256, RIGHT_L, 29, 20, [18, 27], x, y);
	assert.deepEqual([at(0, 2), at(26, 2), at(30, 2), at(56, 21), at(0, 21)], [0, 0, 20, 39, 19]);
	assert.deepEqual([at(28, 2), at(57, 2), at(0, 1), at(0, 22), at(0, 23), at(70, 5)], [undefined, undefined, undefined, undefined, undefined, undefined]);
	const c = (x: number, y: number) => spreadRowAt(40, 256, RIGHT_L, 21, 20, [18, 27], x, y);
	assert.deepEqual([c(0, 1), c(30, 1), c(56, 20), c(0, 0), c(0, 21)], [0, 20, 39, undefined, undefined]);
});

/** The right column's text of a large-layout frame (past its last " │ "), and the block under MAP. */
const right = (l: string) => l.split(" │ ").at(-1)!;
const underMap = (l: string, w = 255) => plain(l).slice(2 + 62 + 3, w - 2 - 3 - RIGHT_L).trimEnd();
/** 40 layers of 256, 8 a token: the real 255 x 63 render's model. */
const FORTY: Model = { ...HC, name: "forty", L: 40, k: 8 };

test("large layout with experts: EXPERTS to EXPERTS_SHARE of the right column in whole rows of grids (all its layers at most), its rule, ROUTING SPREAD AND USAGE the rest (full, compact or round EXPERTS' window); RESIDUAL STREAM under MAP, its views 40 wide", async () => {
	// EXPERTS' lines: its title, the naming line, rows of 3 grids (5 lines each at 256 experts, 9 at 512), a blank, EXPERTS FOR, k rows, a blank, the legend
	const cases = [[HC, 255, 63, 2 + 4 * 5 + 8, "full"], [FORTY, 255, 63, 2 + 4 * 5 + 12, "full"], [FORTY, 223, 60, 2 + 4 * 5 + 12, "compact"],
		[NEXT, 255, 63, 2 + 2 * 9 + 14, "window"], [NEXT, 223, 60, 2 + 2 * 9 + 14, "window"]] as const;
	for (const [m, w, h, ex, form] of cases) {
		const { d, host } = dockFor(m, h), say = `${m.name} at ${w}x${h}`;
		d.render(w);
		await tick();
		const lines = d.render(w).map(plain), at = lines.findIndex((l) => right(l).startsWith("ROUTING SPREAD AND USAGE"));
		assert.equal(at, 2 + ex + 1, `${say}: under EXPERTS (${ex} lines) and its rule`);
		assert.ok(right(lines[at - 1]).startsWith("─────") && right(lines[2]).startsWith("EXPERTS"), say);
		assert.equal(lines.slice(at).filter((l) => /^L\d+ /.test(right(l))).length, form === "full" ? Math.ceil(m.L / 2) : h - 4 - at + 1, `${say}: its list's rows`);
		const ids = moeLayersOf(m);   // the model layer of each MoE layer: HC's every fourth (L3, L7 …), FORTY's with gaps
		assert.match(right(lines[at + (form === "full" ? 2 : 1)]), form === "window" ? new RegExp(`^L(?!${ids[0]} )\\d+ `) : new RegExp(`^L${ids[0]} `), say);
		assert.equal(lines.some((l) => right(l).includes(`L${ids.at(-1)} `)), form !== "window" || w === 255, `${say}: L${ids.at(-1)}`);
		assert.equal(lines.some((l) => right(l).includes(`mean of ${m.L} MoE layers`)), form === "full", `${say}: the all row`);
		assert.equal(/mean ~\d+ of/.test(right(lines[at])), form !== "full", `${say}: the mean in the title`);
		if (form === "compact") {   // a click on L23's row (the right column's third) picks it
			const y = at + 3, x = lines[y].lastIndexOf(" │ ") + 3 + 31;
			assert.deepEqual((d as any).handleMouse({ type: "click", button: "left", x, y, screenX: x, screenY: y, width: w, height: h, shift: false, alt: false, ctrl: false }), { handled: true });
			assert.equal(host.expertLayer, 22, `${say}: L23`);
		}
		if (w !== 255 || m === FORTY) continue;
		const s = lines.findIndex((l) => underMap(l).startsWith("RESIDUAL STREAM"));
		assert.ok(s > 20 && /^ ?LENS /.test(plain(lines[s]).slice(2)), `${m.name}: RESIDUAL STREAM under MAP, on LENS's line`);
		assert.ok(!lines.some((l) => right(l).startsWith("RESIDUAL STREAM")), `${m.name}: not in the right column`);
		assert.ok(lines.slice(s + 2, -2).every((l) => !underMap(l).slice(40, 43).trim()), `${m.name}: two views of 40, 3 apart`);
	}
});

test("large layout: the panel's focus is EXPERTS' layer (↓ moves both), each named by its model layer; a click on a row picks that layer; ? on EXPERTS its sentence and the panel's recipe", async () => {
	const { d, host } = dockFor(HC, 63);
	d.render(255);
	await tick();
	const ids = moeLayersOf(HC), focus = () => ids.indexOf(+d.render(255).map(plain).map(right).find((l) => /▸ L\d+ · 256 experts/.test(l))!.match(/▸ L(\d+) · 256/)![1]);
	const was = +focus();
	for (let i = 0; i < 6 && host.panel !== "EXPERTS"; i++) d.handleInput("\t");
	assert.equal(host.panel, "EXPERTS");
	d.handleInput("\x1b[B");
	assert.equal(+focus(), was + 1, "↓: EXPERTS' layer, the panel's too");
	const lines = d.render(255).map(plain), y = lines.findIndex((l) => /^L11 /.test(right(l))), x = lines[y].lastIndexOf(" │ ") + 3;
	const click = (type: string, cx: number) => (d as any).handleMouse({ type, button: "left", x: cx, y, screenX: cx, screenY: y, width: 255, height: 63, shift: false, alt: false, ctrl: false });
	assert.deepEqual(click("click", x + 1), { handled: true });
	assert.equal(host.expertLayer, 2, "L11: the third MoE layer");
	assert.equal(focus(), 2);
	assert.equal(click("click", x + 28), undefined, "between the columns: nothing");
	assert.equal(click("move", x + 1), undefined, "a move: nothing");
	host.captions = true;
	const said = d.render(255).map(plain).map((l) => l.trim());
	assert.ok(said.some((l) => l.startsWith(EXPLAIN.EXPERTS_WINDOW)) && RECIPE.SPREAD.split("\n").every((x) => said.includes(x)), "EXPERTS' sentence, then the recipe a line each");
});

test("the board under the large layout's size, the one-panel board, the mini dock, the full-size EXPERTS pages and a model without experts: as they were", async () => {
	assert.deepEqual(await boardFrames(), frames);
});

/** `n` tokens routed at `L` layers of `E`, two experts each, each token's own. */
const many = (n: number, L: number, E: number, from = 0): any[] => Array.from({ length: n }, (_, x) => {
	const i = x + from;
	return routed(...Array.from({ length: L }, (_, l): [number[], number[]] => [[(i * 5 + l) % E, (i * 3 + l * 7 + 1) % E], [1 + ((i * 37 + l) % 250), 1 + ((i * 11) % 200)]]));
});
/** Whether two tallies are the same: n and every share. */
const sameTally = (u: Usage, f: Usage, what: string) => {
	assert.equal(u.n, f.n, `${what}: n`);
	for (let l = 0; l < u.L; l++) for (let e = 0; e < u.E; e++) assert.ok(Math.abs(u.share(l, e) - f.share(l, e)) < 1e-12, `${what}: layer ${l}, expert ${e}`);
};

test("Usage: the tokens with routing up to the focus, however reached: routing gone from the oldest leaves the tally, stepping back and forth past them the same", () => {
	const L = 3, E = 16, toks = many(10, L, E), u = new Usage(L, E).to(toks, 9);
	for (let x = 0; x < 4; x++) delete toks[x].experts, delete toks[x].expert_w;
	for (const i of [9, 6, 0, 3, 9]) sameTally(u.to(toks, i), new Usage(L, E).to(toks, i), `token ${i}`);
	assert.equal(u.to(toks, 9).n, 6);
});

test("Usage: a late token spliced into the tokens (state.ts addToken) counted in its place, the rest as they were", () => {
	const L = 3, E = 16, toks = many(10, L, E), u = new Usage(L, E).to(toks, 9);
	toks.splice(3, 0, ...many(1, L, E, 100));
	sameTally(u.to(toks, 10), new Usage(L, E).to(toks, 10), "spliced at 3");
	toks.splice(0, 0, ...many(2, L, E, 200));
	sameTally(u.to(toks, 5), new Usage(L, E).to(toks, 5), "two at the start, back to 5");
});

test("ROUTING SPREAD AND USAGE's title counts the tokens tallied (routing dropped from older ones: fewer)", async () => {
	const { d, live } = dockFor(FORTY, 63), title = () => right(d.render(255).map(plain).find((l) => right(l).startsWith("ROUTING SPREAD AND USAGE"))!).trimEnd();
	d.render(255);
	await tick();
	assert.match(title(), /· reply · 60 tok$/, "a reply of no conversation: its own");
	for (const t of live.reply!.tokens.slice(0, 10)) delete t.experts, delete t.expert_w;
	assert.match(title(), /· reply · 50 tok$/);
});

/** /scope/api/experts/usage's answer for `sums` (L by E): a session's (`ids`) or all chats'. */
const usageAnswer = (sums: { sum: Float32Array; hits: Int32Array; n: number; L: number; E: number }, more: object) => ({ tokens: sums.n, L: sums.L, E: sums.E,
	sum: Buffer.from(sums.sum.buffer).toString("base64"), hits: Buffer.from(sums.hits.buffer).toString("base64"), ...more });
/** `n` tokens' sums at `L` layers of `E`, all their weight on expert `e`. */
const onOne = (L: number, E: number, e: number, n: number) => ({ sum: new Float32Array(L * E).map((_, i) => (i % E === e ? n : 0)), hits: new Int32Array(L * E).map((_, i) => (i % E === e ? n : 0)), n, L, E });

test("ROUTING SPREAD AND USAGE follows EXPERTS' scope (a), both headings naming it: the session, its saved replies' sums with the reply's own added where they do not count it; all chats the server's sums alone; the reply to the token in focus", async () => {
	const L = FORTY.L, E = FORTY.E, toks = Array.from({ length: 60 }, (_, i) => tok(FORTY, i));
	// The session's two saved replies: 100 tokens, all their weight on #255 at every layer.
	const sums = onOne(L, E, 255, 100), answer = (ids: string[]) => usageAnswer(sums, { ids, replies: ids.length });
	// All chats': 50 tokens, all their weight on #7.
	const allSums = onOne(L, E, 7, 50);
	let saved = ["S0", "S1"];
	const urls: string[] = [];
	const { d, host } = dockFor(FORTY, 63, 60, { conversation: "c", fetch: (url) => (urls.push(url), url.includes("/experts/usage")
		? (url.includes("conversation=") ? answer(saved) : usageAnswer(allSums, { replies: 3412 }))
		: url.includes("/experts/specialists") ? { against: "tally", tokens: 1240, traces: 2, experts: [] } : undefined) });
	const lines = async () => { d.render(255); await tick(); await tick(); return d.render(255).map(plain).map(right).map((l) => l.trimEnd()); };
	const title = (ls: string[]) => ls.find((l) => l.startsWith("ROUTING SPREAD AND USAGE"))!.trimEnd();
	const focus = (ls: string[]) => ls.find((l) => /weight shared by ~\d+ of 256/.test(l))!.match(/weight shared by (~\d+ of 256)/)![1];
	const want = (u: Usage) => `~${Math.round(u.spread()[Math.floor(L / 2)])} of 256`;
	let ls = await lines();
	assert.ok(urls.includes("http://h/scope/api/experts/usage?model=forty&conversation=c"), "the session's sums asked for");
	assert.match(title(ls), /· session · 3 replies · 160 tok$/, "two saved and the reply shown");
	assert.ok(ls.some((l) => l.endsWith(`${LABELS.its} · session · 2 replies · 1,240 tok`)), "EXPERTS' heading: what the server counted");
	const ours = new Usage(L, E).to(toks, 59), both = ours.plus(sums);
	assert.equal(focus(ls), want(both), "the focus layer's shared by: the sums added");
	assert.notEqual(want(both), want(ours));
	saved = ["S0", "S1", "T"];   // the reply shown saved since: counted by the server, not again
	(d as any).experts.xpData.clear();
	ls = await lines();
	assert.match(title(ls), /· session · 3 replies · 100 tok$/, "no double count");
	for (let i = 0; i < 6 && host.panel !== "EXPERTS"; i++) d.handleInput("\t");
	d.handleInput("a");
	assert.equal(host.expertScope, "all");
	ls = await lines();
	assert.ok(urls.includes("http://h/scope/api/experts/usage?model=forty"), "all chats' sums asked for");
	assert.match(title(ls), /· all chats · 3,412 replies · 50 tok$/, "the saved chats: the reply shown not added");
	assert.ok(ls.some((l) => l.endsWith(`${LABELS.its} · all chats`)), "EXPERTS' heading as it was");
	const alone = new Usage(L, E).plus(allSums, false);
	assert.equal(focus(ls), want(alone), "the server's sums, as Usage fed them");
	assert.notEqual(want(alone), want(ours.plus(allSums)));
	assert.ok(!ls.some((l) => l.includes("--rebuild")), "every chat counted: no command");
	d.handleInput("a");
	assert.equal(host.expertScope, "reply");
	ls = await lines();
	assert.match(title(ls), /· reply · 60 tok$/);
	assert.ok(ls.some((l) => l.endsWith(`${LABELS.its} · reply · 60 tok`)), "EXPERTS' heading: the reply's own");
	assert.equal(focus(ls), want(ours));
	d.sel = 29;
	assert.match(title(await lines()), /· reply · 30 tok$/, "to the token in focus");
});

test("ROUTING SPREAD AND USAGE over all chats: while asked for, the layers blank; the server's sums with their replies and tokens; none counted: the command; a click on a row picks its layer", async () => {
	const L = FORTY.L, E = FORTY.E, sums = onOne(L, E, 7, 500);
	let got: any = null;
	const { d, host } = dockFor(FORTY, 63, 60, { conversation: "c", fetch: (url) => (url.includes("/experts/usage") ? got : undefined) });
	host.expertScope = "all";
	const frame = () => d.render(255).map(plain).map(right).map((l) => l.trimEnd());
	const lines = async () => { d.render(255); await tick(); await tick(); return frame(); };
	const again = async (x: any) => { got = x; (d as any).experts.xpData.clear(); (d as any).experts.xpLast.clear(); return lines(); };
	const title = (ls: string[]) => ls.find((l) => l.startsWith("ROUTING SPREAD AND USAGE"))!;
	let ls = frame();
	assert.equal(title(ls), "ROUTING SPREAD AND USAGE  weight shared by, a layer · all chats", "asked for: the scope alone");
	assert.ok(ls.some((l) => /^L\d+ +– /.test(l)) && ls.some((l) => l.includes("weight shared by –")), "the layers, a dash each");
	ls = await again(usageAnswer(sums, { replies: 3412, tokens: 1234567 }));
	assert.equal(title(ls), "ROUTING SPREAD AND USAGE  weight shared by, a layer · all chats · 3,412 replies · 1,234,567 tok");
	const part = ls.findIndex((l) => l.startsWith("ROUTING SPREAD AND USAGE"));
	assert.ok(ls.slice(part + 1).some((l) => /^L\d+ .*~1 of 256/.test(l)), "drawn: the server's sums");
	const long = "all chats · ".padEnd(60, "9");
	for (const rows of [21, 40]) assert.equal(bare(spreadPanel(tagged, { ...view(40, 256, 20, [18, 27]), counted: long }, RIGHT_L, rows)[0]).trimEnd(), `ROUTING SPREAD AND USAGE  ${long}`, "too long for the rest: what it counted alone");
	const fr = d.render(255).map(plain), y = fr.findIndex((l) => /^L\d+ /.test(right(l))), x = fr[y].lastIndexOf(" │ ") + 3;
	assert.deepEqual((d as any).handleMouse({ type: "click", button: "left", x: x + 1, y, screenX: x + 1, screenY: y, width: 255, height: 63, shift: false, alt: false, ctrl: false }), { handled: true });
	assert.equal(host.expertLayer, 0, "a click on the first row: its layer");
	{
		ls = await again({ replies: 0, tokens: 0, L: 0, E: 0, sum: "", hits: "" });
		const at = ls.findIndex((l) => l.startsWith("ROUTING SPREAD AND USAGE"));
		assert.deepEqual([ls[at], ls[at + 1].trim()], ["ROUTING SPREAD AND USAGE  all chats", "not counted · metalscope experts tally --rebuild"], "none: the command, nothing drawn");
		assert.ok(!ls.slice(at + 1).some((l) => /^L\d+ /.test(l)));
	}
	ls = await again(null);
	assert.equal(title(ls), "ROUTING SPREAD AND USAGE  weight shared by, a layer · all chats", "failed: as while asked for");
});

test("the session picker over the large board: a click on ROUTING SPREAD AND USAGE's rows under it changes nothing", async () => {
	const { d, host } = dockFor(FORTY, 60);
	host.sessions = async () => [];
	d.render(223);
	await tick();
	for (let i = 0; i < 6 && host.panel !== "MAP"; i++) d.handleInput("\t");
	const lines = d.render(223).map(plain), at = lines.findIndex((l) => right(l).startsWith("ROUTING SPREAD AND USAGE")), y = at + 3, x = lines[y].lastIndexOf(" │ ") + 3 + 31;
	d.handleInput("s");
	d.render(223);
	assert.ok((d as any).picker && at > 0, "the picker open");
	const was = host.expertLayer;
	assert.equal((d as any).handleMouse({ type: "click", button: "left", x, y, screenX: x, screenY: y, width: 223, height: 60, shift: false, alt: false, ctrl: false }), undefined);
	assert.equal(host.expertLayer, was);
});

test("large layout at its least width (223): RESIDUAL STREAM's head under MAP whole, its streams' colours in what is left, the views' names whole; five streams and more too", async () => {
	for (const streams of [4, 6, 9]) {
		const { d } = dockFor({ ...HC, name: `hc${streams}`, streams }, 60);
		d.render(223);
		await tick();
		const lines = d.render(223).map(plain), under = (l: string) => l.slice(67, 67 + 51), s = lines.findIndex((l) => under(l).startsWith("RESIDUAL STREAM"));
		assert.ok(s > 0 && !lines.some((l) => /(?<![\w-])top: (?!its )/.test(l)), `${streams}: drawn`);
		assert.match(under(lines[s]), new RegExp(`^RESIDUAL STREAM  ${streams} streams( |$)`), `${streams}: ${under(lines[s])}`);
		const names = under(lines[s + 1]).split(/ {3,}/).map((x) => x.trim()).filter(Boolean);
		assert.ok(names.length === 2 && names.every((x) => /^(spikes|largest) \((hc|layers)\)$/.test(x)), `${streams}: the views' names ${JSON.stringify(under(lines[s + 1]))}`);
	}
});
