import assert from "node:assert/strict";
import { test } from "node:test";
import { TuiAltScreen, visibleWidth } from "@earendil-works/pi-tui";
import { READ_TOP, litA, litBg, term } from "../attnbase.ts";
import { type AttnState, attnColumns, attnDoc, attnHeads, attnKeys, headTiles, attnModel, attnTotals, barChar, barScale, firstN, layerOf, nextWin, stackBar, winReach } from "../attention.ts";
import { ATTN_KEY } from "../board.ts";
import { RECIPE, capLines, colourCode, finePct } from "../draw.ts";
import { Dock } from "../dock.ts";
import { type Reads, rankOf } from "../session.ts";
import { type AttnStep, HWQ, HW_KEEP, type Live, MAX_PROMPT, type Reply, fillAttn, headShares, onEvent, promptRow, rowAsks, takeRows } from "../state.ts";
import EX from "./fixtures/attention-example.json" with { type: "json" };

// The attention screen (v): the prompt and each token's attention as the stream sends them, what it counts, and the
// screen at top's sizes.

const plain = (s: string) => s.replace(/\x1b\[[0-9;:]*m/g, "");
const text = (lines: string[]) => lines.map((l) => plain(l).replace(/^  /, "").trimEnd());
const piTheme = { fg: (_c: string, s: string) => s, bg: (_c: string, s: string) => s, bold: (s: string) => s };
const ALL: AttnState = { layer: -1, win: 0, sinks: false };
/** A window's name as the screen gives it. */
const wn = (win: number) => (win >= 1000 ? `${win / 1000}k` : `${win}`);
const range = (a: number, b: number) => Array.from({ length: b - a }, (_, x) => a + x);
/** v (0 to 1) as a float16's bits, rounded to nearest. */
const f16 = (v: number) => {
	if (!(v > 0)) return 0;
	let e = Math.floor(Math.log2(v));
	if (e < -14) return Math.round(v / 2 ** -24);
	let m = Math.round((v / 2 ** e - 1) * 1024);
	if (m === 1024) (m = 0), e++;
	return ((e + 15) << 10) | m;
};
/** Each layer's heads' weights ([L][h][source]) as the stream sends them: Hn heads, Hb a layer's float16s in base64. */
export const hb = (hs: number[][][]) => ({ Hn: hs[0].length, Hb: hs.map((layer) => {
	const k = layer[0].length, b = Buffer.alloc(2 * layer.length * k);
	layer.forEach((h, x) => h.forEach((v, y) => b.writeUInt16LE(f16(v), 2 * (x * k + y))));
	return b.toString("base64");
}) });
/** Each head's sink as the stream sends it (Hs): float16 [2 layers][16 heads] in base64, `at` index -> weight. */
const hsOf = (at: Record<number, number>) => {
	const b = Buffer.alloc(2 * 32);
	for (const [i, v] of Object.entries(at)) b.writeUInt16LE(f16(v), 2 * +i);
	return b.toString("base64");
};
/** A model's tally as [source, weight] by source, from `j0` (past the template). */
const tallied = (M: NonNullable<ReturnType<typeof attnModel>>, j0 = 3) => {
	const out: [number, number][] = [];
	for (let j = j0; j < M.known; j++) if (M.at(j) > 0) out.push([j, +(M.at(j) / 2 ** 32).toFixed(3)]);
	return out;
};
/** The panel's token's sources by layer as the band's lower block counts them (Model.sel: each row's recorded sources,
 * w from its own token), the template's left out, in order. */
const picks = (r: Reply, M: NonNullable<ReturnType<typeof attnModel>>) => (M.sel ? M.sel.L.map((m) => [...m.keys()].filter((j) => attnDoc(r)!.TK[j] !== 0)) : []);
/** The rows under a list's title on the right (attnColumns): TOTALS', or the token's sources' (under " sources read", a
 * passage's under "of N tokens · M sources"). */
const listOf = (c: { band: string[]; left?: string[]; right: string[]; lw: number; rw: number; tagAt: (x: number, y: number) => string | undefined }, tally = false) => {
	const y0 = c.right.findIndex((l) => (tally ? / TOTALS / : / sources read| of [\d,]+ tokens · [\d,]+ sources/).test(plain(l))), out: number[] = [];
	for (let y = y0 + 1; y > 0 && y < c.right.length; y++) {
		const t = c.tagAt((c.left ? c.lw + 3 : 0) + c.rw - 1, y + c.band.length);
		if (!t || !/^s:\d+:t$/.test(t)) break;
		out.push(+t.split(":")[1]);
	}
	return out;
};
/** The token's sources listed on the right: their positions, top to bottom. */
const sourcesOf = (c: Parameters<typeof listOf>[0]) => listOf(c);

// A small reply: the template (0-2), the system's line (3-5), the user's (6-7); reply tokens at 8, 9, 10. Token i is
// chosen by the row at 7 + i.
const PROMPT = [["<|im_start|>", 0], ["system", 0], ["\n", 0], [" Be", 1], [" brief", 1], ["\n", 1], [" Hi", 2], [" there", 2]];
const STEPS = [
	{ L: [[[0, 0.5], [3, 0.2], [6, 0.1], [7, 0.1]], [[4, 0.4], [6, 0.3], [1, 0.2]]], top: [[0, 0.4], [3, 0.2]] },
	{ L: [[[3, 0.3], [8, 0.5]], [[6, 0.6]]], top: [[3, 0.3]] },
	{ L: [[[6, 0.4]], [[3, 0.1], [4, 0.1]]], top: [[6, 0.2], [3, 0.1], [9, 0.3]] },
];
const attnOf = (s: (typeof STEPS)[number], layers = [3, 7]) => ({ layers, L: s.L, Lreads: layers.map(() => 4), top: s.top, reads: 4, spread: 6 });

function small(): Live {
	const live: Live = { base: "http://h", clientId: "", level: "on", connected: true, attn: true };
	onEvent(live, { type: "start", rid: "r", model: "m" });
	onEvent(live, { type: "prompt", rid: "r", n: PROMPT.length, tokens: PROMPT });
	STEPS.forEach((s, i) => onEvent(live, { type: "token", rid: "r", i, id: i, text: [" A", " B", " C"][i], p: 0.9, entropy: 0, alts: [], n_layers: 8, attn: attnOf(s) }));
	return live;
}

test("attention: the prompt event and each token's attention, packed", () => {
	const live = small(), r = live.reply!;
	assert.deepEqual(r.prompt!.text, PROMPT.map((p) => p[0]));
	assert.deepEqual([...r.prompt!.kind], PROMPT.map((p) => p[1]));
	assert.deepEqual(r.attnLayers, [3, 7]);
	const a = r.tokens[0].attn!;
	assert.equal(a.A, 4);
	assert.deepEqual([...a.src], [0, 3, 6, 7, 4, 6, 1, -1]);   // per layer, padded with -1
	assert.ok(Math.abs(a.w[4] - 0.4) < 1e-6);
	assert.ok(!("top" in a), "the mean row not kept");
	// Malformed: a kind out of range leaves the prompt out; a bad attention drops it, the token kept.
	onEvent(live, { type: "prompt", rid: "r", n: 1, tokens: [["x", 9]] });
	assert.equal(r.prompt!.text.length, PROMPT.length);
	onEvent(live, { type: "token", rid: "r", i: 3, id: 3, text: " D", p: 0.9, entropy: 0, alts: [], n_layers: 8, attn: { layers: [3, 7], L: [[[1, "x"]]], top: [] } });
	assert.equal(r.tokens.length, 4);
	assert.equal(r.tokens[3].attn, undefined);
	// An entropy sent as null (NaN): unknown, the attention kept.
	onEvent(live, { type: "token", rid: "r", i: 4, id: 4, text: " E", p: 0.9, entropy: 0, alts: [], n_layers: 8, attn: { ...attnOf(STEPS[0]), Lreads: [4, null], reads: null } });
	const e = r.tokens[4].attn!;
	assert.ok(e && Number.isNaN(e.Lreads[1]) && e.Lreads[0] === 4 && Number.isNaN(e.reads));
	// Text made safe; a prompt for the last reply while the next one runs goes to it.
	onEvent(live, { type: "start", rid: "r2", model: "m" });
	onEvent(live, { type: "token", rid: "r2", i: 0, id: 0, text: "x", p: 1, entropy: 0, alts: [], n_layers: 8 });
	onEvent(live, { type: "prompt", rid: "r", n: 1, tokens: [["a\x1bb", 2]] });
	assert.deepEqual(live.prev!.prompt!.text, ["a·b"]);
	assert.equal(live.reply!.prompt, undefined);
});

test("attention: the tally (the grid's ▀), the set-asides; the panel's token's picks and shares, w looking only so far back", () => {
	const r = small().reply!, M = attnModel(r, 2, ALL)!;
	// 3: .2 + .3 + .1; 4: .4 + .1; 6: .1 + .3 + .6 + .4; 7: .1; 8: .5 (token 0, read by token 1's row). The template a sink.
	assert.deepEqual(tallied(M), [[3, 0.6], [4, 0.5], [6, 1.4], [7, 0.1], [8, 0.5]]);
	assert.ok(Math.abs(M.aSink - 0.7) < 1e-6 && Math.abs(M.all - 3.8) < 1e-6);
	// Token 2 (its row at 9): 6 at L3, 3 and 4 at L7; of its 2 pairs user .4, sys .2.
	assert.deepEqual(picks(r, M), [[6], [3, 4]]);
	assert.ok(Math.abs(M.sh![2] - 0.2) < 1e-6 && Math.abs(M.sh![1] - 0.1) < 1e-6 && M.sh![6] === 0, `${M.sh}`);
	// w back 5: 3 and 4 (6 and 5 back) out of reach, earlier; the tally the same.
	const W = attnModel(r, 2, { ...ALL, win: 5 })!;
	assert.deepEqual(picks(r, W), [[6], []]);
	assert.ok(Math.abs(W.sh![6] - 0.1) < 1e-6 && W.sh![1] === 0, `${W.sh}`);
	assert.deepEqual(tallied(W), tallied(M));
	// One layer; up to token 1 only (stepped back).
	assert.deepEqual(tallied(attnModel(r, 2, { ...ALL, layer: 0 })!), [[3, 0.5], [6, 0.5], [7, 0.1], [8, 0.5]]);
	assert.deepEqual(tallied(attnModel(r, 1, ALL)!), [[3, 0.5], [4, 0.4], [6, 1], [7, 0.1], [8, 0.5]]);
	// TOTALS' rows, the template aside (but with a) and what is not recorded: the base (6 pairs) exactly.
	for (const [cur, sinks] of [[2, false], [2, true], [1, false], [0, true]] as const) {
		const T = attnTotals(r, cur, { ...ALL, sinks })!, m = attnModel(r, cur, { ...ALL, sinks })!;
		const sum = T.list.reduce((a, x) => a + x.v, 0) + (sinks ? 0 : m.aSink) + (T.base - m.all);
		assert.ok(Math.abs(sum - T.base) < 1e-6 && T.base === 2 * (cur + 1), `#${cur} a ${sinks}: ${sum} of ${T.base}`);
	}
	// A reply token hovered: the panel's token (its picks), the tally still the token in focus's.
	const H = attnModel(r, 2, { ...ALL, hover: "r:9" })!;
	assert.ok(H.me === 1 && H.cur === 2 && M.me === 2);
	assert.deepEqual(picks(r, H), [[3, 8], [6]]);
	assert.deepEqual(tallied(H), tallied(M));
});

test("attention: each head's weights (the stream's H) packed beside the layer's; headShares' mean over the heads is the layer's share of a cell", () => {
	// Two heads a layer: 1.5 and 0.5 times each source's weight at L3; at L7 the first head all of it, the second none.
	const live: Live = { base: "http://h", clientId: "", level: "on", connected: true, attn: true };
	onEvent(live, { type: "start", rid: "r", model: "m" });
	onEvent(live, { type: "prompt", rid: "r", n: PROMPT.length, tokens: PROMPT });
	const by = (s: (typeof STEPS)[number], L: number, k: number) => s.L[L].map((p) => p[1] * k);
	const headsOf = (s: (typeof STEPS)[number]) => [[by(s, 0, 1.5), by(s, 0, 0.5)], [by(s, 1, 2), by(s, 1, 0)]];
	STEPS.forEach((s, i) => onEvent(live, { type: "token", rid: "r", i, id: i, text: [" A", " B", " C"][i], p: 0.9, entropy: 0, alts: [], n_layers: 8, attn: { ...attnOf(s), ...hb(headsOf(s)) } }));
	const r = live.reply!, rows = r.tokens.map((t) => t.attn!);
	assert.equal(rows[0].H, 2);
	// Two bytes a weight (HWQ units).
	assert.ok(rows[0].hw instanceof Uint16Array);
	assert.deepEqual([...rows[0].hw!.slice(0, 8)].map((x) => +(x / HWQ).toFixed(3)), [0.75, 0.3, 0.15, 0.15, 0.25, 0.1, 0.05, 0.05]);   // L3: head 0's 4, head 1's
	assert.deepEqual([...rows[0].hw!.slice(8, 16)].map((x) => +(x / HWQ).toFixed(3)), [0.8, 0.6, 0.4, 0, 0, 0, 0, 0]);
	// The reply so far's L3 cell of source 3 (the worked example's 17%: .2 + .3 over 3 rows) and L7's of sources 3-4.
	const M = attnModel(r, 2, { ...ALL, layer: 0 })!, cell = (L: number, has: (j: number) => boolean) => {
		let s = 0;
		for (const [j, v] of M.perL[L]) if (has(j)) s += v / 2 ** 32;
		return s / M.counted;
	};
	for (const [L, has] of [[0, (j: number) => j === 3], [1, (j: number) => j === 3 || j === 4]] as const) {
		const hs = headShares(rows, L, has)!, mean = (hs[0] + hs[1]) / 2;
		assert.ok(Math.abs(mean - cell(L, has)) < 3e-4, `${L}: ${[...hs]} ${cell(L, has)}`);   // the heads' float16s
	}
	assert.deepEqual([...headShares(rows, 0, (j) => j === 3)!].map((x) => +x.toFixed(4)), [0.25, 0.0833]);
	assert.deepEqual([...headShares(rows, 1, (j) => j === 3 || j === 4)!].map((x) => +x.toFixed(3)), [0.4, 0]);
	// A row without heads (an older server; heads too few for its sources, the rest kept): none.
	onEvent(live, { type: "token", rid: "r", i: 3, id: 3, text: " D", p: 0.9, entropy: 0, alts: [], n_layers: 8, attn: { ...attnOf(STEPS[0]), ...hb([[[1]], [[1]]]) } });
	const d = r.tokens[3].attn!;
	assert.equal(d.A, 4);
	assert.equal(d.hw, undefined);
	assert.equal(headShares([...rows, d], 0, () => true), undefined);
});

/** The small reply with 16 heads a layer, every row the same: at L3 heads 0-11 put 90% on " Hi" (6), 12-15 10%; at L7
 * heads 0 and 1 95% (head 0 3% on the template: it kept 98%), the other 14 2%. Each layer's weight is their mean. */
function headed(h1 = [0.95, 0, 0.05], sink?: Record<number, number>, L3w?: number[]): Live {
	const live: Live = { base: "http://h", clientId: "", level: "on", connected: true, attn: true };
	onEvent(live, { type: "start", rid: "r", model: "m" });
	onEvent(live, { type: "prompt", rid: "r", n: PROMPT.length, tokens: PROMPT });
	const src = [6, 3, 0], L3 = range(0, 16).map((k) => (k < 12 ? [0.9, 0.05, 0.05] : [0.1, 0.8, 0.1]));
	const L7 = range(0, 16).map((k) => (k === 0 ? [0.95, 0, 0.03] : k === 1 ? h1 : [0.02, 0.5, 0.48]));
	const mean = (hs: number[][]) => src.map((j, x) => [j, hs.reduce((a, h) => a + h[x], 0) / 16]);
	for (let i = 0; i < 3; i++) onEvent(live, { type: "token", rid: "r", i, id: i, text: [" A", " B", " C"][i], p: 0.9, entropy: 0, alts: [], n_layers: 8,
		attn: { layers: [3, 7], L: [L3w ? src.map((j, x) => [j, L3w[x]]) : mean(L3), mean(L7)], ...hb([L3, L7]), Lreads: [4, 4], top: [[6, 0.5]], reads: 4, spread: 6, ...(sink && { Hs: hsOf(sink) }) } });
	return live;
}

test("attention heads: each head's share of the place (at rest the token's heaviest cell; a band cell hovered, its block's), a layer's the mean of its heads and the band's cell; the head shown hovered, else pinned, else the strongest; its row's sums", () => {
	const r = headed().reply!, S: AttnState = { ...ALL }, d = attnHeads(r, 2, S)!, f = (v: number) => +v.toFixed(3);   // the heads' float16s
	assert.ok(d.g?.blk === 1 && d.g.a === 6 && d.g.e === 7, `at rest the token's heaviest cell: ${d.g?.a}`);
	assert.deepEqual([...d.grid![0]].map(f), [...Array(12).fill(0.9), ...Array(4).fill(0.1)], "L3: 12 of 16 heads on it");
	assert.deepEqual([...d.grid![1]].map(f), [0.95, 0.95, ...Array(14).fill(0.02)], "L7: 2");
	// A layer's: the mean of its heads, the band's cell there (its block's tally: the token's; a cell of the reply so far).
	const M = attnModel(r, 2, S)!, band = (T: NonNullable<typeof M.sel>, L: number, j: number) => (T.L[L].get(j) ?? 0) / 2 ** 32 / T.counted;
	for (const [blk, T] of [[1, M.sel!], [0, M.T]] as const) {
		const g = blk ? d.grid! : attnHeads(r, 2, { ...S, cell: "g:0:0:6" })!.grid!;
		for (const L of [0, 1]) {
			const mean = g[L].reduce((a, v) => a + v, 0) / 16;
			assert.ok(Math.abs(mean - band(T, L, 6)) < 3e-4, `block ${blk} L${L}: ${mean} ${band(T, L, 6)}`);
		}
	}
	assert.equal(f(d.grid![0].reduce((a, v) => a + v, 0) / 16), 0.7);
	// Another cell hovered: its heads (" Be", 3: L3's last four, L7's other 14).
	const be = attnHeads(r, 2, { ...S, hover: "g:1:-1:3" })!;
	assert.deepEqual([be.grid![0][0], be.grid![0][12], be.grid![1][1], be.grid![1][2]].map(f), [0.05, 0.8, 0, 0.5]);
	// The head shown: the strongest at rest (not the user's); hovered; pinned; hovered over pinned; one not there, none.
	for (const [over, want, mine, pinned] of [[{}, [1, 0], false, false], [{ hover: "h:0:5" }, [0, 5], true, false], [{ head: "h:0:13" }, [0, 13], true, true],
		[{ head: "h:0:13", hover: "h:1:4" }, [1, 4], true, false], [{ hover: "h:2:0", head: "h:0:16" }, [1, 0], false, false]] as const) {
		const x = attnHeads(r, 2, { ...S, ...over })!;
		assert.deepEqual([x.show, x.mine, x.pinned], [want, mine, pinned], JSON.stringify(over));
	}
	// Its row: by source as the band counts (the template aside), what it kept (its row's sum over its 25: 98% for L7·h0),
	// with a its sources all of what it kept.
	const h0 = d.reads(1, 1, 0), all = attnHeads(r, 2, { ...S, sinks: true })!.reads(1, 1, 0), sum = (v: Float64Array) => v.reduce((a, x) => a + x, 0);
	assert.deepEqual([h0.js, f(sum(h0.v)), f(h0.kept), h0.best], [[6], 0.95, 0.98, 6]);
	assert.deepEqual([all.js, f(sum(all.v)), f(all.kept)], [[6, 0], 0.98, 0.98]);
	for (let k = 0; k < 16; k++) for (const L of [0, 1]) assert.ok(sum(d.reads(1, L, k).v) <= d.reads(1, L, k).kept + 1e-9 && d.reads(1, L, k).kept <= 1 + 1e-3);
});

test("attention heads: a head's sink (the stream's Hs) apart from what it did not record; what it kept by recorded's rule (a source past its row's place not kept)", () => {
	const r = headed(undefined, { 16: 0.01 }).reply!;   // L7·h0's sink 1%
	assert.equal(+(r.tokens[0].attn!.hs![16] / HWQ).toFixed(3), 0.01);
	assert.equal(headed().reply!.tokens[0].attn!.hs, undefined);   // none sent: none
	const a0 = r.tokens[0].attn!;
	assert.equal(r.hwBytes, 3 * (a0.hw!.byteLength + a0.hs!.byteLength));   // the sinks counted in HW_KEEP's bytes
	for (const t of r.tokens) t.attn!.src[1 * t.attn!.A + 2] = 999;   // L7's third source (h0's 3%) past every row's place
	const d = attnHeads(r, 2, { ...ALL, hover: "h:1:0" })!, h0 = d.reads(1, 1, 0);
	assert.deepEqual([+h0.kept.toFixed(3), +h0.sink.toFixed(3)], [0.95, 0.01]);
	const x = attnColumns(r, 2, { ...ALL, hover: "h:1:0" }, 252, 59, "truecolor")!;
	assert.match(x.right.map(plain)[2], /^L7·h0 reads 95% here · sink 1% · not recorded 4%/);
});

test("attention heads: a grid row's mean is the band's cell there (one definition), not its heads' mean", () => {
	const r = headed(undefined, undefined, [0.5, 0.1, 0.1]).reply!;   // L3's row 50% on " Hi"; its heads' mean 70%
	const R = attnColumns(r, 2, { ...ALL }, 252, 59, "truecolor")!.right.map(plain), row = R.find((l) => l.startsWith("L3 "))!;
	assert.match(row, / mean 50% *$/, row);
	const M = attnModel(r, 2, ALL)!;
	assert.equal(+((M.sel!.L[0].get(6) ?? 0) / 2 ** 32 / M.sel!.counted).toFixed(3), 0.5);
});

test("attention heads: the grid over TOTALS (whole numbers from 10, no sign; its means); a head hovered or pinned drawn in place of its layer's band row (pink), at rest none; without head weights, no grid and the band as with them at rest", () => {
	const r = headed().reply!, at = (S: AttnState) => attnColumns(r, 2, S, 252, 59, "truecolor")!;
	const c = at({ ...ALL }), R = c.right.map(plain), B = c.band.map(plain);
	assert.ok(R[2].startsWith("heads ") && R.some((l) => / TOTALS /.test(l)) && c.right.every((l) => visibleWidth(l) === c.rw), R.join("\n"));
	const row = (L: number) => R.find((l) => l.startsWith(`L${L} `))!, cells = (l: string) => l.slice(7).replace(/▕/g, " ").trim().split(/ +/);
	assert.deepEqual(cells(row(3)), [...Array(12).fill("90"), ...Array(4).fill("10"), "mean", "70%"], row(3));
	assert.deepEqual(cells(row(7)), ["95", "95", "mean", "14%"], row(7));   // 2%: colour alone
	// At rest: no head's line, no head's row, nothing pink in the grid; the band as without head weights.
	const strip = headed();
	strip.reply!.tokens.forEach((t) => t.attn && (t.attn.hw = t.attn.H = undefined));
	const o = attnColumns(strip.reply!, 2, ALL, 252, 59, "truecolor")!;
	assert.ok(!R.some((l) => /·h\d+ reads/.test(l)) && !B.some((l) => /^L\d+·h/.test(l)) && !c.right.slice(2).some((l) => l.includes(PINK_BG) || l.includes(PINK)), R.join("\n"));
	assert.ok(!o.right.map(plain).some((l) => l.startsWith("heads ")));
	assert.deepEqual(o.band, c.band);
	// Hovered or pinned: its line; its row in place of its layer's in the token's block (pink steps only, its share
	// where the rows have their first number), the reply so far's rows the layers', no row added.
	for (const S of [{ hover: "h:1:0" }, { head: "h:1:0" }]) {
		const x = at({ ...ALL, ...S }), XB = x.band.map(plain), hy = XB.findIndex((l) => l.startsWith("L7·h0")), what = JSON.stringify(S);
		assert.match(x.right.map(plain)[2], /^(▣ )?L7·h0 reads 95% here · not recorded 2%/, what);
		assert.ok(hy > 0 && x.band[hy].includes(`${PINK}\x1b[1mL7·h0`) && /95% {7}$/.test(XB[hy]) && XB[hy].indexOf("%") === XB[hy - 1].indexOf("%") && XB[hy - 1].startsWith("L3 ") && XB[hy - 5].startsWith("token") && XB[hy + 1].startsWith("    ") && XB.filter((l) => l.startsWith("L7 ")).length === 1, `${what}\n${XB.join("\n")}`);
		assert.equal(x.band.length, c.band.length, what);
		const rgb = [...x.band[hy].matchAll(/\x1b\[[34]8;2;(\d+);(\d+);(\d+)m/g)].map((m) => m.slice(1).map(Number));
		assert.ok(rgb.length > 3 && rgb.every(([, g, b]) => b >= g), `pink, no cream: ${JSON.stringify(rgb)}`);
		const L3 = at({ ...ALL, ...S, ...(S.hover ? { hover: "h:0:5" } : { head: "h:0:5" }) }).band.map(plain);
		assert.ok(L3.filter((l) => l.startsWith("L3·h5")).length === 1 && L3[L3.findIndex((l) => l.startsWith("L3·h5")) + 1].startsWith("L7 "), L3.join("\n"));
	}
	// A head's row pink by its share of each cell, not the steps (L7·h2: 50% on token 3, 48% on 0, 2% on 6): the
	// strongest full pink, 2% dim, none whitish.
	const P = at({ ...ALL, head: "h:1:2" }), py = P.band.map(plain).findIndex((l) => l.startsWith("L7·h2")), cellFg: number[][] = [];
	let fg: number[] = [];
	for (const p of P.band[py].split(/(\x1b\[[0-9;:]*m)/)) {
		const m = /^\x1b\[38;2;(\d+);(\d+);(\d+)m$/.exec(p);
		if (m) fg = m.slice(1).map(Number);
		else if (!p.startsWith("\x1b[")) for (const ch of p) if (ch === "▇") cellFg.push(fg);
	}
	const lit = cellFg.filter(([r]) => r > 30), top = lit.reduce((a, c) => (c[0] > a[0] ? c : a));
	assert.ok(lit.length >= 2 && top[0] >= 190 && lit.some(([r]) => r < 100) && lit.every(([, g]) => g <= 110), JSON.stringify(lit));
	// The place a cell of the reply so far: the head's row in that block.
	const up = at({ ...ALL, hover: "h:1:0", cell: "g:0:0:6" }), UB = up.band.map(plain), uy = UB.findIndex((l) => l.startsWith("L7·h0"));
	assert.ok(uy > 0 && UB[uy - 1].startsWith("L3 ") && UB[uy + 1].startsWith("token"), UB.join("\n"));
	assert.ok(at({ ...ALL, cell: "g:0:0:6" }).right.map(plain)[2].includes("the cell hovered"));
});

test("attention heads: a tile's text is the head line's share (one rounding) as a whole number from 10, no sign, centred; under 10, and on 2-column tiles, colour alone; under 0.5%, slate", () => {
	for (const [v, cell, line] of [[1, "100", "100%"], [0.9996, "100", "100%"], [0.9946, "99", "99%"], [0.0996, "10", "10%"], [0.0951, "", "9.5%"], [0.02, "", "2%"], [0.004, "", "0.4%"]] as const) {
		for (const [w, want] of [[252, cell], [70, ""]] as const) {
			const c = attnColumns(headed([v, 0, 1 - v]).reply!, 2, { ...ALL, hover: "h:1:1" }, w, 59, "truecolor")!, R = c.right.map(plain);
			const row = R.find((l) => l.startsWith("L7 "))!, got = w === 252 ? row.slice(14, 19) : row.slice(11, 13);
			assert.equal(got.trim(), want, `${v} at ${w}: ${row}`);
			if (w === 252) assert.equal(got, want.length === 3 ? " 100 " : want ? `  ${want} ` : "     ", `${v}: centred`);
			if (v === 0.004 && w === 252) assert.ok(c.right[R.indexOf(row)].includes("\x1b[48;2;24;27;33m"), "slate");
			assert.ok(R[2].startsWith(`L7·h1 reads ${line} here`), `${v}: ${R.join("\n")}`);
		}
	}
});

/** A reply of `nl` layers (3, 7, …) and `H` heads, every row the same: at layer l the first 4 + l heads 90% on " Hi",
 * the rest 10%. */
function heads(nl: number, H: number): Live {
	const live: Live = { base: "http://h", clientId: "", level: "on", connected: true, attn: true };
	onEvent(live, { type: "start", rid: "r", model: "m" });
	onEvent(live, { type: "prompt", rid: "r", n: PROMPT.length, tokens: PROMPT });
	const layers = range(0, nl).map((l) => 3 + 4 * l), hs = range(0, nl).map((l) => range(0, H).map((k) => (k < 4 + l ? [0.9, 0.1] : [0.1, 0.9])));
	const L = hs.map((h) => [6, 3].map((j, x) => [j, h.reduce((a, r) => a + r[x], 0) / H]));
	for (let i = 0; i < 3; i++) onEvent(live, { type: "token", rid: "r", i, id: i, text: [" A", " B", " C"][i], p: 0.9, entropy: 0, alts: [], n_layers: 48,
		attn: { layers, L, ...hb(hs), Lreads: layers.map(() => 4), top: [[6, 0.5]], reads: 4, spread: 6 } });
	return live;
}

test("attention heads: tiles as wide as the panel gives (up to 6), a gap column's right eighth apart (▕ on the tile), each underlined in the ground colour (10 x 16 at 125: 5); narrower, 2, then 1, then no gap; many layers as the band groups them; hover and click on the whole tile with its half; the head hovered pink round it (above and below where the terminal takes an underline colour)", () => {
	assert.deepEqual(headTiles(125, 10, 16, 10), { tw: 5, gap: 1, nh: 16, lpr: 1 });
	assert.deepEqual(headTiles(200, 10, 16, 10), { tw: 6, gap: 1, nh: 16, lpr: 1 }, "wider: 6 at most");
	assert.deepEqual(headTiles(70, 10, 16, 10), { tw: 2, gap: 1, nh: 16, lpr: 1 }, "narrower: 2 columns");
	assert.deepEqual(headTiles(50, 10, 16, 10), { tw: 1, gap: 1, nh: 16, lpr: 1 }, "then 1");
	assert.deepEqual(headTiles(125, 15, 64, 40, 4), { tw: 1, gap: 0, nh: 64, lpr: 4 }, "40 x 64: a column a head, as the band groups");
	assert.deepEqual(headTiles(60, 25, 64, 10), { tw: 1, gap: 0, nh: 42, lpr: 1 }, "narrow: the first that fit");
	// As drawn under a band of 10 rows a block (the middle 252x60): L3's tiles, their tags.
	const c = attnColumns(heads(10, 16).reply!, 2, { ...ALL }, 252, 60, "truecolor")!, R = c.right.map(plain), x0 = c.lw + 3, y = c.band.length + 4;
	assert.ok(R[4].startsWith("L3 ") && R[5].startsWith("L7 ") && /^ {10}0 {5}1 {5}2 /.test(R[3]), R.join("\n"));
	assert.match(R[4], /^L3 +(90 ▕ {2}){4}(10 ▕ {2}){11}10 ▕ mean 30% *$/);
	const ulAt = (l: string) => {
		let on = false;
		const out: boolean[] = [];
		for (const p of l.split(/(\x1b\[[0-9;:]*m)/)) if (p.startsWith("\x1b[")) on = p === "\x1b[4m" ? true : p === "\x1b[24m" ? false : on;
		else for (const _ of p) out.push(on);
		return out;
	}, U = ulAt(c.right[4]);
	assert.ok(!U[7] && U.slice(8, 104).every(Boolean) && !U[104], "every tile underlined, its half too");
	assert.ok(!c.right[4].includes("\x1b[58:"), "at rest the underline the ground's (its text's colour)");
	assert.equal(c.tagAt(x0 + 7, y), undefined, "the name's");
	for (let x = 8; x < 14; x++) assert.equal(c.tagAt(x0 + x, y), "h:0:0", `${x}`);
	assert.equal(c.tagAt(x0 + 14, y), "h:0:1");
	// h:1:1 hovered (L7): pink halves either side, pink underline, and the one over it (L3's tile 1).
	const ul = "\x1b[58:2::255:105:180m", ulc = term.ulc;
	term.ulc = true;
	const hv = attnColumns(heads(10, 16).reply!, 2, { ...ALL, hover: "h:1:1" }, 252, 60, "truecolor")!, H6 = plain(hv.right[5]);
	assert.ok(H6[13] === "▐" && H6[19] === "▐" && hv.right[5].includes(PINK) && hv.right[5].includes(ul) && hv.right[4].includes(ul) && !hv.right[6].includes(ul), H6);
	const top = attnColumns(heads(10, 16).reply!, 2, { ...ALL, hover: "h:0:1" }, 252, 60, "truecolor")!;
	assert.ok(top.right[3].includes(ul) && plain(top.right[4])[13] === "▐", "the first row's top: the head numbers underlined");
	assert.ok(!attnColumns(heads(10, 16).reply!, 2, { ...ALL, hover: "h:1:1" }, 252, 60, "256color")!.right.some((l) => l.includes("\x1b[58")), "256 colours: no underline colour");
	term.ulc = false;
	assert.ok(!attnColumns(heads(10, 16).reply!, 2, { ...ALL, hover: "h:1:1" }, 252, 60, "truecolor")!.right.some((l) => l.includes("\x1b[58")), "a terminal not known to: none");
	term.ulc = ulc;
	// Dense: 40 layers of 64 heads, full: a line a group of layers, a column a head.
	const d = attnColumns(heads(40, 64).reply!, 2, { ...ALL, heads: 2 }, 252, 60, "truecolor")!, DR = d.right.map(plain);
	assert.ok(DR.some((l) => /^L3-15 {3}.{64} mean \S+%/.test(l)) && d.right.every((l) => visibleWidth(l) === d.rw), DR.join("\n"));
	assert.ok(DR.some((l) => /^ {8}0 {2}3 {2}6 {2}9 {2}12 15 .* 60 *$/.test(l)), "the head numbers every 3rd");
	// 181 columns (178, one panel): 2 columns a head (more than 32 heads: no gap), numbered every other one; each head's
	// tile its own tag, the head hovered (L19·h17: V4.1's ds4 heads) pink in its group's row.
	const n = attnColumns(heads(40, 64).reply!, 2, { ...ALL, hover: "h:4:17", heads: 2 }, 178, 60, "truecolor")!, NR = n.right.map(plain);
	const ny = NR.findIndex((l) => l.startsWith("L19-31 ")), tags = new Set(range(0, 178).map((x) => n.tagAt(x, n.band.length + ny)));
	assert.ok(ny > 0 && /^ {9}0 {3}2 {3}4 .* 62 *$/.test(NR[ny - 2]) && n.right.every((l) => visibleWidth(l) === n.rw), NR.join("\n"));
	assert.ok(range(0, 64).every((k) => [...tags].some((t) => t?.endsWith(`:${k}`))) && NR[ny].slice(8 + 2 * 16, 8 + 2 * 18) === "  ▇▇", NR[ny]);
});

test("attention heads: three forms (S.heads, h): folded one line (the layers' means, then the place), compact two layers a line (▀: the upper's tile over the lower's, tagged h:L:h:L2, the stronger first; hovered, both named), full a line a layer; by default full where a line a layer fits in half the column (10 layers), else compact (40); a layer chosen, its row alone; TOTALS keeps its 6; at 255x63 and a tall narrow 120x80", () => {
	for (const [w, h, packs] of [[252, 60, 5], [118, 76, 20]] as const) {
		const at = (nl: number, H: number, S: Partial<AttnState> = {}) => {
			const St = { ...ALL, ...S }, c = attnColumns(heads(nl, H).reply!, 2, St, w, h, "truecolor")!, R = c.right.map(plain), t = R.findIndex((l) => l.startsWith(" TOTALS "));
			const g0 = R.findIndex((l) => /^(heads|L\d+·h|▣)/.test(l)), x0 = c.left ? c.lw + 3 : 0;
			assert.ok(g0 >= 0 && R.length - t >= 6 && c.right.every((l) => visibleWidth(l) === c.rw), `${w}: ${R.join("\n")}`);
			return { St, c, R, grid: R.slice(g0, t), tags: (y: number) => range(0, c.rw).map((x) => c.tagAt(x0 + x, c.band.length + g0 + y)) };
		};
		const q = at(10, 16), v = at(40, 64);
		assert.ok(q.St.hdrawn === 2 && q.grid.length === 12 && q.grid[2].startsWith("L3 ") && q.grid[11].startsWith("L39 "), `${w} 10 x 16: full\n${q.grid.join("\n")}`);
		assert.ok(v.St.hdrawn === 1 && v.grid.length === 2 + packs && v.grid.slice(2).every((l) => (l.match(/▀/g) ?? []).length === 64), `${w} 40 x 64: compact\n${v.grid.join("\n")}`);
		const tags = v.tags(2).filter(Boolean) as string[];
		assert.ok(range(0, 64).every((k) => tags.some((t) => new RegExp(`^h:\\d+:${k}:\\d+$`).test(t))), `${w}: every head its tile, both its layers: ${[...new Set(tags)].slice(0, 6)}`);
		// Folded: one line; full at 40 x 64: a line a layer where the lines allow, else grouped.
		for (const [nl, H] of [[10, 16], [40, 64]] as const) {
			const f = at(nl, H, { heads: 0 });
			assert.ok(f.St.hdrawn === 0 && f.grid.length === 1 && new RegExp(`^heads ▀{${nl}}  share on`).test(f.grid[0]) && f.tags(0).includes("h:f"), f.grid.join("\n"));
		}
		const full = at(40, 64, { heads: 2 });
		assert.ok(full.St.hdrawn === 2 && full.grid.slice(2).every((l) => /^L\d+(-\d+)? +mean \d+%/.test(l)), full.grid.join("\n"));
		// Compact at 10 x 16 (pairs of single layers: L3-7) and the tile's look: the upper layer's colour over the lower's.
		const c = at(10, 16, { heads: 1 });
		assert.ok(c.grid.length === 7 && c.grid[2].startsWith("L3-7 ") && c.tags(2).includes("h:1:4:0") && c.tags(2).includes("h:0:0:1"), c.grid.join("\n"));
		// Hovered (h:1:4:0: L7·h4 90%, over L3·h4 10%): both named, both halves pink; a layer chosen (l): its row alone, full.
		const hv = at(10, 16, { heads: 1, hover: "h:1:4:0" }), y = hv.R.findIndex((l) => l.startsWith("L3-7 "));
		assert.ok(hv.grid[0].startsWith("L3·h4 10% · L7·h4 90%") && hv.c.right[y].includes(`${PINK}${PINK_BG}▀`), hv.grid[0]);
		const one = at(10, 16, { layer: 5 }), one40 = at(40, 64, { layer: 5 });
		assert.ok(one.grid.length === 3 && /^L23 +(\d\d ▕ +)+/.test(one.grid[2]) && one40.grid.length === 3 && one40.grid[2].startsWith("L23 "), [...one.grid, ...one40.grid].join("\n"));
	}
});

test("attention heads: no reading-from strip; the grid over TOTALS while TOTALS keeps 6 lines (255x63: the band 24 lines, TOTALS 20 rows; a band of 10 rows a block, 11); the place follows the band cell hovered in either block; without head weights the lines TOTALS'", () => {
	const strip = (live: Live) => (live.reply!.tokens.forEach((t) => t.attn && (t.attn.hw = t.attn.H = undefined)), live);
	const at = (live: Live, h: number, S: AttnState = ALL) => attnColumns(live.reply!, 2, S, 252, h, "truecolor")!;
	const tot = (R: string[]) => R.findIndex((l) => l.startsWith(" TOTALS "));
	for (const [h, band, col] of [[59, 24, 35], [60, 34, 26]] as const) {
		const c = at(heads(10, 16), h), R = c.right.map(plain);
		assert.ok(c.band.length === band && R.length === col && R[1].startsWith("set aside") && R[2].startsWith("heads  share on tokens 6–6 · the token's heaviest cell") && R[13].startsWith("L39 ") && tot(R) === 14, R.join("\n"));
	}
	for (const h of [59, 60]) for (const live of [heads(10, 16), strip(heads(10, 16))]) {
		const X = at(live, h).right.map(plain), hw = !!live.reply!.tokens[0].attn?.hw;
		assert.ok(!X.some((l) => /reading from|← \d+ tokens/.test(l)) && X.some((l) => l.startsWith("heads ")) === hw && (hw || tot(X) === 2), `${h} ${hw}: ${X.join("\n")}`);
	}
	for (const cell of ["g:1:0:6", "g:0:0:6", "g:1:-1:6", "g:0:-1:6"]) assert.ok(at(heads(10, 16), 59, { ...ALL, cell }).right.map(plain)[2].includes("the cell hovered"), cell);
	// Short of lines, the layers as the band groups them, TOTALS its 6; a token pinned (its sources too: 12), no grid.
	const g40 = at(heads(10, 16), 40).right.map(plain), g38 = at(heads(10, 16), 40, { ...ALL, pin: true }).right.map(plain);
	assert.ok(g40.some((l) => l.startsWith("L3-7 ")) && g40.length - tot(g40) >= 6 && !g38.some((l) => l.startsWith("heads ")), [...g40, "", ...g38].join("\n"));
	// A head of a grouped band row: that row its own (that layer's head alone), the other block's kept.
	const b40 = at(heads(10, 16), 40).band.map(plain), h40 = at(heads(10, 16), 40, { ...ALL, head: "h:9:0" }).band.map(plain), n = (B: string[], s: string) => B.filter((l) => l.startsWith(s)).length;
	assert.ok(n(b40, "L35-39 ") === 2 && n(h40, "L35-39 ") === 1 && n(h40, "L39·h0") === 1, h40.join("\n"));
	// Streaming: each frame from the newest token (its place).
	assert.match(attnColumns(headed().reply!, 2, ALL, 252, 59, "truecolor")!.right.map(plain).find((l) => l.startsWith("L3 "))!, /70% *$/);
});

test("attention heads: a passage over prompt rows without head weights (read from the trace or lent by another): the grid's one line saying so, TOTALS the rest, no throw; over the reply's rows, the grid; a reply with none at all, nothing", () => {
	const live = headed(), r = live.reply!, at = (S: AttnState) => attnColumns(r, 2, S, 252, 59, "truecolor")!.right.map(plain);
	onEvent(live, { type: "prompt_attn", rid: "r", at: 5, rows: [attnOf({ L: [[[1, 0.2], [5, 0.5]], [[0, 0.3]]], top: [[1, 0.2]] }), attnOf({ L: [[[3, 0.4]], [[1, 0.1]]], top: [[3, 0.4]] })] });
	r.cached = { from: 7, lenders: [{ trace: "t0", read_from: 0, to: 7 }] };
	const mixed = at({ ...ALL, sel: [6, 9] }), reply = at({ ...ALL, sel: [8, 10] });
	const k = mixed.findIndex((l) => l.startsWith("heads "));
	assert.ok(mixed[k].startsWith("heads  no head weights for these rows") && mixed[k + 1].startsWith(" TOTALS ") && mixed.filter((l) => l.startsWith("heads")).length === 1, mixed.join("\n"));
	assert.ok(reply.some((l) => l.startsWith("heads  share on")), reply.join("\n"));
	const bare = headed();
	bare.reply!.tokens.forEach((t) => t.attn && (t.attn.hw = t.attn.H = undefined));
	assert.ok(!attnColumns(bare.reply!, 2, ALL, 252, 59, "truecolor")!.right.map(plain).some((l) => l.startsWith("heads")), "none at all: nothing");
});

test("attention heads: a click on a tile pins its head, again lets it go, esc lets it go; the band cell hovered stays its place on the way; esc names it; h steps the forms (a compact tile pins its stronger layer; a click on the folded line unfolds)", () => {
	const live = headed(), { send, move, click, d, rest } = screenOf(live, 255, 63), S = (d as any).attn as AttnState;
	let s = send("v");
	assert.ok(s.map(plain).some((l) => l.includes("heads  share on")) && !plain(s.at(-1)!).includes("h heads"), s.map(plain).join("\n"));
	const c = attnColumns(live.reply!, 2, { ...ALL }, 252, 59, "truecolor")!, where = (t: string, cc = c) => {
		for (let y = 0; y < 59; y++) for (let x = 0; x < 252; x++) if (cc.tagAt(x, y) === t) return [x + 2, y + 2] as const;
		throw new Error(t);
	};
	click(...where("h:0:5"));
	assert.equal(S.head, "h:0:5");
	s = move(...where("g:1:0:3"));
	assert.ok(S.moving && S.cell === undefined && s.map(plain).some((l) => l.includes("▣ L3·h5 reads 90% here")), "on the way: the grid's place as it was");
	s = rest();
	assert.ok(!S.moving && S.cell === "g:1:0:3" && s.map(plain).some((l) => l.includes("▣ L3·h5 reads 5% here")), "pinned; another place hovered, at rest");
	s = move(...where("h:1:2"));
	assert.ok(S.cell === "g:1:0:3" && s.map(plain).some((l) => l.includes("L7·h2 reads 50% here")), "the place kept over the grid");
	const [hx, hy] = where("h:0:5");
	click(hx + 1, hy);   // anywhere on the tile (another column: not a double click)
	assert.equal(S.head, undefined, "again: let go");
	click(...where("h:0:5"));
	assert.ok(plain(send("").at(-1)!).includes("esc unpin L3·h5"), "the key line names the head pinned");
	send("\x1b");
	assert.ok(S.head === undefined && (d as any).attnPage, "esc lets it go, the screen stays");
	// h: folded (one line: the layers' means, then the place), compact (L3-7), full again, each named on the key line.
	const form = () => S.heads, grid = (s: string[]) => s.map(plain).filter((l) => /│ (heads|L\d)/.test(l)).map((l) => l.slice(l.lastIndexOf("│") + 2).trimEnd());
	assert.ok(plain(send("").at(-1)!).includes("h heads folded"));
	s = send("h");
	assert.ok(form() === 0 && grid(s).length === 1 && /^heads ▀▀  /.test(grid(s)[0]) && plain(s.at(-1)!).includes("h heads compact"), grid(s).join("\n"));
	s = send("h");
	assert.ok(form() === 1 && grid(s).some((l) => l.startsWith("L3-7 ")) && plain(s.at(-1)!).includes("h heads full"), grid(s).join("\n"));
	// A compact tile, h0's (tagged h:L:0:L2, L its stronger layer at the place): a click pins L.
	const cc = attnColumns(live.reply!, 2, { ...S }, 252, 59, "truecolor")!, t0 = range(0, 59 * 252).map((i) => cc.tagAt(i % 252, Math.floor(i / 252))).find((t) => /^h:\d:0:\d$/.test(t ?? ""))!;
	click(...where(t0, cc));
	assert.ok(S.head === t0.slice(0, 5) && plain(send("").at(-1)!).includes(`esc unpin L${[3, 7][+t0[2]]}·h0`), `${t0} ${S.head}`);
	send("\x1b");
	s = send("h");
	assert.ok(form() === 2 && grid(s).some((l) => l.startsWith("L3 ")) && grid(s).some((l) => l.startsWith("L7 ")), grid(s).join("\n"));
	// Folded, a click on its line unfolds (as it fits); a hover there does nothing.
	send("h");
	const f = attnColumns(live.reply!, 2, { ...ALL, heads: 0 }, 252, 59, "truecolor")!, fat = (() => {
		for (let y = 0; y < 59; y++) for (let x = 0; x < 252; x++) if (f.tagAt(x, y) === "h:f") return [x + 2, y + 2] as const;
		throw new Error("h:f");
	})();
	s = move(...fat);
	assert.ok(grid(s).length === 1 && S.cell === "g:1:0:3", "hovered: nothing");
	click(...fat);
	assert.ok(form() === undefined && grid(send("")).some((l) => l.startsWith("L7 ")), "clicked: unfolded");
});

/** Three tokens, each reading one source: " Hi" (6), " there" (7), the reply's " A" (8); `n` of them (fewer: still streaming). */
function three(n = 3): Live {
	const live: Live = { base: "http://h", clientId: "", level: "on", connected: true, attn: true };
	onEvent(live, { type: "start", rid: "r", model: "m" });
	onEvent(live, { type: "prompt", rid: "r", n: PROMPT.length, tokens: PROMPT });
	[6, 7, 8].slice(0, n).forEach((j, i) => onEvent(live, { type: "token", rid: "r", i, id: i, text: [" A", " B", " C"][i], p: 0.9, entropy: 0, alts: [], n_layers: 8,
		attn: { layers: [3, 7], L: [[[j, 0.6]], [[j, 0.6]]], Lreads: [4, 4], top: [[j, 0.6]], reads: 4, spread: 6 } }));
	return live;
}

test("attention colours: pink the selection (the token picked solid, underlined; its name's chips) and what is pointed at; amber what is read in scope (nothing picked: the whole reply's, TOTALS'; a token picked: its reads), never solid; a hover on the selection pink text on its wash; streaming, the reply so far", () => {
	const ramp = new Set(range(0, 7).map((k) => colourCode(litBg(litA(k / 6, READ_TOP)), "truecolor", true)));
	const lit = (s: string, t: string) => ramp.has(new RegExp(`(\\x1b\\[48;2;[\\d;]+m)(\\x1b\\[1m)?[^\\x1b]*${t}`).exec(s)?.[1] ?? "");
	const at = (live: Live, S: Partial<AttnState>, cur = 2) => attnColumns(live.reply!, cur, { ...ALL, ...S }, 252, 59, "truecolor")!;
	const left = (c: ReturnType<typeof at>) => c.left!.join("\n"), all = (c: ReturnType<typeof at>) => [...c.band, ...c.left!, ...c.right].join("\n");
	const dots = (c: ReturnType<typeof at>) => c.right.map(plain).filter((l) => /^● +\d/.test(l)).length;
	// Nothing picked: the whole reply's reads lit, no token marked, no ● in TOTALS; nothing pink.
	const whole = at(three(), { follow: true }), L = left(whole);
	assert.ok(lit(L, "Hi") && lit(L, " there") && lit(L, "A") && !L.includes("\x1b[4m") && dots(whole) === 0 && !all(whole).includes("255;105;180"), L);
	// Picked (stepped, or pinned): its reads alone, amber, none solid; it solid pink and underlined, the session's only
	// pink; its name pink on the now line and the band's title.
	for (const S of [{}, { follow: true, pin: true }]) {
		const c = at(three(), S), P = c.left!.slice(1).join("\n"), now = c.right.find((l) => plain(l).startsWith("now "))!;
		assert.ok(lit(P, "A") && !lit(P, "Hi") && !lit(P, " there") && P.includes(`${MARK}\x1b[1m C`) && dots(c) > 0, JSON.stringify(S));
		assert.ok(P.split(PINK_BG).length === 2 && !P.includes(AMBER_BG) && now.includes(`${PINK_BG}\x1b[1m C `) && c.band[0].includes(`${PINK_BG}\x1b[1m token `), `${JSON.stringify(S)}: the pick the one pink, no read solid`);
	}
	// A source hovered: pink there; the token picked hovered (its source row): pink text on the hover's wash, underlined.
	assert.ok(left(at(three(), { follow: true, pin: true, hover: "s:8:t" })).split(PINK_BG).length === 3);
	const hs = left(at(three(), { follow: true, pin: true, hover: "s:10:t" }));
	assert.ok(/38;2;255;105;180m\x1b\[48;2;[\d;]+m\x1b\[4m\x1b\[1m C/.test(hs) && !hs.includes(PINK_BG), hs);
	// A head pinned: pink kept at rest (its tile, its source underlined in the session).
	const hd = at(headed(), { head: "h:0:0", follow: true });
	assert.ok(hd.right.some((l) => l.includes(PINK)) && /38;2;255;105;180m(\x1b\[48;2;[\d;]+m)?\x1b\[4m/.test(left(hd)) && !left(hd).includes(PINK_BG));
	// Streaming, nothing picked: the reply so far (two tokens: " Hi" and " there", not yet " A").
	const so = left(at(three(2), { follow: true }, 1));
	assert.ok(lit(so, "Hi") && lit(so, " there") && !lit(so, "A"), so);
	// The dock: open (nothing picked), → picks the newest, ← the one before, esc the whole reply again.
	const { send } = screenOf(three(), 255, 63), sess = (s: string[]) => s.slice(s.findIndex((l) => plain(l).includes(" SESSION ")), -2).map((l) => l.slice(0, l.indexOf("│"))).join("\n");
	let s = send("v");
	assert.ok(lit(sess(s), "Hi") && lit(sess(s), "A") && !plain(s.at(-1)!).includes("esc"), plain(s.at(-1)!));
	s = send("\x1b[C");
	assert.ok(lit(sess(s), "A") && !lit(sess(s), "Hi") && plain(s.at(-1)!).includes("esc whole reply") && plain(s[0]).includes("paused at #2"), plain(s[0]));
	s = send("\x1b[D");
	assert.ok(lit(sess(s), " there") && !lit(sess(s), "A"));
	s = send("\x1b");
	assert.ok(lit(sess(s), "Hi") && lit(sess(s), " there") && lit(sess(s), "A") && !plain(s[0]).includes("paused"));
});

test("attention heads: a head pinned scrolls the session to its heaviest source once; the wheel then moves the session and it stays", () => {
	const { live, g, tok, layers } = written(1500, 60);
	for (let i = 0; i < g; i++) {
		const t: any = tok(i);
		Object.assign(t.attn, hb(layers.map(() => range(0, 4).map(() => range(0, 25).map((x) => (x === 3 ? 0.9 : 0.1 / 24))))));
		onEvent(live, t);
	}
	const { send, click, wheel } = screenOf(live, 255, 63);
	send("v");
	const c = attnColumns(live.reply!, g - 1, { ...ALL }, 252, 59, "truecolor")!, where = (t: string) => {
		for (let y = 0; y < 59; y++) for (let x = 0; x < 252; x++) if (c.tagAt(x, y) === t) return [x + 2, y + 2] as const;
		throw new Error(t);
	};
	const sess = (s: string[]) => {
		const P = s.map(plain), k = P.findIndex((l) => l.includes(" SESSION "));
		return { k, lines: P.slice(k + 1, k + 30).map((l) => l.slice(0, l.indexOf("│")).trimEnd()) };
	};
	const s0 = sess(send(""));
	const pinned = sess((click(...where("h:0:0")), send("")));
	assert.notDeepEqual(pinned.lines, s0.lines, "pinned: scrolled to its place");
	for (let n = 0; n < 8; n++) wheel(10, pinned.k + 6, 1);
	const after = sess(send("")), again = sess(send(""));
	assert.deepEqual(after.lines.slice(0, 5), pinned.lines.slice(24, 29), "the wheel's 24 lines down");
	assert.deepEqual(again.lines, after.lines, "and it stays");
});

test("attention heads: a head pinned while the reply streams scrolls the session once, not again for each new token's heaviest source", () => {
	const { live, tok, layers } = written(1500, 80), heads = (t: any) => (Object.assign(t.attn, hb(layers.map(() => range(0, 4).map(() => range(0, 25).map((x) => (x === 6 ? 0.9 : 0.1 / 24)))))), t);
	for (let i = 0; i < 60; i++) onEvent(live, heads(tok(i)));
	const { send, click } = screenOf(live, 255, 63);
	send("v");
	const c = attnColumns(live.reply!, 59, { ...ALL }, 252, 59, "truecolor")!, where = (t: string) => {
		for (let y = 0; y < 59; y++) for (let x = 0; x < 252; x++) if (c.tagAt(x, y) === t) return [x + 2, y + 2] as const;
		throw new Error(t);
	};
	const sess = (s: string[]) => {
		const P = s.map(plain), k = P.findIndex((l) => l.includes(" SESSION "));
		return P.slice(k + 1, k + 30).map((l) => l.slice(0, l.indexOf("│")).trimEnd());
	};
	click(...where("h:0:0"));
	const pinned = sess(send("")), views = new Set<string>(), view = (l: string[]) => l.slice(1, 12).join("\n").replace(/ *\d+(\.\d+)?%/g, "");
	for (let i = 60; i < 70; i++) onEvent(live, heads(tok(i))), views.add(view(sess(send(""))));
	assert.ok(views.size === 1 && views.has(view(pinned)), `the view held: ${[...views].join(" | ")}`);
});

test("attention heads: the band cell the grid and session follow let go with the hover's rest: off the band onto the session, a token step, l w a; kept over a head's tile (the cell, not one passed on the way)", () => {
	const live = headed(), { send, move, d, rest } = screenOf(live, 255, 63), S = (d as any).attn as AttnState;
	send("v");
	const c = attnColumns(live.reply!, 2, { ...ALL }, 252, 59, "truecolor")!, where = (t: string) => {
		for (let y = 0; y < 59; y++) for (let x = 0; x < 252; x++) if (c.tagAt(x, y) === t) return [x + 2, y + 2] as const;
		throw new Error(t);
	};
	move(...where("g:1:0:3")), rest();
	assert.ok(S.cell === "g:1:0:3" && S.still === "g:1:0:3");
	move(...where("g:1:0:4"));
	move(...where("h:1:2"));
	assert.ok(!S.moving && S.cell === "g:1:0:3" && S.still === "g:1:0:3", "over a tile: the cell kept, not the one passed");
	const at = (d as any).attnAt, src = (() => {
		for (let y = 0; y < 59; y++) for (let x = 0; x < 252; x++) if (/^[rp]:\d+$/.test(at.tagAt(x, y) ?? "")) return [x + at.x, y + at.y] as const;
		throw new Error("no source");
	})();
	move(...src);
	assert.ok(S.cell === undefined && S.still === undefined, "onto a source: let go");
	for (const k of ["l", "w", "a", "\x1b[D"]) {
		move(...where("g:1:0:3")), rest();
		send(k);
		assert.ok(S.cell === undefined && S.still === undefined && !S.moving, `${JSON.stringify(k)}: let go`);
	}
});

test("attention heads: rows whose heads' weights were let go past HW_KEEP: the grid's line says how many tokens keep them", () => {
	const nl = 40, H = 64, layers = range(0, nl), L = layers.map(() => range(0, 25).map((x) => [x, 0.04]));
	const enc = hb(layers.map(() => range(0, H).map(() => range(0, 25).map(() => 0.04))));
	const live: Live = { base: "http://h", clientId: "", level: "on", connected: true, attn: true };
	onEvent(live, { type: "start", rid: "r", model: "m" });
	onEvent(live, { type: "prompt", rid: "r", n: 600, tokens: range(0, 600).map((j) => [` p${j}`, 2]) });
	const fit = Math.floor(HW_KEEP / (nl * H * 25 * 2)), n = fit + 38;
	for (let i = 0; i < n; i++) onEvent(live, { type: "token", rid: "r", i, id: i, text: ` r${i}`, p: 0.9, entropy: 0, alts: [], n_layers: 48, attn: { layers, L, ...enc, Lreads: layers.map(() => 4), top: [[1, 0.1]], reads: 4, spread: 6 } });
	const at = (cur: number) => attnColumns(live.reply!, cur, { ...ALL }, 252, 59, "truecolor")!.right.map(plain).find((l) => l.startsWith("heads"));
	assert.ok((at(0) ?? "").startsWith(`heads  head weights kept on the newest ${fit.toLocaleString("en")} tokens`), at(0) ?? "");
	assert.match(at(n - 1) ?? "", /^(heads  share on|L\d+·h\d+)/);
});

/** A reply on a prompt of `n` tokens with 40 layers of 64 heads (128 kB a row: HW_KEEP holds `fit`); `at(heads)` a row's attention. */
function wide(n: number) {
	const nl = 40, H = 64, layers = range(0, nl), L = layers.map(() => range(0, 25).map((x) => [x, 0.04])), row = nl * H * 25 * 2;
	const enc = hb(layers.map(() => range(0, H).map(() => range(0, 25).map(() => 0.04)))), at = (heads: boolean) => ({ layers, L, ...(heads ? enc : {}), Lreads: layers.map(() => 4), top: [[1, 0.1]], reads: 4, spread: 6 });
	const live: Live = { base: "http://h", clientId: "", level: "on", connected: true, attn: true };
	onEvent(live, { type: "start", rid: "r", model: "m" });
	onEvent(live, { type: "prompt", rid: "r", n, tokens: range(0, n).map((j) => [` p${j}`, 2]) });
	const tok = (i: number, heads = true) => ({ type: "token", rid: "r", i, id: i, text: ` r${i}`, p: 0.9, entropy: 0, alts: [], n_layers: 48, attn: at(heads) });
	return { live, at, tok, row, fit: Math.floor(HW_KEEP / row) };
}

test("attention heads: one byte budget (HW_KEEP) for the heads' weights over a reply's rows: its tokens' the newest kept (the oldest let go, marked; every third without heads); its prompt rows' let go first, and never a token's", () => {
	const { live, at, tok, fit } = wide(600), n = 3 * Math.ceil(fit * 0.6);   // with heads: more than fit
	onEvent(live, { type: "prompt_attn", rid: "r", at: 499, rows: range(0, 100).map(() => at(true)) });
	for (let i = 0; i < n; i++) onEvent(live, tok(i, i % 3 !== 2));
	const r = live.reply!, held = () => [...r.tokens.map((t) => t.attn), ...(r.rows?.got.values() ?? []), ...r.promptAttn!.steps].filter((a) => a?.hw) as AttnStep[];
	const bytes = () => held().reduce((a, st) => a + st.hw!.byteLength, 0), toks = () => r.tokens.filter((t) => t.attn?.hw).length;
	assert.ok(bytes() <= HW_KEEP && bytes() === r.hwBytes && held().length === fit && toks() === fit, `${bytes()} ${r.hwBytes} ${held().length} ${toks()}`);
	assert.ok(r.promptAttn!.steps.every((st) => !st!.hw && !st!.hwCut), "the prompt rows' let go first (unmarked: not the tokens' note)");
	assert.ok(r.tokens[n - 2].attn!.hw && !r.tokens[0].attn!.hw && r.tokens[0].attn!.hwCut && !r.tokens[2].attn!.hwCut, "the newest kept, the oldest let go");
	r.rows = { got: new Map(), asked: new Set(), kept: new Map() };
	takeRows(r, "t:0", { at: 0, rows: range(0, 128).map(() => at(true)) });
	assert.ok(bytes() === r.hwBytes && toks() === fit && r.tokens[n - 2].attn!.hw, "prompt rows read by range: no token's let go for them");
});

test("attention heads: the rows holding head weights queued without what was let go elsewhere (prompt rows dropped or read again): the queues stay within twice what they hold", () => {
	const layers = [0, 1], live: Live = { base: "http://h", clientId: "", level: "on", connected: true, attn: true };
	const at = () => ({ layers, L: layers.map(() => [[0, 0.5], [1, 0.5]]), ...hb(layers.map(() => [[0.5, 0.5], [0.5, 0.5]])), Lreads: [1, 1], top: [[0, 0.5]], reads: 1, spread: 1 });
	onEvent(live, { type: "start", rid: "r", model: "m" });
	onEvent(live, { type: "prompt", rid: "r", n: 3, tokens: [["a", 2], ["b", 2], ["c", 2]] });
	for (let i = 0; i < 12288; i++) onEvent(live, { type: "token", rid: "r", i, id: i, text: " x", p: 0.9, entropy: 0, alts: [], n_layers: 8, attn: at() });
	const r = live.reply!;
	r.rows = { got: new Map(), asked: new Set(), kept: new Map() };
	for (let k = 0; k < 40; k++) takeRows(r, `t:${(k % 3) * 1000}`, { at: (k % 3) * 1000, rows: range(0, 1000).map(at) });
	const held = r.tokens.filter((t) => t.attn?.hw).length;
	assert.ok(held === 12288 && r.hwQ!.q.length <= 2 * held && r.hwP!.q.length <= 2 * r.rows.got.size, `${held} ${r.hwQ!.q.length} ${r.hwP!.q.length}`);
});

test("attention heads: an edit's reply counts only its own tokens' head weights, not the ones it continues (its reply's to count and keep), however long it runs; tokens cut by its end let theirs go", () => {
	const layers = [0, 1], live: Live = { base: "http://h", clientId: "", level: "on", connected: true, attn: true };
	const at = () => ({ layers, L: layers.map(() => [[0, 0.5], [1, 0.5]]), ...hb(layers.map(() => [[0.5, 0.5], [0.5, 0.5]])), Lreads: [1, 1], top: [[0, 0.5]], reads: 1, spread: 1 });
	const tok = (rid: string, i: number) => ({ type: "token", rid, i, id: i, text: " x", p: 0.9, entropy: 0, alts: [], n_layers: 8, attn: at() });
	onEvent(live, { type: "start", rid: "r", model: "m" });
	onEvent(live, { type: "prompt", rid: "r", n: 3, tokens: [["a", 2], ["b", 2], ["c", 2]] });
	for (let i = 0; i < 300; i++) onEvent(live, tok("r", i));
	onEvent(live, { type: "end", rid: "r", n_tokens: 300 });
	const base = live.reply!, was = base.hwBytes;
	onEvent(live, { type: "start", rid: "e", model: "m", edit: { of: "r", at: 150 } });
	for (let i = 0; i < 4106; i++) onEvent(live, tok("e", i));
	const e = live.reply!, own = e.tokens.filter((t) => t.i >= 150 && t.attn?.hw).reduce((a, t) => a + t.attn!.hw!.byteLength, 0);
	assert.ok(e !== base && base.tokens.every((t) => t.attn?.hw) && base.hwBytes === was && e.hwBytes === own, `${base.hwBytes} ${was} ${e.hwBytes} ${own}`);
	// Its end cutting tokens past it: theirs let go too.
	onEvent(live, { type: "end", rid: "e", n_tokens: 4096 });
	const kept = e.tokens.filter((t) => t.i >= 150 && t.attn?.hw).reduce((a, t) => a + t.attn!.hw!.byteLength, 0);
	assert.ok(kept < own && e.hwBytes === kept, `${e.hwBytes} ${kept}`);
});

test("attention: a passage's reads kept on the passage (let go with it), not among the rows' (D.rd) as its rows come in", () => {
	const { live, g, tok, layers } = written(3000, 20);
	for (let i = 0; i < g; i++) onEvent(live, tok(i));
	const r = live.reply!, S: AttnState = { ...ALL, sel: [1000, 1299] }, means = new Set<object>();
	r.rows = { got: new Map(), asked: new Set(), kept: new Map() };
	const row = (x: number) => ({ layers, L: layers.map(() => [[Math.max(0, x - 1), 0.5], [x % 97, 0.2]]), Lreads: layers.map(() => 1), top: [[0, 0.5]], reads: 1, spread: 1 });
	for (let q = 999; q < 1299; q += 30) {
		takeRows(r, `t:${q}`, { at: q, rows: range(q, Math.min(q + 30, 1299)).map(row) });
		attnColumns(r, g - 1, structuredClone(S), 252, 59, "truecolor");
		means.add(attnDoc(r)!.pass!.st!);
	}
	const D = attnDoc(r) as any;
	assert.ok(means.size === 10 && ![...(D.rd?.keys() ?? [])].some((st) => means.has(st)) && D.pass.rd.size === 1, `${means.size} ${D.rd?.size}`);
});

test("attention: an answer without heads' weights for a range also asked with them (in flight) leaves that ask counted", () => {
	const { live, at, tok } = wide(2000), r = live.reply!;
	for (let i = 0; i < 20; i++) onEvent(live, tok(i));
	r.done = true;
	const a = rowAsks(r, "t", 0, [], [[1000, 1010]], 8).filter((x) => x.from <= 999 && x.to > 999), b = rowAsks(r, "t", 0, [], [[1000, 1010]], 8, [1000, 1010]);
	assert.ok(a.length === 1 && a[0].heads === false && b.length === 1 && b[0].heads === undefined && a[0].from === b[0].from, JSON.stringify([a, b]));
	takeRows(r, `t:${a[0].from}`, { at: a[0].from, rows: range(a[0].from, a[0].to).map(() => at(false)) }, false);
	assert.equal(r.rows!.wait!.get(`t:${b[0].from}`), 10);
	takeRows(r, `t:${b[0].from}`, { at: b[0].from, rows: range(b[0].from, b[0].to).map(() => at(true)) }, true);
	assert.ok(!r.rows!.wait!.size && range(999, 1009).every((q) => r.rows!.got.get(q)!.hw));
});

test("attention heads: drawn from the Doc's caches as from nothing while the budget lets an older token's heads go (a token pinned, a head hovered), after its tokens' attention came late (fillAttn: the newest kept), and with heads hovered over many rows (the caches kept small)", () => {
	const { live, tok, fit } = wide(2000), r = live.reply!, n = fit + 38;   // token 40's heads kept, 20 more let them go
	for (let i = 0; i < n; i++) onEvent(live, tok(i));
	const drawn = (cur: number, S: AttnState) => {
		const c = attnColumns(r, cur, structuredClone(S), 252, 59, "truecolor")!;
		return [...c.band, ...(c.left ?? []), ...c.right].map(plain);
	};
	const same = (cur: number, S: AttnState, what: string) => {
		const done = r.done;
		r.done = true;   // TOTALS in order at once (live, they move a place a draw)
		const a = drawn(cur, S), D = attnDoc(r) as any;
		delete D.hc, delete D.hg0, delete D.rd, delete D.acc;
		assert.deepEqual(a, drawn(cur, S), what);
		r.done = done;
	};
	const S: AttnState = { ...ALL, pin: true };
	drawn(40, S), drawn(40, { ...S, hover: "h:3:4" });
	assert.ok(r.tokens[40].attn!.hw);
	for (let i = n; i < n + 20; i++) onEvent(live, tok(i));
	assert.ok(!r.tokens[40].attn!.hw && r.tokens[n + 19].attn!.hw);
	same(40, S, "pinned, its heads let go since");
	same(40, { ...S, hover: "h:3:4" }, "a head hovered");
	// Its first half's attention from its trace: the newest tokens keep their heads.
	const half = r.tokens.slice(0, 160).map((t) => t.i);
	for (const t of r.tokens.slice(0, 160)) delete t.attn;
	drawn(n + 19, ALL);
	fillAttn(r, half.map((i) => tok(i)));
	assert.ok(r.tokens[n + 19].attn!.hw && !r.tokens[0].attn!.hw && r.tokens.filter((t) => t.attn?.hw).length === fit, "the newest kept");
	same(n + 19, ALL, "after fillAttn");
	// Every head of a layer hovered, every token's row hovered: the caches hold a few.
	const D = attnDoc(r) as any;
	for (let h = 0; h < 64; h++) drawn(n + 19, { ...ALL, hover: `h:0:${h}` });
	assert.ok(D.hc.m.size <= 8, `${D.hc.m.size}`);
	for (let i = 0; i < 300; i++) drawn(n + 19, { ...ALL, hover: `r:${2000 + i}` });
	assert.ok(D.rd.size <= 64, `${D.rd.size}`);
	// The heads' scratch array kept as the reply streams (room past NTOK).
	drawn(n + 19, { ...ALL, head: "h:0:0" });
	const acc = D.acc;
	onEvent(live, tok(n + 20)), drawn(n + 20, { ...ALL, head: "h:0:0" });
	assert.ok(acc && D.acc === acc);
});

test("attention heads: with a head pinned, a token step scrolls the session to the head's heaviest source for the new token (once); the token keys move freely", () => {
	const CTX = 3000, live: Live = { base: "http://h", clientId: "", level: "on", connected: true, attn: true }, NL = 4;
	onEvent(live, { type: "start", rid: "r", model: "m" });
	onEvent(live, { type: "prompt", rid: "r", n: CTX, tokens: range(0, CTX).map((j) => [j < 3 ? "<|im_start|>" : j % 9 === 0 ? "\n" : ` p${j}`, j < 3 ? 0 : 2]) });
	// Head 0 all but on one far source, another each token.
	const spot = (i: number) => 100 + ((i * 977) % (CTX - 300));
	for (let i = 0; i < 60; i++) {
		const q = CTX + i - 1, src = [q, q - 1, spot(i), ...range(0, 22).map((x) => 50 + x * 120 + (i % 7))];
		const hs = range(0, NL).map(() => range(0, 4).map((h) => src.map((_, x) => (h === 0 ? (x === 2 ? 0.9 : 0.004) : x === 2 ? 0.1 : 0.04))));
		onEvent(live, { type: "token", rid: "r", i, id: i, text: ` r${i}`, p: 0.9, entropy: 0, alts: [], n_layers: 48,
			attn: { layers: range(0, NL), L: range(0, NL).map(() => src.map((j, x) => [j, x === 2 ? 0.3 : 0.03])), ...hb(hs), Lreads: range(0, NL).map(() => 4), top: [[1, 0.1]], reads: 4, spread: 6 } });
	}
	const { send, click, d } = screenOf(live, 255, 63), A = () => (d as any).attnAt;
	send("v");
	const where = (re: RegExp) => {
		for (let y = 0; y < 59; y++) for (let x = 0; x < 252; x++) if (re.test(A().tagAt(x, y) ?? "")) return [x + A().x, y + A().y] as const;
		throw new Error(String(re));
	};
	const inView = (j: number) => {
		for (let y = 0; y < 59; y++) for (let x = 0; x < 124; x++) if (new RegExp(`^[psr]:${j}(:|$)`).test(A().tagAt(x, y) ?? "")) return true;
		return false;
	};
	click(...where(/^h:0:0$/));
	send("");
	assert.ok(inView(spot(59)));
	for (let k = 1; k <= 4; k++) send("\x1b[D"), assert.ok(inView(spot(59 - k)), `#${59 - k}: its source ${spot(59 - k)} in view`);
});

test("attention: a reply adopted mid-stream puts its tokens at their places; no prompt or attention, nothing", () => {
	const live: Live = { base: "http://h", clientId: "", level: "on", connected: true, attn: true };
	onEvent(live, { type: "prompt", rid: "r", n: PROMPT.length, tokens: PROMPT });   // adopts the reply
	onEvent(live, { type: "token", rid: "r", i: 2, id: 2, text: " C", p: 0.9, entropy: 0, alts: [], n_layers: 8, attn: attnOf(STEPS[2]) });
	const D = attnDoc(live.reply)!;
	assert.equal(D.TS[PROMPT.length + 2], " C");
	assert.equal(D.steps[0], undefined);
	assert.deepEqual(tallied(attnModel(live.reply, 2, ALL)!).map(([j]) => j), [3, 4, 6]);
	const bare: Live = { base: "http://h", clientId: "", level: "on", connected: true };
	onEvent(bare, { type: "token", rid: "s", i: 0, id: 0, text: "x", p: 1, entropy: 0, alts: [], n_layers: 8 });
	assert.equal(attnDoc(bare.reply), undefined);
});

test("attention: kept on every token of a reply, however long (the totals are the whole reply's); a prompt over MAX_PROMPT not kept", () => {
	const live = small(), r = live.reply!, had = r.tokens.filter((t) => t.attn).length, first = r.tokens[0].attn;
	for (let i = 3; i < 4101; i++) onEvent(live, { type: "token", rid: "r", i, id: i, text: " x", p: 0.9, entropy: 0, alts: [], n_layers: 8, attn: attnOf(STEPS[1]) });
	assert.equal(r.tokens.filter((t) => t.attn).length, had + 4098);
	assert.ok(first && r.tokens[0].attn === first);
	assert.ok(r.tokens.at(-1)!.attn);
	const M = attnModel(r, r.tokens.length - 1, ALL)!;
	assert.equal(M.counted, had + 4098);
	const big: Live = { base: "http://h", clientId: "", level: "on", connected: true };
	onEvent(big, { type: "start", rid: "b" });
	onEvent(big, { type: "prompt", rid: "b", n: MAX_PROMPT + 1, tokens: Array.from({ length: MAX_PROMPT + 1 }, () => ["x", 1]) });
	assert.equal(big.reply!.prompt, undefined);
});

/** A longer reply: `n` prompt tokens across the regions, `g` reply tokens with 12 layers of 25 sources each. */
function longer(n = 900, g = 300): Live {
	const live: Live = { base: "http://h", clientId: "", level: "on", connected: true, attn: true };
	onEvent(live, { type: "start", rid: "r", model: "m" });
	const words = [" flour", " eggs", " milk", " butter", " sugar", "\n", " salt", " pan"];
	const kind = (j: number) => (j < 3 ? 0 : j < n * 0.3 ? 1 : j < n * 0.5 ? 2 : j < n - 4 ? 3 : 0);
	onEvent(live, { type: "prompt", rid: "r", n, tokens: Array.from({ length: n }, (_, j) => [kind(j) ? words[j % words.length] : "<|im_start|>", kind(j)]) });
	const layers = Array.from({ length: 12 }, (_, l) => 3 + 4 * l);
	for (let i = 0; i < g; i++) {
		const q = n + i - 1, pick = (l: number, x: number) => [(x * 37 + l * 11 + i * 7) % (q + 1), +(0.3 / (x + 1)).toFixed(5)];
		onEvent(live, { type: "token", rid: "r", i, id: i, text: words[i % words.length], p: 0.9, entropy: 0, alts: [], n_layers: 48,
			attn: { layers, L: layers.map((_, l) => Array.from({ length: 25 }, (_, x) => pick(l, x))), Lreads: layers.map(() => 30), top: Array.from({ length: 40 }, (_, x) => pick(0, x)), reads: 30, spread: 80 } });
	}
	onEvent(live, { type: "end", rid: "r", n_tokens: g, trace_id: "T" });
	return live;
}

function dockOf(live: Live, rows: number) {
	const host: any = { live, captions: false };
	const d = new Dock({ terminal: { rows }, requestRender() {} }, piTheme, host);
	return d;
}

test("attention: w cycles the sizes under the reply's reach (1,200 tokens: all, back 1k, 100, 50, 10): the token's sources only those within w before it (the list, the grid's ▄, the session's reads, the now line's shares), the tally not", () => {
	const live = longer(), r = live.reply!, d = dockOf(live, 60), seen: number[] = [], n = r.prompt!.text.length;
	d.handleInput("v");
	for (let x = 0; x < 6; x++) seen.push(d.attn.win), d.handleInput("w");
	assert.deepEqual(seen, [0, 1000, 100, 50, 10, 0]);
	for (const cur of [299, 150, 60]) {
		const q = n + cur - 1, all = attnModel(r, cur, ALL, true)!, srcAll = sourcesOf(attnColumns(r, cur, { ...ALL, pin: true }, 252, 59, "truecolor")!);
		for (const win of [1000, 100, 50, 10]) {
			const S = { ...ALL, win, pin: true }, M = attnModel(r, cur, S, true)!, c = attnColumns(r, cur, S, 252, 59, "truecolor")!, R = c.right.map(plain), at = `${cur} back ${win}`;
			// The reply's own tally (Model.at) the same whatever w; what the band's upper block and TOTALS draw is that
			// tally within w (Screen.WT: the band's blocks windowed alike, tested below).
			for (let j = 0; j < M.known; j++) assert.equal(M.at(j), all.at(j), `${at}: the tally at ${j}`);
			// ▄: those of all within w.
			picks(r, M).forEach((s, L) => assert.deepEqual(s, picks(r, all)[L].filter((j) => q - j < win), `${at}: L${L}`));
			// The list: those of all within w, in its order; the shares of its whole attention, those further back earlier.
			const src = sourcesOf(c), kept = srcAll.filter((j) => q - j < win);
			assert.ok(src.every((j) => q - j < win) && kept.length <= src.length, at);
			assert.deepEqual(src.slice(0, kept.length), kept, at);
			assert.ok(R.some((l) => /^\d+ sources hold \d+% of its weight · top 10 \d+%/.test(l)) && R.some((l) => l.includes(` sources read · back ${wn(win)}`)), `${at}: its foot, its title`);
			assert.ok(Math.abs(M.sh!.reduce((a, b) => a + b, 0) - all.sh!.reduce((a, b) => a + b, 0)) < 1e-9 && (win > 100 || M.sh![6] > 0), `${at}: w moves its shares to earlier: ${M.sh}`);
			assert.ok(R.some((l) => /· earlier \d+%/.test(l)) && plain(c.band[0]).includes(`· back ${wn(win)} `), at);
			// TOTALS: each token's sources within w before it (all its tokens' at most w + 1 back from the reply's start).
			const tl = listOf(c, true);
			// Its shares are of all attention: the rows (all of them listed), the template aside (but with a) and what is
			// not recorded make at most the base (what w leaves out the rest; exactly the base without w: below).
			for (const sinks of [false, true]) {
				const rows = attnTotals(r, cur, { ...S, sinks })!, M = attnModel(r, cur, { ...S, sinks })!;
				const listed = rows.list.reduce((a: number, x: { v: number }) => a + x.v, 0), rest = (sinks ? 0 : M.aSink) + rows.base - M.all;
				if (rows.list.length < 128) assert.ok(listed + rest <= rows.base * (1 + 1e-9), `${at}: TOTALS' rows within ${rows.base}`);
			}
			assert.ok(win > 50 || tl.every((j) => j >= n - 1 - win), `${at}: the tally within w: ${tl.filter((j) => j < n - 1 - win)}`);
			// The session lights (tags s:j) only what is within w.
			for (let y = 0; y < 59; y++) for (let x = 0; x < c.lw; x++) {
				const t = c.tagAt(x, y);
				if (t?.startsWith("s:")) assert.ok(q - +t.slice(2) < win, `${at}: ${t} lit in the session`);
			}
		}
	}
	assert.ok(attnKeys(ALL, [3], false, undefined, false, Infinity, 1199).includes("· w back 1k ·") && attnKeys({ ...ALL, win: 10 }, [3], false).includes("· w all ·"));
	assert.ok(attnKeys(ALL, [3], false).endsWith("· z folded · ? explain") && attnKeys({ ...ALL, fold: true }, [3], false).endsWith("· z full · ? explain"));
});

test("attention screen: 255x63, 223x60 and 181x50, following or stepped back, every setting: each line exactly the width", () => {
	const live = longer();
	for (const [width, rows] of [[255, 63], [223, 60], [181, 50]]) {
		const d = dockOf(live, rows);
		d.handleInput("v");
		const check = (what: string) => {
			const out = d.render(width), at = `${width}x${rows} ${what}`;
			assert.equal(out.length, rows, at);
			for (const l of out) assert.equal(visibleWidth(l), width, `${at}: ${plain(l)}`);
			const lines = text(out);
			assert.ok(lines.some((l) => l.includes(" ATTENTION ")), `${at}: the panel`);
			assert.ok(lines.some((l) => l.includes(" TOTALS ")), `${at}: the tally`);
			assert.ok(!lines.some((l) => /(sys|user|think|reply) +(sys|user|think|reply) *$/.test(l)), `${at}: no kinds' row under the grid`);
			assert.equal(lines.some((l) => l.startsWith(" SESSION ")), width >= 223, `${at}: the session on the left from 223 columns`);
			assert.ok(lines.some((l) => / TOTALS +[\d,]+ tokens · \d+ sources/.test(l)) && !lines.some((l) => / sources read/.test(l)), `${at}: the tally alone`);
			assert.match(lines.at(-1)!, /^v board · ←\/→ token/);
			return lines;
		};
		const was = check("following");
		d.handleInput("k");
		assert.deepEqual(check("after k"), was, "k does nothing (no top-10 / top-25 any more)");
		for (const k of ["l", "w", "a", "z", "w", "left", "l", "w", "z", "w", "w"]) {
			d.handleInput(k === "left" ? "\x1b[D" : k);
			check(`after ${k}`);
		}
		assert.match(check("stepped").join("\n"), /paused at #298/);
	}
});

test("attention screen: v toggles it and the board; the board's key line offers it only with attention", () => {
	const live = longer(200, 40), d = dockOf(live, 60);
	assert.ok(text(d.render(223)).at(-1)!.includes(ATTN_KEY));
	d.handleInput("v");
	assert.ok(d.attnPage);
	assert.ok(text(d.render(223)).some((l) => l.includes(" ATTENTION ")));
	d.handleInput("v");
	assert.ok(!d.attnPage);
	assert.ok(text(d.render(223)).some((l) => l.startsWith("REPLY")));
	// No attention: one line says so; the board's key line does not offer it.
	const bare: Live = { base: "http://h", clientId: "", level: "on", connected: true };
	onEvent(bare, { type: "start", rid: "s", model: "m" });
	for (let i = 0; i < 5; i++) onEvent(bare, { type: "token", rid: "s", i, id: i, text: " x", p: 1, entropy: 0, alts: [], n_layers: 8 });
	const e = dockOf(bare, 60);
	assert.ok(!text(e.render(223)).at(-1)!.includes(ATTN_KEY));
	e.handleInput("v");
	const lines = text(e.render(223));
	assert.equal(lines.length, 60);
	assert.deepEqual(lines.slice(2, -2).filter(Boolean), ["no attention recorded for this reply"]);
});

test("attention screen: tokens with attention but no prompt received say so", () => {
	const live: Live = { base: "http://h", clientId: "", level: "on", connected: true, attn: true };
	onEvent(live, { type: "start", rid: "r", model: "m" });
	STEPS.forEach((s, i) => onEvent(live, { type: "token", rid: "r", i, id: i, text: " A", p: 0.9, entropy: 0, alts: [], n_layers: 8, attn: attnOf(s) }));
	const d = dockOf(live, 60);
	d.handleInput("v");
	assert.deepEqual(text(d.render(223)).slice(2, -2).filter(Boolean), ["prompt not received for this reply"]);
});

test("attention screen: the tally counts the tokens with attention (MTP: a verify's last row only)", () => {
	const live = small(), r = live.reply!;
	for (let i = 3; i < 10; i++) onEvent(live, { type: "token", rid: "r", i, id: i, text: " x", p: 0.9, entropy: 0, alts: [], n_layers: 8, ...(i % 2 ? {} : { attn: attnOf(STEPS[1]) }) });
	assert.equal(attnModel(r, 9, ALL)!.counted, 6);
	assert.equal(attnModel(r, 9, { ...ALL, win: 10 })!.counted, 6);
	const d = dockOf(live, 60);
	d.handleInput("v");
	const lines = text(d.render(223));
	assert.ok(lines.some((l) => l.includes("now  x  #9  no attention for this token")), "the token in focus has none");
	assert.ok(lines.some((l) => l.startsWith(" SESSION ")));
});

test("attention: the tally kept as tokens come, the cursor and the keys move equals one counted from nothing", () => {
	const live: Live = { base: "http://h", clientId: "", level: "on", connected: true, attn: true }, n = 300, layers = [3, 7, 11];
	onEvent(live, { type: "start", rid: "r", model: "m" });
	const words = [" flour", " eggs", " milk", "\n", " salt"], kind = (j: number) => (j < 3 || j % 50 === 0 ? 0 : 1 + (j % 4));
	onEvent(live, { type: "prompt", rid: "r", n, tokens: Array.from({ length: n }, (_, j) => [kind(j) ? words[j % words.length] : "<|im_start|>", kind(j)]) });
	// Every third token without attention (a verify's earlier rows); sources up to the token before it.
	const tok = (i: number, text = words[i % words.length]) => ({ type: "token", rid: "r", i, id: i, text, p: 0.9, entropy: 0, alts: [], n_layers: 16,
		...(i % 3 === 2 ? {} : { attn: { layers, L: layers.map((_, l) => Array.from({ length: 25 }, (_, x) => [x < 2 ? n + i - 1 - x : (x * 37 + l * 11 + i * 7) % (n + i), +(0.3 / (x + 1) + i * 1e-4).toFixed(6)])),
			Lreads: layers.map(() => 30), top: [[(i * 5) % (n + i), 0.2]], reads: 30, spread: 80 } }) });
	const r = () => live.reply!;
	const snap = (M: NonNullable<ReturnType<typeof attnModel>>) => ({ counted: M.counted, aSink: M.aSink, all: M.all,
		at: Array.from({ length: M.known }, (_, j) => M.at(j)), perL: M.perL.map((a) => [...a].filter(([j]) => j < M.known).sort((x, y) => x[0] - y[0])),
		hist: [...M.T.hist], far: [...M.T.far] });
	const check = (cur: number, S: AttnState, at: string) => {
		const a = attnModel(r(), cur, S)!, b = attnModel(r(), cur, S, true)!;
		assert.deepEqual(snap(a), snap(b), at);
		assert.equal(a.counted, r().tokens.filter((t) => t.i < a.n && t.attn).length, at);
		assert.ok(a.all > 0 && a.aSink > 0, at);
	};
	const settings: AttnState[] = [ALL, { ...ALL, win: 10 }, { ...ALL, layer: 0 }, { ...ALL, layer: 1, win: 50 }, { ...ALL, sinks: true, win: 100 }, { ...ALL, layer: 2, sinks: true }, { ...ALL, win: 1000 }];
	for (let i = 0; i < 120; i++) {
		if (i !== 50) onEvent(live, tok(i));   // 50 comes late
		if (i) check(i, settings[Math.floor(i / 10) % settings.length], `following ${i}`);
	}
	for (let cur = 119, x = 0; cur > 0; cur -= 7, x++) check(cur, settings[x % settings.length], `stepped back to ${cur}`);
	// Tokens' attention gone (cut by an end, never sent) as the next one comes; a late token of the template's kind (a sink).
	for (let i = 0; i < 10; i++) delete r().tokens[i].attn;
	onEvent(live, tok(120));
	check(120, ALL, "oldest dropped");
	onEvent(live, tok(50, "<|im_end|>"));
	check(120, ALL, "a late sink");
	check(100, { ...ALL, sinks: true }, "a late sink, stepped back");
});

const SIZES = [[255, 63], [223, 60], [181, 50]];
const PINK_BG = "\x1b[48;2;255;105;180m", PINK = "\x1b[38;2;255;105;180m", AMBER_BG = "\x1b[48;2;240;162;58m", MARK = `${PINK_BG}\x1b[4m`;

/** A reply written token by token: a prompt of `n` tokens (the template, the system's lines, the user's), each word its
 * own (p<j>, r<i>), lines of 6 to 40 words; the reply thinks up to its token `th`. Each token's attention: the template,
 * the tokens before it, a few spots read throughout, a stretch drifting along the context and the rest scattered. */
function written(n = 1500, g = 400, th = 200, nl = 12) {
	const live: Live = { base: "http://h", clientId: "", level: "on", connected: true, attn: true }, layers = Array.from({ length: nl }, (_, l) => (nl === 12 ? 3 + 4 * l : l));
	onEvent(live, { type: "start", rid: "r", model: "m" });
	let h = 7;
	const rnd = () => ((h = (Math.imul(h, 1103515245) + 12345) >>> 0) / 2 ** 32), len = () => 6 + Math.floor(rnd() * 34);
	let left = len();
	const word = (s: string) => (--left > 0 ? s : ((left = len()), "\n"));
	const kind = (j: number) => (j < 3 ? 0 : j < n * 0.4 ? 1 : 2);
	onEvent(live, { type: "prompt", rid: "r", n, tokens: Array.from({ length: n }, (_, j) => [kind(j) ? word(` p${j}`) : "<|im_start|>", kind(j)]) });
	const step = (i: number) => {
		const q = n + i - 1, at = () => Math.floor(rnd() * (q + 1)), focus = () => (Math.floor(i * 3.7 + rnd() * 80) % q), spot = (L: number, x: number) => 40 + ((L * 7 + x) * 131) % (n - 40);
		const L = layers.map((_, l) => Array.from({ length: 25 }, (_, x) => [x < 1 ? 0 : x < 3 ? q - x : x < 5 ? spot(l, x) : x < 8 ? focus() : at(), +(0.3 / (x + 1)).toFixed(5)]));
		return { layers, L, Lreads: layers.map(() => 30), top: Array.from({ length: 40 }, (_, x) => [x < 8 ? spot(0, x) : at(), +(0.2 / (x + 1)).toFixed(5)]), reads: 30, spread: 80 };
	};
	left = len();
	const tok = (i: number) => ({ type: "token", rid: "r", i, id: i, text: i === th ? "</think>" : word(` r${i}`), p: 0.9, entropy: 0, alts: [], n_layers: 48, attn: step(i) });
	return { live, n, g, tok, layers, step };
}

/** top's screen: pi-tui's alternate screen on a terminal of `width` x `rows` that keeps what is written, the dock in it. */
function screenOf(live: Live, width: number, rows: number) {
	let input = (_: string) => {};
	const term: any = { columns: width, rows, out: "", start(i: (s: string) => void) { input = i; }, stop() {}, drainInput: async () => {}, write(s: string) { this.out += s; },
		kittyProtocolActive: false, moveBy() {}, hideCursor() {}, showCursor() {}, clearLine() {}, clearFromCursor() {}, clearScreen() {}, setTitle() {}, setProgress() {}, setProgramStatus() {} };
	const tui = new TuiAltScreen(term), d = new Dock(tui, undefined, { live, captions: false } as any);
	tui.addChild(d as any);
	tui.setFocus(d as any);
	tui.start();
	const send = (s: string) => (input(s), tui.renderNow(), tui.getScreenLines());
	/** SGR mouse: motion with no button held over column x and line y (0-based); a left press and release; the wheel (up: -1). */
	const move = (x: number, y: number) => send(`\x1b[<35;${x + 1};${y + 1}M`);
	const click = (x: number, y: number) => (send(`\x1b[<0;${x + 1};${y + 1}M`), send(`\x1b[<0;${x + 1};${y + 1}m`));
	const wheel = (x: number, y: number, dir: 1 | -1) => send(`\x1b[<${dir < 0 ? 64 : 65};${x + 1};${y + 1}M`);
	/** The mouse at rest (Dock.settle, as SETTLE_MS after a move would): the session and the heads grid follow the cell. */
	const rest = () => ((d as any).settle(), tui.renderNow(), tui.getScreenLines());
	return { term, tui, d, send, move, click, wheel, rest };
}

test("attention screen: the mouse over a grid cell or a source row: its tokens pink there and in the session, scrolled to them, no card; a press on a reply token in the session steps to it; the board ignores it", () => {
	const { live, g, tok } = written(1500, 300);
	for (let i = 0; i < g; i++) onEvent(live, tok(i));
	const r = live.reply!, CTX = r.prompt!.text.length;
	for (const [width, rows] of SIZES) {
		const { term, tui, d, send, move, click, wheel, rest } = screenOf(live, width, rows), at = `${width}x${rows}`, w = width - 3, h = rows - 4, wide = w >= 220;
		send("v");
		// Where each tag is (attnColumns as the dock asks it, nothing hovered): its first cell on screen (under the head
		// and its rule, past the edge).
		const c = attnColumns(r, g - 1, { ...ALL }, w, h, "truecolor")!, where = new Map<string, [number, number]>(), sep = wide ? c.lw + 2 : -1;
		for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
			const t = c.tagAt(x, y);
			if (t && !where.has(t)) where.set(t, [x + 2, y + 2]);
		}
		const left = (s: string[]) => s.slice(2 + c.band.length, -2).map((l) => (wide ? l.slice(0, l.indexOf("│")) : ""));
		const card = (s: string[]) => s.some((l) => plain(l).includes("┌─"));
		// A cell of the band's upper block (the reply so far, its row 2) near the end: its line, the cell, its tokens in the session.
		const read = (b: number) => plain(attnColumns(r, g - 1, { ...ALL, hover: `g:0:2:${b}` }, w, h, "truecolor")!.band[1]).includes("· reads ");
		let b = Math.max(...[...where.keys()].filter((t) => t.startsWith("g:0:2:")).map((t) => +t.split(":")[3])) - 1;
		while (!read(b)) b--;
		const [gx, gy] = where.get(`g:0:2:${b}`)!;
		let s = move(gx, gy);
		assert.ok(!left(s).some((l) => l.includes(PINK_BG)) || !wide, `${at}: on the way, the session not yet`);
		s = rest();
		const hl = s.map(plain).find((l) => l.includes(" · tokens "));
		assert.ok(hl && /^ *so far · L\d+(-\d+)? · tokens [\d,]+–[\d,]+ .*· reads [\d.]+% step \d · heaviest  \S+  [\d.]+% · [\d,]+ back · \S/.test(hl) && !hl.includes('"'), `${at}: the hover line, no text quoted: ${hl}`);
		assert.ok(new RegExp(`${PINK.replace(/\[/g, "\\[")}\\x1b\\[48;2;[\\d;]+m▇`).test(s[gy]), `${at}: the cell marked`);
		if (wide) assert.ok(left(s).some((l) => l.includes(PINK_BG)) && s.map(plain).some((l) => l.includes(" SESSION ") && /· token | #\d+ of \d+ · /.test(l)), `${at}: its tokens pink in the session, the title says where: ${s.map(plain).find((l) => l.includes(" SESSION "))}`);
		assert.ok(!card(s), `${at}: no card`);
		// Off the grid (its label column): gone.
		s = move(gx - b - 1, gy);
		assert.ok(!s.some((l) => l.includes(PINK_BG)), `${at}: off the grid`);
		// A source row: the row pink, its source pink in the session.
		const [tx, ty] = where.get([...where.keys()].find((t) => /^s:\d+:t$/.test(t))!)!;
		s = move(tx, ty);
		assert.ok(s[ty].includes(PINK_BG) && !card(s), `${at}: the row pink`);
		if (wide) assert.ok(left(s).some((l) => l.includes(PINK_BG)), `${at}: its source pink in the session`);
		assert.ok(![...where.keys()].some((t) => /^r:\d+:a$/.test(t)), `${at}: no reading-from strip`);
		if (wide) {
			// A reply token in the session: a press steps to it; the wheel over the session never steps, over the grid it does.
			move(gx - b - 1, gy);
			const rt = [...where.keys()].filter((t) => /^r:\d+$/.test(t) && where.get(t)![0] < sep).sort((x, y) => where.get(x)![1] - where.get(y)![1]).at(-2)!, [rx, ry] = where.get(rt)!;
			s = click(rx, ry);
			const i = +rt.slice(2) - CTX;
			assert.match(plain(s[0]), new RegExp(`paused at #${i}\\b`), `${at}: stepped to it`);
			s = wheel(rx, ry, -1);
			assert.match(plain(s[0]), new RegExp(`paused at #${i}\\b`), `${at}: the wheel over the session does not step`);
			s = wheel(gx, gy, -1);
			assert.match(plain(s[0]), new RegExp(`paused at #${i - 1}\\b`), `${at}: over the grid it does`);
		}
		// v back to the board: the mouse is not the dock's there.
		s = send("v");
		assert.ok(!d.attnPage && !s.some((l) => l.includes(PINK_BG)));
		assert.equal(d.handleMouse({ type: "move", button: "none", x: gx, y: gy, screenX: 0, screenY: 0, width, height: rows, shift: false, alt: false, ctrl: false }), undefined);
		for (const l of move(gx, gy)) assert.equal(visibleWidth(l), width);
		// Leaving restores the terminal's mouse mode.
		tui.stop();
		assert.ok(term.out.includes("\x1b[?1003l\x1b[?1002l\x1b[?1000l"), `${at}: mouse reporting off on exit`);
	}
});

test("attention screen: the wheel over the token's sources scrolls them (their title says which rows), over the session the session, the token staying; a token key brings the session back to the token; another reply starts both at the top", () => {
	const { live, g, tok } = written(1500, 400);
	for (let i = 0; i < g; i++) onEvent(live, tok(i));
	onEvent(live, { type: "end", rid: "r", n_tokens: g, trace_id: "T" });
	const { d, send, wheel } = screenOf(live, 255, 63);
	send("v");
	(d as any).attn.pin = true;   // its sources under the tally
	let s = send("");
	const ty = s.findIndex((l) => /#\d+ · \d+ sources read · rows \d+-\d+/.test(plain(l))), tx = plain(s[ty]).lastIndexOf("│") + 2;
	const rows = (s: string[]) => {
		const m = plain(s[ty]).match(/· (\d+) sources read · rows (\d+)-(\d+)/)!.slice(1).map(Number);
		return [m[1], m[2], m[0]];
	}, head = (s: string[]) => plain(s[0]).match(/paused at #\d+/)?.[0];
	const [a, b, all] = rows(s);
	assert.ok(ty > 20 && a === 1 && b < all && b >= 8, `the sources' rows: ${a}-${b}/${all}`);
	s = wheel(tx + 8, ty + 4, 1);
	assert.ok(rows(s)[0] > 1 && rows(s)[2] === all, `scrolled: ${rows(s)}`);
	assert.equal(head(s), undefined, "the token stays (following)");
	for (let k = 0; k < 300; k++) s = wheel(tx + 8, ty + 4, 1);
	assert.deepEqual(rows(s).slice(1), [all, all], "down to its last row");
	for (let k = 0; k < 300; k++) s = wheel(tx + 8, ty + 4, -1);
	assert.equal(rows(s)[0], 1, "and back to its first");
	// The session: paused near the end, scrolled up past the token in focus; a key steps and brings it back.
	s = send("\x1b[D");
	const at = head(s), text = (s: string[]) => s.slice(s.findIndex((l) => plain(l).includes("┬")) + 2, -2).map((l) => l.slice(0, l.indexOf("│"))).join("\n");
	assert.ok(at && text(s).includes(MARK), "the token in focus in the session (pinned: pink, underlined)");
	const was = text(s);
	const sy = s.findIndex((l) => plain(l).includes("┬")) + 5;   // in the session, under the band
	for (let k = 0; k < 40; k++) s = wheel(6, sy, -1);
	assert.ok(text(s) !== was && !text(s).includes(MARK), "scrolled away from it");
	assert.equal(head(s), at, "the token stays");
	s = send("\x1b[D");
	assert.ok(head(s) !== at && text(s).includes(MARK), "a key: the session follows the token again");
	// Both scrolled, then another reply: each from its top.
	for (let k = 0; k < 5; k++) wheel(tx + 8, ty + 4, 1), wheel(6, sy, -1);
	onEvent(live, { type: "start", rid: "r2", model: "m" });
	assert.ok((d as any).attn.sub > 0 && (d as any).attn.scroll !== undefined);
	onEvent(live, { ...tok(0), rid: "r2" });
	send("f");
	assert.equal((d as any).attn.sub, undefined);
	assert.equal((d as any).attn.scroll, undefined);
});

test("attention screen: the grid's axis marks the token in focus (▲) and the session's span in view (lit underneath); the right alone, only the token", () => {
	const { live, n, g, tok } = written(1500, 400);
	for (let i = 0; i < g; i++) onEvent(live, tok(i));
	const r = live.reply!;
	/** The axis's cells: the character, its background. */
	// Lit: the span's own mark (dim beneath; a cell of two regions, whose lower half is the second's, underlined).
	const DIM = "\x1b[48;2;123;132;146m";
	const cells = (l: string) => {
		const out: { ch: string; bg?: string }[] = [];
		let bg: string | undefined, ul = false;
		for (const p of l.split(/(\x1b\[[0-9;:]*m)/)) {
			if (p === "\x1b[4m" || p === "\x1b[24m") ul = p === "\x1b[4m";
			else if (p.startsWith("\x1b[")) bg = p.startsWith("\x1b[48;") ? p : p === "\x1b[49m" ? undefined : bg;
			else for (const ch of p) out.push({ ch, bg: bg === DIM || ul ? DIM : undefined });
		}
		return out;
	};
	const axis = (cur: number, S: AttnState, w: number) => {
		const X = attnColumns(r, cur, S, w, 59, "truecolor")!;
		const per = +/(\d+) tok a cell/.exec(X.band.map(plain).join("\n"))![1], c = cells(X.band[X.band.length - 4]);
		return { X, per, c, at: (j: number) => 8 + Math.floor(j / per), lit: c.flatMap((x, k) => (x.bg ? [k] : [])), up: c.flatMap((x, k) => (x.ch === "▲" ? [k] : [])) };
	};
	// Following: ▲ at the token, the span one run around it.
	let A = axis(g - 1, { ...ALL }, 252);
	assert.deepEqual(A.up, [A.at(n + g - 1)]);
	assert.ok(A.lit.length && A.lit.length === A.lit.at(-1)! - A.lit[0] + 1, `one run: ${A.lit}`);
	assert.ok(A.lit[0] <= A.up[0] + 1 && A.lit.at(-1)! >= A.up[0] - 1, `${A.lit} ▲ ${A.up}`);
	// Scrolled to the top: the span at the session's start.
	A = axis(g - 1, { ...ALL, scroll: 0 }, 252);
	assert.equal(A.lit[0], 8);
	// The right alone: ▲, nothing lit.
	A = axis(150, ALL, 178);
	assert.ok(!A.X.left && A.lit.length === 0);
	assert.deepEqual(A.up, [A.at(n + 150)]);
});

test("attention screen: a source row draws the same wherever the wheel put the list (its bar and amber against the first row's)", () => {
	const { live, g, tok } = written(1500, 400);
	for (let i = 0; i < g; i++) onEvent(live, tok(i));
	const r = live.reply!, right = (sub: number) => attnColumns(r, g - 1, { ...ALL, sub, pin: true }, 252, 59, "truecolor")!.right;
	const byRank = (s: string[]) => {
		const ty = s.findIndex((l) => / sources read/.test(plain(l)));
		return new Map(s.slice(ty + 1).flatMap((l) => { const m = /^ *(\d+) [█▏▎▍▌▋▊▉ ]{6} /.exec(plain(l)); return m ? [[+m[1], l] as const] : []; }));
	};
	const a = byRank(right(0)), b = byRank(right(2)), z = byRank(right(1e9)), both = [...b.keys()].filter((k) => a.has(k));
	assert.ok(!b.has(1) && b.has(3) && both.length >= 7, `${[...b.keys()]}`);
	for (const k of both) assert.equal(b.get(k), a.get(k), `row ${k}`);
	// Scrolled to the foot: its first row's bar is not the full one row 1 draws.
	const full = (l: string) => (plain(l).slice(5, 11).match(/█/g) ?? []).length;
	assert.equal(full(a.get(1)!), 6);
	assert.ok(full(z.get(Math.min(...z.keys()))!) < 6);
});

/** A line's cells by column: the character, its foreground and background codes (truecolor). */
const cellsOf = (l: string) => {
	const out: { ch: string; fg?: string; bg?: string }[] = [];
	let fg: string | undefined, bg: string | undefined;
	for (const p of l.split(/(\x1b\[[0-9;:]*m)/)) {
		if (p.startsWith("\x1b[")) {
			if (p.startsWith("\x1b[38;")) fg = p;
			else if (p.startsWith("\x1b[48;")) bg = p;
			else if (p === "\x1b[39m") fg = undefined;
			else if (p === "\x1b[49m") bg = undefined;
		} else for (const ch of p) out.push({ ch, fg, bg });
	}
	return out;
};

test("attention screen: a bar stacked by region: each region's eighths in proportion to its weight, reply at the bottom; a character of two the lower as the block, the upper behind it", () => {
	const kw = (o: Record<number, number>) => Float64Array.from({ length: 6 }, (_, z) => o[z] ?? 0);
	assert.deepEqual(stackBar(kw({ 3: 1 }), 12), [[3, 12]], "one region: the whole bar");
	assert.deepEqual(stackBar(kw({ 5: 3, 3: 1 }), 16), [[5, 12], [3, 16]], "thinking under the tool's quarter");
	assert.deepEqual(stackBar(kw({ 4: 1, 5: 1, 3: 2 }), 8), [[4, 2], [5, 4], [3, 8]], "reply, thinking, tool, bottom to top");
	assert.deepEqual(stackBar(kw({ 5: 99, 3: 1 }), 1), [[5, 1]], "one eighth: the heaviest's");
	assert.deepEqual(stackBar(kw({ 5: 2, 3: 1 }), 4), [[5, 3], [3, 4]], "the eighth left over to the largest remainder");
	assert.deepEqual(stackBar(kw({ 0: 5, 3: 5 }), 4), [[3, 2], [0, 4]], "the template (a) on top");
	assert.deepEqual(stackBar(kw({}), 8), []);
	assert.deepEqual(stackBar(kw({ 3: 1 }), 0), []);
	// its parts' eighths sum to the bar's, whatever the weights
	for (let e = 1; e <= 32; e++) assert.equal(stackBar(kw({ 1: 0.3, 2: 0.01, 3: 7, 4: 2.2, 5: 1 }), e).at(-1)![1], e);
	// a cell of 6 weights among several (at)
	assert.deepEqual(stackBar(Float64Array.from([0, 0, 0, 9, 0, 0, 0, 0, 0, 1, 0, 3]), 8, 6), [[5, 6], [3, 8]]);
	const st: [number, number][] = [[5, 12], [3, 20]];
	assert.deepEqual(barChar(st, 0, 8), [8, 5, -1], "the first line: thinking alone");
	assert.deepEqual(barChar(st, 8, 8), [4, 5, 3], "the second: thinking's 4 eighths, the tool's behind");
	assert.deepEqual(barChar(st, 16, 4), [4, 3, -1], "the top: the tool's 4");
	assert.deepEqual(barChar([[5, 3], [3, 5]], 0, 5), [5, 5, -1], "two under the bar's top: the larger alone");
	assert.deepEqual(barChar([[5, 2], [3, 5]], 0, 5), [5, 3, -1]);
	assert.deepEqual(barChar([[4, 2], [5, 3], [3, 8]], 0, 8), [2, 4, 3], "a third in a full character: the larger above");
	assert.deepEqual(barChar([], 0, 0), [0, 0, -1]);
});

test("attention screen: the strip shows a cell's second region beneath its first; a cell of one as before", () => {
	// longer's regions: the system's to token 270, the user's to 450, the tool's to 896, 4 of the template, the reply.
	const n = 901, live = longer(n, 300), X = attnColumns(live.reply!, 150, ALL, 178, 59, "truecolor")!;
	const per = +/(\d+) tok a cell/.exec(X.band.map(plain).join("\n"))![1], kind = (j: number) => (j < 3 ? 0 : j < n * 0.3 ? 1 : j < n * 0.5 ? 2 : j < n - 4 ? 3 : j < n ? 0 : 4);
	const strip = cellsOf(X.band[X.band.length - 4]), rgb = (s?: string) => s?.replace(/^\x1b\[\d+;/, "");
	// Each cell's regions, most tokens first (the template's never shown beside another).
	const cells = Array.from({ length: Math.ceil((n + 151) / per) }, (_, x) => {
		const c = new Map<number, number>();
		for (let j = x * per; j < Math.min((x + 1) * per, n + 151); j++) if (kind(j)) c.set(kind(j), (c.get(kind(j)) ?? 0) + 1);
		return [...c].sort((a, b) => b[1] - a[1]).map(([k]) => k);
	});
	const two = cells.flatMap((c, x) => (c.length > 1 ? [x] : [])), up = new Map<number, string | undefined>();
	cells.forEach((c, x) => c.length === 1 && strip[8 + x].ch !== "▲" && up.set(c[0], rgb(strip[8 + x].fg)));
	assert.equal(two.length, 3, `the system's last token, the user's, the tool's with the reply's first: ${two}`);
	assert.deepEqual(strip.flatMap((c, x) => (c.bg ? [x - 8] : [])), two, "a lower half only where a cell holds two");
	for (const x of two) {
		assert.equal(strip[8 + x].ch, "▀");
		assert.equal(rgb(strip[8 + x].fg), up.get(cells[x][0]), `cell ${x} above: the region with most of its tokens`);
		assert.equal(rgb(strip[8 + x].bg), up.get(cells[x][1]), `cell ${x} beneath: the next`);
	}
});

test("attention screen: the band across the width: exactly w wide, the reply so far over the token on one axis, the same rows in both blocks, a cell's column the same tokens in every row and the strip", () => {
	const { live, n, g, tok } = written(1500, 400);
	for (let i = 0; i < g; i++) onEvent(live, tok(i));
	const r = live.reply!;
	for (const [w, h] of [[252, 59], [178, 46], [97, 32]]) {
		const c = attnColumns(r, g - 1, ALL, w, h, "truecolor")!, B = c.band.map(plain), at = `${w}x${h}`, G = c.grid!;
		assert.ok(c.band.length > 0 && c.band.every((l) => visibleWidth(l) === w), `${at}: each band line ${w} wide`);
		assert.ok(c.band.length <= Math.floor(h / 2) + 4 && h - c.band.length >= 16, `${at}: ${c.band.length} lines, the halves keep ${h - c.band.length}`);
		assert.equal(c.right.length, h - c.band.length, `${at}: the halves under it`);
		assert.match(B[0], /^ ATTENTION .* reply so far {3}token {3}r399 {2}#399/, at);
		// The rows: the bars (so far, token), then the same layer rows in each block.
		const rows = B.map((l, y) => [l.slice(0, 8).trim(), y] as const).filter(([s]) => /^L\d/.test(s)), k = rows.length / 2;
		assert.ok(k >= 3 && rows.slice(0, k).map((x) => x[0]).join() === rows.slice(k).map((x) => x[0]).join(), `${at}: ${rows.map((x) => x[0])}`);
		assert.ok(B.some((l) => l.startsWith("so far │")) && B.some((l) => l.startsWith("token  │")), `${at}: the blocks named`);
		// Every tagged cell at column 8 + b is cell b, in every line of both blocks; its tokens b·per..; ▲ at the token's cell.
		for (let x = 0; x < w; x++) {
			const bs = new Set<number>(), blks = new Set<string>();
			for (let y = 0; y < c.band.length; y++) {
				const t = c.tagAt(x, y);
				if (t?.startsWith("g:")) bs.add(+t.split(":")[3]), blks.add(t.split(":")[1]);
			}
			assert.ok(bs.size === 0 || (bs.size === 1 && bs.has(x - 8) && blks.size === 2), `${at}: column ${x}: cells ${[...bs]} in blocks ${[...blks]}`);
		}
		const strip = cellsOf(c.band[c.band.length - 4]);
		assert.deepEqual(strip.flatMap((x, k) => (x.ch === "▲" ? [k] : [])), [8 + Math.floor((n + g - 1) / G.per)], `${at}: ▲ at the token's cell`);
		const step = 2 ** (Math.floor(Math.log2(n + g)) - 3), len = Math.ceil((n + g) / step) * step;   // binLen: the cells stay put as the context grows
		assert.ok(G.E === n + g && G.per === Math.ceil(len / (w - 20)), `${at}: the axis to the token, ${G.per} a cell`);
		for (const blk of [0, 1]) {
			const hl = plain(attnColumns(r, g - 1, { ...ALL, hover: `g:${blk}:1:30` }, w, h, "truecolor")!.band[1]);
			assert.ok(hl.includes(` · tokens ${(30 * G.per).toLocaleString("en")}–${(31 * G.per - 1).toLocaleString("en")} `), `${at}: cell 30's tokens in block ${blk}: ${hl}`);
		}
		// One scale for both blocks (the larger), its ticks at the left; one ladder, risen as the cells are fewer.
		assert.ok(G.scale === Math.max(G.up, G.lo) && G.up > 0 && G.lo > 0, `${at}: ${JSON.stringify(G)}`);
		assert.match(B.find((l) => / ┐$/.test(l.slice(0, 8)))!, new RegExp(`^ *${+(G.scale * 100).toPrecision(2)}% ┐`), `${at}: the scale's tick`);
		// The ladder by the cells the session fills (the axis to the token), not every column.
		const filled = Math.ceil(G.E / G.per);
		assert.ok(filled < w - 20, `${at}: ${filled} cells filled of ${w - 20}`);
		assert.deepEqual(G.steps.map((s) => +s.toPrecision(6)), [0.00006, 0.0002, 0.0005, 0.0015, 0.005].map((s) => +((s * 232) / filled).toPrecision(6)), at);
		if (w > 100) assert.ok(G.steps.every((s) => B[1].includes(`≥${+(s * 100).toPrecision(2)}%`)), `${at}: the caption's steps: ${B[1]}`);
	}
	// Too short (the halves would keep fewer than 16 lines): the single grid in the right half, as before; one line more, the band.
	const small = attnColumns(r, g - 1, ALL, 252, 27, "truecolor")!, big = attnColumns(r, g - 1, ALL, 252, 28, "truecolor")!;
	assert.ok(small.band.length === 0 && small.right.map(plain).some((l) => /^layers {2}\d+ tok/.test(l)) && plain(small.right[0]).startsWith(" ATTENTION "), "27 lines: the single grid");
	assert.ok(big.band.length === 12 && !big.right.map(plain).some((l) => /^layers {2}/.test(l)), `28 lines: the band, ${big.band.length} lines`);
	const sg = attnColumns(r, g - 1, { ...ALL, hover: "g:0:1:20" }, 252, 26, "truecolor")!;
	assert.ok(sg.right.map(plain).some((l) => /^so far · L\d+-\d+ · tokens /.test(l)), "the single grid's cell hovered");
	// Its row's label pink, the others not.
	const pinkRows = sg.right.flatMap((l) => (/^\x1b\[38;2;255;105;180m(\x1b\[1m)?L\d/.test(l) ? [plain(l).split(" ")[0]] : []));
	assert.equal(pinkRows.length, 1, pinkRows.join());
});

test("attention: a band cell hovered turns its row's label pink in its own block only; the bars' labels keep their colours", () => {
	const r = small().reply!, band = (hover?: string) => attnColumns(r, 2, { ...ALL, hover, follow: true }, 120, 40, "truecolor")!.band;   // nothing picked: the token's label amber
	const PINK = "\x1b[38;2;255;105;180m", pink = (B: string[]) => B.flatMap((l, y) => (y > 1 && l.startsWith(PINK) ? [`${y} ${plain(l).slice(0, 8).trim()}`] : []));
	// The rows (under the title and the hover line): the reply so far's L3 and L7 at lines 6 and 7, the token's at 12 and 13.
	assert.deepEqual([6, 7, 12, 13].map((y) => plain(band()[y]).slice(0, 2)), ["L3", "L7", "L3", "L7"]);
	assert.deepEqual(pink(band()), []);
	assert.deepEqual(pink(band("g:0:1:3")), ["7 L7"], "the reply so far's L7");
	assert.deepEqual(pink(band("g:1:1:4")), ["13 L7"], "the token's L7, not the reply so far's");
	assert.deepEqual(pink(band("g:1:0:6")), ["12 L3"]);
	assert.deepEqual(pink(band("g:0:-1:6")), [], "a bars cell: the labels as they were");
});

test("attention screen: the band's lower block is the token, or the passage highlighted; the upper the reply so far either way; a cell hovered tints its column through both blocks", () => {
	const { live, n, g, tok } = written(1500, 400);
	for (let i = 0; i < g; i++) onEvent(live, tok(i));
	const r = live.reply!, at = (S: AttnState) => attnColumns(r, g - 1, S, 252, 59, "truecolor")!;
	const T = at(ALL), P = at({ ...ALL, sel: [n + 120, n + 180] }), H = 4, k = (T.band.length - 6 - 2 * H) / 2, up = (c: typeof T) => c.band.slice(2, 2 + H + k), low = (c: typeof T) => c.band.slice(2 + H + k, 2 + 2 * (H + k));
	// The reply so far's rows the same (its bars only as high as the scale both blocks share).
	assert.deepEqual(up(P).slice(H), up(T).slice(H), "the reply so far the same");
	assert.notDeepEqual(low(P).slice(H), low(T).slice(H), "the lower block the passage's");
	assert.ok(plain(low(T)[0]).startsWith("token  │") && plain(low(P)[0]).startsWith("passage│") && plain(low(P)[1]).startsWith("61 tok"), `${plain(low(P)[0])}`);
	assert.match(plain(P.band[0]), / reply so far {3}passage {3}r120 … r180 {2}#120–#180/);
	const strip = cellsOf(P.band[P.band.length - 4]), per = P.grid!.per;
	assert.deepEqual(strip.flatMap((x, c) => (x.ch === "▲" ? [c] : [])), Array.from({ length: Math.floor((n + 180) / per) - Math.floor((n + 120) / per) + 1 }, (_, x) => 8 + Math.floor((n + 120) / per) + x), "▲ under the passage");
	// The passage's tally: each of its rows' recorded sources, as the reply's.
	const M = attnModel(r, g - 1, { ...ALL, sel: [n + 120, n + 180] })!;
	assert.equal(M.sel!.counted, 61);
	// A cell hovered in the upper block: its column tinted in every row of both blocks, the cell itself pink; the next column not.
	const b = 150, hv = at({ ...ALL, hover: `g:0:2:${b}` }), x = 8 + b;
	const rowsOf = (c: typeof T) => [...up(c).slice(H), ...low(c).slice(H)];
	for (const l of rowsOf(hv)) {
		const cs = cellsOf(l);
		assert.ok(cs[x].bg && !cs[x + 1].bg && !cs[x - 1].bg, `the column tinted, not the next: ${plain(l).slice(0, 8)}`);
	}
	assert.ok(rowsOf(hv).filter((l) => cellsOf(l)[x].fg === PINK).length === 1, "the cell itself pink");
	assert.ok(!rowsOf(T).some((l) => cellsOf(l)[x].bg), "nothing hovered: no tint");
	const bars = [...up(hv).slice(0, H), ...low(hv).slice(0, H)].map((l) => cellsOf(l)[x]);
	assert.ok(bars.every((cl) => cl.bg), "the bars' column too");
});

test("attention: the band's cells kept as tokens come and the cursor moves equal those binned afresh", () => {
	const make = (upTo: number) => {
		const w = written(1500, 400);
		for (let i = 0; i < upTo; i++) onEvent(w.live, w.tok(i));
		return w.live.reply!;
	};
	const kept = written(1500, 400), band = (r: NonNullable<Live["reply"]>, cur: number, S: AttnState) => attnColumns(r, cur, S, 252, 59, "truecolor")!.band;
	for (let i = 0; i < 400; i++) {
		onEvent(kept.live, kept.tok(i));
		if (i % 97 === 50) band(kept.live.reply!, i, ALL);   // drawn while following: its bins kept
	}
	for (const [cur, S] of [[399, ALL], [250, ALL], [399, { ...ALL, win: 100 }], [300, { ...ALL, sinks: true }], [120, ALL], [399, ALL]] as const) {
		const a = band(kept.live.reply!, cur, S), b = band(make(400), cur, S);
		assert.deepEqual(a, b, `cursor at ${cur}, ${JSON.stringify(S)}`);
	}
	// The same reply's events, some tokens without their attention at first (filled later from the trace: fillAttn), or
	// with another token's.
	const src = written(1500, 400), evs = Array.from({ length: 400 }, (_, i) => JSON.stringify(src.tok(i)));
	const again = (upTo: number, late = new Set<number>(), draw = false) => {
		const w = written(1500, 0);
		for (let i = 0; i < upTo; i++) {
			const ev = JSON.parse(evs[i]);
			if (late.has(i)) delete ev.attn;
			onEvent(w.live, ev);
			if (draw && i % 97 === 50) band(w.live.reply!, i, ALL);
		}
		return w.live.reply!;
	};
	// Late attention: tokens 100-140 counted without it, then filled.
	const late = new Set(range(100, 141)), L = again(400, late, true);
	band(L, 399, ALL), band(L, 250, ALL);
	fillAttn(L, [...late].map((i) => JSON.parse(evs[i])));
	assert.deepEqual(band(L, 399, ALL), band(again(400), 399, ALL), "late attention filled");
	assert.deepEqual(band(L, 250, { ...ALL, win: 100 }), band(again(400), 250, { ...ALL, win: 100 }), "late attention filled, stepped back, w");
	// A token's attention replaced after it was counted (another object, other sources).
	const R = again(400, new Set(), true), F = again(400);
	band(R, 399, ALL);
	for (const r of [R, F]) (r.tokens[150].attn = undefined), fillAttn(r, [{ type: "token", i: 150, attn: JSON.parse(evs[160]).attn }]);
	assert.deepEqual(band(R, 399, ALL), band(F, 399, ALL), "token 150's attention replaced");
	// The reply cut short (an edit): 400 tokens to 300.
	const C = again(400, new Set(), true);
	band(C, 399, ALL);
	C.tokens = C.tokens.slice(0, 300);
	assert.deepEqual(band(C, 299, ALL), band(again(300), 299, ALL), "cut to 300 tokens");
});

test("attention: the band's lower block counted for one token at a time: following a reply keeps one selection tally, not one a token", () => {
	const { live, tok } = written(1500, 300), seen: [number, object][] = [];
	for (let i = 0; i < 300; i++) {
		onEvent(live, tok(i));
		attnColumns(live.reply, i, ALL, 252, 59, "truecolor");
		if (i % 50 === 0) seen.push([i, attnModel(live.reply, i, ALL)!.sel!]);
	}
	const r = live.reply!, D = attnDoc(r)!, last = attnModel(r, 299, ALL)!.sel!;
	assert.equal(attnModel(r, 299, ALL)!.sel, last, "kept while the token and setting are the same");
	assert.equal(D.selT?.T, last, "the one kept, on the Doc");
	// An earlier token's is not kept anywhere: back on it, counted again (and that one now the one kept).
	for (const [i, T] of seen) {
		const now = attnModel(r, i, ALL)!.sel!;
		assert.ok(now !== T && D.selT?.T === now, `token ${i}: counted again`);
		assert.deepEqual([...now.L.map((m) => [...m])], [...(T as typeof now).L.map((m) => [...m])], `token ${i}: the same counts`);
	}
});

test("attention: w windows both of the band's blocks alike (the reply so far's sources within w of each token, the token's within w of it), and the single grid's", () => {
	const { live, g, tok } = written(1500, 400);
	for (let i = 0; i < g; i++) onEvent(live, tok(i));
	const r = live.reply!, nums = (S: AttnState) => {
		const c = attnColumns(r, g - 1, S, 252, 59, "truecolor")!, B = c.band.map(plain), nb = 252 - 20;
		return B.filter((l) => /^L\d/.test(l)).map((l) => l.slice(8 + nb).trim().split(/ +/));
	};
	const all = nums(ALL), w100 = nums({ ...ALL, win: 100 }), k = all.length / 2;
	assert.ok(all.slice(0, k).some(([far]) => far !== "0%") && all.slice(k).some(([far]) => far !== "0%"), `w all: reads 1k back in both: ${all}`);
	// Within w back 100: nothing 1k back, the median under 100 (– where a row reads nothing within it).
	for (const [x, [far, med]] of w100.entries()) assert.ok((far === "0%" && (+med < 100 || med === "–")) || (far === "–" && med === "–"), `w back 100, ${x < k ? "the reply so far" : "the token"}'s row ${x % k}: ${far} ≥1k, median ${med}`);
	assert.ok(w100.every(([far]) => far === "0%"), `${w100}`);
	// The single grid (too short for the band): its ▀ the reply so far within w too, on the axis w moves (from token
	// 1,400: 500 tokens, binLen 512 over 109 cells, 5 a cell), its head saying where it starts.
	const grid = (S: AttnState) => attnColumns(r, g - 1, { ...S, hover: "g:0:1:20" }, 252, 26, "truecolor")!.right.map(plain);
	const cell = (S: AttnState) => grid(S).find((l) => / · tokens /.test(l)) ?? "";
	assert.match(cell(ALL), / · tokens 360–377 .* · reads /);
	assert.match(cell({ ...ALL, win: 100 }), / · tokens 1,500–1,504 .* · reads /);
	const head = (S: AttnState) => attnColumns(r, g - 1, S, 252, 26, "truecolor")!.right.map(plain).find((l) => /^layers {2}/.test(l)) ?? "";
	assert.ok(/^layers {2}5 tok(ens)? a cell · tokens 1,400–[\d,]+ \([\d,]+\) · /.test(head({ ...ALL, win: 100 })) && / a cell · [\d,]+ tok · /.test(head(ALL)), head({ ...ALL, win: 100 }) + head(ALL));
});

/** A reply of `n` prompt tokens (none the template's) and `g` reply tokens, each row reading position 0 and 4 back. */
function sized(n: number, g = 2): Live {
	const live: Live = { base: "http://h", clientId: "", level: "on", connected: true, attn: true };
	onEvent(live, { type: "start", rid: "r", model: "m" });
	onEvent(live, { type: "prompt", rid: "r", n, tokens: Array.from({ length: n }, () => [" x", 1]) });
	for (let i = 0; i < g; i++) {
		const q = n + i - 1, L = [[0, 0.5], [q - 4, 0.3]];
		onEvent(live, { type: "token", rid: "r", i, id: i, text: " y", p: 0.9, entropy: 0, alts: [], n_layers: 8, attn: { layers: [3], L: [L], Lreads: [4], top: L, reads: 4, spread: 4 } });
	}
	return live;
}

test("attention: w offers only the sizes that leave a source out (under the tokens the newest row reads), all after the smallest; a size no longer offered still works, w going on from it", () => {
	const cycle = (reach: number) => {
		const out = [0];
		for (let s = nextWin(0, reach); s; s = nextWin(s, reach)) out.push(s);
		return out;
	};
	for (const [n, want] of [[10, [0]], [12, [0, 10]], [60, [0, 50, 10]], [1001, [0, 100, 50, 10]], [1002, [0, 1000, 100, 50, 10]], [150_001, [0, 100000, 10000, 1000, 100, 50, 10]]] as const) {
		const r = sized(n - 2).reply!, reach = winReach(r);
		assert.equal(reach, n - 1, `${n} tokens: the newest row (at ${n - 2}) reads ${n - 1}`);
		assert.deepEqual(cycle(reach), want, `${n} tokens`);
	}
	// The bound as the window applies it: back 1k leaves position 0 out of the newest row at 1,002 tokens, not at 1,001.
	for (const [n, out] of [[1001, false], [1002, true]] as const) assert.equal(attnModel(sized(n - 2).reply, 1, { ...ALL, win: 1000 })!.sh![6] > 0, out, `${n} tokens`);
	// The names, as the key line's next step.
	const keyW = (win: number, reach: number) => /· (w [^·]+) ·/.exec(attnKeys({ ...ALL, win }, [3], false, undefined, false, Infinity, reach))?.[1];
	assert.deepEqual([0, 100000, 10000, 1000, 100, 50, 10].map((w) => keyW(w, 150_000)), ["w back 100k", "w back 10k", "w back 1k", "w back 100", "w back 50", "w back 10", "w all"]);
	// A size no longer offered (set on a longer reply): the next one offered under it.
	assert.deepEqual([keyW(100000, 1199), keyW(10000, 59), keyW(1000, 11), keyW(50, 9)], ["w back 1k", "w back 50", "w back 10", "w all"]);
	// It still works, as all (nothing is further back): the band all's but for the setting's name.
	const { live, g, tok } = written(1500, 400);
	for (let i = 0; i < g; i++) onEvent(live, tok(i));
	const band = (S: AttnState) => attnColumns(live.reply, g - 1, S, 252, 59, "truecolor")!.band.map(plain), big = band({ ...ALL, win: 100000 }), all = band(ALL);
	assert.ok(big[0].includes("· back 100k ") && !all[0].includes(" back "), big[0]);
	assert.deepEqual(big.slice(1), all.slice(1));
	// In the dock: a 60-token reply.
	const d = dockOf(sized(58), 60), seen: number[] = [], keys = () => text(d.render(250)).at(-1)!;
	d.handleInput("v");
	assert.match(keys(), /· w back 50 ·/);
	for (let x = 0; x < 4; x++) seen.push(d.attn.win), d.handleInput("w");
	assert.deepEqual(seen, [0, 50, 10, 0]);
	d.attn.win = 1000;
	assert.match(keys(), /· w back 50 ·/);
	d.handleInput("w");
	assert.equal(d.attn.win, 50);
});

/** Each cell's weight (Q units) on an axis from a0, `per` tokens a cell, counted by hand from rows [q, its row] at
 * layers Ls: each layer's recorded sources, the template and d ≥ win left out; the sources counted. */
const byHand = (rows: [number, AttnStep][], win: number, TK: Uint8Array, a0: number, per: number, nb: number, Ls: number[]) => {
	const v = new Float64Array(nb), seen: number[] = [];
	for (const [q, st] of rows) for (const L of Ls) for (let x = 0; x < st.A; x++) {
		const j = st.src[L * st.A + x], w = Math.round(st.w[L * st.A + x] * 2 ** 32);
		if (!(j >= 0 && j <= q && w > 0) || TK[j] === 0 || (win && q - j >= win)) continue;
		seen.push(j);
		v[Math.floor((j - a0) / per)] += w;
	}
	return { v, seen };
};

test("attention: w moves the band's axis to the earliest token a counted row can read (the reply's first token's, a pinned or hovered token's, a passage's first row's, less w); each cell's weight by hand on it, nothing counted left of it; all as before", () => {
	const { live, n, g, tok, layers } = written(1500, 400);
	for (let i = 0; i < g; i++) onEvent(live, tok(i));
	// Prompt rows for the prompt tokens 601..n-1 (rows 600..n-2).
	const at = 600, prow = (q: number) => ({ layers, L: layers.map(() => Array.from({ length: 25 }, (_, x) => [q - 3 - x * 7, +(0.3 / (x + 1)).toFixed(5)])),
		Lreads: layers.map(() => 30), top: Array.from({ length: 30 }, (_, x) => [q - 3 - x * 5, +(0.2 / (x + 1)).toFixed(5)]), reads: 30, spread: 80 });
	onEvent(live, { type: "prompt_attn", rid: "r", at, rows: Array.from({ length: n - 1 - at }, (_, k) => prow(at + k)) });
	const r = live.reply!, D = attnDoc(r)!, cur = g - 1, W = 252, nb = W - 20;
	/** Context position p's row (the one at p - 1) as [q, row]. */
	const rowAt = (p: number): [number, AttnStep] => [p - 1, p >= n ? r.tokens[p - n].attn! : promptRow(r, p - 1)!];
	const cases: [AttnState, number, number[]][] = [
		[{ ...ALL, win: 100 }, n - 100, [n + cur]],
		[{ ...ALL, win: 10 }, n - 10, [n + cur]],
		[{ ...ALL, win: 1000, layer: 2 }, n - 1000, [n + cur]],
		[{ ...ALL, win: 100, hover: `r:${n + 200}` }, n - 100, [n + 200]],
		[{ ...ALL, win: 100, pin: true, at: 1200 }, 1200 - 100, [1200]],
		[{ ...ALL, win: 50, sel: [1250, n + 5] }, 1250 - 50, range(1250, n + 6)],
		[{ ...ALL, win: 100000 }, 0, [n + cur]],
		[ALL, 0, [n + cur]],
	];
	for (const [S, a0, lower] of cases) {
		const c = attnColumns(r, cur, S, W, 59, "truecolor")!, G = c.grid!, B = c.band.map(plain), what = JSON.stringify(S), E = n + cur + 1;
		const step = 2 ** (Math.floor(Math.log2(E - a0)) - 3), len = Math.ceil((E - a0) / step) * step, filled = Math.ceil((E - a0) / G.per);
		assert.ok(G.A0 === a0 && G.E === E && G.per === Math.ceil(len / nb), `${what}: from ${G.A0}, ${G.per} a cell`);
		assert.deepEqual(G.steps.map((s) => +s.toPrecision(6)), [0.00006, 0.0002, 0.0005, 0.0015, 0.005].map((s) => +((s * 232) / filled).toPrecision(6)), `${what}: the ladder by the cells filled`);
		// Each block's cells as counted by hand on this axis; nothing the tallies counted lies left of it.
		const Ls = S.layer >= 0 ? [S.layer] : range(0, layers.length), M = attnModel(r, cur, S)!;
		for (const [blk, rows] of [[0, range(n, E).map(rowAt)], [1, lower.filter((p) => rowAt(p)[1]).map(rowAt)]] as const) {
			const h = byHand(rows, S.win, D.TK, a0, G.per, nb, Ls);
			assert.ok(h.seen.every((j) => j >= a0) && (blk || h.seen.length), `${what}, block ${blk}: a source left of ${a0}: ${h.seen.reduce((a, b) => Math.min(a, b), Infinity)}`);
			assert.deepEqual([...G.cells[blk]], [...h.v], `${what}, block ${blk}: each cell's weight`);
		}
		for (const T of S.win ? [D.wtally!, M.sel!] : []) for (const m of T.L) for (const j of m.keys()) assert.ok(j >= a0, `${what}: ${j} counted`);
		// The head says where the axis starts, only where it moved.
		const en = (x: number) => x.toLocaleString("en");
		assert.ok(B[1].includes(a0 ? `${G.per} tok a cell · tokens ${en(a0)}–${en(G.E - 1)} (${en(G.E - a0)}) ` : `${G.per} tok a cell · ${en(G.E)} tok `), `${what}: ${B[1]}`);
		// Cell b's tokens (the hover line, session positions) from a0 + b·per, the last to the axis's end; its tag at 8 + b.
		for (const b of [0, 1, 33, filled - 1]) {
			const e = Math.min(E, a0 + (b + 1) * G.per), hl = plain(attnColumns(r, cur, { ...S, hover: `g:0:-1:${b}` }, W, 59, "truecolor")!.band[1]);
			assert.ok(hl.includes(` · tokens ${(a0 + b * G.per).toLocaleString("en")}–${(e - 1).toLocaleString("en")} `), `${what}, cell ${b}: ${hl}`);
			assert.ok(Math.floor((a0 + b * G.per - a0) / G.per) === b && Math.floor((e - 1 - a0) / G.per) === b && (b < filled - 1 || e === E), `${what}, cell ${b}`);
			assert.equal(c.tagAt(8 + b, 2), `g:0:-1:${b}`, `${what}: cell ${b}'s tag`);
		}
		assert.equal(c.tagAt(8 + filled, 2), undefined, `${what}: no cell past the axis`);
	}
	// At w back 100: the labels from the first cell (the turn the axis starts in; the system's, wholly left of it, gone),
	// the reply's at its cell; the strip's regions as all's at the same tokens; ▲ at the token.
	const A = attnColumns(r, cur, ALL, W, 59, "truecolor")!, Z = attnColumns(r, cur, { ...ALL, win: 100 }, W, 59, "truecolor")!, zp = Z.grid!.per, ap = A.grid!.per;
	const lab = (c: typeof A) => plain(c.band[c.band.length - 3]), strip = (c: typeof A) => cellsOf(c.band[c.band.length - 4]);
	assert.ok(lab(A).slice(8, 11) === "sys" && /^ {8}t1 /.test(lab(Z)) && !lab(Z).includes("sys") && lab(Z).indexOf("reply") === 8 + Math.floor(100 / zp), lab(Z));
	// The axis's numbers under the labels: its first token left, its last after the cells, round steps between at their cells.
	const tick = (c: typeof A) => plain(c.band[c.band.length - 2]);
	assert.ok(/^ {6}0 /.test(tick(A)) && /^ {2}1,400 +1,450 .* [\d,]+ *$/.test(tick(Z)) && tick(A).trimEnd().split(" ").pop() === tick(Z).trimEnd().split(" ").pop(), tick(Z));
	for (const m of [...tick(Z).slice(8).matchAll(/[\d,]+/g)].slice(0, -1)) assert.equal(m.index, Math.floor((+m[0].replace(/,/g, "") - 1400) / zp), `tick ${m[0]}`);
	for (const j of [1400, 1450, 1600, 1800]) assert.equal(strip(Z)[8 + Math.floor((j - 1400) / zp)].fg, strip(A)[8 + Math.floor(j / ap)].fg, `token ${j}'s region`);
	assert.notEqual(strip(Z)[8].fg, strip(Z)[8 + Math.floor(300 / zp)].fg, "the user's and the reply's apart");
	assert.deepEqual(strip(Z).flatMap((x, k) => (x.ch === "▲" ? [k] : [])), [8 + Math.floor((n + cur - 1400) / zp)]);
	// A cell hovered: its tokens marked in the session (pink: those read in it), none outside them.
	const b = Math.floor(120 / zp), a = 1400 + b * zp, H = attnColumns(r, cur, { ...ALL, win: 100, hover: `g:0:-1:${b}`, follow: true }, W, 59, "truecolor")!, pink: number[] = [];
	H.left!.forEach((l, y) => cellsOf(l).forEach((x, k) => x.bg === PINK_BG && pink.push(+(H.tagAt(k, y + H.band.length) ?? "").split(":")[1])));
	assert.ok(pink.length && pink.every((j) => j >= a && j < a + zp), `the session's marks: ${pink} (cell ${a}–${a + zp - 1})`);
});

test("attention: following a reply with w set, the axis stays at the reply's first token less w and the cells are kept, binned again only where all's would be (the cells' length changed)", () => {
	const { live, n, tok } = written(1500, 400), bins = new Set<object>(), lens = new Set<number>(), from = new Set<number>();
	for (let i = 0; i < 400; i++) {
		onEvent(live, tok(i));
		if (i < 300) continue;
		const G = attnColumns(live.reply, i, { ...ALL, win: 100 }, 252, 59, "truecolor")!.grid!, span = G.E - G.A0, step = 2 ** (Math.floor(Math.log2(span)) - 3);
		from.add(G.A0), lens.add(Math.ceil(span / step) * step), bins.add(attnDoc(live.reply)!.wtally!.bins!);
	}
	assert.deepEqual([...from], [n - 100]);
	assert.ok(bins.size === lens.size && lens.size <= 4, `${bins.size} binnings for ${lens.size} lengths over 100 tokens`);
});

test("attention: a cell's share and step from its tokens by hand (one token a cell); the bars' scale (the larger 3rd-heaviest cell, rounded up) and √ height", () => {
	const r = small().reply!, c = attnColumns(r, 2, ALL, 120, 40, "truecolor")!, G = c.grid!, B = c.band.map(plain);
	assert.ok(G.per === 1 && G.E === 11 && B.length === 18, `${JSON.stringify(G)}, ${B.length} lines`);
	// The reply so far: 3 rows at 2 layers, 6 pairs; past the template (see the tally's test): 3 .6, 4 .5, 6 1.4, 7 .1, 8 .5.
	// Cell 6 (the user's " Hi") 1.4/6; the ladder at 11 cells filled: STEPS5 × 232/11 → ≥11% step 5.
	const steps = [0.00006, 0.0002, 0.0005, 0.0015, 0.005].map((s) => (s * 232) / 11);
	assert.deepEqual(G.steps.map((s) => +s.toPrecision(6)), steps.map((s) => +s.toPrecision(6)));
	const line = (tag: string) => plain(attnColumns(r, 2, { ...ALL, hover: tag }, 120, 40, "truecolor")!.band[1]);
	const reads = (tag: string, v: number, step: number) => assert.ok(line(tag).includes(` · reads ${finePct(v)} step ${step} · `), `${tag}: ${line(tag)}`);
	reads("g:0:-1:6", 1.4 / 6, 5);
	assert.match(line("g:0:-1:6"), /tokens 6–6 user /);
	// Row L7 alone (3 .1, 4 .5, 6 .9 of 3 pairs): cell 3 1/30, step 4; the token's (its row: 6 .4 at L3, 3 and 4 .1 at L7, 2 pairs) cell 6 .2, step 5.
	reads("g:0:1:3", 0.1 / 3, 4);
	reads("g:1:-1:6", 0.4 / 2, 5);
	// Scale: the reply so far's 3rd-heaviest .083 → .1, the token's .05 → .05; the larger, .1.
	assert.ok(Math.abs(G.up - 0.1) < 1e-12 && Math.abs(G.lo - 0.05) < 1e-12 && G.scale === G.up, JSON.stringify(G));
	// √ height in eighths of 4 lines: cell 3 at the scale and 6 past it full, 4 and 8 √(.083/.1)·32 = 29 (▅ over three █),
	// 7 √(.017/.1)·32 = 13; the token's cell 3 √(.05/.1)·32 = 23 (▇ over two █).
	const col = (y0: number, b: number) => range(0, 4).map((y) => B[y0 + y][8 + b]).join("");
	assert.deepEqual([col(2, 6), col(2, 3), col(2, 4), col(2, 5), col(2, 7), col(2, 8)], ["████", "████", "▅███", "    ", "  ▅█", "▅███"]);
	assert.deepEqual([col(8, 3), col(8, 6)], [" ▇██", "████"]);
	// The rounding: 1, 1.5, 2, 3, 5, 7.5 × 10^n at or above the 3rd-heaviest; none read, none.
	for (const [v, want] of [[[0.9, 0.5, 0.11, 0.05], 0.15], [[0.3, 0.3, 0.3], 0.3], [[0.5, 0.4, 0.31], 0.5], [[0.9, 0.8, 0.7], 0.75], [[0.9, 0.8, 0.76], 1],
		[[0.02, 0.012, 0.0101], 0.015], [[0.002, 0.002, 0.002], 0.002], [[0.5, 0.2], 0.2], [[0.4, 0.3, 0.1], 0.1], [[0, 0, 0], 0]] as const)
		assert.ok(Math.abs(barScale(Float64Array.from(v)) - want) < 1e-12, `${v}: ${barScale(Float64Array.from(v))}`);
});

/** A reply reading evenly over a long prompt (every source the same weight): the bars' scale small. */
function even(n = 6000, g = 200) {
	const live: Live = { base: "http://h", clientId: "", level: "on", connected: true, attn: true }, layers = range(0, 12);
	onEvent(live, { type: "start", rid: "r", model: "m" });
	onEvent(live, { type: "prompt", rid: "r", n, tokens: Array.from({ length: n }, (_, j) => [j < 3 ? "<|im_start|>" : ` p${j}`, j < 3 ? 0 : j < n / 2 ? 1 : 2]) });
	let h = 11;
	const rnd = () => ((h = (Math.imul(h, 1103515245) + 12345) >>> 0) / 2 ** 32);
	for (let i = 0; i < g; i++) {
		const q = n + i - 1, L = layers.map(() => Array.from({ length: 25 }, () => [3 + Math.floor(rnd() * (q - 6)), 0.03]));
		onEvent(live, { type: "token", rid: "r", i, id: i, text: ` r${i}`, p: 0.9, entropy: 0, alts: [], n_layers: 12,
			...(i < g - 1 ? { attn: { layers, L, Lreads: layers.map(() => 30), top: L[0], reads: 30, spread: 80 } } : {}) });
	}
	return live.reply!;
}

test("attention: the band's scale from the blocks that have a scale (a token without attention leaves the lower out); the ticks' labels fit their column", () => {
	const r = even(), c = attnColumns(r, 199, ALL, 1600, 120, "truecolor")!, G = c.grid!, B = c.band.map(plain);
	assert.ok(G.lo === 0 && G.up > 0 && G.up < 0.01 && G.scale === G.up, `the token's block empty: ${JSON.stringify({ up: G.up, lo: G.lo, scale: G.scale })}`);
	// Each tick a share and ┐ or ┤ in the 8 columns, whole (fewer figures where 2 do not fit: 0.009%, not .0094%), the
	// line's share of the scale (√).
	const ticks = B.slice(2, 6).filter((l) => /[┐┤]$/.test(l.slice(0, 8))).map((l) => l.slice(0, 8));
	assert.equal(ticks.length, 3, `${B.slice(2, 6).map((l) => l.slice(0, 8))}`);
	for (const [y, t] of [0, 2, 3].map((y, x) => [y, ticks[x]] as const)) {
		const m = /^ *(\d+(\.\d+)?)% [┐┤]$/.exec(t), want = G.scale * ((4 - y) / 4) ** 2 * 100;
		assert.ok(m && Math.abs(+m[1] - want) / want < 0.35, `line ${y}: "${t}" for ${want}%`);
	}
});

test("attention: a pinned prompt token's number under the lower block's name (its place, as 'token N' says it); the reply's label never left of the reply, ▸ alone where it does not fit; a lower block's cell hovered not read by the single grid", () => {
	const { live, n, g, tok, step } = written(1500, 400);
	for (let i = 0; i < g; i++) onEvent(live, tok(i));
	onEvent(live, { type: "prompt_attn", rid: "r", at: 1000, rows: Array.from({ length: 100 }, (_, k) => step(1000 + k - n + 1)) });
	const r = live.reply!, B = attnColumns(r, g - 1, { ...ALL, pin: true, at: 1050 }, 252, 59, "truecolor")!.band.map(plain);
	const y = B.findIndex((l) => l.startsWith("token  │"));
	assert.ok(y > 0 && B[y + 1].startsWith("1,050  │"), `the lower block's labels: ${B[y].slice(0, 9)} / ${B[y + 1].slice(0, 9)}`);
	assert.match(B[0], / token 1,050 /, "the title says it in full");
	// A reply of 3 tokens: under 5 cells, ▸ at its first cell; 400, the word at its first cell.
	for (const [toks, word] of [[3, false], [400, true]] as const) {
		const W = written(1500, toks);
		for (let i = 0; i < toks; i++) onEvent(W.live, W.tok(i));
		const c = attnColumns(W.live.reply!, toks - 1, ALL, 252, 59, "truecolor")!, lab = plain(c.band[c.band.length - 3]), rx = 8 + Math.floor(1500 / c.grid!.per);
		assert.equal(lab.indexOf("reply"), word ? rx : -1, `${toks} tokens: |${lab.slice(rx - 10, rx + 10)}|`);
		if (!word) assert.equal(lab.indexOf("▸"), rx, `${toks} tokens: ▸ at the reply's cell`);
	}
	// The band given way (26 lines): a lower block's cell hovered left over is no cell of the single grid's.
	const cellLine = (tag: string) => attnColumns(r, g - 1, { ...ALL, hover: tag }, 252, 26, "truecolor")!.right.map(plain).find((l) => / · tokens /.test(l));
	assert.equal(cellLine("g:1:1:20"), undefined);
	assert.match(cellLine("g:0:1:20") ?? "", /^so far · /);
});

test("attention screen: the band or the single grid decided by the height without ? (the recipe's lines): from 32 rows the band, with ? too, shorter, the panel the rest; every line its width", () => {
	const live = longer();
	for (const width of [100, 255]) for (const rows of [30, 31, 32, 33, 34, 35, 36]) {
		const host: any = { live, captions: false }, d = new Dock({ terminal: { rows }, requestRender() {} }, piTheme, host);
		d.handleInput("v");
		const shot = (q: boolean) => {
			host.captions = q;
			const out = d.render(width), at = `${width}x${rows}${q ? " ?" : ""}`;
			assert.equal(out.length, rows, at);
			for (const l of out) assert.equal(visibleWidth(l), width, `${at}: ${plain(l)}`);
			const L = text(out);
			assert.ok(!L.some((l) => /rows (\d+)-(\d+)/.test(l) && +/rows (\d+)-(\d+)/.exec(l)![2] < +/rows (\d+)-(\d+)/.exec(l)![1]), `${at}: no rows named past the room (rows 1-0)`);
			return { band: L.some((l) => l.startsWith("so far │")) ? L.filter((l) => /^(so far|token |L\d)/.test(l)).length : 0, grid: L.some((l) => /(^|│ )layers {2}\d+ tok/.test(l)), panel: L.some((l) => l.includes(" ATTENTION ")) };
		};
		const a = shot(false), b = shot(true), at = `${width}x${rows}`;
		assert.equal(!!a.band, rows >= 32, `${at}: the band from 32 rows`);
		assert.ok(!!b.band === !!a.band && b.grid === a.grid && a.grid === !a.band, `${at}: ? keeps the kind: ${JSON.stringify([a, b])}`);
		assert.ok(b.band <= a.band && a.panel && b.panel, `${at}: with ? the band no taller`);
	}
});

test("attention: thinking a kind of its own (the reply's up to its </think>, an earlier turn's in the prompt): its share, colour and legend", () => {
	const live: Live = { base: "http://h", clientId: "", level: "on", connected: true, attn: true };
	onEvent(live, { type: "start", rid: "r", model: "m" });
	const P = [["<|im_start|>", 0], ["assistant", 0], ["\n", 0], ["<think>", 0], [" hmm", 4], ["</think>", 0], [" ok", 4], ["<|im_end|>", 0], [" Hi", 2], [" there", 2], ["<think>", 0]];
	onEvent(live, { type: "prompt", rid: "r", n: P.length, tokens: P });
	const C = P.length, srcs = [[4, 0.2], [6, 0.1], [C, 0.3], [8, 0.4]];
	[" a", " b", " c", "</think>", " d", " e", " f"].forEach((text, i) => onEvent(live, { type: "token", rid: "r", i, id: i, text, ...(text === "</think>" ? { kind: 0 } : {}), p: 0.9, entropy: 0, alts: [], n_layers: 8,
		attn: { layers: [3, 7], L: [srcs, srcs], Lreads: [4, 4], top: srcs, reads: 4, spread: 6 } }));
	const D = attnDoc(live.reply)!;
	assert.deepEqual([...D.TK.subarray(0, D.NTOK)], [0, 0, 0, 0, 5, 0, 4, 0, 2, 2, 0, 5, 5, 5, 0, 4, 4, 4]);
	// The last token's reads: thinking's the earlier turn's and the reply's (.2 + .3), the reply's the earlier answer's.
	const sh = attnModel(live.reply, 6, ALL)!.sh!;
	assert.ok(Math.abs(sh[5] - 0.5) < 1e-6 && Math.abs(sh[4] - 0.1) < 1e-6 && Math.abs(sh[2] - 0.4) < 1e-6, `${sh}`);
	const d = dockOf(live, 60);
	d.handleInput("v");
	const out = d.render(223), THINK = "\x1b[38;2;175;131;74m", THINKC = "\x1b[38;2;182;147;102m", lines = text(out);
	assert.ok(!lines.some((l) => /\bfrom (think|user|reply) \d/.test(l)), "its reads by region: the band's, by colour, not a line");
	assert.ok(out.some((l) => l.includes(`${THINK} ▄`) && plain(l).includes("▄ think ▄ reply")), "the band's legend");
	assert.ok(out.some((l) => l.includes(`${THINKC}✻ `)), "the session's thinking in its colour");
	// The session: the earlier turn's thinking and the reply's alike, open under ✻.
	assert.ok(lines.some((l) => /^✻ hmm/.test(l)) && lines.some((l) => /^✻ a b c/.test(l)), "the session's thinking");
});

test("attention screen: the now line one line: nothing under it moves as the tokens' texts and numbers change", () => {
	const { live, tok } = written(1500, 200, 1000), words = [" a", " consequently", " pancakes", ",", " 1", " thoroughly"];
	const ys = new Map<number, Set<number>>();
	for (let i = 0; i < 200; i++) {
		const ev = tok(i);
		ev.text = words[i % words.length];
		ev.attn.reads = [3, 30, 3000, 300000, 12][i % 5];
		onEvent(live, ev);
		for (const w of [178, 252, 330]) {
			const c = attnColumns(live.reply, i, ALL, w, 59, "truecolor")!, y = c.right.findIndex((l) => plain(l).startsWith("set aside"));
			if (!ys.has(w)) ys.set(w, new Set());
			ys.get(w)!.add(y);
		}
	}
	for (const [w, s] of ys) assert.equal(s.size, 1, `${w}: set aside at ${[...s]}`);
	assert.deepEqual([...ys.get(178)!, ...ys.get(252)!, ...ys.get(330)!], [1, 1, 1]);   // the now line one line at every width
});

test("attention: a layer setting left from a reply with more layers: all layers (no throw, no Lundefined); l goes on from there", () => {
	const mk = (layers: number[]) => {
		const live: Live = { base: "http://h", clientId: "", level: "on", connected: true, attn: true };
		onEvent(live, { type: "start", rid: "r", model: "m" });
		onEvent(live, { type: "prompt", rid: "r", n: PROMPT.length, tokens: PROMPT });
		STEPS.forEach((st, i) => onEvent(live, { type: "token", rid: "r", i, id: i, text: " A", p: 0.9, entropy: 0, alts: [], n_layers: 8,
			attn: { layers, L: layers.map((_, l) => st.L[l % 2]), Lreads: layers.map(() => 4), top: st.top, reads: 4, spread: 6 } }));
		return live;
	};
	const S = { ...ALL, layer: 4 };
	for (const layers of [[3, 7, 11, 15], [7]]) {
		const r = mk(layers).reply!, c = attnColumns(r, 2, S, 252, 59, "truecolor")!;
		assert.ok(plain(c.band[0]).includes(`${layers.length} layer`) && ![...c.band, ...c.right].some((l) => plain(l).includes("undefined")), `${layers}`);
		assert.deepEqual(picks(r, attnModel(r, 2, S)!), picks(r, attnModel(r, 2, ALL)!));
		assert.equal(layerOf(S, layers.length), -1);
		assert.ok(attnKeys(S, layers, false).includes(`l L${layers[0]}`));
	}
	const live = mk([7]), d = dockOf(live, 60);
	d.handleInput("v");
	d.attn.layer = 4;
	d.handleInput("l");
	assert.equal(d.attn.layer, 0);
});

test("attention screen: a model recording every layer (43): several layers a row, the same rows in both blocks, the sources keep their room; a cell's line names its layers", () => {
	const { live, tok } = written(1500, 300, 1000, 43);
	for (let i = 0; i < 300; i++) onEvent(live, tok(i));
	for (const [width, rows] of SIZES) {
		const w = width - 3, h = rows - 4, c = attnColumns(live.reply, 299, ALL, w, h, "truecolor")!, r = c.right.map(plain), at = `${width}x${rows}`;
		const names = c.band.map(plain).filter((l) => /^L\d+(-\d+)? /.test(l)).map((l) => l.slice(0, 8)), n = names.length / 2;
		assert.ok(n >= 4 && n <= 12 && names.slice(0, n).join() === names.slice(n).join(), `${at}: ${n} rows a block, the same in both: ${names}`);
		assert.equal(names[0].trim(), `L0-${Math.ceil(43 / n) - 1}`, `${at}: layers a row`);
		const t = r.findIndex((l) => / TOTALS /.test(l));
		assert.ok(t > 0 && r.length - t - 1 >= 8 && c.band.length <= h / 2 + 4 && h - c.band.length >= 16, `${at}: ${r.length - t - 1} tally rows under a band of ${c.band.length}`);
		const hov = attnColumns(live.reply, 299, { ...ALL, hover: "g:0:1:3" }, w, h, "truecolor")!;
		assert.ok(plain(hov.band[1]).startsWith(`so far · ${names[1].trim()} · tokens `), `${at}: the hover line: ${plain(hov.band[1])}`);
	}
});

test("attention: Mistral 5 Nano's [THINK]…[/THINK] is thinking as <think>…</think> is: an earlier turn's and the reply's, the marks the template's", () => {
	const live: Live = { base: "http://h", clientId: "", level: "on", connected: true, attn: true };
	onEvent(live, { type: "start", rid: "r", model: "m" });
	const P = [["[INST]", 0], [" Hi", 2], ["[/INST]", 0], ["[THINK]", 0], [" hmm", 4], ["[/THINK]", 0], [" ok", 4], ["</s>", 0],
		["[INST]", 0], [" more", 2], ["[/INST]", 0], ["[THINK]", 0]];
	onEvent(live, { type: "prompt", rid: "r", n: P.length, tokens: P });
	[" a", " b", "[/THINK]", " d"].forEach((text, i) => onEvent(live, { type: "token", rid: "r", i, id: i, text, ...(text === "[/THINK]" ? { kind: 0 } : {}), p: 0.9, entropy: 0, alts: [], n_layers: 8,
		attn: { layers: [3], L: [[[1, 0.5]]], Lreads: [4], top: [[1, 0.5]], reads: 4, spread: 6 } }));
	const D = attnDoc(live.reply)!;
	assert.deepEqual([...D.TK.subarray(0, D.NTOK)], [0, 2, 0, 0, 5, 0, 4, 0, 0, 2, 0, 0, 5, 5, 0, 4]);
	assert.deepEqual([D.DS[3], ...D.DS.slice(D.CTX)], ["⟨think⟩", " a", " b", "⟨/think⟩", " d"]);
});

test("attention: Muse Glimmer's message to itself is thinking while it streams (its marks runs of tokens), cut mid-thought too; an earlier turn's in the prompt", () => {
	const G = [" to", "=self", "<|message|>"], U = ["<|eom|>", "<|start|>", "assistant", " to", "=user", "<|message|>"];
	const kindOf = (s: string) => (s.startsWith("<|") ? 0 : 4);
	const live: Live = { base: "http://h", clientId: "", level: "on", connected: true, attn: true };
	onEvent(live, { type: "start", rid: "r", model: "m" });
	// an earlier turn kept its thinking: its tokens are the earlier reply's (4) in the prompt, thinking's (5) here
	const P = [["<|start|>", 0], ["user", 0], ["<|message|>", 0], [" Hi", 2], ["<|eot|>", 0], ["<|start|>", 0], ["assistant", 0],
		...G.map((t) => [t, kindOf(t)]), [" hmm", 4], ...U.map((t) => [t, kindOf(t)]), [" ok", 4], ["<|eot|>", 0], ["<|start|>", 0], ["assistant", 0]];
	onEvent(live, { type: "prompt", rid: "r", n: P.length, tokens: P });
	const send = (texts: string[], from: number) => texts.forEach((text, k) => onEvent(live, { type: "token", rid: "r", i: from + k, id: from + k, text, kind: kindOf(text) as 0 | 4,
		p: 0.9, entropy: 0, alts: [], n_layers: 8, attn: { layers: [3], L: [[[1, 0.5]]], Lreads: [4], top: [[1, 0.5]], reads: 4, spread: 6 } }));
	const reply = () => { const D = attnDoc(live.reply)!; return [...D.TK.subarray(D.CTX, D.NTOK)]; };
	send([...G, " Pan", "cakes"], 0);
	assert.deepEqual([...attnDoc(live.reply)!.TK.subarray(7, 18)], [4, 4, 0, 5, 0, 0, 5, 5, 5, 0, 4], "the earlier turn's");
	assert.deepEqual(reply(), [5, 5, 0, 5, 5], "thinking as it streams, its header too, before its end arrives (and so a reply cut here)");
	send([...U, " Mix"], 5);
	assert.deepEqual(reply(), [5, 5, 0, 5, 5, 0, 0, 5, 5, 5, 0, 4], "the answer after the answer's header");
});

test("attention: a prompt ending in an empty think block (thinking off): the answer is the reply's, not thinking", () => {
	const cases: [string[], number[]][] = [[["<think>", "</think>", "\n"], [4, 4, 4]], [["<think>", "\n\n", "</think>", "\n\n"], [4, 4, 4]], [["<think>", "\n"], [5, 5, 5]]];
	for (const [tail, kinds] of cases) {
		const live: Live = { base: "http://h", clientId: "", level: "on", connected: true, attn: true };
		onEvent(live, { type: "start", rid: "r", model: "m" });
		const P = [["<|im_start|>", 0], [" Hi", 2], ["<|im_start|>", 0], ["assistant", 0], ...tail.map((t) => [t, 0])];
		onEvent(live, { type: "prompt", rid: "r", n: P.length, tokens: P });
		[" Pancakes", " need", " flour"].forEach((text, i) => onEvent(live, { type: "token", rid: "r", i, id: i, text, p: 0.9, entropy: 0, alts: [], n_layers: 8,
			attn: { layers: [3], L: [[[1, 0.5]]], Lreads: [4], top: [[1, 0.5]], reads: 4, spread: 6 } }));
		const D = attnDoc(live.reply)!;
		assert.deepEqual([...D.TK.subarray(D.CTX, D.NTOK)], kinds, JSON.stringify(tail));
	}
});

test("attention: an answer quoting a thinking mark stays answer: after its thinking ended, and with thinking off; inside open thinking a typed-out mark ends it", () => {
	const cases: [string[], string[], number[]][] = [
		[["<think>", "\n\n", "</think>", "\n\n"], ["Use", " </", "think", ">", " tags"], [4, 4, 4, 4, 4]],
		[["<think>", "\n"], ["hm", "</think>", "Use", " </", "think", ">"], [5, 5, 4, 4, 4, 4]],
		[["<think>", "\n"], ["I", " see", " </", "think", ">", " Hi"], [5, 5, 5, 5, 5, 4]],
	];
	for (const [tail, texts, kinds] of cases) {
		const live: Live = { base: "http://h", clientId: "", level: "on", connected: true, attn: true };
		onEvent(live, { type: "start", rid: "r", model: "m" });
		const P = [["<|im_start|>", 0], [" Hi", 2], ["<|im_start|>", 0], ["assistant", 0], ...tail.map((t) => [t, 0])];
		onEvent(live, { type: "prompt", rid: "r", n: P.length, tokens: P });
		texts.forEach((text, i) => onEvent(live, { type: "token", rid: "r", i, id: i, text, p: 0.9, entropy: 0, alts: [], n_layers: 8,
			attn: { layers: [3], L: [[[1, 0.5]]], Lreads: [4], top: [[1, 0.5]], reads: 4, spread: 6 } }));
		const D = attnDoc(live.reply)!;
		assert.deepEqual([...D.TK.subarray(D.CTX, D.NTOK)], kinds, JSON.stringify(texts));
	}
});

test("attention screen: a source row's excerpt stops at the token, its source keeps its column while following; w back 10 lists only those 10 back; wide characters by columns", () => {
	const { live, tok } = written(1500, 300, 1000), S = { ...ALL, win: 10, pin: true }, col = new Map<number, number>();
	let rows = 0;
	for (let i = 0; i < 300; i++) {
		// Reply tokens 5, 6 and 7 back read too (its row 4, 5 and 6 back: within w).
		const ev = tok(i);
		[5, 6, 7].forEach((x) => (ev.attn.top[x][0] = 1500 + i - x));
		onEvent(live, ev);
		const c = attnColumns(live.reply, i, S, 252, 59, "truecolor")!;
		for (let y = c.right.findIndex((l) => / sources read/.test(plain(l))) + 1; y > 0 && y < 59; y++) {
			const t = c.tagAt(c.lw + 3 + c.rw - 1, y + c.band.length);
			if (t && /^s:\d+:t$/.test(t)) assert.ok(1500 + i - 1 - +t.split(":")[1] < 10, `token ${i}: ${t} within w`);
			if (!t || !/^s:\d+:t$/.test(t) || +t.split(":")[1] < 1500) continue;
			const j = +t.split(":")[1], x = plain(c.right[y]).search(new RegExp(`(?<!\\d)r${j - 1500}(?!\\d)`));
			if (x < 0) continue;
			rows++;
			if (col.has(j)) assert.equal(x, col.get(j), `token ${i}: r${j - 1500} moved`);
			col.set(j, x);
		}
	}
	assert.ok(rows > 500, `${rows} rows seen`);
	// Stepped back: nothing written after the token in focus quoted.
	for (const cur of [120, 200]) {
		const r = attnColumns(live.reply, cur, ALL, 252, 59, "truecolor")!.right.map(plain).filter((l) => /^ +\d+ [█▏▎▍▌▋▊▉ ]{6} /.test(l));
		for (const l of r) for (const m of l.matchAll(/\br(\d+)\b/g)) assert.ok(+m[1] <= cur, `${cur}: ${l}`);
	}
	// Wide characters: each row exactly its width, the words before the source measured in columns.
	const wide: Live = { base: "http://h", clientId: "", level: "on", connected: true, attn: true }, CJK = ["面粉", "鸡蛋", "牛奶", "黄油"];
	onEvent(wide, { type: "start", rid: "r", model: "m" });
	onEvent(wide, { type: "prompt", rid: "r", n: 400, tokens: Array.from({ length: 400 }, (_, j) => [j < 3 ? "<|im_start|>" : ` ${CJK[j % 4]}${j}`, j < 3 ? 0 : 2]) });
	for (let i = 0; i < 20; i++) onEvent(wide, { type: "token", rid: "r", i, id: i, text: " x", p: 0.9, entropy: 0, alts: [], n_layers: 8,
		attn: { layers: [3, 7], L: [3, 7].map(() => Array.from({ length: 10 }, (_, x) => [50 + x * 30, 0.3 / (x + 1)])), Lreads: [4, 4], top: Array.from({ length: 10 }, (_, x) => [50 + x * 30, 0.3 / (x + 1)]), reads: 4, spread: 6 } });
	const c = attnColumns(wide.reply, 19, { ...ALL, pin: true }, 178, 46, "truecolor")!, lit = c.right.filter((l) => /^ +\d+ [█▏▎▍▌▋▊▉ ]{6} /.test(plain(l)));
	assert.ok(lit.length >= 6);
	for (const l of lit) assert.equal(visibleWidth(plain(l)), 178);
	// The source after at most 42% of the excerpt's room (the bar and share take 17 columns): about 70, not 110.
	const xs = lit.slice(2, 6).map((l) => visibleWidth(plain(l.slice(0, l.indexOf("\x1b[48;2;", l.indexOf("%"))))));
	assert.ok(xs.every((x) => x <= 17 + Math.floor((178 - 17) * 0.42)), `${xs}`);
});

test("attention screen: token numbers from 0 everywhere, as the board's; an edit's answer counts the tokens it continues, which have no attention of their own", () => {
	const live = small(), d = dockOf(live, 60);
	d.handleInput("v");
	d.handleInput("\x1b[D");
	const lines = text(d.render(223));
	assert.ok(lines[0].includes("paused at #1") && lines.some((l) => l.includes("now  B  #1 ")), lines.slice(0, 4).join("\n"));
	// An edit's answer from token 2 of r: its own first token is #2; stepped onto #0 (r's), it says so.
	onEvent(live, { type: "end", rid: "r", n_tokens: 3, trace_id: "T" });
	onEvent(live, { type: "start", rid: "e", model: "m", edit: { of: "r", at: 2 } });
	onEvent(live, { type: "prompt", rid: "e", n: PROMPT.length + 2, tokens: [...PROMPT, [" A", 4], [" B", 4]] });
	onEvent(live, { type: "token", rid: "e", i: 0, id: 0, text: " Z", p: 0.9, entropy: 0, alts: [], n_layers: 8, attn: attnOf(STEPS[0]) });
	const e = dockOf(live, 60);
	e.handleInput("v");
	assert.ok(text(e.render(223)).some((l) => l.includes("now  Z  #2 ")));
	e.handleInput("\x1b[D");
	e.handleInput("\x1b[D");
	const at0 = text(e.render(223));
	assert.ok(at0[0].includes("paused at #0") && at0.includes("a token of the reply edited: no attention here"), at0.join("\n"));
});

test("attention screen: the TOTALS of the reply so far under the panel, the full height; a reply token hovered (its title pink) or the one in focus pinned (amber): the tally above, the same, its sources below, by its weight; the now line and the grid's ▄ follow too", () => {
	const { live, n, g, tok } = written(1500, 300);
	for (let i = 0; i < g; i++) onEvent(live, tok(i));
	const r = live.reply!, at = (S: AttnState) => attnColumns(r, g - 1, S, 252, 59, "truecolor")!;
	const title = (c: ReturnType<typeof at>, i: number) => c.right.findIndex((l) => new RegExp(`  #${i} · \\d+ sources read`).test(plain(l)));
	const tally = listOf(at(ALL), true), x = 252 - 126 + 30;
	// Nothing hovered (or a source): the TOTALS down to the foot.
	for (const S of [ALL, { ...ALL, hover: "s:500" }]) {
		const c = at(S), R = c.right.map(plain), ty = R.findIndex((l) => / TOTALS +[\d,]+ tokens · \d+ sources · rows 1-/.test(l));
		assert.ok(ty === 2 && !R.some((l) => / sources read/.test(l)) && c.paneAt(x, 58) === "tally" && c.paneAt(x, c.band.length + ty + 1) === "tally" && c.paneAt(x, c.band.length - 1) === undefined, `${S.hover}: ${ty}`);
		assert.deepEqual(listOf(c, true), tally);
	}
	for (const [S, i, bg] of [[{ ...ALL, pin: true }, g - 1, PINK_BG], [{ ...ALL, hover: `r:${n + 120}` }, 120, PINK_BG], [{ ...ALL, pin: true, hover: `r:${n + 120}` }, g - 1, PINK_BG]] as const) {
		const c = at(S), R = c.right.map(plain), sy = title(c, i), fy = R.findIndex((l) => /^\d+ sources hold \d+% of its weight · top 10 \d+%/.test(l)), what = `${S.hover ?? ""}${S.pin ? " pinned" : ""}`;
		assert.ok(sy > 15 && fy === c.right.length - 1, `${what}: title ${sy}, foot ${fy}`);
		assert.ok(c.right[sy].includes(`${bg}\x1b[1m`), `${what}: its title pink, hovered or pinned`);
		assert.deepEqual(listOf(c, true), tally.slice(0, listOf(c, true).length), `${what}: the tally the same`);
		assert.ok(listOf(c, true).length > 8 && c.paneAt(x, c.band.length + sy - 1) === "tally" && c.paneAt(x, c.band.length + sy + 1) === "reads", `${what}: the tally above`);
		assert.ok(R.some((l) => new RegExp(`^now .* #${i}  reads ~`).test(l)), `${what}: the now line its`);
		const rows = R.slice(sy + 1, fy).filter(Boolean), m = rows.map((l) => /^ +(\d+) [█▏▎▍▌▋▊▉ ]{6} +([\d.]+)%  \S/.exec(l)!);
		assert.ok(rows.length >= 9 && m.every((x, k) => +x[1] === k + 1 && (!k || +x[2] <= +m[k - 1][2])), `${what}: ranked by weight: ${m.map((x) => x?.[2])}`);
		const M = attnModel(r, g - 1, S)!;
		assert.equal(M.me, i, `${what}: the panel's token`);
	}
});

test("attention screen: hovering a reply token in the session shows its sources, leaving the token in focus's; a click steps there (its sources stay); a row hovered marks its source pink there and in the session; the wheel over the list scrolls it", () => {
	const { live, n, g, tok } = written(1500, 300);
	for (let i = 0; i < g; i++) onEvent(live, tok(i));
	const r = live.reply!, { send, move, click, wheel, d } = screenOf(live, 255, 63), S = (d as any).attn as AttnState;
	let s = send("v");
	const c = attnColumns(r, g - 1, { ...ALL }, 252, 59, "truecolor")!, where = new Map<string, [number, number]>();
	for (let y = 0; y < 59; y++) for (let x = 0; x < 252; x++) {
		const t = c.tagAt(x, y);
		if (t && !where.has(t)) where.set(t, [x + 2, y + 2]);
	}
	const of = (s: string[]) => +/#(\d+) · \d+ sources read/.exec(s.map(plain).join("\n"))![1], rows = (s: string[]) => +/#\d+ · \d+ sources read · rows (\d+)-\d+/.exec(s.map(plain).join("\n"))![1];
	const rt = [...where.keys()].filter((t) => /^r:\d+$/.test(t)).sort((x, y) => where.get(x)![1] - where.get(y)![1]).at(-2)!, [rx, ry] = where.get(rt)!, i = +rt.slice(2) - n;
	const [px, py] = where.get([...where.keys()].find((t) => /^s:\d+$/.test(t) && +t.slice(2) < n && where.get(t)![0] < 120)!)!;
	const has = (s: string[]) => s.some((l) => / sources read/.test(plain(l)));
	assert.ok(!has(s) && i !== g - 1, "nothing hovered: the tally alone");
	assert.ok(!has(move(px, py)), "a prompt token: the tally alone");
	s = move(rx, ry);
	const sy = s.findIndex((l) => /#\d+ · \d+ sources read/.test(plain(l))), x = plain(s[sy]).lastIndexOf("│") + 2 + 30;
	assert.equal(of(s), i, "a reply token hovered: its, under the tally");
	assert.ok(!has(move(x, 2)), "left: the tally alone again");
	// A click steps there; its sources stay as the mouse leaves; a row hovered: pink there and its source in the session.
	s = click(rx, ry);
	assert.match(plain(s[0]), new RegExp(`paused at #${i}\\b`));
	s = move(x, sy + 2);
	assert.ok(of(s) === i && /^s:\d+:t$/.test(S.hover!), "stepped: its");
	assert.ok(s[sy + 2].includes(PINK_BG) && s.slice(2, -2).some((l) => l.slice(0, l.indexOf("│")).includes(PINK_BG)), "a row: pink, its source pink in the session");
	// The wheel over the list: its rows, the token staying.
	assert.equal(rows(s), 1);
	s = wheel(x, sy + 3, 1);
	assert.ok(rows(s) === 2 && S.sub === 1, "the rows scroll");
	assert.match(plain(s[0]), new RegExp(`paused at #${i}\\b`), "it does not step");
	// The click pinned it (▣): another reply token hovered leaves the panel on it, still marked pink in the session.
	const [ox, oy] = where.get([...where.keys()].filter((t) => /^r:\d+$/.test(t) && t !== rt).at(-1)!)!;
	s = move(ox, oy);
	assert.ok(S.pin && of(s) === i && s.map(plain).some((l) => l.includes(`▣ `)), "pinned: hovering another leaves it");
	// ←: the pin moves with the token in focus; esc unpins (the screen stays), esc again leaves.
	s = send("\x1b[D");
	assert.ok(S.pin && of(move(ox, oy)) === i - 1, "← keeps it pinned, on the token stepped to");
	send("\x1b");
	assert.ok(!S.pin && (d as any).attnPage, "esc unpins, the screen stays");
	assert.equal(of(move(ox, oy)), +[...where.keys()].filter((t) => /^r:\d+$/.test(t) && t !== rt).at(-1)!.slice(2) - n, "unpinned: the hovered token's again");
	// A click pins, a click on it again lets it go: nothing picked, the whole reply.
	click(rx, ry);
	assert.ok(S.pin, "pinned");
	click(rx, ry);
	assert.ok(!S.pin && (d as any).sel === -1, "the pinned one clicked again: the whole reply");
});

test("attention screen: the sources list, the tokens just before too: every source a chosen layer recorded; each row's layer cells lit where that layer's own top has it", () => {
	// Token 2 (its row at 9): layer 3 reads 6 (.4), layer 7 reads 3 and 4 (.1 each): of 2 pairs, 6 20%, 3 and 4 5%.
	const r = small().reply!, c = attnColumns(r, 2, { ...ALL, pin: true }, 252, 59, "truecolor")!;
	assert.deepEqual(sourcesOf(c), [6, 3, 4], "by weight");
	assert.ok(c.right.map(plain).some((l) => /#2 · 3 sources read/.test(l)), "its title: how many it reads");
	// A row's cells: the sources list's (under its title), or TOTALS'.
	const cells = (j: number, tally = false) => {
		const y0 = c.right.findIndex((l) => (tally ? / TOTALS / : / sources read/).test(plain(l)));
		const row = c.right.find((_, y) => y > y0 && c.tagAt(c.lw + 3 + c.rw - 1, y + c.band.length) === `s:${j}:t`)!;
		return [...row.matchAll(/\x1b\[38;2;(\d+;\d+;\d+)m\x1b\[48;2;[\d;]+m(▀+)/g)].flatMap((m) => Array(m[2].length).fill(m[1]));
	};
	const [six, three, four] = [cells(6), cells(3), cells(4)];
	assert.ok(six.length === 2 && three.length === 2 && four.length === 2, `a cell a layer: ${six} ${three} ${four}`);
	assert.ok(six[0] !== six[1] && three[0] === six[1] && four[0] === six[1], "6: layer 3's only; 3 and 4 layer 7's only");
	assert.ok(three[1] !== three[0] && three[1] !== six[0] && three[1] === four[1], "3: layer 7's, dimmer (0.1 against 0.4)");
	// TOTALS' rows draw none (the band shows the layers): the excerpt takes their columns.
	assert.deepEqual([cells(6, true), cells(3, true)], [[], []], "TOTALS: no layer cells");
	// Every source a chosen layer recorded (25 a layer), the template's aside: all listed, the wheel down to the last.
	const { live, g, tok } = written(1500, 50);
	for (let i = 0; i < g; i++) onEvent(live, tok(i));
	const D = attnDoc(live.reply)!, st = live.reply!.tokens[g - 1].attn!, want = new Set<number>();
	for (let x = 0; x < st.src.length; x++) if (st.src[x] >= 0 && st.w[x] > 0 && D.TK[st.src[x]] !== 0) want.add(st.src[x]);
	const S: AttnState = { ...ALL, pin: true }, at = () => attnColumns(live.reply, g - 1, S, 252, 59, "truecolor")!, got = new Set<number>();
	assert.ok(at().right.map(plain).some((l) => l.includes(`${want.size} sources read · rows 1-`)), "its title");
	for (let k = 0; k < want.size; k++, S.sub = k) for (const j of sourcesOf(at())) got.add(j);
	assert.deepEqual([...got].sort((a, b) => a - b), [...want].sort((a, b) => a - b), "every one listed");
});

test("attention: a prompt token whose row the engine scored (prompt_attn) as a reply token: hovered, its sources below the TOTALS; a click pins it, the session lighting its reads; again or esc unpins; one without a row as before", () => {
	const { live, n, g, tok, layers } = written(1500, 300);
	for (let i = 0; i < g; i++) onEvent(live, tok(i));
	const r = live.reply!, at = 600, row = (q: number) => ({ layers, L: layers.map(() => Array.from({ length: 25 }, (_, x) => [q - 3 - x * 7, +(0.3 / (x + 1)).toFixed(5)])),
		Lreads: layers.map(() => 30), top: Array.from({ length: 30 }, (_, x) => [q - 3 - x * 5, +(0.2 / (x + 1)).toFixed(5)]), reads: 30, spread: 80 });
	// Rows at..n-2 (prompt tokens at+1..n-1), the last one null.
	onEvent(live, { type: "prompt_attn", rid: "r", at, rows: [...Array.from({ length: n - 2 - at }, (_, k) => row(at + k)), null] });
	onEvent(live, { type: "prompt_attn", rid: "r", at: -1, rows: [] });
	assert.ok(r.promptAttn?.at === at && r.promptAttn.steps.length === n - 1 - at && r.promptAttn.steps.at(-1) === undefined, "packed; a malformed one left out");
	const j = 1200, cols = (S: AttnState) => attnColumns(r, g - 1, S, 252, 59, "truecolor")!;
	const tally = listOf(cols(ALL), true), titled = (c: ReturnType<typeof cols>) => c.right.map(plain).some((l) => new RegExp(`token ${(1200).toLocaleString("en")} · \\d+ sources read`).test(l));
	for (const S of [{ ...ALL, hover: `r:${j}` }, { ...ALL, pin: true, at: j }]) {
		const c = cols(S), M = attnModel(r, g - 1, S)!;
		assert.ok(M.me === j - n && titled(c), `${S.hover ?? "pinned"}: its sources, titled with its place`);
		assert.ok(sourcesOf(c).length > 8 && sourcesOf(c).every((s) => s < j), "what its row read");
		assert.deepEqual(listOf(c, true), tally.slice(0, listOf(c, true).length), "the TOTALS the reply's");
		assert.equal(M.focus, S.pin ? j - n : g - 1, "pinned: the token in focus");
	}
	// A prompt token without a row: hovered, nothing.
	assert.ok(!cols({ ...ALL, hover: `r:${at - 5}` }).right.some((l) => / sources read/.test(plain(l))));
	// In the dock: a prompt token with its row tagged r:j in the session; hovered its sources, a click pins (the session's
	// token in focus there), again unpins; esc unpins.
	const { move, click, send, d } = screenOf(live, 255, 63), S = (d as any).attn as AttnState;
	send("v");
	const c = cols({ ...ALL }), where = new Map<string, [number, number]>();
	for (let y = 0; y < 59; y++) for (let x = 0; x < c.lw; x++) {
		const t = c.tagAt(x, y);
		if (t && !where.has(t)) where.set(t, [x + 2, y + 2]);
	}
	const pt = [...where.keys()].find((t) => /^r:\d+$/.test(t) && +t.slice(2) < n && +t.slice(2) > at)!, pj = +pt.slice(2), [px, py] = where.get(pt)!;
	assert.ok(pt && ![...where.keys()].some((t) => /^r:\d+$/.test(t) && +t.slice(2) <= at), "tagged only with a row");
	const of = (s: string[]) => new RegExp(`token ${pj.toLocaleString("en")} · \\d+ sources read`).test(s.map(plain).join("\n"));
	assert.ok(of(move(px, py)), "hovered: its sources");
	let s = click(px, py);
	assert.ok(S.pin && S.at === pj && of(s), "pinned");
	const focused = s.map((l) => l.slice(0, l.indexOf("│"))).find((l) => l.includes(MARK)) ?? "";
	assert.ok(plain(focused.slice(focused.indexOf(MARK))).trimStart().startsWith(`p${pj}`), "the session's token in focus: it, pinned: pink, underlined");
	// Where it is now (the session follows the token in focus).
	const now = () => {
		const A = (d as any).attnAt;
		for (let y = 0; y < 59; y++) for (let x = 0; x < c.lw; x++) if (A.tagAt(x, y) === pt) return [x + A.x, y + A.y] as const;
		throw new Error("not in view");
	};
	click(...now());
	assert.ok(!S.pin && S.at === undefined, "clicked again: unpinned");
	click(...now());
	assert.ok(S.pin && S.at === pj);
	send("\x1b");
	assert.ok(!S.pin && S.at === undefined && (d as any).attnPage, "esc unpins");
});

test("attention: a passage (sel) is a pin of several tokens: the panel reads the mean of their rows (prompt rows where there are any, one read later counted then); one token reads as that token pinned; the TOTALS stays", () => {
	const live = small(), r = live.reply!, at = (S: AttnState, cur = 2) => ({ c: attnColumns(r, cur, S, 252, 59, "truecolor")!, M: attnModel(r, cur, S)! });
	const nowOf = (c: { right: string[] }) => plain(c.right.find((l) => plain(l).startsWith("now ")) ?? "");
	// The reply's three tokens, read as its last: each row's sources over the 6 pairs, 6 (1.4), 3 (.6), 4 and 8 (.5), 7 (.1), the sinks aside;
	// each layer's picks those of the three rows summed, each w from its own token's row.
	let { c, M } = at({ ...ALL, sel: [8, 10] });
	assert.deepEqual(sourcesOf(c), [6, 3, 4, 8, 7]);
	assert.deepEqual(picks(r, M).map((s) => s.sort((a, b) => a - b)), [[3, 6, 7, 8], [3, 4, 6]]);
	assert.ok(M.me === 2 && M.focus === 2 && /#0–#2 · 3 of 3 tokens/.test(nowOf(c)) && c.right.some((l) => / TOTALS /.test(plain(l))), nowOf(c));
	// One token: as that token pinned (stepped there).
	const one = at({ ...ALL, sel: [9, 9] }), pin = at({ ...ALL, pin: true }, 1);
	assert.deepEqual([one.M.me, picks(r, one.M), one.M.sh, [...one.M.sel!.hist]], [pin.M.me, picks(r, pin.M), pin.M.sh, [...pin.M.sel!.hist]]);
	assert.deepEqual(sourcesOf(one.c), sourcesOf(pin.c));
	assert.equal(nowOf(one.c), nowOf(pin.c));
	// Prompt tokens 5-7 and reply tokens 0-1, either way round: no prompt rows yet, 2 of 5.
	({ c } = at({ ...ALL, sel: [9, 5] }));
	assert.match(nowOf(c), /2 of 5 tokens/);
	assert.deepEqual(c.shown?.at(-1), [5, 8], "its prompt rows asked for (fillRows)");
	// Rows read for prompt tokens 6 and 7 (rows 5, 6): in the next draw's mean. Sinks ranked (a), each row from its own place over the 8 pairs: 6 1.0, 3 .9, 0 .8, then 1, 5, 8 .5, 4 .4, 7 .1.
	onEvent(live, { type: "prompt_attn", rid: "r", at: 5, rows: [attnOf({ L: [[[1, 0.2], [5, 0.5]], [[0, 0.3]]], top: [[1, 0.2]] }), attnOf({ L: [[[3, 0.4]], [[1, 0.1]]], top: [[3, 0.4]] })] });
	({ c } = at({ ...ALL, sel: [9, 5], sinks: true }));
	assert.match(nowOf(c), /4 of 5 tokens/);
	assert.deepEqual(sourcesOf(c), [6, 3, 0, 1, 5, 8, 4, 7]);
});

test("attention screen: a pinned token pink in the session; shift+←/→ from the token in focus, or a drag in the session, pins a passage, its tokens pink; esc, a token key or a click lets it go", () => {
	const { live, n, g, tok } = written(1500, 300);
	for (let i = 0; i < g; i++) onEvent(live, tok(i));
	const { send, click, d } = screenOf(live, 255, 63), S = (d as any).attn as AttnState, fp = n + g - 1;
	const has = (s: string[], t: string) => s.some((l) => plain(l).includes(t)), pink = (s: string[]) => s.slice(2, -2).some((l) => l.slice(0, l.indexOf("│")).includes(PINK_BG));
	let s = send("v");
	assert.ok(has(s, " TOTALS ") && has(s, "⇧←/→ passage") && !pink(s));
	for (let k = 0; k < 5; k++) s = send("\x1b[1;2D");
	assert.deepEqual(S.sel, [fp, fp - 5]);
	assert.ok(has(s, "6 of 6 tokens") && has(s, " TOTALS ") && has(s, "esc whole reply") && pink(s), "shift+←: the passage pinned, pink");
	s = send("\x1b");
	assert.ok(!S.sel && !pink(s) && d.attnPage, "esc: let go, the screen stays");
	s = send("\x1b[1;2C");
	assert.ok(S.sel?.[0] === fp && S.sel[1] === fp && pink(s), "shift+→ on the newest: it alone");
	send("\x1b[D");
	assert.ok(!S.sel && (d as any).sel === g - 2, "←: let go, stepped");
	// Tokens in the session; a click on a reply token pins it, pink.
	const A = (d as any).attnAt, cells: [number, number, number, string][] = [];
	for (let y = 0; y < 59; y++) for (let x = 0; x < 124; x++) {
		const t = A.tagAt(x, y) ?? "", m = /^[rpst]:(\d+)$/.exec(t);
		if (m && !cells.some((c) => c[1] === y + A.y)) cells.push([x + A.x, y + A.y, +m[1], t]);
	}
	const rt = cells.find((c) => c[3].startsWith("r:"))!;
	s = click(rt[0], rt[1]);
	assert.ok(S.pin && pink(s), "a click pins, pink");
	assert.ok(!pink(send("\x1b")), "esc unpins");
	// A drag from one to another some lines down, released there (no click); a click inside it lets it go.
	const [a, b] = [cells[3], cells[10]], sgr = (code: number, c: (number | string)[], end = "M") => send(`\x1b[<${code};${+c[0] + 1};${+c[1] + 1}${end}`);
	sgr(0, a);
	assert.ok(!S.sel, "pressed: nothing yet");
	sgr(32, b);
	s = sgr(0, b, "m");
	assert.deepEqual(S.sel, [a[2], b[2]]);
	assert.ok(pink(s) && has(s, " TOTALS ") && (has(s, ` of ${b[2] - a[2] + 1} tokens`) || has(s, "prompt attention ")), "dragged: the passage");
	s = click(a[0], a[1]);
	assert.ok(!S.sel && !S.pin && !pink(s), "a click inside it lets it go");
});

/** A screen line's cells: each character with its colours ("r;g;b") and whether it is underlined. */
function sgrCells(line: string) {
	const out: { ch: string; fg?: string; bg?: string; ul: boolean }[] = [];
	let fg: string | undefined, bg: string | undefined, ul = false;
	for (const p of line.split(/(\x1b\[[0-9;:]*m)/)) {
		if (!p.startsWith("\x1b[")) {
			for (const ch of p) out.push({ ch, fg, bg, ul });
			continue;
		}
		const body = p.slice(2, -1), m = /^([34])8;2;(\d+;\d+;\d+)$/.exec(body);
		if (m) m[1] === "3" ? (fg = m[2]) : (bg = m[2]);
		else for (const s of body.split(";")) {
			if (s === "" || s === "0") (fg = bg = undefined), (ul = false);
			else if (s === "39") fg = undefined;
			else if (s === "49") bg = undefined;
			else if (s === "4" || /^4:[1-5]$/.test(s)) ul = true;
			else if (s === "24" || s === "4:0") ul = false;
		}
	}
	return out;
}

test("attention colours on the screen (3,000 prompt tokens, a reply of 40): the token picked the one solid pink in the session, its reads amber, none solid; a place hovered over the selection pink text on its wash, underlined; a click on the token picked: the whole reply again", () => {
	const { live, n, g, tok } = written(3000, 40, 20);
	for (let i = 0; i < g; i++) onEvent(live, tok(i));
	onEvent(live, { type: "end", rid: "r", n_tokens: g, trace_id: "T" });
	const { send, click, move, d } = screenOf(live, 255, 63), S = (d as any).attn as AttnState, ACC = "240;162;58", HOV = "255;105;180";
	type Cell = ReturnType<typeof sgrCells>[number] & { x: number; y: number; tag?: string };
	// Every cell drawn, with the tag the mouse finds there (the dock's tagAt); the session's tokens'.
	const grid = (s: string[]): Cell[] => {
		const A = (d as any).attnAt;
		return s.flatMap((l, y) => sgrCells(l).map((c, x) => ({ ...c, x, y, tag: A?.tagAt(x - A.x, y - A.y) as string | undefined })));
	};
	const sess = (G: Cell[]) => G.filter((c) => c.ch.trim() && /^[rpst]:\d+$/.test(c.tag ?? ""));
	const of = (G: Cell[], j: number) => sess(G).filter((c) => +c.tag!.split(":")[1] === j);
	// Lit: a background between the ground and amber, short of solid amber.
	const amberish = (bg?: string) => {
		const c = bg?.split(";").map(Number), a = c && (c[0] - 11) / (240 - 11);
		return !!c && !!a && a > 0.05 && a < 0.99 && Math.abs(c[1] - (13 + a * 149)) <= 2 && Math.abs(c[2] - (16 + a * 42)) <= 2;
	};
	let G = grid(send("v"));
	// A reply token clicked: it solid pink and underlined, the only token so; its reads lit amber, none solid.
	const j = n + g - 8, at = sess(G).find((c) => c.tag === `r:${j}`)!;
	G = grid(click(at.x, at.y));
	assert.ok(of(G, j).length && of(G, j).every((c) => c.bg === HOV && c.ul), "the token picked: solid pink, underlined");
	const rest = sess(G).filter((c) => +c.tag!.split(":")[1] !== j);
	assert.ok(rest.some((c) => amberish(c.bg)), "its reads lit amber");
	assert.deepEqual([...new Set(rest.filter((c) => c.bg === ACC || c.bg === HOV).map((c) => c.tag))], [], "no read solid, nothing else pink");
	// Clicked again: the whole reply's reads (nothing picked, nothing underlined).
	G = grid(click(at.x, at.y));
	assert.ok((d as any).sel === -1 && !S.pin && !of(G, j).some((c) => c.ul) && sess(G).filter((c) => amberish(c.bg)).length > 2 * rest.filter((c) => amberish(c.bg)).length, "a click on the token picked: the whole reply again");
	// A passage dragged over three prompt tokens, the last a TOTALS source: solid pink; its TOTALS row hovered: pink
	// text on the hover's wash there, underlined; the mouse off it, solid pink again.
	const inS = new Set(sess(G).map((c) => +c.tag!.split(":")[1]));
	const src = G.filter((c) => /^s:\d+:t$/.test(c.tag ?? "")).map((c) => +c.tag!.split(":")[1]).find((k) => k < n && inS.has(k) && inS.has(k - 2))!;
	const p0 = of(G, src - 2)[0], p1 = of(G, src)[0];
	send(`\x1b[<0;${p0.x + 1};${p0.y + 1}M`), send(`\x1b[<32;${p1.x + 1};${p1.y + 1}M`);
	G = grid(send(`\x1b[<0;${p1.x + 1};${p1.y + 1}m`));
	assert.deepEqual(S.sel, [src - 2, src]);
	assert.ok(of(G, src).every((c) => c.bg === HOV), "the passage: solid pink");
	const row = G.find((c) => c.tag === `s:${src}:t`)!;
	G = grid(move(row.x + 20, row.y));
	assert.ok(G.some((c) => c.tag === `s:${src}:t` && c.bg === HOV), "its TOTALS row pink");
	assert.ok(of(G, src).length && of(G, src).every((c) => c.fg === HOV && c.bg !== HOV && c.bg !== ACC && c.ul), `hovered over the passage: pink text on the wash, underlined: ${JSON.stringify(of(G, src).map((c) => [c.fg, c.bg, c.ul]))}`);
	assert.ok(of(G, src - 1).every((c) => c.bg === HOV), "the passage's other tokens solid pink");
	G = grid(move(1, 1));
	assert.ok(of(G, src).every((c) => c.bg === HOV), "the mouse off it: solid pink again");
});

test("attention screen: a click on a prompt token selects it, pink at once, its row or not, placed as a pinned reply token is (its name in the title and now line, its list under TOTALS): none recorded (the list its title alone, `prompt attention loading`, then `not recorded`; TOTALS all but that line), recorded but not read yet (asked for, then read as a passage's), read (pinned); again or esc lets it go", () => {
	/** Three reply tokens over the prompt; its rows for prompt tokens 1-7 sent (`rows`), else none. */
	const promptRows = (live: Live) => onEvent(live, { type: "prompt_attn", rid: "r", at: 0, rows: range(0, 7).map((q) => attnOf({ L: [[[Math.max(0, q - 1), 0.5]], [[Math.max(0, q - 1), 0.5]]], top: [[Math.max(0, q - 1), 0.5]] })) });
	const mk = (rows: boolean) => {
		const live: Live = { base: "http://h", clientId: "", level: "on", connected: true, attn: true };
		onEvent(live, { type: "start", rid: "r", model: "m" });
		onEvent(live, { type: "prompt", rid: "r", n: PROMPT.length, tokens: PROMPT });
		[6, 7, 3].forEach((j, i) => onEvent(live, { type: "token", rid: "r", i, id: i, text: [" A", " B", " C"][i], p: 0.9, entropy: 0, alts: [], n_layers: 8,
			attn: { layers: [3, 7], L: [[[j, 0.6]], [[j, 0.6]]], Lreads: [4, 4], top: [[j, 0.6]], reads: 4, spread: 6 } }));
		if (rows) promptRows(live);
		onEvent(live, { type: "end", rid: "r", n_tokens: 3, trace_id: "T" });
		return live;
	};
	const HOV = "255;105;180";
	for (const kind of ["none", "later", "read"] as const) {
		const live = mk(kind === "read"), { send, d } = screenOf(live, 255, 63), S = (d as any).attn as AttnState, asks: [number, number][][] = [];
		(d as any).host.fillRows = (_r: Reply, shown: [number, number][], heads?: [number, number]) => asks.push([...shown, ...(heads ? [heads] : [])]);
		/** The trace's answers for the rows asked: none recorded (ds4's V4.1), each row null. */
		const noRows = () => {
			const r = live.reply!;
			for (const a of rowAsks(r, "T", 0, undefined, asks.flat().slice(0, 1), 8)) takeRows(r, `${a.trace}:${a.from}`, { at: a.from, rows: range(a.from, a.to).map(() => null) }, a.heads !== false);
		};
		let s = send("v");
		/** " Hi" (prompt token 6) in the session: where, its tag, its two cells' backgrounds. */
		const hi = (s: string[]) => {
			const A = (d as any).attnAt;
			for (let y = 0; y < s.length; y++) {
				const cells = sgrCells(s[y]), x = cells.findIndex((c, k) => k < 124 && c.ch === "H" && cells[k + 1]?.ch === "i" && /:6$/.test(A.tagAt(k - A.x, y - A.y) ?? ""));
				if (x >= 0) return { x, y, tag: A.tagAt(x - A.x, y - A.y) as string, bg: [cells[x].bg, cells[x + 1].bg] };
			}
			throw new Error("Hi not in view");
		};
		const at = hi(s), now = (s: string[]) => plain(s.find((l) => plain(l).includes("│ now "))!);
		/** Where the texts are: the title, the now line (the right column's), TOTALS' title and the selection's list's
		 * title (▣) by line, and what pane each line is (the dock's paneAt). */
		const where = (s: string[]) => {
			const A = (d as any).attnAt, P = s.map((l) => plain(l).replace(/\x1b\]8;;[^\x07]*\x07/g, "")), right = (y: number) => Array.from(P[y]).slice(129).join("").trimEnd(), ys = range(0, s.length);
			const sel = ys.find((y) => right(y).trimStart().startsWith("▣ ")) ?? -1;
			return { head: P.find((l) => l.includes(" ATTENTION "))!, now: right(ys.find((y) => right(y).startsWith("now "))!), tot: ys.find((y) => right(y).includes(" TOTALS ")) ?? -1, sel, selText: sel >= 0 ? right(sel).trim().replace(/ +/g, " ") : "",
				pane: (y: number) => A.paneAt(140 - A.x, y - A.y), lower: P.filter((l) => /^ *(token|passage) *│|^ *(no rows|loading) *[│┘]/.test(l)).map((l) => l.slice(0, 9).trim()) };
		};
		/** A pinned reply token's list's title line (" A", clicked in a fresh screen): the place a selection's takes. */
		const ref = (() => {
			const o = screenOf(mk(true), 255, 63), z = o.send("v"), A = (o.d as any).attnAt;
			for (let y = 0; y < z.length; y++) {
				const c = sgrCells(z[y]), x = c.findIndex((e, k) => k < 124 && e.ch === "A" && A.tagAt(k - A.x, y - A.y) === "r:8");
				if (x >= 0) return (o.send(`\x1b[<0;${x + 1};${y + 1}M`), o.send(`\x1b[<0;${x + 1};${y + 1}m`)).map(plain).findIndex((l) => Array.from(l).slice(129).join("").trimStart().startsWith("▣ "));
			}
			return -1;
		})();
		assert.ok(kind === "read" ? at.tag === "r:6" : /^[st]:6$/.test(at.tag) && !at.bg.includes(HOV), `${kind}: ${at.tag}`);
		const click = () => (send(`\x1b[<0;${at.x + 1};${at.y + 1}M`), send(`\x1b[<0;${at.x + 1};${at.y + 1}m`));
		s = click();
		assert.ok(hi(s).bg.every((b) => b === HOV), `${kind}: clicked, pink at once`);
		if (kind === "read") assert.ok(S.pin && S.at === 6 && /now +Hi +token 6 +reads ~/.test(now(s)), now(s));
		else {
			/** No rows yet or none recorded: the title and now line name it (" token " chip, its place) and no more; its list
			 * under TOTALS its title alone, with the note, the pane's last line; the lower block's labels say so. */
			const empty = (note: string, short: string) => {
				const W = where(s);
				assert.ok(/ token +Hi +token 6 +looked at, not used/.test(W.head) && !W.head.includes("prompt attention"), `${kind}: ${W.head}`);
				assert.ok(W.now === "now  Hi  token 6", `${kind}: ${W.now}`);
				assert.ok(W.tot >= 0 && W.sel > W.tot && W.selText === `▣ Hi token 6 · ${note}`, `${kind}: ${W.selText}`);
				assert.ok(W.pane(W.sel) === "reads" && W.pane(W.sel - 1) === "tally" && W.pane(W.sel + 1) === undefined, `${kind}: TOTALS all but the title's line`);
				assert.deepEqual(W.lower, ["token", short], `${kind}: the lower block`);
			};
			assert.ok(S.sel?.[0] === 6 && S.sel[1] === 6, `${kind}: selected`);
			empty("prompt attention loading", "loading");
			assert.ok(asks.some((a) => a.some(([x, y]) => x === 6 && y === 7)), `${kind}: its row asked for: ${JSON.stringify(asks)}`);
			if (kind === "none") {   // the answer: no rows
				noRows();
				s = send("");
				empty("prompt attention not recorded", "no rows");
			}
		}
		if (kind !== "none") {   // its row read (later: as a passage's): what it read, its list where a pinned reply token's is; still pink
			if (kind === "later") promptRows(live), (s = send(""));
			const W = where(s);
			assert.ok(/now +Hi +token 6 +reads ~/.test(W.now) && hi(s).bg.every((b) => b === HOV) && !/prompt attention/.test(s.map(plain).join("")), `${kind}: ${W.now}`);
			assert.ok(W.selText.startsWith("▣ Hi") && W.sel === ref && ref > W.tot && W.pane(W.sel) === "reads" && W.pane(W.sel - 1) === "tally", `${kind}: its list at ${W.sel}, a reply token's at ${ref}`);
		}
		s = click();
		assert.ok(!S.sel && !S.pin && !hi(s).bg.includes(HOV), `${kind}: again, let go`);
		click();
		s = send("\x1b");
		assert.ok(!S.sel && !S.pin && !hi(s).bg.includes(HOV), `${kind}: esc lets it go`);
	}
});

// -- the review's findings: the fold's click, the passage's reach, its rows, its readers, the hold it sets --------------

test("attention screen: a click on a fold's heat cell opens it there and nothing else (the token the re-laid-out session puts under the pointer is not stepped to, pinned or opened)", () => {
	const { live, n, g, tok, layers } = written(1500, 300);
	for (let i = 0; i < g; i++) onEvent(live, tok(i));
	// Every prompt token with its row: tagged r:j, a click pins it.
	const row = (q: number) => ({ layers, L: layers.map(() => [[Math.max(0, q - 3), 0.3]]), Lreads: layers.map(() => 30), top: [[Math.max(0, q - 3), 0.3]], reads: 30, spread: 80 });
	onEvent(live, { type: "prompt_attn", rid: "r", at: 0, rows: Array.from({ length: n - 1 }, (_, q) => row(q)) });
	/** The attention screen, the session scrolled to its top (the system's fold and its heat cells). */
	const top = () => {
		const s = screenOf(live, 255, 63);
		s.send("v");
		(s.d as any).attn.scroll = 0;   // as the wheel holds it
		s.send("");
		return s;
	};
	const heat = (() => {
		const { d } = top();
		const A = (d as any).attnAt, out: [number, number, string][] = [];
		for (let y = 0; y < 59; y++) for (let x = 0; x < 124; x++) {
			const t = A.tagAt(x, y);
			if (t && /^fs:\d+:\d+$/.test(t) && !out.some((c) => c[2] === t)) out.push([x + A.x, y + A.y, t]);
		}
		return out;
	})();
	assert.ok(heat.length > 5, `heat cells: ${heat.length}`);
	let under = 0;
	for (const [x, y, t] of heat.filter((_, k) => k % 3 === 0)) {
		const { click, d } = top(), S = (d as any).attn as AttnState;
		click(x, y);
		const now = (d as any).attnAt.tagAt(x - 2, y - 2) ?? "";
		if (/^[rp]:\d+$/.test(now)) under++;
		assert.ok(S.open?.has(+t.split(":")[1]) && !S.fold, `${t}: opened`);
		assert.ok(!S.pin && (d as any)._sel === -1 && S.at === undefined && !(d as any).boardNote, `${t}: nothing else (now under it: ${now})`);
	}
	assert.ok(under > 0, "some cell has a token under it once opened");
});

test("attention: a passage past the reply shown (its frame's later tokens) is read within the reply: the readers clamp", () => {
	const r = small().reply!, NTOK = attnDoc(r)!.NTOK;
	const c = attnColumns(r, 2, { ...ALL, sel: [NTOK + 2, NTOK + 5] }, 252, 59, "truecolor")!;
	assert.ok(c.right.some((l) => plain(l).startsWith("now ")), "drawn");
	const M = attnModel(r, 2, { ...ALL, sel: [NTOK - 2, NTOK + 5] })!;
	assert.equal(M.me, NTOK - 1 - attnDoc(r)!.CTX, "read as the reply's last token");
});

test("attention: a passage's mean row kept while its rows are the same (a token streamed, the passage in the prompt), made again when a row in it changes (an evicted range read again with other rows)", () => {
	const live = small(), r = live.reply!, S: AttnState = { ...ALL, sel: [6, 7] };
	onEvent(live, { type: "prompt_attn", rid: "r", at: 5, rows: [attnOf({ L: [[[1, 0.2], [5, 0.5]], [[0, 0.3]]], top: [[1, 0.2]] }), attnOf({ L: [[[3, 0.4]], [[1, 0.1]]], top: [[3, 0.4]] })] });
	attnColumns(r, 2, S, 252, 59, "truecolor");
	const st = attnDoc(r)!.pass!.st;
	onEvent(live, { type: "token", rid: "r", i: 3, id: 3, text: " D", p: 0.9, entropy: 0, alts: [], n_layers: 8, attn: attnOf(STEPS[0]) });
	attnColumns(r, 3, S, 252, 59, "truecolor");
	assert.equal(attnDoc(r)!.pass!.st, st, "a token streamed: the same mean row");
	// Rows read by range (no prompt_attn): a range evicted and read again with other rows, as many.
	const q = small().reply!, P: AttnState = { ...ALL, sel: [6, 7], sinks: true };
	q.rows = { got: new Map(), asked: new Set(), kept: new Map() };
	takeRows(q, "t:5", { at: 5, rows: [attnOf({ L: [[[3, 0.4]], [[3, 0.1]]], top: [[3, 0.4]] }), attnOf({ L: [[[3, 0.4]], [[3, 0.1]]], top: [[3, 0.4]] })] });
	assert.deepEqual(sourcesOf(attnColumns(q, 2, P, 252, 59, "truecolor")!), [3]);
	takeRows(q, "t:5", { at: 5, rows: [attnOf({ L: [[[1, 0.4]], [[1, 0.1]]], top: [[1, 0.4]] }), attnOf({ L: [[[1, 0.4]], [[1, 0.1]]], top: [[1, 0.4]] })] });
	assert.deepEqual(sourcesOf(attnColumns(q, 2, P, 252, 59, "truecolor")!), [1], "the rows now in it");
});

test("attention: a passage's prompt rows asked for (fillRows) only for its prompt part, all of it however long; asked once, no fetch loop", () => {
	// Wholly in the reply (the right half alone: nothing in view asked): nothing.
	const r = small().reply!, c = attnColumns(r, 2, { ...ALL, sel: [8, 10] }, 150, 59, "truecolor")!;
	r.rows = undefined;
	assert.deepEqual(rowAsks(r, "t", 0, [], c.shown ?? []), [], `${JSON.stringify(c.shown)}`);
	// 19,401 prompt tokens pinned: every row of them asked, then nothing (every row it asked kept).
	const { live, g, tok, layers } = written(20000, 20);
	for (let i = 0; i < g; i++) onEvent(live, tok(i));
	const q = live.reply!, S: AttnState = { ...ALL, sel: [100, 19500] };
	const row = (x: number) => ({ layers, L: layers.map(() => [[Math.max(0, x - 1), 0.5]]), Lreads: layers.map(() => 1), top: [[Math.max(0, x - 1), 0.5]], reads: 1, spread: 1 });
	let asks = 0;
	for (let k = 0; k < 6; k++) {
		const shown = attnColumns(q, g - 1, S, 252, 59, "truecolor")!.shown!, pass = shown.at(-1)!;
		assert.deepEqual(pass, [100, 19501], `the passage's part: ${pass}`);
		const a = rowAsks(q, "t", 0, [], shown, 1000);
		if (k) asks += a.length;
		for (const x of a) takeRows(q, `${x.trace}:${x.from}`, { at: x.from, rows: Array.from({ length: x.to - x.from }, (_, z) => row(x.from + z)) });
	}
	assert.equal(asks, 0, "asked once");
	assert.ok(q.rows!.got.size >= 19400, `${q.rows!.got.size} rows kept`);
});

test("attention: a saved reply's prompt rows asked with their heads' weights only where shown with them (a passage's, a prompt token pinned's), in calls near ASK_BYTES (40 x 64 heads: 24 rows), where all fit beside the reply's tokens (top asks 8 at a time); the prompt rows held let go oldest first, those shown last; a pinned token stepped over rows held asks nothing", () => {
	const { live, at, tok, row, fit } = wide(2000), r = live.reply!;
	const a = rowAsks(r, "t", 0, [], [[0, 2000]], 1000);
	assert.ok(a.length === 16 && a.every((x) => x.to - x.from <= 128 && x.heads === false), "without heads: blocks of 128, none with them");
	r.rows = undefined;
	const T = fit - 62;   // room for 62 rows beside its tokens
	for (let i = 0; i < T; i++) onEvent(live, tok(i));
	r.done = true;
	// The session at the prompt's start, a passage of 1,000 rows: asked as top asks, each answer as the server gives it.
	const ask = (shown: [number, number][], heads?: [number, number]) => {
		const all: ReturnType<typeof rowAsks> = [];
		for (let a = rowAsks(r, "t", 0, [], shown, 8, heads); a.length; a = rowAsks(r, "t", 0, [], shown, 8, heads)) {
			all.push(...a);
			for (const x of a) takeRows(r, `${x.trace}:${x.from}`, { at: x.from, rows: range(x.from, x.to).map(() => at(x.heads !== false)) }, x.heads !== false);
		}
		return all;
	};
	const toks = () => r.tokens.filter((t) => t.attn?.hw).length, rows = () => [...r.rows!.got.values()].filter((st) => st.hw).length;
	assert.ok(ask([[0, 300], [1000, 2000]], [1000, 2000]).every((x) => x.heads === false) && toks() === T, "a passage of 1,000 rows: more than HW_KEEP holds beside the tokens, none with them");
	// One of 60 (HW_KEEP holds 62 beside the tokens) behind 13 calls' worth in view: with them, over several calls, no more.
	const pass = ask([[300, 600], [1500, 1560]], [1500, 1560]), withH = pass.filter((x) => x.heads !== false), n = withH.reduce((s, x) => s + x.to - x.from, 0);
	assert.ok(pass.every((x) => x.to - x.from <= 24) && withH.every((x) => x.to > 1499 && x.from < 1559) && pass.at(-1)!.heads === undefined, "with heads: the passage's alone, 24 rows a call");
	assert.ok(rows() === 62 && range(1499, 1559).every((q) => r.rows!.got.get(q)!.hw) && n < 60 + 48 && toks() === T && r.hwBytes === HW_KEEP - (HW_KEEP % row), `${n} rows asked with heads, ${rows()} kept; ${toks()} tokens keep theirs`);
	// A prompt token pinned in view (its row asked without): asked again with them, the oldest of the passage's let go
	// for its chunk; stepped over the rows that came with it, nothing asked.
	const pin = ask([[0, 300]], [100, 101]);
	assert.ok(pin.length === 1 && pin[0].heads === undefined && pin[0].from <= 99 && pin[0].to > 99 && r.rows!.got.get(99)!.hw, JSON.stringify(pin));
	assert.ok(rows() === 62 && range(pin[0].from, pin[0].to).every((q) => r.rows!.got.get(q)!.hw) && r.rows!.got.get(1557)!.hw && toks() === T, "the passage's oldest let go");
	for (let j = 101; j < pin[0].to + 1; j++) assert.deepEqual(ask([[0, 300]], [j, j + 1]), [], `${j}: asked once`);
	// A passage over the stream's prompt_attn rows (without heads): those asked with them, read before the stream's.
	const q = wide(400);
	onEvent(q.live, { type: "prompt_attn", rid: "r", at: 299, rows: range(0, 100).map(() => q.at(false)) });
	for (let i = 0; i < 10; i++) onEvent(q.live, q.tok(i));
	const R = q.live.reply!, b = rowAsks(R, "t", 0, [], [[350, 400]], 8, [350, 400]);
	assert.ok(b.some((x) => x.from <= 349 && x.to > 349 && x.heads === undefined) && b.every((x) => x.heads === false ? x.to <= 304 : x.to > 349), JSON.stringify(b));
	for (const x of b) takeRows(R, `${x.trace}:${x.from}`, { at: x.from, rows: range(x.from, x.to).map(() => q.at(true)) }, true);
	assert.ok(range(349, 399).every((x) => promptRow(R, x)?.hw) && !promptRow(R, 320)?.hw && rowAsks(R, "t", 0, [], [[350, 400]], 8, [350, 400]).length === 0);
});

test("attention: a passage's mean row is the panel's alone: a reply token hovered marks its own reads in the TOTALS (as without the passage), the sources' title says how many it reads", () => {
	const r = small().reply!, at = (S: AttnState) => attnColumns(r, 2, S, 252, 59, "truecolor")!;
	const tally = (c: ReturnType<typeof at>) => {
		const y0 = c.right.findIndex((l) => / TOTALS /.test(plain(l)));
		return c.right.slice(y0 + 1, y0 + 4).map((l) => l.replace(/\x1b\[38;2;[\d;]+m/g, "").replace("●", " "));
	};
	assert.deepEqual(tally(at({ ...ALL, sel: [8, 10], hover: "r:10" })), tally(at({ ...ALL, hover: "r:10" })), "token 2's reads, not the passage's");
	const c = at({ ...ALL, sel: [8, 10] });
	assert.ok(c.right.some((l) => /#0–#2 · 3 of 3 tokens · \d+ sources read/.test(plain(l))), c.right.map(plain).join("\n"));
});

test("attention screen: esc letting a passage go lets the session follow the token in focus again (the drag's hold released); the wheel stepping a token lets it go, as a key does", () => {
	const { live, g, tok } = written(1500, 300);
	for (let i = 0; i < g; i++) onEvent(live, tok(i));
	const { send, wheel, d } = screenOf(live, 255, 63), S = (d as any).attn as AttnState;
	send("v");
	const A = (d as any).attnAt, cells: [number, number][] = [];
	for (let y = 0; y < 59; y++) for (let x = 0; x < 124; x++) if (/^[rpst]:\d+$/.test(A.tagAt(x, y) ?? "") && !cells.some((c) => c[1] === y + A.y)) cells.push([x + A.x, y + A.y]);
	const [a, b] = [cells[3], cells[10]], sgr = (code: number, c: number[], end = "M") => send(`\x1b[<${code};${c[0] + 1};${c[1] + 1}${end}`);
	sgr(0, a), sgr(32, b), sgr(0, b, "m");
	assert.ok(S.sel && S.scroll !== undefined, "dragged: the passage, the session held");
	send("\x1b");
	assert.ok(!S.sel && S.scroll === undefined, "esc: let go, the session follows again");
	send("\x1b[1;2D");
	assert.ok(S.sel);
	wheel(200, 5, -1);   // over the panel's head: a token back
	assert.ok(!S.sel && (d as any)._sel === g - 2, "the wheel stepped: let go");
});

test("attention screen: ? swaps the key line for how its numbers are made (up to 7 lines, the screen shorter by as many), ? again the keys", () => {
	const recipe = RECIPE.ATTENTION.split("\n");
	assert.ok(recipe.length <= 7 && recipe.every((l) => [...l].length <= 96), "7 lines of 96 at most: whole at 100 columns");
	assert.match(RECIPE.ATTENTION, /3rd-heaviest cell, rounded up · steps .* × 232\/cells filled/, "the scale and the ladder as the band makes them");
	for (const [width, rows] of [[223, 60], [100, 36]] as const) {
		const live = longer(200, 40), d = dockOf(live, rows);
		d.handleInput("v");
		const keyLine = text(d.render(width)).at(-1)!;
		assert.ok(keyLine.startsWith("v board") && keyLine.endsWith("? explain"), keyLine);
		d.handleInput("?");
		const lines = text(d.render(width)), want = capLines(RECIPE.ATTENTION, width - 3, 7).map((l) => l.trimEnd());
		assert.equal(lines.length, rows);
		assert.deepEqual(lines.slice(-want.length), want, `${width}x${rows}`);
		assert.ok(/^─{20}/.test(lines.at(-want.length - 1)!), "under the rule");
		if (width === 223) assert.ok(RECIPE.ATTENTION.split("\n").every((l) => lines.includes(l)), "every line whole");
		d.handleInput("?");
		assert.equal(text(d.render(width)).at(-1), keyLine, "? again: the keys");
	}
});

test("attention screen: the key line too wide drops whole keys (s, z, a, w, l, then ⇧←/→), never cuts one; v, the token keys and ? stay", () => {
	const S = { layer: -1, win: 0, sinks: false, fold: false, pin: true } as any;
	const all = attnKeys(S, [3, 7], true, undefined, true).split(" · ");
	assert.deepEqual(all.filter((k) => /^[ozawkl] |^⇧/.test(k)).map((k) => k[0]), ["⇧", "l", "w", "a", "z", "o"]);
	let was = all.length;
	const dropped: string[] = [];
	for (let w = 160; w >= 40; w--) {
		const line = attnKeys(S, [3, 7], true, undefined, true, w), got = line.split(" · ");
		for (const k of all) if (!got.includes(k) && !dropped.includes(k)) dropped.push(k);
		assert.ok(got.every((k) => all.includes(k)), `${w}: whole keys only: ${line}`);
		assert.ok(["v board", "←/→ token", "esc whole reply", "f live", "? explain"].every((k) => got.includes(k)), `${w}: kept`);
		assert.ok(visibleWidth(line) <= w || got.length === 5, `${w}: fits, or nothing left to drop`);
		assert.ok(got.length <= was, `${w}: narrower drops, never adds`);
		was = got.length;
	}
	assert.deepEqual(dropped.map((k) => k[0]), ["o", "z", "a", "w", "l", "⇧"], "least needed first");
	const at100 = attnKeys(S, [3, 7], true, undefined, true, 97).split(" · ");
	assert.ok(!at100.includes("o sessions") && at100.includes("⇧←/→ passage"), `97: s first: ${at100.join(" · ")}`);
});

test("attention: docs/attention.md's worked example, number by number (its tables are the fixture's: tests/test_attention_doc.py)", () => {
	type Src = [number, number][];
	const rows = EX.rows as Src[][], [w, h] = EX.size, cur = EX.cur;
	// The layers' mean row as the engines make it: each layer's row by source, summed, over the layers; heaviest first.
	const meanTop = (row: Src[]) => {
		const m = new Map<number, number>();
		for (const l of row) for (const [j, v] of l) m.set(j, (m.get(j) ?? 0) + v / row.length);
		return [...m].sort((a, b) => b[1] - a[1] || a[0] - b[0]).map(([j, v]) => [j, +v.toFixed(5)]);
	};
	const live: Live = { base: "http://h", clientId: "", level: "on", connected: true, attn: true };
	onEvent(live, { type: "start", rid: "r", model: "m" });
	onEvent(live, { type: "prompt", rid: "r", n: EX.prompt.length, tokens: EX.prompt });
	rows.forEach((row, i) => onEvent(live, { type: "token", rid: "r", i, id: i, text: EX.reply[i], p: 0.9, entropy: 0, alts: [], n_layers: 8,
		attn: { layers: EX.layers, L: row, Lreads: EX.layers.map(() => 4), top: meanTop(row), reads: 4, spread: 4 } }));
	const r = live.reply!, D = attnDoc(r)!, M = attnModel(r, cur, ALL)!, c = attnColumns(r, cur, ALL, w, h, "truecolor")!, G = c.grid!, B = c.band.map(plain);
	assert.equal(B.length, 18, "the band: 4 bar lines and a row a layer in each block");
	const n3 = (v: number) => `${+v.toFixed(3)}`, Q = 2 ** 32;
	// A tally's row at layers Ls (template left out), by source in order, and its whole.
	const tallyRow = (T: NonNullable<typeof M.sel>, Ls: number[]) => {
		const m = new Map<number, number>();
		for (const L of Ls) for (const [j, v] of T.L[L]) if (D.TK[j] !== 0) m.set(j, (m.get(j) ?? 0) + v / Q);
		const s = [...m].sort((a, b) => a[0] - b[0]);
		return `${s.map(([j, v]) => `${j} ${n3(v)}`).join(" · ")} (row ${n3(s.reduce((a, [, v]) => a + v, 0))})`;
	};
	const hover = (tag: string) => plain(attnColumns(r, cur, { ...ALL, hover: tag }, w, h, "truecolor")!.band[1]).replace(/\s+/g, " ").trim();
	const cell = (tag: string) => / · reads (\S+ step \d) · /.exec(hover(tag))?.[1];
	// A bar's height in eighths: its column's characters over the 4 bar lines from line y0 (the cells start at 8).
	const eighths = (y0: number, b: number) => `${range(0, 4).reduce((a, y) => a + " ▁▂▃▄▅▆▇█".indexOf(B[y0 + y][8 + b]), 0)} eighths`;
	const nums = (...ys: number[]) => ys.map((y) => B[y].slice(-12).trim().replace(/\s+/g, " ")).join(" · ");
	const p = attnColumns(r, cur, { ...ALL, pin: true }, w, h, "truecolor")!, P = p.right.map(plain), y0 = P.findIndex((l) => / sources read/.test(l));
	const pct = (s: string) => /[\d.]+%/.exec(s)?.[0];
	const { list, base } = attnTotals(r, cur, ALL)!;
	// Token #0 pinned at layer setting `layer`: " Be" (3) in its sources list; the lower block's cell 3 hovered.
	const be = (layer: number) => {
		const S = { ...ALL, pin: true, layer }, q = attnColumns(r, 0, S, w, h, "truecolor")!, Q0 = q.right.map(plain), z = Q0.findIndex((l) => / sources read/.test(l));
		const band = / · reads (\S+) /.exec(plain(attnColumns(r, 0, { ...S, hover: "g:1:-1:3" }, w, h, "truecolor")!.band[1]))?.[1];
		return `${pct(Q0[z + 1 + sourcesOf(q).indexOf(3)])}; ${band}`;
	};
	const got: Record<string, () => string | undefined> = {
		"set aside: template (sources 0, 1)": () => n3(M.aSink),
		"all weight recorded": () => n3(M.all),
		"pairs: 3 rows × 2 layers": () => `${M.base}`,
		"set aside line: 0.7 / 6, 1 − 3.8 / 6": () => /set aside · (.*?) of all/.exec(c.right.map(plain).find((l) => l.startsWith("set aside")) ?? "")?.[1],
		"reply so far, L3": () => tallyRow(M.T, [0]),
		"reply so far, L7": () => tallyRow(M.T, [1]),
		"reply so far, bars (L3 + L7)": () => tallyRow(M.T, [0, 1]),
		"token #2, L3": () => tallyRow(M.sel!, [0]),
		"token #2, L7": () => tallyRow(M.sel!, [1]),
		"token #2, bars": () => tallyRow(M.sel!, [0, 1]),
		"tokens a cell; cells filled": () => `${G.per}; ${Math.ceil(G.E / G.per)}`,
		"steps: 0.006% 0.02% 0.05% 0.15% 0.5% × 232 / 11": () => /steps (.*?) of a row/.exec(B[1])?.[1].match(/≥[\d.]+%/g)?.join(" "),
		"reply so far, L3, cell 3: 0.5 / 3": () => cell("g:0:0:3"),
		"reply so far, L7, cell 3: 0.1 / 3": () => cell("g:0:1:3"),
		"reply so far, bars, cell 6: 1.4 / 6": () => cell("g:0:-1:6"),
		"token #2, bars, cell 6: 0.4 / 2": () => cell("g:1:-1:6"),
		"token #2, L7, cell 4: 0.1 / 1": () => cell("g:1:1:4"),
		"bar scale: reply so far (3rd heaviest 0.083), token #2 (0.05); the larger": () => `${n3(G.up)}, ${n3(G.lo)}; ${n3(G.scale)}`,
		"ticks at the bar lines' tops: 0.1 × (4/4)², (2/4)², (1/4)²": () => [2, 4, 5].map((y) => pct(B[y].slice(0, 8))).join(" "),
		"bar, reply so far, cell 4: √(0.083 / 0.1) × 32 = 29.2": () => eighths(2, 4),
		"bar, reply so far, cells 3 and 6: at and past the scale": () => `${eighths(2, 3)}, ${eighths(2, 6)}`,
		"bar, token #2, cell 3: √(0.05 / 0.1) × 32 = 22.6": () => eighths(8, 3),
		"≥1k and med: reply so far's bars, L3, L7": () => nums(2, 6, 7),
		"≥1k and med: token #2's bars, L3, L7": () => nums(8, 12, 13),
		"hover: the reply so far's bar at cell 6": () => hover("g:0:-1:6"),
		"TOTALS: each source's weight of 6": () => list.map((x) => `${x.j} ${finePct(x.v / base)}`).join(" · "),
		"now line, #2: L3 and L7, of 2": () => /· (template .*)$/.exec(c.right.map(plain).find((l) => l.startsWith("now "))!.trimEnd())?.[1],
		"#2's sources (pinned), top 10": () => [...sourcesOf(p).map((j, x) => `${j} ${pct(P[y0 + 1 + x])}`), `top 10 ${/top 10 (\d+%)/.exec(P.at(-1)!)?.[1]}`].join(" · "),
		"#0 pinned, \" Be\" (3), L3 + L7: sources list; band": () => be(-1),
		"#0 pinned, \" Be\" (3), L3: sources list; band": () => be(0),
	};
	assert.deepEqual(EX.expect.map(([what]) => what), Object.keys(got), "a check for every value of the example, in its order");
	for (const [what, want] of EX.expect) assert.equal(got[what](), want, what);
});

test("TOTALS: by weight; while the reply streams with the cursor on its newest token rows overtake a place a draw, else in order at once", () => {
	// One layer; sources 3, 4 and 6. #0: 3 .5, 4 .45, 6 .4. #1: 6 .7 (it leaps from third to first). #2: 4 .1 (4 then
	// leads 3 by under 10%: .57 to .52).
	const W = [[[3, 0.5], [4, 0.45], [6, 0.4]], [[6, 0.7], [3, 0.02], [4, 0.02]], [[4, 0.1]]];
	const stream = () => {
		const live: Live = { base: "http://h", clientId: "", level: "on", connected: true, attn: true };
		onEvent(live, { type: "start", rid: "r", model: "m" });
		onEvent(live, { type: "prompt", rid: "r", n: PROMPT.length, tokens: PROMPT });
		const tok = (i: number) => onEvent(live, { type: "token", rid: "r", i, id: i, text: " x", p: 0.9, entropy: 0, alts: [], n_layers: 8, attn: { layers: [3], L: [W[i]], Lreads: [4], top: W[i], reads: 4, spread: 6 } });
		return { live, tok };
	};
	const order = (live: Live, cur: number) => {
		const r = live.reply!;
		attnColumns(r, cur, ALL, 252, 59, "truecolor");
		return (attnDoc(r) as any).tally.rows.list.map((x: { j: number }) => x.j);
	};
	// Live: the cursor on the newest token as each comes.
	let { live, tok } = stream();
	tok(0);
	assert.deepEqual(order(live, 0), [3, 4, 6]);
	tok(1);
	assert.deepEqual(order(live, 1), [3, 6, 4], "6 a place up");
	assert.deepEqual(order(live, 1), [6, 3, 4], "and another on the next draw: in order");
	tok(2);
	assert.deepEqual(order(live, 2), [6, 4, 3], "4 past 3, under 10% ahead");
	// Paused (stepped back while it streams): in order at once.
	({ live, tok } = stream());
	[0, 1, 2].forEach(tok);
	assert.deepEqual(order(live, 0), [3, 4, 6]);
	assert.deepEqual(order(live, 1), [6, 3, 4], "stepped to #1: in order at once");
	// Saved (ended): in order at once, the newest token too.
	({ live, tok } = stream());
	[0, 1, 2].forEach(tok);
	assert.deepEqual(order(live, 0), [3, 4, 6]);
	onEvent(live, { type: "end", rid: "r", n_tokens: 3, trace_id: "T" });
	assert.deepEqual(order(live, 2), [6, 4, 3], "ended: in order at once");
	const v = attnTotals(live.reply!, 2, ALL)!.list.map((x) => x.v);
	assert.ok(v.every((x, k) => !k || x <= v[k - 1]), `descending: ${v}`);
});

test("attention: the whole reply as a passage reads what TOTALS holds at its last token, source by source: all layers and one, with w and without, a and not", () => {
	const { live, g, tok } = written(1500, 120, 60);
	for (let i = 0; i < g; i++) onEvent(live, tok(i));
	const r = live.reply!, CTX = r.prompt!.text.length, last = g - 1, Q = 2 ** 32;
	for (const layer of [-1, 4]) for (const win of [0, 100]) for (const sinks of [false, true]) {
		const S = { ...ALL, layer, win, sinks }, at = `layer ${layer} w ${win} a ${sinks}`;
		const T = attnTotals(r, last, S)!, M = attnModel(r, last, { ...S, sel: [CTX, CTX + last], pin: true })!, sel = M.sel!, D = attnDoc(r)!;
		assert.equal(sel.counted, T.T.counted, `${at}: as many rows`);
		const base = T.base, tot = new Map(T.list.map((x) => [x.j, x.v / base]));
		const pass = new Map<number, number>();
		for (const L of M.Ls) for (const [j, v] of sel.L[L]) if (v && (sinks || D.TK[j] !== 0)) pass.set(j, (pass.get(j) ?? 0) + v / Q / base);
		// TOTALS lists its heaviest 128: each of them the passage's share exactly; none the passage has heavier past them.
		for (const [j, v] of tot) assert.ok(Math.abs((pass.get(j) ?? 0) - v) < 1e-12, `${at}: source ${j}: ${pass.get(j)} vs ${v}`);
		const floor = Math.min(...tot.values());
		assert.ok([...pass].every(([j, v]) => tot.has(j) || v <= floor + 1e-12), `${at}: nothing the passage holds heavier missing from TOTALS`);
		// On screen: the passage's sources list in TOTALS' order, the same shares.
		const c = attnColumns(r, last, { ...S, sel: [CTX, CTX + last], pin: true }, 252, 59, "truecolor")!, tl = listOf(c, true), sl = sourcesOf(c);
		const k = Math.min(tl.length, sl.length);
		assert.ok(k >= 5, `${at}: both lists drawn (${tl.length}, ${sl.length})`);
		assert.deepEqual(sl.slice(0, k), tl.slice(0, k), `${at}: the lists`);
	}
});

test("attention: the heads' sinks (the stream's Lsink, V4.1) packed, their share said apart from what is not recorded (the set-aside line, the now line); a malformed Lsink left out", () => {
	// small()'s three tokens with the sinks holding 0.1 at L3 and 0.3 at L7 on every row: 0.2 of the base (6 pairs).
	const live: Live = { base: "http://h", clientId: "", level: "on", connected: true, attn: true };
	onEvent(live, { type: "start", rid: "r", model: "m" });
	onEvent(live, { type: "prompt", rid: "r", n: PROMPT.length, tokens: PROMPT });
	STEPS.forEach((s, i) => onEvent(live, { type: "token", rid: "r", i, id: i, text: [" A", " B", " C"][i], p: 0.9, entropy: 0, alts: [], n_layers: 8, attn: { ...attnOf(s), Lsink: [0.1, 0.3] } }));
	const r = live.reply!;
	assert.deepEqual([...r.tokens[0].attn!.hsink!].map((x) => +x.toFixed(6)), [0.1, 0.3]);
	const M = attnModel(r, 2, ALL)!;
	assert.ok(Math.abs(M.hsink - 1.2) < 1e-6, `${M.hsink}`);
	// the set-aside line: template 0.7 / 6, sink 1.2 / 6, not recorded 1 − 3.8 / 6 − 0.2 (without the sinks 37%)
	const right = attnColumns(r, 2, ALL, 200, 59, "truecolor")!.right.map(plain);
	assert.match(right.find((l) => l.startsWith("set aside"))!, /^set aside · template 12% · sink 20% · not recorded 17% of all/);
	// token #2's now line: its pairs keep 0.6 of 2, its sinks (0.1 + 0.3) / 2 = 20%, so 50% not recorded
	assert.match(right.find((l) => /^now /.test(l))!, / · sink 20% · not recorded 50%/);
	// without Lsink, as before: nothing said of sinks
	assert.ok(!small().reply!.tokens[0].attn!.hsink);
	assert.match(attnColumns(small().reply!, 2, ALL, 200, 59, "truecolor")!.right.map(plain).find((l) => l.startsWith("set aside"))!, /^set aside · template 12% · not recorded 37% of all/);
	// a malformed Lsink (a layer short, a weight past 1) is left out, the attention kept
	for (const Lsink of [[0.1], [0.1, 1.5], [0.1, "x"]]) {
		onEvent(live, { type: "token", rid: "r", i: 3, id: 3, text: " D", p: 0.9, entropy: 0, alts: [], n_layers: 8, attn: { ...attnOf(STEPS[0]), Lsink } });
		assert.ok(r.tokens[3].attn && !r.tokens[3].attn.hsink, JSON.stringify(Lsink));
	}
});

test("attention: a passage's reads ~ as a row's, exp of the mean entropy over its pairs (the rows' reads averaged in the log), and its sinks their mean", () => {
	const live: Live = { base: "http://h", clientId: "", level: "on", connected: true, attn: true };
	onEvent(live, { type: "start", rid: "r", model: "m" });
	onEvent(live, { type: "prompt", rid: "r", n: PROMPT.length, tokens: PROMPT });
	const reads = [2, 8, 32];
	STEPS.forEach((s, i) => onEvent(live, { type: "token", rid: "r", i, id: i, text: [" A", " B", " C"][i], p: 0.9, entropy: 0, alts: [], n_layers: 8, attn: { ...attnOf(s), Lreads: [reads[i], reads[i]], reads: reads[i], Lsink: [0.1 * i, 0.2] } }));
	const M = attnModel(live.reply!, 2, { ...ALL, pin: true, sel: [8, 10] })!;
	assert.ok(Math.abs(M.st!.reads - 8) < 1e-4, `${M.st!.reads}: exp(mean(ln 2, ln 8, ln 32)) = 8, not their mean 14 (token #2 alone 32)`);
	assert.deepEqual([...M.st!.hsink!].map((x) => +x.toFixed(6)), [0.1, 0.2]);
});

test("attention: a token's shares, its reads and the tally count by one rule: a source in its row (0 ≤ j ≤ q) with weight; one past its row or of weight 0 counts nowhere", () => {
	// token 0's row at 7: at L3 a source at 9 (past it) and one of weight 0 beside small()'s
	const live: Live = { base: "http://h", clientId: "", level: "on", connected: true, attn: true };
	onEvent(live, { type: "start", rid: "r", model: "m" });
	onEvent(live, { type: "prompt", rid: "r", n: PROMPT.length, tokens: PROMPT });
	const L0 = [[[3, 0.2], [9, 0.3], [6, 0]], [[6, 0.4]]];
	onEvent(live, { type: "token", rid: "r", i: 0, id: 0, text: " A", p: 0.9, entropy: 0, alts: [], n_layers: 8, attn: { ...attnOf(STEPS[0]), L: L0 } });
	onEvent(live, { type: "token", rid: "r", i: 1, id: 1, text: " B", p: 0.9, entropy: 0, alts: [], n_layers: 8, attn: attnOf(STEPS[1]) });
	const M = attnModel(live.reply!, 0, ALL)!;
	// of 2 pairs: sys .2 / 2, user .4 / 2; the reply's (9) nothing
	assert.deepEqual(M.sh!.map((x) => +x.toFixed(6)), [0, 0.1, 0.2, 0, 0, 0, 0]);
	assert.deepEqual(tallied(M), [[3, 0.2], [6, 0.4]]);
});

test("attention: a reply token's kind is the server's, none sent the reply's (top keeps no copy of the rule); a reply place the server never sent (a special) the template's", () => {
	const live: Live = { base: "http://h", clientId: "", level: "on", connected: true, attn: true };
	onEvent(live, { type: "start", rid: "r", model: "m" });
	onEvent(live, { type: "prompt", rid: "r", n: PROMPT.length, tokens: PROMPT });
	const at = attnOf(STEPS[0]);
	// i 0 the server's 4 though its text looks a special's; i 1 none sent; i 2 no kind though its text is a special's; i 3 plain
	onEvent(live, { type: "token", rid: "r", i: 0, id: 0, text: "<|x|>", kind: 4, p: 0.9, entropy: 0, alts: [], n_layers: 8, attn: at });
	onEvent(live, { type: "token", rid: "r", i: 2, id: 2, text: "<|im_end|>", p: 0.9, entropy: 0, alts: [], n_layers: 8, attn: at });
	onEvent(live, { type: "token", rid: "r", i: 3, id: 3, text: " ok", p: 0.9, entropy: 0, alts: [], n_layers: 8, attn: at });
	const D = attnDoc(live.reply)!, C = PROMPT.length;
	assert.deepEqual([...D.TK.subarray(C, D.NTOK)], [4, 0, 4, 4]);
});

// -- TOTALS and the whole reads on a long reply: the heaviest selected, not every source sorted ---------------------

const lcg = (seed: number) => () => ((seed = (Math.imul(seed, 1103515245) + 12345) >>> 0) / 2 ** 32);

test("firstN: the first n as sorting them all and keeping n gives (the same items, the same order, ties in the order put), on random and tied weights", () => {
	const rnd = lcg(7);
	for (const [len, levels] of [[0, 0], [1, 3], [60, 0], [5000, 0], [5000, 4], [5000, 1], [400, 40]]) {
		const v = Array.from({ length: len }, () => (levels ? Math.floor(rnd() * levels) : rnd()));
		const xs = range(0, len);
		for (let k = len - 1; k > 0; k--) {   // put in a shuffled order: ties by share alone follow it
			const s = Math.floor(rnd() * (k + 1));
			[xs[k], xs[s]] = [xs[s], xs[k]];
		}
		// TOTALS' rule (by weight, ties by place) and the whole reads' (by share, ties as put)
		const rules: [string, (a: number, b: number) => number][] = [["by place", (a, b) => v[a] - v[b] || b - a], ["as put", (a, b) => v[a] - v[b]]];
		for (const [name, ahead] of rules) for (const n of [0, 1, 5, 24, 128, len, len + 3]) {
			const { top, put } = firstN(n, ahead);
			xs.forEach((x) => put(x));
			assert.deepEqual(top, [...xs].sort((a, b) => ahead(b, a)).slice(0, n), `${len} weights of ${levels || "any"} levels, ties ${name}, n ${n}`);
		}
	}
});

test("rankOf: a source's place in reads holding only their heaviest, as ranking them all gives it (ties in the map's order); counted once", () => {
	const rnd = lcg(5), m = new Map<number, number>();
	for (let j = 0; j < 3000; j++) if (rnd() < 0.8) m.set(j, Math.floor(rnd() * 50) / 50);
	const all = [...m].sort((a, b) => b[1] - a[1]), { top, put } = firstN<number>(128, (a, b) => m.get(a)! - m.get(b)!);
	m.forEach((_, j) => put(j));
	const R: Reads = { m, max: m.get(top[0])!, rank: new Map(top.map((j, k) => [j, k + 1])), top: top.map((j) => [j, m.get(j)!]) };
	assert.deepEqual(R.top, all.slice(0, 128));
	all.forEach(([j], k) => assert.equal(rankOf(R, j), k + 1, `source ${j}`));
	m.set(all[2000][0], 99);   // kept: not counted again
	assert.equal(rankOf(R, all[2000][0]), 2001);
});

test("firstN: 50,000 sources weighed in one pass and a few hundred placings: comparisons the one each and a small multiple of n, not a sort's", () => {
	const M = 50000, N = 128, rnd = lcg(3), v = Array.from({ length: M }, () => rnd());
	let calls = 0;
	const { top, put } = firstN<number>(N, (a, b) => (calls++, v[a] - v[b]));
	for (let j = 0; j < M; j++) put(j);
	assert.equal(top.length, N);
	assert.ok(calls <= M + 100 * N, `${calls} comparisons for ${M} sources (sorting them all: ~${Math.round(M * Math.log2(M))})`);
});

/** A finished reply on a prompt of `n` tokens, its `g` tokens each reading 25 random sources at 12 layers with
 * weights of 4 sizes (many ties): tens of thousands of sources. */
function spread(n: number, g: number) {
	const live: Live = { base: "http://h", clientId: "", level: "on", connected: true, attn: true }, layers = range(0, 12), rnd = lcg(17);
	onEvent(live, { type: "start", rid: "r", model: "m" });
	onEvent(live, { type: "prompt", rid: "r", n, tokens: Array.from({ length: n }, (_, j) => [j < 3 ? "<|im_start|>" : ` p${j}`, j < 3 ? 0 : j < n / 2 ? 1 : 2]) });
	for (let i = 0; i < g; i++) {
		const q = n + i - 1, L = layers.map(() => Array.from({ length: 25 }, () => [3 + Math.floor(rnd() * (q - 6)), 0.01 * (1 + Math.floor(rnd() * 4))]));
		onEvent(live, { type: "token", rid: "r", i, id: i, text: ` r${i}`, p: 0.9, entropy: 0, alts: [], n_layers: 12, attn: { layers, L, Lreads: layers.map(() => 30), top: L[0], reads: 30, spread: 80 } });
	}
	onEvent(live, { type: "end", rid: "r", n_tokens: g, trace_id: "T" });
	return live.reply!;
}

test("attention: TOTALS and the whole reply's reads over ~46,000 sources: none of that length sorted for a frame; TOTALS' rows and the session's ranks (one hovered far past its heaviest) as sorting them all gives", () => {
	const r = spread(60000, 300), cur = 299, S: AttnState = { ...ALL, follow: true }, D = attnDoc(r)!, M = attnModel(r, cur, S, true)!;
	const js = range(0, D.NTOK).filter((j) => D.TK[j] !== 0 && M.at(j) > 0).sort((a, b) => M.at(b) - M.at(a) || a - b);
	assert.ok(js.length > 40000, `${js.length} sources`);
	const far = js[Math.floor(js.length * 0.6)], near = js[3];
	attnColumns(r, cur, S, 255, 63, "truecolor");   // the Doc and the session's lines built once
	const sort = Array.prototype.sort;
	let most = 0;
	Array.prototype.sort = function (this: unknown[], ...a: unknown[]) {
		most = Math.max(most, this.length);
		return sort.apply(this, a as [((x: unknown, y: unknown) => number)?]);
	} as typeof sort;
	const titles: string[] = [];
	let rows;
	try {
		rows = attnTotals(r, cur, S)!;
		for (const j of [far, near]) titles.push(plain(attnColumns(r, cur, { ...S, hover: `s:${j}` }, 255, 63, "truecolor")!.left!.find((l) => l.includes(" SESSION "))!));
	} finally {
		Array.prototype.sort = sort;
	}
	assert.ok(most < 1000, `an array of ${most} sorted`);
	assert.deepEqual(rows.list.map((x) => x.j), js.slice(0, 128));
	assert.match(titles[0], new RegExp(`#${js.indexOf(far) + 1} of ${js.length} `));
	assert.match(titles[1], new RegExp(`#4 of ${js.length} `));
});
