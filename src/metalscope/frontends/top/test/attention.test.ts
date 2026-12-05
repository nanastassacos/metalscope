import assert from "node:assert/strict";
import { test } from "node:test";
import { TuiAltScreen, visibleWidth } from "@earendil-works/pi-tui";
import { type AttnState, WIDE_W, attnColumns, attnDoc, attnKeys, attnModel, attnView, layerOf } from "../attention.ts";
import { ATTN_KEY } from "../board.ts";
import { Dock } from "../dock.ts";
import { type Live, MAX_ATTN, MAX_PROMPT, onEvent } from "../state.ts";

// The attention screen (v): the prompt and each token's attention as the stream sends them, what it counts, and the
// screen at top's sizes.

const plain = (s: string) => s.replace(/\x1b\[[0-9;]*m/g, "");
const text = (lines: string[]) => lines.map((l) => plain(l).replace(/^  /, "").trimEnd());
const piTheme = { fg: (_c: string, s: string) => s, bg: (_c: string, s: string) => s, bold: (s: string) => s };
const ALL: AttnState = { K: 0, layer: -1, win: 0, sinks: false };
/** A model's tally as [source, weight] by source. */
const tallied = (M: NonNullable<ReturnType<typeof attnModel>>) => {
	const out: [number, number][] = [];
	for (let j = 0; j < M.known; j++) if (M.tally(j) > 0) out.push([j, +M.tally(j).toFixed(3)]);
	return out;
};
const listed = (M: NonNullable<ReturnType<typeof attnModel>>) => M.list.map((r) => r.j);

// A small reply: the template (0-2), the system's line (3-5), the user's (6-7); reply tokens at 8, 9, 10. Token i is
// chosen by the row at 7 + i: sources within 3 of it are near.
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
	assert.deepEqual([...a.top], [0, 3]);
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

test("attention: the tally, its rows, the set-asides and this token's picks", () => {
	const r = small().reply!, M = attnModel(r, 2, ALL)!;
	// 3: .2 + .3 + .1; 4: .4 + .1; 6: .4 (token 2's, at distance 3). The template is a sink; within 3 back, near.
	assert.deepEqual(tallied(M), [[3, 0.6], [4, 0.5], [6, 0.4]]);
	assert.ok(Math.abs(M.aSink - 0.7) < 1e-6 && Math.abs(M.aNear - 1.6) < 1e-6 && Math.abs(M.all - 3.8) < 1e-6);
	// The rows, a source each in the held order, ranked from 1; all they share.
	assert.deepEqual(listed(M), [3, 4, 6]);
	assert.deepEqual(M.list.map((x) => [x.rank, +x.v.toFixed(3)]), [[1, 0.6], [2, 0.5], [3, 0.4]]);
	assert.ok(Math.abs(M.tsum - 1.5) < 1e-6 && M.rankOf.get(6)!.rank === 3);
	// This token: the mean row's top, the brightest 1, near ones left out (9 is the token before it).
	assert.deepEqual([...M.curSet.entries()], [[6, 1], [3, 0.5]]);
	// One layer; the sinks ranked; up to token 1 only (stepped back).
	const L0 = attnModel(r, 2, { ...ALL, layer: 0 })!;
	assert.deepEqual(tallied(L0), [[3, 0.5], [6, 0.4]]);
	assert.deepEqual(listed(L0), [3, 6]);
	assert.deepEqual([...L0.curSet.keys()], [6]);
	const sinks = attnModel(r, 2, { ...ALL, sinks: true })!;
	assert.ok(Math.abs(sinks.tally(0) - 0.5) < 1e-6 && listed(sinks).includes(0) && Math.abs(sinks.tsum - 2.2) < 1e-6);
	const back = attnModel(r, 1, ALL)!;
	assert.deepEqual(tallied(back), [[3, 0.5], [4, 0.4]]);
	assert.deepEqual(listed(back), [3, 4]);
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

test("attention: kept on the newest MAX_ATTN tokens; a prompt over MAX_PROMPT not kept", () => {
	const live = small(), r = live.reply!;
	for (let i = 3; i < MAX_ATTN + 5; i++) onEvent(live, { type: "token", rid: "r", i, id: i, text: " x", p: 0.9, entropy: 0, alts: [], n_layers: 8, attn: attnOf(STEPS[1]) });
	assert.equal(r.tokens.filter((t) => t.attn).length, MAX_ATTN);
	assert.equal(r.tokens[0].attn, undefined);
	assert.ok(r.tokens.at(-1)!.attn);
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
	const host: any = { live, captions: false, close() {}, unfocus() {} };
	const d = new Dock({ terminal: { rows }, requestRender() {} }, piTheme, host);
	d.stepIn(-1);
	return d;
}

test("attention: w cycles the whole reply, the last 1000, 100, 50, 10; a window counts exactly its tokens, one not shorter than the reply the whole", () => {
	const live = longer(), r = live.reply!, d = dockOf(live, 60), seen: number[] = [];
	d.handleInput("v");
	for (let x = 0; x < 6; x++) seen.push(d.attn.win), d.handleInput("w");
	assert.deepEqual(seen, [0, 1000, 100, 50, 10, 0]);
	// Its tally: the whole one to the token in focus less the whole one to the window's start (Q units: exact).
	for (const cur of [299, 150, 60]) for (const win of [100, 50, 10]) if (win <= cur) {
		const M = attnModel(r, cur, { ...ALL, win }, true)!, upTo = attnModel(r, cur, ALL, true)!, before = attnModel(r, M.from - 1, ALL, true)!;
		assert.equal(M.from, cur + 1 - win);
		assert.equal(M.win, win);
		for (let j = 0; j < M.known; j++) assert.equal(M.at(j), upTo.at(j) - (j < before.known ? before.at(j) : 0), `${cur} last ${win} at ${j}`);
		for (const x of M.list) assert.ok(x.v > 0 && Math.abs(x.v - M.tally(x.j)) < 1e-12, `${cur} last ${win}: row ${x.j} its window's`);
	}
	// 1000 of 300 tokens, or 100 of 60: the whole reply's, drawn faint (the heads; the key line's offer of it).
	const T0 = (M: NonNullable<ReturnType<typeof attnModel>>) => [M.from, M.win, M.counted, tallied(M), listed(M)];
	assert.deepEqual(T0(attnModel(r, 299, { ...ALL, win: 1000 })!), T0(attnModel(r, 299, ALL)!));
	assert.deepEqual(T0(attnModel(r, 59, { ...ALL, win: 100 })!), T0(attnModel(r, 59, ALL)!));
	const FAINT_FG = "\x1b[38;2;77;85;98m", cols = (S: AttnState) => attnColumns(r, 299, S, 252, 59, "truecolor")!.right;
	assert.ok(cols({ ...ALL, win: 1000 })[0].includes(`${FAINT_FG}last 1000`) && plain(cols({ ...ALL, win: 100 })[0]).includes("· last 100 ·"));
	assert.ok(cols({ ...ALL, win: 1000 }).some((l) => plain(l).includes(" TALLY ") && l.includes(`${FAINT_FG}last 1000`)));
	assert.ok(cols({ ...ALL, win: 100 }).some((l) => plain(l).includes(" TALLY   last 100 · top-10 · 12 layers")));
	const f = (s: string, faint: boolean) => (faint ? `[${s}]` : s);
	assert.ok(attnKeys(ALL, [3], false, 300, f).includes("[w last 1000]") && attnKeys(ALL, [3], false, 1001, f).includes(" w last 1000 "));
	assert.ok(attnKeys(ALL, [3], false).endsWith("· o packed") && attnKeys({ ...ALL, packed: true }, [3], false).endsWith("· o placed"));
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
			assert.ok(lines.some((l) => l.includes(" TALLY ")), `${at}: the tally`);
			assert.equal(lines.some((l) => l.startsWith(" REPLY ")), width >= 223, `${at}: the reply on the left from 223 columns`);
			assert.equal(lines.some((l) => l.startsWith(" CONTEXT ")), width >= 223, `${at}: the context under it`);
			assert.ok(lines.some((l) => /[ ●]  1 [█▏▎▍▌▋▊▉]/.test(l)), `${at}: the tally's first line`);
			assert.match(lines.at(-1)!, /^v board · ←\/→ token/);
			return lines;
		};
		check("following");
		for (const k of ["k", "l", "w", "a", "o", "w", "left", "l", "w", "o", "w", "w"]) {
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
	assert.ok(lines.some((l) => l.includes(" CONTEXT ")) && lines.some((l) => l.includes("no attention for this token")));
});

test("attention: the tally kept as tokens come, the window slides, the cursor and the keys move equals one counted from nothing", () => {
	const live: Live = { base: "http://h", clientId: "", level: "on", connected: true, attn: true }, n = 300, layers = [3, 7, 11];
	onEvent(live, { type: "start", rid: "r", model: "m" });
	const words = [" flour", " eggs", " milk", "\n", " salt"], kind = (j: number) => (j < 3 || j % 50 === 0 ? 0 : 1 + (j % 4));
	onEvent(live, { type: "prompt", rid: "r", n, tokens: Array.from({ length: n }, (_, j) => [kind(j) ? words[j % words.length] : "<|im_start|>", kind(j)]) });
	// Every third token without attention (a verify's earlier rows); sources up to the token before it, some near.
	const tok = (i: number, text = words[i % words.length]) => ({ type: "token", rid: "r", i, id: i, text, p: 0.9, entropy: 0, alts: [], n_layers: 16,
		...(i % 3 === 2 ? {} : { attn: { layers, L: layers.map((_, l) => Array.from({ length: 25 }, (_, x) => [x < 2 ? n + i - 1 - x : (x * 37 + l * 11 + i * 7) % (n + i), +(0.3 / (x + 1) + i * 1e-4).toFixed(6)])),
			Lreads: layers.map(() => 30), top: [[(i * 5) % (n + i), 0.2]], reads: 30, spread: 80 } }) });
	const r = () => live.reply!;
	const snap = (M: NonNullable<ReturnType<typeof attnModel>>) => ({ counted: M.counted, from: M.from, aSink: M.aSink, aNear: M.aNear, all: M.all, tsum: M.tsum,
		list: M.list, at: Array.from({ length: M.known }, (_, j) => M.at(j)), perL: M.perL.map((a) => [...a].filter(([j]) => j < M.known).sort((x, y) => x[0] - y[0])) });
	// The held order is worked out once from the first token on: where the oldest tokens' attention has gone, one worked
	// out afresh may differ (its rows' values still the same).
	const check = (cur: number, S: AttnState, at: string, order = true) => {
		const a = attnModel(r(), cur, S)!, b = attnModel(r(), cur, S, true)!;
		assert.deepEqual({ ...snap(a), list: order ? a.list : 0 }, { ...snap(b), list: order ? b.list : 0 }, at);
		for (const x of a.list) assert.equal(x.v, a.tally(x.j), at);
		assert.equal(a.counted, r().tokens.filter((t) => t.i >= a.from && t.i < a.n && t.attn).length, at);
		assert.ok(a.tsum > 0 && a.aNear > 0 && a.aSink > 0, at);
	};
	const settings: AttnState[] = [ALL, { ...ALL, win: 10 }, { ...ALL, K: 1 }, { ...ALL, layer: 1, win: 50 }, { ...ALL, sinks: true, win: 100 }, { ...ALL, K: 1, layer: 2, sinks: true }, { ...ALL, win: 1000 }];
	for (let i = 0; i < 120; i++) {
		if (i !== 50) onEvent(live, tok(i));   // 50 comes late
		if (i) check(i, settings[Math.floor(i / 10) % settings.length], `following ${i}`);
	}
	for (let cur = 119, x = 0; cur > 0; cur -= 7, x++) check(cur, settings[x % settings.length], `stepped back to ${cur}`);
	// The oldest tokens' attention dropped (MAX_ATTN) as the next one comes; a late token of the template's kind (a sink).
	for (let i = 0; i < 10; i++) delete r().tokens[i].attn;
	onEvent(live, tok(120));
	check(120, ALL, "oldest dropped", false);
	check(120, { ...ALL, win: 50 }, "oldest dropped, window", false);
	onEvent(live, tok(50, "<|im_end|>"));
	check(120, ALL, "a late sink", false);
	check(100, { ...ALL, sinks: true }, "a late sink, stepped back", false);
});

const SIZES = [[255, 63], [223, 60], [181, 50]];
const ACCENT_BG = "\x1b[48;2;240;162;58m", PINK_BG = "\x1b[48;2;255;105;180m", PINK = "\x1b[38;2;255;105;180m", REPLY_FG = "\x1b[38;2;246;195;121m";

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
	return { live, n, g, tok, layers };
}

test("attention screen: the reply: the token in focus amber, once; after it faint; following, at the foot; stepped back, in view and still", () => {
	const live = longer(), r = live.reply!;
	for (const [width, rows] of SIZES.filter(([w]) => w - 3 >= WIDE_W)) {
		const w = width - 3, h = rows - 4, R = Math.round(h * 0.3), S: AttnState = { ...ALL }, at = (cur: number) => `${width}x${rows} at ${cur}`;
		const strip = (cur: number, held: boolean) => attnColumns(r, cur, S, w, h, "truecolor", held)!.left!.slice(1, 1 + R);
		const row = (s: string[]) => s.findIndex((l) => l.includes(ACCENT_BG));
		let s = strip(299, false);
		assert.equal(s.filter((l) => l.includes(ACCENT_BG)).length, 1, at(299));
		assert.equal(row(s), s.map((l) => !!plain(l).trim()).lastIndexOf(true), `${at(299)}: following, the last row drawn`);
		let prev = s.map(plain), moved = 0;
		for (let cur = 298; cur >= 150; cur--) {
			s = strip(cur, true);
			const y = row(s), now = s.map(plain);
			assert.ok(y >= 0 && s.filter((l) => l.includes(ACCENT_BG)).length === 1, at(cur));
			for (const l of s.slice(y + 1)) assert.ok(!l.includes(REPLY_FG), `${at(cur)}: after it faint: ${plain(l)}`);
			if (y > 0) assert.ok(s.slice(0, y).some((l) => l.includes(REPLY_FG)), `${at(cur)}: before it not`);
			if (now.join("\n") !== prev.join("\n")) moved++;
			prev = now;
		}
		// Stepping back a token at a time: the rows move only when the token in focus would leave the view, a row at a time.
		assert.ok(moved <= 150 / 8, `${width}x${rows}: the view moved ${moved} times in 149 steps`);
	}
	// Following as the reply is written: a row drawn stays as it is (shifted up whole as the view follows).
	const { live: wl, g, tok } = written(1500, 300);
	let prev: string[] | undefined, bad = 0;
	for (let i = 0; i < g; i++) {
		onEvent(wl, tok(i));
		const now = attnColumns(wl.reply, i, { ...ALL }, 252, 59, "truecolor")!.left!.slice(1, 1 + Math.round(59 * 0.3)).map((l) => plain(l).slice(6).trimEnd());
		if (prev) {
			const done = prev.slice(0, prev.map(Boolean).lastIndexOf(true)), ok = [0, 1, 2, 3].some((k) => done.every((l, y) => y < k || now[y - k] === l));
			if (!ok) bad++;
		}
		prev = now;
	}
	assert.equal(bad, 0, "following, rows drawn never change");
});

test("attention: the context view: the token's heaviest sources that fit, in reading order, a few words either side; the template and the last 3 left out; o packs the rows", () => {
	const { live, n, tok } = written(1500, 200);
	for (let i = 0; i < 200; i++) onEvent(live, tok(i));
	const r = live.reply!, D = attnDoc(r)!;
	for (const cur of [199, 150, 60]) {
		// Its sources by weight: every layer's top 25, each weighted by its mean over the layers.
		const st = r.tokens[cur].attn!, q = n + cur - 1, m = new Map<number, number>();
		for (let x = 0; x < st.src.length; x++) {
			const j = st.src[x];
			if (j >= 0 && j <= q - 3 && D.TK[j] !== 0) m.set(j, (m.get(j) ?? 0) + st.w[x] / 12);
		}
		const byWeight = [...m].sort((a, b) => b[1] - a[1] || a[0] - b[0]).map(([j]) => j);
		for (const [w, h] of [[124, 38], [108, 36], [124, 400], [124, 6]]) {
			const at = `${cur} ${w}x${h}`, V = attnView(r, cur, ALL, w, h)!;
			assert.equal(V.tot, m.size, at);
			assert.ok(V.N <= V.tot && (h < 400 || V.N === V.tot) && (h > 6 || V.N < V.tot), `${at}: ${V.N} of ${V.tot}`);
			assert.deepEqual(new Set(V.srcs), new Set(byWeight.slice(0, V.N)), `${at}: the heaviest`);
			// Each drawn, its word in its line's row; the rows in reading order, none overlapping, inside the view.
			for (const j of V.srcs) {
				const name = D.TS[j].trim(), row = V.rows.find((x) => x.l === D.LN[j]);
				assert.ok(row, `${at}: ${j}'s line`);
				if (name) assert.match(row!.text, new RegExp(`(^|[ …])${name}( |$|…|↵)`), `${at}: ${name} in ${row!.text}`);   // a newline read too: ↵
			}
			V.rows.forEach((x, k) => k && assert.ok(x.l > V.rows[k - 1].l && x.y >= V.rows[k - 1].y + V.rows[k - 1].n, `${at}: row ${k}`));
			assert.ok(V.rows.every((x) => x.y + x.n <= h), at);
			// Cut "…" where the line goes on; a few words either side, not whole lines.
			if (h === 38) assert.ok(V.rows.some((x) => x.text.includes("…")) && V.rows.every((x) => x.text.length < 6 * w), at);
		}
		// Packed: one under the other from the top.
		const P = attnView(r, cur, { ...ALL, packed: true }, 124, 38)!;
		P.rows.forEach((x, k) => assert.equal(x.y, k ? P.rows[k - 1].y + P.rows[k - 1].n : 0, `${cur} packed row ${k}`));
	}
	// One layer: that layer's 25 sources.
	const V1 = attnView(r, 199, { ...ALL, layer: 3 }, 124, 400)!;
	assert.ok(V1.tot <= 25 && V1.N === V1.tot);
});

test("attention: the tally's order holds (a row passes the one above only when ahead of it by 10%); stepping back shows what following showed", () => {
	const { live, g, tok } = written(1500, 300);
	for (const S of [ALL, { ...ALL, win: 50 }]) {
		const follow: number[][] = [], at = S.win ? "last 50" : "whole";
		for (let i = 0; i < g; i++) {
			if (S === ALL) onEvent(live, tok(i));
			const M = attnModel(live.reply, i, S)!;
			follow.push(listed(M));
			M.list.forEach((x, k) => k && assert.ok(x.v <= M.list[k - 1].v * 1.1 + 1e-12, `${at} ${i}: row ${k + 1} not ahead of the one above by 10%`));
		}
		for (let i = g - 1; i >= 0; i -= 7) {
			assert.deepEqual(listed(attnModel(live.reply, i, S)!), follow[i], `${at}: stepped back to ${i}`);
			assert.deepEqual(listed(attnModel(live.reply, i, S, true)!), follow[i], `${at}: from nothing at ${i}`);
		}
		// Steadier than plain rank: fewer of the first 30 rows move a step.
		const lcs = (a: number[], b: number[]) => {
			const d = new Array(b.length + 1).fill(0);
			for (const x of a) for (let k = 1, p = 0; k <= b.length; k++) {
				const t = d[k];
				d[k] = x === b[k - 1] ? p + 1 : Math.max(d[k], d[k - 1]);
				p = t;
			}
			return d[b.length];
		};
		let held = 0, plainRank = 0, prev: number[] = [], prevP: number[] = [];
		for (let i = 0; i < g; i++) {
			const M = attnModel(live.reply, i, S)!, T = listed(M).slice(0, 30), P = M.list.slice().sort((a, b) => b.v - a.v || b.j - a.j).slice(0, 30).map((x) => x.j);
			if (i) (held += T.length - lcs(prev, T)), (plainRank += P.length - lcs(prevP, P));
			(prev = T), (prevP = P);
		}
		assert.ok(held < plainRank * 0.8, `${at}: rows moved ${held} held, ${plainRank} by plain rank`);
	}
});

/** top's screen: pi-tui's alternate screen on a terminal of `width` x `rows` that keeps what is written, the dock in it. */
function screenOf(live: Live, width: number, rows: number) {
	let input = (_: string) => {};
	const term: any = { columns: width, rows, out: "", start(i: (s: string) => void) { input = i; }, stop() {}, drainInput: async () => {}, write(s: string) { this.out += s; },
		kittyProtocolActive: false, moveBy() {}, hideCursor() {}, showCursor() {}, clearLine() {}, clearFromCursor() {}, clearScreen() {}, setTitle() {}, setProgress() {}, setProgramStatus() {} };
	const tui = new TuiAltScreen(term), d = new Dock(tui, undefined, { live, captions: false, close() {}, unfocus() {} } as any);
	tui.addChild(d as any);
	tui.setFocus(d as any);
	d.stepIn(-1);
	tui.start();
	const send = (s: string) => (input(s), tui.renderNow(), tui.getScreenLines());
	/** SGR mouse: motion with no button held over column x and line y (0-based); a left press and release; the wheel (up: -1). */
	const move = (x: number, y: number) => send(`\x1b[<35;${x + 1};${y + 1}M`);
	const click = (x: number, y: number) => (send(`\x1b[<0;${x + 1};${y + 1}M`), send(`\x1b[<0;${x + 1};${y + 1}m`));
	const wheel = (x: number, y: number, dir: 1 | -1) => send(`\x1b[<${dir < 0 ? 64 : 65};${x + 1};${y + 1}M`);
	return { term, tui, d, send, move, click, wheel };
}

test("attention screen: the mouse over a grid cell, a tally row, a source or a reply token: its card and its tokens pink; a press on a reply token steps to it, the wheel steps; off them, gone; the board ignores it", () => {
	const live = longer(), r = live.reply!, CTX = r.prompt!.text.length;
	for (const [width, rows] of SIZES) {
		const { term, tui, d, send, move, click, wheel } = screenOf(live, width, rows), at = `${width}x${rows}`, w = width - 3, h = rows - 4, wide = w >= WIDE_W;
		send("v");
		assert.ok(d.attnPage);
		// Where each tag is (attnColumns as the dock asks it, nothing hovered): its first cell on screen (under the head
		// and its rule, past the edge).
		const c = attnColumns(r, 299, { ...ALL }, w, h, "truecolor")!, where = new Map<string, [number, number]>(), sep = wide ? c.lw + 1 : -1;
		for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
			const t = c.tagAt(x, y);
			if (t && !where.has(t)) where.set(t, [x + 2, y + 2]);
		}
		const left = (s: string[]) => s.slice(2, -2).map((l) => (wide ? l.slice(0, l.indexOf("│")) : ""));
		// A grid cell near the end (the reply's tokens): its line, the cell, its tokens in the reply.
		const cells = [...where.keys()].filter((t) => t.startsWith("g:2:")).map((t) => +t.split(":")[2]), b = Math.max(...cells) - 1, [gx, gy] = where.get(`g:2:${b}`)!;
		let s = move(gx, gy);
		const head = s.map(plain).find((l) => l.includes(`L${r.attnLayers![2]} · tokens `));
		assert.ok(head, `${at}: the hover line`);
		assert.ok(s[gy].includes(`${PINK}${PINK_BG}▀`), `${at}: the cell marked`);
		assert.ok(s.some((l) => plain(l).includes(`┌─ L${r.attnLayers![2]} · tokens`)), `${at}: its card`);
		if (wide) assert.ok(left(s).some((l) => l.includes(PINK_BG)), `${at}: its tokens marked in the reply`);
		s = move(gx + 1, gy);
		assert.ok(s.map(plain).some((l) => l.includes(`L${r.attnLayers![2]} · tokens `)) && !s.map(plain).includes(head!), `${at}: the next cell`);
		// Off the grid (its label column): gone.
		s = move(gx - b - 1, gy);
		assert.ok(!s.some((l) => l.includes(PINK_BG)), `${at}: off the grid`);
		assert.ok(s.map(plain).some((l) => l.includes("tokens a cell · ▀ tally at the layer")), `${at}: the grid's own head again`);
		// A tally row: its card over the left half (the right alone: over its top), the row pink.
		const [tx, ty] = where.get([...where.keys()].find((t) => /^s:\d+:t$/.test(t))!)!;
		s = move(tx, ty);
		const card = s.findIndex((l) => plain(l).includes("┌─ #1 "));
		assert.ok(card >= 0 && (wide ? plain(s[card]).indexOf("┌") < sep : card === 2), `${at}: the tally row's card`);
		assert.ok(s[ty].includes(PINK_BG), `${at}: the row pink`);
		// Over the card: it stays.
		s = move(wide ? 4 : tx, wide ? rows - 5 : 4);
		assert.ok(s.some((l) => plain(l).includes("┌─ #1 ")), `${at}: over the card, it stays`);
		if (wide) {
			// A source in the context: pink there, its card over the tally.
			const [sx, sy] = where.get([...where.keys()].find((t) => /^s:\d+$/.test(t) && where.get(t)![1] > 2 + Math.round(h * 0.3) + 2)!)!;
			move(gx - b - 1, gy);
			s = move(sx, sy);
			assert.ok(left(s).some((l) => l.includes(PINK_BG)), `${at}: the source pink`);
			const k = s.findIndex((l) => plain(l).includes("┌─ "));
			assert.ok(k >= 0 && plain(s[k]).indexOf("┌") > sep, `${at}: the source's card over the tally`);
			// A reply token: its card over the tally; a press steps to it, the wheel a token a notch.
			const rt = [...where.keys()].filter((t) => /^r:\d+$/.test(t) && where.get(t)![0] < sep).sort((x, y) => where.get(x)![1] - where.get(y)![1])[0], [rx, ry] = where.get(rt)!;
			s = move(rx, ry);
			assert.ok(s.some((l) => plain(l).includes(`┌─ reply #${+rt.slice(2) - CTX} `)), `${at}: the reply token's card`);
			s = click(rx, ry);
			assert.match(plain(s[0]), new RegExp(`paused at #${+rt.slice(2) - CTX}\\b`), `${at}: stepped to it`);
			s = wheel(rx, ry, -1);
			assert.match(plain(s[0]), new RegExp(`paused at #${+rt.slice(2) - CTX - 1}\\b`), `${at}: the wheel back`);
			s = wheel(rx, ry, 1);
			assert.match(plain(s[0]), new RegExp(`paused at #${+rt.slice(2) - CTX}\\b`), `${at}: and on`);
		}
		// Keys still work, the hover kept; v back to the board: the mouse is not the dock's there.
		move(gx, gy);
		s = send("\x1b[D");
		assert.match(plain(s[0]), /paused at #\d+/);
		assert.ok(s.some((l) => l.includes(PINK_BG)), `${at}: the hover kept as the token moves`);
		s = send("v");
		assert.ok(!d.attnPage && !s.some((l) => l.includes(PINK_BG)));
		assert.equal(d.handleMouse({ type: "move", button: "none", x: gx, y: gy, screenX: 0, screenY: 0, width, height: rows, shift: false, alt: false, ctrl: false }), undefined);
		for (const l of move(gx, gy)) assert.equal(visibleWidth(l), width);
		// Leaving restores the terminal's mouse mode.
		tui.stop();
		assert.ok(term.out.includes("\x1b[?1003l\x1b[?1002l\x1b[?1000l"), `${at}: mouse reporting off on exit`);
	}
});

test("attention: thinking a kind of its own (the reply's up to its </think>, an earlier turn's in the prompt): its share, colour, label and legend", () => {
	const live: Live = { base: "http://h", clientId: "", level: "on", connected: true, attn: true };
	onEvent(live, { type: "start", rid: "r", model: "m" });
	const P = [["<|im_start|>", 0], ["assistant", 0], ["\n", 0], ["<think>", 0], [" hmm", 4], ["</think>", 0], [" ok", 4], ["<|im_end|>", 0], [" Hi", 2], [" there", 2]];
	onEvent(live, { type: "prompt", rid: "r", n: P.length, tokens: P });
	const C = P.length, srcs = [[4, 0.2], [6, 0.1], [C, 0.3], [8, 0.4]];
	[" a", " b", " c", "</think>", " d", " e", " f"].forEach((text, i) => onEvent(live, { type: "token", rid: "r", i, id: i, text, p: 0.9, entropy: 0, alts: [], n_layers: 8,
		attn: { layers: [3, 7], L: [srcs, srcs], Lreads: [4, 4], top: srcs, reads: 4, spread: 6 } }));
	const D = attnDoc(live.reply)!;
	assert.deepEqual([...D.TK.subarray(0, D.NTOK)], [0, 0, 0, 0, 5, 0, 4, 0, 2, 2, 5, 5, 5, 0, 4, 4, 4]);
	// The last token's reads: thinking's the earlier turn's and the reply's (.2 + .3), the reply's the earlier answer's.
	const sh = attnModel(live.reply, 6, ALL)!.sh!;
	assert.ok(Math.abs(sh[6] - 0.5) < 1e-6 && Math.abs(sh[5] - 0.1) < 1e-6 && Math.abs(sh[3] - 0.4) < 1e-6, `${sh}`);
	const d = dockOf(live, 60);
	d.handleInput("v");
	const out = d.render(223), THINK = "\x1b[38;2;175;131;74m", THINKC = "\x1b[38;2;182;147;102m", lines = text(out);
	assert.ok(lines.some((l) => /from think 50% user 40% reply 10%/.test(l)), "the token's reads by region");
	assert.ok(out.some((l) => l.includes(`${THINK}▄`) && plain(l).includes("▄ think  ▄ reply")), "the legend");
	assert.ok(out.some((l) => l.includes(`${THINKC}think`)), "the reply's label in thinking's colour");
	// The context view: the reply's thinking under its own label, the prompt's under the prompt's.
	assert.ok(lines.some((l) => l.startsWith("prompt ")) && lines.some((l) => l.startsWith("think ")), "the context's kinds");
});

test("attention screen: the now line's lines decided by the width alone: nothing under it moves as the tokens' texts and numbers change", () => {
	const { live, tok } = written(1500, 200, 1000), words = [" a", " consequently", " pancakes", ",", " 1", " thoroughly"];
	const ys = new Map<number, Set<number>>();
	for (let i = 0; i < 200; i++) {
		const ev = tok(i);
		ev.text = words[i % words.length];
		ev.attn.reads = [3, 30, 3000, 300000, 12][i % 5];
		onEvent(live, ev);
		for (const w of [178, 252, 330]) {
			const c = attnColumns(live.reply, i, ALL, w, 59, "truecolor")!, y = c.right.findIndex((l) => plain(l).startsWith("layers"));
			if (!ys.has(w)) ys.set(w, new Set());
			ys.get(w)!.add(y);
		}
	}
	for (const [w, s] of ys) assert.equal(s.size, 1, `${w}: the grid's head at ${[...s]}`);
	assert.deepEqual([...ys.get(178)!, ...ys.get(252)!, ...ys.get(330)!], [2, 3, 2]);   // one line in 160 columns or more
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
		assert.ok(plain(c.right[0]).includes(`${layers.length} layer`) && !c.right.some((l) => plain(l).includes("undefined")), `${layers}`);
		assert.deepEqual(attnModel(r, 2, S)!.list, attnModel(r, 2, ALL)!.list);
		assert.equal(layerOf(S, layers.length), -1);
		assert.ok(attnKeys(S, layers, false).includes(`l L${layers[0]}`));
	}
	const live = mk([7]), d = dockOf(live, 60);
	d.handleInput("v");
	d.attn.layer = 4;
	d.handleInput("l");
	assert.equal(d.attn.layer, 0);
});

test("attention screen: a model recording every layer (43): several layers a grid row, the tally keeps its room; a cell's card names its layers", () => {
	const { live, tok } = written(1500, 300, 1000, 43);
	for (let i = 0; i < 300; i++) onEvent(live, tok(i));
	for (const [width, rows] of SIZES) {
		const w = width - 3, h = rows - 4, c = attnColumns(live.reply, 299, ALL, w, h, "truecolor")!, r = c.right.map(plain);
		const grid = r.filter((l) => /^L\d+-\d+ /.test(l));
		assert.ok(grid.length >= 4 && grid.length <= 12, `${width}x${rows}: ${grid.length} grid rows`);
		assert.ok(r.some((l) => l.includes("4 layers a row")), `${width}x${rows}: the grid says so`);
		const t = r.findIndex((l) => l.includes(" TALLY "));
		assert.ok(t > 0 && h - t - 1 >= 15, `${width}x${rows}: ${h - t - 1} tally rows`);
		const hov = attnColumns(live.reply, 299, { ...ALL, hover: "g:1:3" }, w, h, "truecolor")!;
		assert.ok(hov.right.some((l) => plain(l).startsWith("L4-7 · tokens ")), `${width}x${rows}: the hover line`);
		assert.ok([...(hov.left ?? []), ...hov.right].some((l) => plain(l).includes("┌─ L4-7 · tokens")), `${width}x${rows}: the card`);
	}
});

test("attention screen: a card never covers what it is for (the mouse stays on it, not on the card)", () => {
	const { live, tok } = written(1500, 300, 1000);
	for (let i = 0; i < 300; i++) onEvent(live, tok(i));
	for (const [width, rows] of [...SIZES, [181, 40], [223, 40]]) {
		const w = width - 3, h = rows - 4, c = attnColumns(live.reply, 299, ALL, w, h, "truecolor")!, first = new Map<string, [number, number]>();
		for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
			const t = c.tagAt(x, y);
			if (t && !first.has(t)) first.set(t, [x, y]);
		}
		let n = 0;
		for (const [t, [x, y]] of first) if (n++ % 7 === 0)
			assert.notEqual(attnColumns(live.reply, 299, { ...ALL, hover: t }, w, h, "truecolor")!.tagAt(x, y), "k", `${width}x${rows}: ${t}`);
	}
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

test("attention screen: a tally row's excerpt stops at the token in focus, its source keeps its column while following; wide characters by columns", () => {
	const { live, tok } = written(1500, 300, 1000), S = { ...ALL, win: 10 }, col = new Map<number, number>();
	let rows = 0;
	for (let i = 0; i < 300; i++) {
		// Some reply tokens 4 to 15 back read too (the tally holds reply sources).
		const ev = tok(i);
		ev.attn.L.forEach((L: number[][], l: number) => [5, 6, 7].forEach((x) => (L[x][0] = 1500 + i - 4 - ((x * 3 + l) % 12))));
		onEvent(live, ev);
		const c = attnColumns(live.reply, i, S, 252, 59, "truecolor")!;
		for (let y = 0; y < 59; y++) {
			const t = c.tagAt(c.lw + 3 + c.rw - 1, y);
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
		const r = attnColumns(live.reply, cur, ALL, 252, 59, "truecolor", true)!.right.map(plain).filter((l) => /^[● ] +\d+ /.test(l));
		for (const l of r) for (const m of l.matchAll(/\br(\d+)\b/g)) assert.ok(+m[1] <= cur, `${cur}: ${l}`);
	}
	// Wide characters: each row exactly its width, the words before the source measured in columns.
	const wide: Live = { base: "http://h", clientId: "", level: "on", connected: true, attn: true }, CJK = ["面粉", "鸡蛋", "牛奶", "黄油"];
	onEvent(wide, { type: "start", rid: "r", model: "m" });
	onEvent(wide, { type: "prompt", rid: "r", n: 400, tokens: Array.from({ length: 400 }, (_, j) => [j < 3 ? "<|im_start|>" : ` ${CJK[j % 4]}${j}`, j < 3 ? 0 : 2]) });
	for (let i = 0; i < 20; i++) onEvent(wide, { type: "token", rid: "r", i, id: i, text: " x", p: 0.9, entropy: 0, alts: [], n_layers: 8,
		attn: { layers: [3, 7], L: [3, 7].map(() => Array.from({ length: 10 }, (_, x) => [50 + x * 30, 0.3 / (x + 1)])), Lreads: [4, 4], top: [[50, 0.3]], reads: 4, spread: 6 } });
	const c = attnColumns(wide.reply, 19, ALL, 178, 46, "truecolor")!, lit = c.right.filter((l) => /^[● ] +\d+ /.test(plain(l)));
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
	assert.ok(text(attnColumns(live.reply, 1, { ...ALL, hover: `r:${PROMPT.length + 1}` }, 252, 59, "truecolor")!.right).some((l) => l.includes("┌─ reply #1 ")));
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
