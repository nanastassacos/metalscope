import assert from "node:assert/strict";
import { test } from "node:test";
import { TuiAltScreen, visibleWidth } from "@earendil-works/pi-tui";
import { Dock, jumpTo } from "../dock.ts";
import { COLOURS as RGB, dockTheme, lensSettle, offTop, wrapTokens } from "../draw.ts";
import { type MapPaint, mapCells, mapStarts, sessionMap } from "../board.ts";
import type { Session } from "../picker.ts";
import { type LookupAnswer, type Sweep, SWEEP_MS, engramCalls, keptLevel, keptShade, lookupMap, lookupRgb, lookupView, sweepAt } from "../lookup.ts";
import { type Live, type MapReply, type Reply, type TokenEvent, fillAttn, mapReply, onEvent } from "../state.ts";
import HELPED from "./fixtures/lookup-helped.json" with { type: "json" };

const toks = ["The", " cat", " sat", ".", " It", " purred", " softly", ".", "\n", "Then", " it", " slept", "!", " Done"].map((text) => ({ text }));
// sentence starts: 0 ("The"), 4 (" It"), 9 ("Then", after the newline token 8), 13 (" Done", after "!")

test("jumpTo: fixed steps clamp to the ends", () => {
	assert.equal(jumpTo(toks, 0, 1, "step", 10), 10);
	assert.equal(jumpTo(toks, 10, 1, "step", 10), 13);
	assert.equal(jumpTo(toks, 3, -1, "step", 10), 0);
	assert.equal(jumpTo([], 0, 1, "step"), 0);
});

test("jumpTo: sentences forward and back", () => {
	assert.equal(jumpTo(toks, 0, 1, "sentence"), 4);
	assert.equal(jumpTo(toks, 4, 1, "sentence"), 9);
	assert.equal(jumpTo(toks, 9, 1, "sentence"), 13);
	assert.equal(jumpTo(toks, 13, 1, "sentence"), 13);            // the last sentence: stays on the last token
	assert.equal(jumpTo(toks, 6, -1, "sentence"), 4);             // mid-sentence: to its start
	assert.equal(jumpTo(toks, 4, -1, "sentence"), 0);             // at a start: to the previous start
	assert.equal(jumpTo(toks, 13, -1, "sentence"), 9);
	assert.equal(jumpTo(toks, 0, -1, "sentence"), 0);
});

// A theme that marks colours; ANSI-shaped, so widths stay right.
const COLOURS: Record<string, number> = { success: 2, muted: 8, dim: 7, accent: 6, warning: 3, error: 1 };
const theme = {
	fg: (c: string, s: string) => `\x1b[38;5;${COLOURS[c] ?? 15}m${s}\x1b[39m`,
	bg: (_c: string, s: string) => `\x1b[48;5;236m${s}\x1b[49m`,
	bold: (s: string) => `\x1b[1m${s}\x1b[22m`,
};
const plain = (s: string) => s.replace(/\x1b\[[0-9;]*m/g, "");

// The token being chosen is " Paris" (id 42). The lens has it at L8, loses it at L12 and holds it from L16 on: settle L16.
const lens: [number, number, string][] = [[0, 7, " the"], [4, 9, " a"], [8, 42, " Paris"], [12, 13, " France"], [16, 42, " Paris"], [20, 42, " Paris"]];
const ev = (i: number, extra: Partial<TokenEvent> = {}): TokenEvent =>
	({ i, id: 42, text: " Paris", p: 0.8, entropy: 0.6, alts: [[" Lyon", 0.1]], n_layers: 24, ...extra });

test("lensSettle: the earliest layer from which every deeper read layer has the token", () => {
	assert.equal(lensSettle(lens, 42), 16);
	assert.equal(lensSettle(lens.map(([l, , s]) => [l, 42, s] as [number, number, string]), 42), 0);   // all agree: the first layer
	assert.equal(lensSettle([...lens, [24, 5, " Rome"]], 42), null);                                     // the last read layer differs
});

/** A dock on a fake TUI following a reply of `toks`. */
function dock(toks: TokenEvent[], done = false) {
	const live: Live = { base: "", clientId: "me", level: "on", connected: true, reply: { rid: "r", tokens: toks, done, prefill: 3 } };
	const host = { live, captions: false };
	return new Dock({ terminal: { rows: 40 }, requestRender() {} }, theme, host);
}

test("dock: top's header lists the known servers, the key while one answers, and a stopped one shown as stopped", () => {
	const d = dock([ev(0)]);
	const head = () => plain(d.render(104)[0]);
	assert.doesNotMatch(head(), /omlx/);
	(d["host"] as any).servers = () => [{ name: "omlx", up: false, here: true }, { name: "ds4", up: false, here: false }];
	d.invalidate();
	assert.match(head(), /metalscope  omlx · ds4  /);
	assert.doesNotMatch(head(), /ctrl\+n/);
	(d["host"] as any).servers = () => [{ name: "omlx", up: true, here: false }, { name: "ds4", up: false, here: true }];
	d["host"].live.reads = "http://127.0.0.1:8008";   // ds4 stopped: its saved replies read from oMLX (top.ts)
	d.invalidate();
	assert.match(head(), /omlx · ds4 ctrl\+n  ds4 stopped/);
	d["host"].live.reads = undefined;
	(d["host"] as any).servers = () => [{ name: "omlx", up: true, here: true }, { name: "ds4", up: true, here: false }];
	d.invalidate();
	assert.match(head(), /omlx · ds4 ctrl\+n/);
	(d["host"] as any).servers = () => [{ name: "omlx", up: true, here: true, busy: true }, { name: "ds4", up: true, here: false, busy: true }];
	d.invalidate();
	assert.match(head(), /omlx · ds4● ctrl\+n/);   // a reply running on the server not shown
});

test("dock: while the next request reads its prompt, the last reply stays drawn and the status says so", () => {
	const d = dock([ev(0, { text: "Purring" }), ev(1, { text: " cats" })], true);
	const live = d["host"].live;
	live.prev = live.reply;
	live.reply = { rid: "next", tokens: [], done: false, prefill: 812 };
	const text = d.render(104).map((l) => plain(l).replace(/^  /, "").trim()).join(" ");
	assert.match(text, /reading the prompt · 812 tok · the last reply below/);
	assert.match(text, /Purring cats/);
	assert.doesNotMatch(text, /Fills in as a traced reply streams/);
});

test("dock: an empty dock says what fills it and the keys that need no reply", () => {
	const d = dock([]);
	d["host"].live.reply = undefined;
	d["host"].live.level = "off";   // tracing on, the idle scene instead (test/idle.test.ts)
	const empty = d.render(60).map((l) => plain(l).replace(/^  /, "").trimEnd()).join(" ");
	assert.match(empty, /Fills in as a traced reply streams/);
	assert.equal(plain(d.render(60).at(-1)!).replace(/^  /, "").trimEnd(), "m mini");
});

test("wrapTokens: a token wider than the strip wraps whole, nothing of it lost at a break (ASCII and wide characters)", () => {
	const text = "abcdefghijklmnopqrstuvwxyz0123456789";
	const { lines } = wrapTokens(theme, [{ text, p: 0.95 }], 10);
	assert.equal(lines.map(plain).join(""), text);
	assert.ok(lines.every((l) => visibleWidth(l) <= 10));
	const wide = wrapTokens(theme, [{ text: "ab", p: 0.95 }, { text: "一二三四五六七八九十", p: 0.95 }], 6).lines;
	assert.equal(wide.map(plain).join(""), "ab一二三四五六七八九十");
	assert.ok(wide.every((l) => visibleWidth(l) <= 6));
});

test("offTop: under half chosen while another token had over half", () => {
	assert.equal(offTop(0.068, [[" far", 0.83]]), true);
	assert.equal(offTop(0.4, [[" a", 0.35]]), false);                           // hesitant: nothing had half
	assert.equal(offTop(0.6, [[" x", 0.4]]), false);                            // not unsure at all
	assert.equal(offTop(null, []), false);
});

test("dock colours: its own palette whatever the theme given, 256 colours where the terminal has no more", () => {
	const purple = { ...theme, getColorMode: () => "truecolor" };
	const lines = dock([ev(0, { lens })], true).render(60);
	assert.ok(lines.every((l) => l.startsWith("\x1b[48;2;11;13;16m\x1b[38;2;215;219;226m")), "background and text colour");
	assert.ok(lines.every((l) => !l.includes("\x1b[48;5;236m")), "not a message background");
	assert.equal(dockTheme(purple).fg("success", "x"), "\x1b[38;2;127;201;143mx\x1b[39m");
	assert.equal(dockTheme(purple).fg("lens", "x"), "\x1b[38;2;183;156;242mx\x1b[39m");
	const t256 = dockTheme({ getColorMode: () => "256color" });
	assert.match(t256.fg("accent", "x"), /^\x1b\[38;5;\d+mx\x1b\[39m$/);
	assert.match(t256.bg("customMessageBg", "x"), /^\x1b\[48;5;\d+mx\x1b\[49m$/);
});

test("dock margin: two plain columns, no edge saying who has the keyboard (top has it always)", () => {
	const out = dock([ev(0, { lens })], true).render(104);
	assert.ok(out.every((l) => plain(l).startsWith("  ") && !/[▌▐]/.test(plain(l).slice(0, 2))), "a blank margin");
});

/** top's dock: every client's replies, no session of its own; `calls` what it asked of top. `extra`: more of the host
 * (steering: the Steer page). */
function topDock(toks: TokenEvent[], extra: Record<string, unknown> = {}) {
	const live: Live = { base: "", clientId: "", level: "on", connected: true, reply: { rid: "r", tokens: toks, done: true, prefill: 3, traceId: "T" } };
	const calls: string[] = [];
	const host: any = { live, captions: false,
		servers: () => [{ name: "omlx", up: true, here: true }, { name: "ds4", up: true, here: false }],
		attnShown: (on: boolean) => calls.push(`attn ${on}`), fillAttn: () => calls.push("fill"), ...extra };
	const d = new Dock({ terminal: { rows: 40 }, requestRender() {} }, theme, host);
	return { d, host, live, calls };
}
const STRAY_WORDS = /ctrl\+\\|\/scope help|no steering|steer page|\b6 steer|\b6 panel|1-4 6/;

test("top: esc and q follow the newest again, ctrl+\\ does nothing; no 6 Steer page where the host does not steer; no words for stepping in or a slash help, on the board, its ? explain and the mini dock", () => {
	const { d, calls } = topDock([ev(0), ev(1), ev(2)]);
	const all = () => d.render(140).map(plain).join("\n");
	assert.doesNotMatch(all(), STRAY_WORDS);
	d.handleInput("\x1b[D");
	for (const k of ["\x1b", "q", "\x1c", "6"]) {
		d.handleInput(k);
		assert.doesNotMatch(all(), STRAY_WORDS, `after ${JSON.stringify(k)}`);
	}
	assert.ok(!d.steerPage);
	assert.equal(d.sel, -1);   // esc: following the newest again
	assert.deepEqual(calls, []);
	d.handleInput("?");
	assert.doesNotMatch(all(), STRAY_WORDS, "? explain");
	d.handleInput("m");
	assert.doesNotMatch(all(), STRAY_WORDS, "the mini dock");
	d.handleInput("\x1c");
	assert.deepEqual(calls, []);
	// No reply yet: the key line says what works.
	const { d: e, live } = topDock([]);
	live.reply = undefined;
	assert.doesNotMatch(e.render(140).map(plain).join("\n"), STRAY_WORDS);
	// top's host steers: 6 opens the Steer page, still no words for stepping in or a slash help.
	const { d: s } = topDock([ev(0)], { steerModel: () => "M", steering: async () => ({ model: "M", concepts: [] }), steer: async () => [] });
	s.handleInput("6");
	assert.ok(s.steerPage);
	assert.doesNotMatch(s.render(140).map(plain).join("\n"), /ctrl\+\\|\/scope help|no steering/);
});

test("top: the header's trace mode is the server's; a reply cut off says so", () => {
	const { d, live } = topDock([ev(0)]);
	live.level = "off";
	live.reply = undefined;
	assert.match(plain(d.render(140)[0]), /tracing off · waiting for a reply/);
	live.level = "on";
	live.reply = { rid: "r", tokens: [ev(0)], done: true, unfinished: true, prefill: 0 };
	d.invalidate();
	assert.match(plain(d.render(140)[0]), /cut off · 1 tok/);
});

test("top: ctrl+n's serverChanged clears what was set on the last server; v asks top for attention while shown, and a reply's saved attention once", () => {
	const { d, host, live, calls } = topDock([ev(0), ev(1)]);
	d.handleInput("v");
	d.render(140);
	d.render(140);
	assert.deepEqual(calls, ["attn true", "fill"]);   // done, saved, no prompt here: asked of its trace, once
	live.reply!.attnFrom = "loading";
	d.invalidate();
	assert.ok(d.render(140).map(plain).some((l) => l.includes("reading its attention from the saved reply")));
	d.attn.hover = "s:3:t";
	d.attn.layer = 2;
	host.expertLayer = 5;
	d.handleInput("\x1b[D");
	d.serverChanged();
	assert.equal(d.attn.hover, undefined);
	assert.equal(host.expertLayer, undefined);
	assert.equal(d.sel, -1);
	d.handleInput("v");
	assert.deepEqual(calls.slice(2), ["attn false"]);
});

// A reply streamed with attention asked for from token `from` on (the prompt comes then: 0, from the start), saved.
const ATTN = { layers: [3], L: [[[0, 0.5], [1, 0.3]]], Lreads: [4], top: [[0, 0.4]], reads: 4, spread: 6 };
function attnReply(live: Live, from: number, n = 4) {
	live.reply = undefined;
	onEvent(live, { type: "start", rid: "r", model: "m" });
	for (let i = 0; i < n; i++) {
		if (i === from) onEvent(live, { type: "prompt", rid: "r", n: 2, tokens: [["<|im_start|>", 0], [" Hi", 2]] });
		onEvent(live, { type: "token", rid: "r", ...ev(i), ...(i >= from ? { attn: ATTN } : {}) });
	}
	onEvent(live, { type: "end", rid: "r", n_tokens: n, trace_id: "T" });
	return live.reply!;
}

test("top: the attention screen opened mid-reply: once done, the tokens before read from its saved trace, once; one streamed whole: none", () => {
	const { d, live, calls } = topDock([]);
	live.attn = true;
	const r = attnReply(live, 2);
	assert.ok(r.prompt && r.attnLate && !r.tokens[0].attn);
	d.handleInput("v");
	d.render(140);
	d.render(140);
	assert.deepEqual(calls, ["attn true", "fill"]);
	r.attnFrom = "loading";
	d.invalidate();
	const head = plain(d.render(140)[0]);
	assert.match(head, /reading its attention from the saved reply/, "drawn with what it has, the note in the head");
	// The saved events fill the gaps (a new array: the screen reads it again), the streamed kept.
	const was = r.tokens, kept = r.tokens[2].attn;
	assert.ok(fillAttn(r, [0, 1, 2].map((i) => ({ type: "token", i, attn: ATTN }))));
	assert.ok(r.tokens !== was && r.tokens.every((t) => t.attn) && r.tokens[2].attn === kept);
	// Streamed whole: nothing asked.
	const b = topDock([]);
	b.live.attn = true;
	assert.ok(!attnReply(b.live, 0).attnLate);
	b.d.handleInput("v");
	b.d.render(140);
	assert.deepEqual(b.calls, ["attn true"]);
});

test("top: g asks the server shown as top's own client, its stop to the same server; only that client's progress is kept", async () => {
	const sent: [string, string, unknown][] = [], server = { name: "omlx", base: "http://a", status: { caps: ["lookup"] } as any };
	const json = async (base: string, path: string, _ms?: unknown, body?: unknown): Promise<any> => {
		sent.push([base, path, body]);
		return (body as any)?.stop ? { stopping: true } : new Promise(() => {});   // the readings under way
	};
	const calls = engramCalls(() => server, "top-me", json);
	const { d, live } = topDock([ev(0), ev(1)], calls);
	assert.deepEqual(calls.caps!(), ["lookup"]);
	d.handleInput("g");
	await new Promise((r) => setTimeout(r, 0));
	const [base, path, body] = sent[0] as [string, string, any];
	assert.deepEqual([base, path, body.trace, body.client, body.session], ["http://a", "/api/lookup", "T", "top-me", true]);
	// Another client's progress dropped; its own kept.
	live.asker = "top-me";
	onEvent(live, { type: "lookup", client: "pi-1", ask: body.ask, reading: 0, done: 0.5, next: 0.6, elapsed: 1, expect: 2 });
	assert.equal(live.lookup, undefined);
	onEvent(live, { type: "lookup", client: "top-me", ask: body.ask, reading: 0, done: 0.5, next: 0.6, elapsed: 1, expect: 2 });
	assert.equal((live as Live).lookup?.done, 0.5);
	// Moved to another server, g stops it where it was asked.
	server.base = "http://b";
	d.handleInput("g");
	await new Promise((r) => setTimeout(r, 0));
	assert.deepEqual(sent[1], ["http://a", "/api/lookup", { trace: "T", ask: body.ask, stop: true }]);
	// Caps asked for now where the last known lack it (the status kept).
	server.status = {};
	const fresh = engramCalls(() => server, "top-me", async () => ({ caps: ["lookup", "edit_at"] }));
	assert.deepEqual(await fresh.freshCaps!(), ["lookup", "edit_at"]);
	assert.deepEqual(server.status.caps, ["lookup", "edit_at"]);
});

test("top: g on a stopped server: its readings kept asked of the server its replies are read from, never measured; a refusal says it is not running; its caps its own", async () => {
	const ds4: any = { name: "ds4", base: "http://127.0.0.1:8009", status: { caps: ["lookup"] } };
	const sent: [string, string, any][] = [];
	let kept = false;
	const json = async (base: string, path: string, _ms: any, body?: any) => (sent.push([base, path, body]),
		path === "/api/status" ? { caps: [] } : kept ? { trace: "T", ids: [] } : { error: "the engram inspection is not under way: ask again" });
	const e = engramCalls(() => ds4, "top-me", json, { base: () => "http://127.0.0.1:8008", stopped: () => "ds4" });
	assert.deepEqual([e.caps!(), await e.freshCaps!()], [["lookup"], ["lookup"]]);
	await assert.rejects(e.lookup!("T", "a1"), /^Error: ds4 is not running$/);
	kept = true;
	assert.deepEqual(await e.lookup!("T", "a2"), { trace: "T", ids: [] });
	assert.deepEqual(sent.map(([b, p, x]) => [b, p, x.again]), [["http://127.0.0.1:8008", "/api/lookup", true], ["http://127.0.0.1:8008", "/api/lookup", true]]);
	// Up: its own status asked and kept on it.
	const up = engramCalls(() => ds4, "top-me", json, { base: () => ds4.base, stopped: () => undefined });
	assert.deepEqual(await up.freshCaps!(), []);
	assert.deepEqual(ds4.status, { caps: [] });
});

test("top: the tokens the engram helped, one rule with Python's (fixtures/lookup-helped.json, tests/test_lookup.py): the shown reply's count and a kept reply's alike, a gain of exactly 0.1 included", () => {
	const a = HELPED.answer as LookupAnswer, n = a.ids.length + 1;   // the reply's last token is not fed
	const shown: Reply = { rid: "r", done: true, prefill: 0, traceId: a.trace, tokens: Array.from({ length: n }, (_, i) => ({ ...ev(i), id: a.ids[i] ?? 0 })) };
	assert.equal(lookupView(shown, a).helped, HELPED.helped);
	// The same rows as a kept reply of the session's answer (whole: conversation token x + 1 at row x).
	const whole = { from: 1, lp_on: [0, ...a.lp_on], lp_off: [0, ...a.lp_off] };
	const m = mapReply({ rid: "k", traceId: "K", tokens: Array.from({ length: n }, (_, i) => ({ i, text: "x", p: 0.9 })) });
	assert.equal(keptLevel({ ...a, whole, replies: [{ trace: "K", start: 2, n: a.ids.length }] }, m).helped, HELPED.helped);
});

test("top: g's session answer paints every MAP reply of the conversation from whole, by each token's reply index; another's dimmer than quiet; the sweep crosses them all", () => {
	// whole's row x: conversation token x + 1. Reply A's fed tokens at 2-4 (rows 1-3: helped 1.5 nats, 0, 0.2), edit E's
	// own at 5 (its joined ones before it), the shown one's at 7-8 (row 5: an edit's joined token, helped 1.8).
	const on = [0, -0.1, -1, -0.3, 0, -0.2, -0.1, -2], off = [0, -1.6, -1, -0.5, 0, -2, -1.6, -2];
	const answer: LookupAnswer = { trace: "T", prompt_tokens: 7, ngram: 3, ids: [7, 8], lp_on: on.slice(6), lp_off: off.slice(6),
		top_ids_on: [[7], [8]], top_lp_on: [[-0.1], [-2]], top_ids_off: [[7], [8]], top_lp_off: [[-1.6], [-2]], vocab: {},
		whole: { from: 1, lp_on: on, lp_off: off }, replies: [{ trace: "A", start: 2, n: 3 }, { trace: "E", start: 5, n: 1 }] };
	const kept = (rid: string, trace: string, is: number[], from?: number) => mapReply({ rid, traceId: trace, from, tokens: is.map((i) => ({ i, text: "x", p: 0.95 })) });
	// A: its reply token 1 never streamed (a special one: Qwen's </think>); E: an edit's reply, its own from 2; B: another conversation's.
	const a = kept("a", "A", [0, 2, 3]), e = kept("e", "E", [0, 1, 2, 3], 2), b = kept("b", "B", [0, 1]);
	assert.deepEqual([a.trace, a.jumps, e.jumps], ["A", [1, 2], undefined]);
	const shown: Reply = { rid: "r", done: true, prefill: 0, traceId: "T", tokens: [7, 8, 9].map((id, i) => ({ ...ev(i), id })) };
	const v = lookupView(shown, answer);
	assert.deepEqual([...v.level], [3, 0, 0]);
	const quiet = lookupRgb(undefined, 0), sa = keptShade(answer, a, 0), se = keptShade(answer, e, 0), sb = keptShade(answer, b, 0);
	assert.deepEqual([0, 1, 2].map(sa), [lookupRgb(v, 0), sa(1), quiet]);   // A's token 1 is reply token 2; its last, not fed: quiet
	assert.notDeepEqual(sa(1), quiet);
	assert.deepEqual([0, 1, 2, 3].map(se), [quiet, sa(1), quiet, quiet]);   // E's joined token 1 by whole too
	assert.deepEqual([keptLevel(answer, a).helped, keptLevel(answer, e).helped, keptLevel(answer, b).helped], [2, 1, 0]);
	assert.notDeepEqual(sb(0), quiet);   // outside the reading: dimmer, not its own colours
	assert.deepEqual(sb(1), sb(0));
	assert.deepEqual(keptShade({ ...answer, whole: undefined }, a, 0)(0), sb(0));
	// An edit's reply shown: its joined token by whole (no row of its own), its own by the answer.
	const edited = lookupView({ ...shown, from: 1, tokens: [5, 7, 8].map((id, i) => ({ ...ev(i), id })) }, answer);
	assert.deepEqual([[...edited.level], [...edited.at], edited.helped], [[3, 3, 0], [-1, 0, 1], 2]);
	// No answer yet: quiet, the sweep's band where its head is, counted on from the shown reply's tokens (`shift`).
	const sw: Sweep = { pass: 0, at: 10 };
	assert.deepEqual([keptShade(undefined, b, 0, sw)(1), keptShade(undefined, b, 9, sw)(1)], [quiet, lookupRgb(undefined, 10, sw)]);
	// Closing: behind its head each reply's own colours.
	assert.equal(keptShade(answer, a, 0, { pass: 1, at: -5, close: true })(0), undefined);
	// Drawn: every kept reply's cells change with the paint.
	const th = dockTheme(theme), map = (m: MapReply[], p?: MapPaint, w = 8) => sessionMap(th, m, shown, -1, w, 6, 0, p);
	const paint = lookupMap(v, -1), draw = (m: MapReply[], p?: MapPaint) => map(m, p).lines.join("\n");
	assert.notEqual(draw([a], paint), draw([a], { ...paint, kept: undefined }));
	assert.notEqual(draw([b], paint), draw([b], { ...paint, kept: undefined }));
	// The sweep's span: every reply's tokens in view, from the shown reply's token 0 along MAP (a 3, e 4, b 2 before it).
	assert.deepEqual(map([a, e, b], paint).swept, [-9, 3]);
	// The dock's: the count of every reply painted in MAP's title; the head half way across all of MAP (in b).
	const { d, host } = topDock(shown.tokens, { now: () => 325 });
	host.lookupOn = "T";
	host.looked = new Map([["T", { answer }]]);
	const g = (d as any).engram;
	assert.equal(g.mapPaint(host.live.reply, -1, [a, e, b]).count, "4 helped");
	assert.match(plain(map([a, e, b], g.mapPaint(host.live.reply, -1, [a, e, b]), 60).lines[0]), /4 helped/);
	g.sweep = { trace: "T", t0: 0 };
	(d as any).mapShown = ["r", 0, 3, [-9, 3]];
	assert.deepEqual(g.sweepNow(host.live.reply), { pass: 0, at: -2 });
});

test("top: g's sweep runs until the answer comes, however long, then once more with it", () => {
	for (const t of [0, 2600, 26_000]) assert.notEqual(typeof sweepAt(t), "string");
	assert.deepEqual(sweepAt(26_000 + SWEEP_MS + 50, 26_000), { pass: 1, frac: 50 / SWEEP_MS });   // 26 s: one pass without, then the last
	assert.equal(sweepAt(26_000 + 2 * SWEEP_MS, 26_000), "done");
});

test("top: EXPERTS' scope, the session where none is picked; a reply of no conversation has none: its own, and a steps reply · all", () => {
	const { d, host, live } = topDock([ev(0, { experts: Uint16Array.from([1, 2]), expert_w: Uint8Array.from([100, 50]), expert_k: 2 }), ev(1, { experts: Uint16Array.from([1, 2]), expert_w: Uint8Array.from([100, 50]), expert_k: 2 })]);
	const x = d["experts"], r = live.reply!;
	assert.deepEqual([x.scope(r), x.nextScope(r)], ["reply", "all"]);
	host.expertScope = "all";
	assert.deepEqual([x.scope(r), x.nextScope(r)], ["all", "reply"]);
	r.conversation = "c";
	host.expertScope = undefined;
	assert.deepEqual([x.scope(r), x.nextScope(r)], ["session", "all"]);
	host.expertScope = "reply";
	assert.equal(x.nextScope(r), "session");
	assert.doesNotMatch(d.render(140).map(plain).join("\n"), /this client/);
});

test("top: the page keys reach the dock under pi-tui's alt screen (capturesViewportInput)", () => {
	let input = (_: string) => {};
	const term: any = { columns: 140, rows: 40, out: "", start(i: (s: string) => void) { input = i; }, stop() {}, drainInput: async () => {}, write() {},
		kittyProtocolActive: false, moveBy() {}, hideCursor() {}, showCursor() {}, clearLine() {}, clearFromCursor() {}, clearScreen() {}, setTitle() {}, setProgress() {}, setProgramStatus() {} };
	const tui = new TuiAltScreen(term), live: Live = { base: "", clientId: "", level: "on", connected: true, reply: { rid: "r", tokens: Array.from({ length: 60 }, (_, i) => ev(i)), done: true, prefill: 0 } };
	const d = new Dock(tui, theme, { live, captions: false } as any);
	d.capturesViewportInput = true;
	tui.addChild(d as any);
	tui.setFocus(d as any);
	tui.start();
	input("\x1b[5~");   // page up: 25 tokens back
	assert.equal(d.sel, 34);
	input("\x1b[6~");
	assert.equal(d.sel, 59);
	tui.stop();
});

test("top: MAP full size draws the shown reply's session alone, a rule row over each turn's first reply, the turns counted; its earlier replies asked for", () => {
	const runs = [1, 1, 2].map((turn) => ({ n: 3, p: () => 0.9, think: -1, turn }));
	assert.deepEqual(mapStarts(runs, 8), { starts: [0, 8, 24], marks: [], rules: [16], end: 27 });
	assert.deepEqual(mapCells(runs, 8, 0, 32).slice(16, 24), Array(8).fill(RGB.faint));
	const kept = (rid: string, conversation: string, turn: number) => mapReply({ rid, client: "pi-1", conversation, turn, tokens: [0, 1, 2].map((i) => ({ i, text: "x", p: 0.9 })) });
	const asked: string[] = [];
	const { d, live } = topDock([ev(0)], { fillSession: (r: Reply) => asked.push(r.rid) });
	Object.assign(live.reply!, { client: "pi-1", conversation: "x", turn: 2 });
	live.map = [kept("a", "x", 1), kept("o", "other", 1), kept("b", "x", 1)];
	d.handleInput("2");   // MAP full size
	const s = d.render(140).map(plain).join("\n");
	assert.match(s, /3 replies · 2 turns · 7 tok/);
	assert.deepEqual(asked, ["r"]);
});

test("top: s opens the session picker (the attention screen, MAP on the board), live first; enter shows one, f the stream again", async () => {
	const S = (id: string, live: boolean, trace: string | null = "T-" + id) =>
		({ id, client: "pi-1", title: `chat ${id}`, first: 1e9, last: 1e9 + 60, turns: 2, replies: 3, written: 1200, context: 4000, model: "Qwen4-35B-A3B-oQ8e-mtp", live, trace });
	const picks: (string | undefined)[] = [];
	let fail = false;
	const tick = () => new Promise((r) => setImmediate(r));
	const { d, host, live } = topDock([ev(0), ev(1)], {
		sessions: async () => [S("old", false), S("gone", false, null), S("now", true)],
		pick: async (s?: Session) => {
			if (fail) throw new Error("that session's reply could not be read");
			picks.push(s?.id);
			live.pinned = s ? { rid: "p", tokens: [ev(0)], done: true, prefill: 0, client: "pi-1", conversation: s.id } : undefined;
			d.serverChanged();
		},
	});
	Object.assign(live.reply!, { client: "pi-1", conversation: "now" });
	const screen = () => d.render(200).map(plain);
	const widths = () => d.render(200).map((l) => visibleWidth(l));
	const was = widths();
	d.handleInput("s");   // the board, LENS in focus: the lens's s
	assert.equal(d.picker, undefined);
	d.handleInput("v");
	assert.match(screen().at(-1)!, /o sessions/);
	d.handleInput("s");
	await tick();
	const s = screen().join("\n");
	assert.match(s, /SESSIONS 2 on this server/);
	assert.ok(s.indexOf("chat now") < s.indexOf("chat old"), "live first");
	assert.doesNotMatch(s, /chat gone/);   // none it can open
	assert.match(s, /chat now.*◂ shown/);
	assert.match(s, /Qwen4-35B-A3B /);
	assert.deepEqual(widths(), was, "over the screen, its widths kept");
	d.handleInput("\x1b[B");
	d.handleInput("\r");
	await tick();
	assert.deepEqual(picks, ["old"]);
	assert.equal(d.picker, undefined);
	assert.match(screen()[0], /saved session/);
	assert.match(screen().at(-1)!, /f live/);
	d.handleInput("f");
	await tick();
	assert.deepEqual(picks, ["old", undefined]);
	assert.equal(live.pinned, undefined);
	// The board: s on MAP; esc closes; a pick that fails says why in the picker.
	d.handleInput("v");
	host.panel = "MAP";
	d.handleInput("s");
	await tick();
	fail = true;
	d.handleInput("\r");
	await tick();
	assert.match(screen().join("\n"), /could not be read/);
	d.handleInput("\x1b");
	assert.equal(d.picker, undefined);
	// o: from any page, LENS too (where s is the lens's own); o closes it.
	host.panel = "LENS";
	d.handleInput("o");
	await tick();
	assert.ok(d.picker);
	d.handleInput("o");
	assert.equal(d.picker, undefined);
});
