import assert from "node:assert/strict";
import { test } from "node:test";
import { TuiAltScreen } from "@earendil-works/pi-tui";
import { Dock, jumpTo } from "../dock.ts";
import { dockTheme, lensSettle, offTop } from "../draw.ts";
import type { Live, TokenEvent } from "../state.ts";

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
	const host = { live, captions: false, close() {}, unfocus() {} };
	return new Dock({ terminal: { rows: 40 }, requestRender() {} }, theme, host);
}

test("dock: top's header lists the known servers, and the key while another answers", () => {
	const d = dock([ev(0)]);
	const head = () => plain(d.render(104)[0]);
	assert.doesNotMatch(head(), /omlx/);
	(d["host"] as any).servers = () => [{ name: "omlx", up: true, here: true }, { name: "ds4", up: false, here: false }];
	d.invalidate();
	assert.match(head(), /metalscope  omlx · ds4  /);
	assert.doesNotMatch(head(), /ctrl\+n/);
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

test("dock: an empty dock says what fills it and how to step in", () => {
	const d = dock([]);
	d["host"].live.reply = undefined;
	d["host"].live.level = "off";   // tracing on, the idle scene instead (test/idle.test.ts)
	const empty = d.render(60).map((l) => plain(l).replace(/^  /, "").trimEnd()).join(" ");
	assert.match(empty, /Fills in as a traced reply streams/);
	assert.match(empty, /ctrl\+\\ steps in: 6 steer · \/scope help dock/);
	d.stepIn(-1);                                                                    // stepped in: the keys that need no reply
	assert.equal(plain(d.render(60).at(-1)!).replace(/^  /, "").trimEnd(), "6 steer · m mini · esc back");
});

test("offTop: under half chosen while another token had over half", () => {
	assert.equal(offTop(0.068, [[" far", 0.83]]), true);
	assert.equal(offTop(0.4, [[" a", 0.35]]), false);                           // hesitant: nothing had half
	assert.equal(offTop(0.6, [[" x", 0.4]]), false);                            // not unsure at all
	assert.equal(offTop(null, []), false);
});

test("dock colours: its own palette whatever Pi's theme, 256 colours where the terminal has no more", () => {
	const purple = { ...theme, getColorMode: () => "truecolor" };
	const lines = dock([ev(0, { lens })], true).render(60);
	assert.ok(lines.every((l) => l.startsWith("\x1b[48;2;11;13;16m\x1b[38;2;215;219;226m")), "background and text colour");
	assert.ok(lines.every((l) => !l.includes("\x1b[48;5;236m")), "not Pi's message background");
	assert.equal(dockTheme(purple).fg("success", "x"), "\x1b[38;2;127;201;143mx\x1b[39m");
	assert.equal(dockTheme(purple).fg("lens", "x"), "\x1b[38;2;183;156;242mx\x1b[39m");
	const t256 = dockTheme({ getColorMode: () => "256color" });
	assert.match(t256.fg("accent", "x"), /^\x1b\[38;5;\d+mx\x1b\[39m$/);
	assert.match(t256.bg("customMessageBg", "x"), /^\x1b\[48;5;\d+mx\x1b\[49m$/);
});

test("dock margin: two plain columns, no edge saying who has the keyboard (top has it always)", () => {
	const d = dock([ev(0, { lens })], true), out = d.render(104);
	d.stepIn(-1);
	const inn = d.render(104);
	for (const ls of [out, inn]) assert.ok(ls.every((l) => plain(l).startsWith("  ") && !/[▌▐]/.test(plain(l).slice(0, 2))), "a blank margin");
	assert.deepEqual(inn.map((l) => plain(l).length), out.map((l) => plain(l).length), "the same widths");
});

/** top's dock (host.alone): every client's replies, no session of its own; `calls` what it asked of top. */
function topDock(toks: TokenEvent[], extra: Record<string, unknown> = {}) {
	const live: Live = { base: "", clientId: "", level: "on", connected: true, reply: { rid: "r", tokens: toks, done: true, prefill: 3, traceId: "T" } };
	const calls: string[] = [];
	const host: any = { live, captions: false, close: () => calls.push("close"), unfocus: () => calls.push("unfocus"), alone: true,
		servers: () => [{ name: "omlx", up: true, here: true }, { name: "ds4", up: true, here: false }],
		attnShown: (on: boolean) => calls.push(`attn ${on}`), fillAttn: () => calls.push("fill"), ...extra };
	const d = new Dock({ terminal: { rows: 40 }, requestRender() {} }, theme, host);
	d.stepIn(-1);
	return { d, host, live, calls };
}
const PI_WORDS = /ctrl\+\\|\/scope help|no steering|steer page|\b6 steer|\b6 panel|1-4 6/;

test("top: esc and q never step out, ctrl+\\ does nothing; no 6 Steer page; none of Pi's words, on the board, its ? keys and the mini dock", () => {
	const { d, calls } = topDock([ev(0), ev(1), ev(2)]);
	const all = () => d.render(140).map(plain).join("\n");
	assert.doesNotMatch(all(), PI_WORDS);
	d.handleInput("\x1b[D");
	for (const k of ["\x1b", "q", "\x1c", "6"]) {
		d.handleInput(k);
		assert.doesNotMatch(all(), PI_WORDS, `after ${JSON.stringify(k)}`);
		assert.ok(d.stepped, `still stepped in after ${JSON.stringify(k)}`);
	}
	assert.ok(!d.steerPage);
	assert.equal(d.sel, -1);   // esc: following the newest again
	assert.deepEqual(calls, []);
	d.handleInput("?");
	assert.doesNotMatch(all(), PI_WORDS, "? keys");
	d.handleInput("m");
	assert.doesNotMatch(all(), PI_WORDS, "the mini dock");
	d.handleInput("\x1c");
	assert.deepEqual(calls, []);
	// No reply yet: the key line says what works.
	const { d: e, live } = topDock([]);
	live.reply = undefined;
	assert.doesNotMatch(e.render(140).map(plain).join("\n"), PI_WORDS);
});

test("top: the header's trace mode is the server's; a reply cut off says so", () => {
	const { d, live } = topDock([ev(0)]);
	live.level = "off";
	live.reply = undefined;
	assert.match(plain(d.render(140)[0]), /off · waiting for a reply/);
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

test("top: EXPERTS' this session is the reply's client's; a reply without one has one source: no this session, no a", () => {
	const { d, host, live } = topDock([ev(0, { experts: Uint16Array.from([1, 2]), expert_w: Uint8Array.from([100, 50]), expert_k: 2 }), ev(1, { experts: Uint16Array.from([1, 2]), expert_w: Uint8Array.from([100, 50]), expert_k: 2 })]);
	const x = d["experts"], r = live.reply!;
	assert.ok(x.oneSource(r));
	host.expertSource = "session";
	assert.equal(x.source(r), "all");
	assert.doesNotMatch(d.render(140).map(plain).join("\n"), /this session/);
	r.client = "pi-a";
	assert.ok(!x.oneSource(r));
	assert.equal(x.source(r), "session");
});

test("top: the page keys reach the dock under pi-tui's alt screen (capturesViewportInput)", () => {
	let input = (_: string) => {};
	const term: any = { columns: 140, rows: 40, out: "", start(i: (s: string) => void) { input = i; }, stop() {}, drainInput: async () => {}, write() {},
		kittyProtocolActive: false, moveBy() {}, hideCursor() {}, showCursor() {}, clearLine() {}, clearFromCursor() {}, clearScreen() {}, setTitle() {}, setProgress() {}, setProgramStatus() {} };
	const tui = new TuiAltScreen(term), live: Live = { base: "", clientId: "", level: "on", connected: true, reply: { rid: "r", tokens: Array.from({ length: 60 }, (_, i) => ev(i)), done: true, prefill: 0 } };
	const d = new Dock(tui, theme, { live, captions: false, close() {}, unfocus() {}, alone: true } as any);
	d.capturesViewportInput = true;
	tui.addChild(d as any);
	tui.setFocus(d as any);
	d.stepIn(-1);
	tui.start();
	input("\x1b[5~");   // page up: 25 tokens back
	assert.equal(d.sel, 34);
	input("\x1b[6~");
	assert.equal(d.sel, 59);
	tui.stop();
});
