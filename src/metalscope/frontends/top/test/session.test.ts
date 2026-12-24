import assert from "node:assert/strict";
import { test } from "node:test";
import { visibleWidth } from "@earendil-works/pi-tui";
import { type AttnState, attnColumns, attnDoc } from "../attention.ts";
import { Dock } from "../dock.ts";
import { type Live, type Reply, ATTN_ROWS_MAX, ROW_BLOCK, onEvent, openIn, placedAt, promptRow, rowAsks, shownReply, takeRows } from "../state.ts";

// The attention screen's left half, SESSION (session.ts): a Qwen-shaped conversation (a system prompt, a call and its
// long markdown result, an earlier reply, a second turn) and a reply that thinks then answers (its </think> not sent).

const plain = (s: string) => s.replace(/\x1b\[[0-9;]*m/g, "");
/** SESSION's title among a screen's lines (under the attention screen's band). */
const sessionTitle = (L: string[]) => L.find((l) => l.includes(" SESSION ")) ?? "";
const ALL: AttnState = { layer: -1, win: 0, sinks: false };
const ACCENT_FG = "\x1b[38;2;240;162;58m", PINK_BG = "\x1b[48;2;255;105;180m";
const T = (s: string, k: number) => [s, k] as [string, number];
const head = (role: string) => [T("<|im_start|>", 0), T(role, 0), T("\n", 0)];
const end = [T("<|im_end|>", 0), T("\n", 0)];
const range = (n: number) => Array.from({ length: n }, (_, i) => i);
const words = (s: string, k: number) => s.split(/(?<=[ \n])/).filter(Boolean).map((w) => T(w, k));
const PAPER = "# Pancakes\nThey need **flour** and *milk* today.\n- eggs first\n1. whisk well\n| item | grams |\n|---|---|\n| flour | 200 |\n```\nmix()\n```\n" +
	Array.from({ length: 60 }, (_, i) => `step${i} `).join("") + "\n";
const PROMPT = [
	...head("system"), ...words("You are a helpful cook.\n", 1), ...end,
	...head("user"), ...words("Read the recipe", 2), ...end,
	...head("assistant"), T("<think>", 0), T("</think>", 0), T("<tool_call>", 0), ...words("\n<function=read>\n<parameter=path>\n/Users/someone/recipe.md\n</parameter>\n</function>\n", 3), T("</tool_call>", 0), ...end,
	...head("tool"), ...words(PAPER, 3), ...end,
	...head("assistant"), T("<think>", 0), ...words(" the recipe is read", 4), T("</think>", 0), ...words(" Found it.", 4), ...end,
	...head("user"), ...words("What goes in?", 2), ...end,
	...head("assistant"), T("<think>", 0), T("\n", 0),
];
const at = (s: string) => PROMPT.findIndex(([t]) => t === s);
/** The reply: thinking, its </think> not sent (a gap in i), then the answer; each token reads the flour and the question. */
const REPLY = ["Flour", " and", " milk.", "\n", "", "## Answer\n", "**Flour**", " and", " milk", "."];
function session(): Live {
	const live: Live = { base: "http://h", clientId: "", level: "on", connected: true, attn: true };
	onEvent(live, { type: "start", rid: "r", model: "m" });
	onEvent(live, { type: "prompt", rid: "r", n: PROMPT.length, tokens: PROMPT });
	const flour = PROMPT.findIndex(([t], j) => t === "**flour** " || (t.startsWith("**flour") && j > 0)), q = at("What ");
	REPLY.forEach((text, i) => text && onEvent(live, { type: "token", rid: "r", i, id: i, text, p: 0.9, entropy: 0, alts: [], n_layers: 8,
		attn: { layers: [3, 7], L: [[[flour, 0.5], [q, 0.2]], [[flour, 0.4]]], Lreads: [4, 4], top: [[flour, 0.5], [q, 0.3]], reads: 4, spread: 6 } }));
	return live;
}
const left = (r: Live["reply"], cur: number, S: AttnState) => attnColumns(r, cur, S, 252, 59, "truecolor")!;

test("session: the conversation as the harness shows it: turns, ❯, a call, a long result and the system folded, every reply's thinking open", () => {
	const r = session().reply!, c = left(r, 9, { ...ALL }), L = c.left!.map(plain).map((l) => l.trimEnd());
	for (const l of c.left!) assert.equal(visibleWidth(l), c.lw);
	assert.match(L[0], /^ SESSION {3}turn 2 · reply 3 · full/);
	const has = (re: RegExp, what: string) => assert.ok(L.some((l) => re.test(l)), `${what}:\n${L.join("\n")}`);
	has(/^◆ system \d+ tok ▸ .+ You are a helpful cook\./, "the system folded, its first words");
	has(/^── {2}turn 1 ─+/, "turn 1's rule");
	has(/^❯ Read the recipe/, "the user");
	has(/^● read\(~\/recipe\.md\)/, "the call, home as ~");
	has(/^ {2}⎿ read \d+ tok ▸ .+ # Pancakes They need/, "the long result folded");
	has(/^✻ the recipe is read/, "an earlier reply's thinking open, as the shown reply's");
	assert.ok(!L.some((l) => /✻ thinking \d+ tok/.test(l)), "no thinking folded");
	has(/^● Found it\./, "its answer");
	has(/^── {2}turn 2 ─+/, "turn 2");
	has(/^✻ Flour and milk\./, "the reply's thinking, not folded");
	has(/^● Answer/, "its answer, the heading's # hidden");
	has(/^ {2}Flour and milk\.?/, "bold's ** hidden");
	assert.equal(c.fold, at("You "), "the first fold in view");
});

test("session: markdown on the grid: a heading amber and bold, bold and italic with markers hidden, lists, a table aligned, code on a band", () => {
	const r = session().reply!, D = attnDoc(r)!, t0 = D.TS.findIndex((t, j) => j > at("tool") && t.startsWith("# "));
	const c = left(r, 9, { ...ALL, open: new Set([t0]) }), L = c.left!.map(plain).map((l) => l.trimEnd()), A = c.left!.join("\n");
	assert.ok(L.some((l) => /^ {2}⎿ read \d+ tok ▾/.test(l)), "open: ▾");
	assert.ok(L.some((l) => /^ {4}Pancakes$/.test(l)) && A.includes("\x1b[1mPancakes"), "a heading bold, # hidden");
	assert.ok(L.some((l) => /^● Answer$/.test(l)) && A.includes(`${ACCENT_FG}\x1b[1mAnswer`), "in an answer amber");
	assert.ok(L.some((l) => /They need flour and milk today\./.test(l)) && A.includes("\x1b[3mmilk"), "bold and italic, their markers hidden");
	assert.ok(L.some((l) => /^ {4}• eggs first/.test(l)) && L.some((l) => /^ {4}1\. whisk well/.test(l)), "lists");
	const tab = L.filter((l) => /│/.test(l) || /─┼─/.test(l));
	assert.equal(tab.length, 3, tab.join("\n"));
	assert.deepEqual(tab.map((l) => l.indexOf("│") >= 0 ? l.indexOf("│") : l.indexOf("┼")), [tab[0].indexOf("│"), tab[0].indexOf("│"), tab[0].indexOf("│")], "columns aligned");
	assert.ok(L.some((l) => /^ {6}mix\(\)/.test(l)) && A.includes("\x1b[48;2;22;26;33m"), "code on its band");
	// Long lines wrap inside the pane, hanging under their text.
	assert.ok(L.filter((l) => /step\d+/.test(l)).length >= 2);
});

test("session: what the token reads lit amber, the token pink, the reply after it faint; its thinking ends at the gap where </think> was (the template's)", () => {
	const r = session().reply!, D = attnDoc(r)!;
	assert.deepEqual([...D.TK.subarray(D.CTX, D.NTOK)], [5, 5, 5, 5, 0, 4, 4, 4, 4, 4], "the gap at 4 ends the thinking, a special: the template's");
	const c = left(r, 6, { ...ALL, open: new Set([D.TS.findIndex((t, j) => j > at("tool") && t.startsWith("# "))]) }), A = c.left!;
	const flourLine = A.find((l) => plain(l).includes("They need flour"))!;
	assert.ok(/\x1b\[48;2;\d+;\d+;\d+m(\x1b\[1m)?flour/.test(flourLine.replace(/\x1b\[38;2;\d+;\d+;\d+m/g, "")), "the flour lit");
	const focus = A.findIndex((l) => l.includes(`${PINK_BG}\x1b[4m\x1b[1mFlour`));
	assert.ok(focus > 0 && plain(A[focus]).startsWith("  Flour and milk"), "the token in focus (picked) pink, bold and underlined: **Flour**, its markers hidden");
	assert.equal(A.join("").split("\x1b[4m").length, 2, "underlined alone: not the lit sources");
	const after = A.slice(focus).join("").match(/\x1b\[38;2;(\d+);(\d+);(\d+)m[^\x1b]* milk/);
	assert.ok(after && +after[1] < 120, `after it faint: ${after}`);
	// The title says where a source under the mouse is.
	const flour = [...attnDoc(r)!.TS.keys()].find((j) => D.TS[j].includes("flour") && j < D.CTX)!;
	assert.match(plain(left(r, 6, { ...ALL, hover: `s:${flour}` }).left![0]), /#1 of 2 · \d+% · read output/);
});

test("session: z folds it to what the token reads (⋯ gaps, unread messages a line); a source hovered on the right opens its fold, pink, in view", () => {
	const r = session().reply!, D = attnDoc(r)!, flour = [...D.TS.keys()].find((j) => D.TS[j].includes("flour") && j < D.CTX)!;
	const z = left(r, 9, { ...ALL, fold: true }).left!.map(plain).map((l) => l.trimEnd());
	assert.match(z[0], /folded to its reads/);
	assert.ok(z.some((l) => /⋯ \d+ tok/.test(l)), "gaps");
	assert.ok(z.some((l) => /^ {2}⎿ read \d+ tok {2}· {2}\d+% of its attention/.test(l)), "the result's share over its passage");
	assert.ok(z.some((l) => /They need flour/.test(l)), "the passage read");
	assert.ok(!z.some((l) => /step30/.test(l)), "not what it does not read");
	// Stepped back: what the reply wrote after the token in focus stays on screen.
	const back = left(r, 0, { ...ALL, fold: true }).left!.map(plain).join("\n");
	assert.match(back, /Flour and milk\./, "the thinking after its first token");
	assert.match(back, /Flour and milk\.[^]*Answer/, "the answer after it");
	assert.doesNotMatch(back.slice(back.indexOf("Flour and milk.")), /⋯ \d+ tok/, "the message in focus (shorter than NEAR) whole after the token: no gap");
	// Full, the result folded: hovering the flour's source row opens it and marks it pink.
	const S: AttnState = { ...ALL, hover: `s:${flour}:t` }, c = left(r, 9, S);
	assert.ok(c.left!.some((l) => l.includes(PINK_BG) && plain(l).includes("flour")), "pink in view");
	assert.ok(c.left!.some((l) => /⎿ read \d+ tok ▾/.test(plain(l))), "its fold opened while hovered");
	assert.equal(S.open, undefined, "not kept open");
});

test("session folded: the message in focus whole for 160 tokens (NEAR) either side of the token in focus, the rest of it a gap; none for the unsent </think> alone", () => {
	// A reply thinking 400 tokens ("th0 th1 …", a line every 10), its </think> not sent (an empty token), then 40 answer
	// tokens; each reads the question.
	const P = [...head("system"), ...words("You are a helpful cook.\n", 1), ...end, ...head("user"), ...words("What goes in pancakes?", 2), ...end, ...head("assistant"), T("<think>", 0), T("\n", 0)];
	const q = P.findIndex(([t]) => t === "pancakes?"), R = [...range(400).map((i) => `th${i}${i % 10 === 9 ? "\n" : " "}`), "", ...range(40).map((i) => `an${i}${i % 10 === 9 ? "\n" : " "}`)];
	const live: Live = { base: "http://h", clientId: "", level: "on", connected: true, attn: true };
	onEvent(live, { type: "start", rid: "r", model: "m" });
	onEvent(live, { type: "prompt", rid: "r", n: P.length, tokens: P });
	R.forEach((text, i) => text && onEvent(live, { type: "token", rid: "r", i, id: i, text, p: 0.9, entropy: 0, alts: [], n_layers: 8,
		attn: { layers: [3, 7], L: [[[q, 0.5]], [[q, 0.4]]], Lreads: [4, 4], top: [[q, 0.5]], reads: 4, spread: 6 } }));
	const at = (cur: number) => {
		const L = attnColumns(live.reply, cur, { ...ALL, fold: true }, 252, 120, "truecolor")!.left!.map(plain), th = (L.join(" ").match(/\bth\d+\b/g) ?? []).map((t) => +t.slice(2));
		return { first: Math.min(...th), last: Math.max(...th), gaps: L.filter((l) => /⋯/.test(l)).map((l) => l.trim()) };
	};
	assert.deepEqual(at(50), { first: 0, last: 50 + 160, gaps: ["⋯ 189 tok"] }, "to 160 after it, then a gap to the message's end (its </think> the template's, not in it)");
	assert.deepEqual(at(239), { first: 239 - 160, last: 399, gaps: ["⋯ 79 tok"] }, "to the message's end but its unsent </think>: no gap for that");
	assert.deepEqual(at(399), { first: 399 - 160, last: 399, gaps: ["⋯ 239 tok"] });
});

/** A turn's question of `n` lines of a token ("x0\n" …), each of 3 reply tokens reading `reads` ([line, weight]). */
function asked(n: number, reads: [number, number][]) {
	const P = [...head("system"), ...words("You are a helpful cook.\n", 1), ...end, ...head("user"), ...range(n).map((i) => T(`x${i}\n`, 2)), ...end, ...head("assistant"), T("<think>", 0), T("\n", 0)];
	const live: Live = { base: "http://h", clientId: "", level: "on", connected: true, attn: true }, x0 = P.findIndex(([t]) => t === "x0\n");
	onEvent(live, { type: "start", rid: "r", model: "m" });
	onEvent(live, { type: "prompt", rid: "r", n: P.length, tokens: P });
	const L = reads.map(([i, w]) => [x0 + i, w]);
	["Flour", " and", " milk."].forEach((text, i) => onEvent(live, { type: "token", rid: "r", i, id: i, text, p: 0.9, entropy: 0, alts: [], n_layers: 8,
		attn: { layers: [3, 7], L: [L, L], Lreads: [4, 4], top: L, reads: 4, spread: 6 } }));
	return { r: live.reply!, x0 };
}
/** The x lines folded at token 2 on a screen `h` tall, and the gaps. */
const foldedXs = (r: Reply, h: number, S: Partial<AttnState> = {}) => {
	const L = attnColumns(r, 2, { ...ALL, fold: true, ...S }, 252, h, "truecolor")!.left!.map(plain);
	return { xs: L.flatMap((l) => (/^(?:❯ | {2})x(\d+) /.exec(l) ? [+/x(\d+)/.exec(l)![1]] : [])), gaps: L.filter((l) => /^ +⋯ \d+ tok/.test(l)).map((l) => l.trim()), L };
};
test("session folded: the turn's question whole up to 320 tokens (2 × NEAR); longer, its reads (⋯ between) and its last 160 tokens whole", () => {
	const short = foldedXs(asked(300, [[150, 0.5]]).r, 400);
	assert.deepEqual([short.xs.length, short.gaps], [300, []], "300 tokens: whole");
	// 1,000 tokens: x200 read ±6 (x194 to x206); then its last 160 (x840 to x999) whole.
	const long = foldedXs(asked(1000, [[200, 0.5]]).r, 400);
	assert.deepEqual(long.xs, [...range(13).map((i) => 194 + i), ...range(160).map((i) => 840 + i)], long.L.join("\n"));
	assert.deepEqual(long.gaps, ["⋯ 194 tok", "⋯ 633 tok"]);
	// A read in the closing stretch: in it, no passage of its own; one across its start extends it back.
	const late = foldedXs(asked(1000, [[200, 0.5], [860, 0.3]]).r, 400);
	assert.deepEqual(late.xs, long.xs);
	assert.deepEqual(foldedXs(asked(1000, [[200, 0.5], [836, 0.3]]).r, 400).xs, [...long.xs.slice(0, 13), ...range(170).map((i) => 830 + i)]);
	// At the edge: 320 whole, 321 folded (x20 read: x14 to x26, then x161 to x320).
	assert.deepEqual(foldedXs(asked(320, [[20, 0.5]]).r, 400).gaps, []);
	const edge = foldedXs(asked(321, [[20, 0.5]]).r, 400);
	assert.deepEqual([edge.xs, edge.gaps], [[...range(13).map((i) => 14 + i), ...range(160).map((i) => 161 + i)], ["⋯ 14 tok", "⋯ 134 tok"]]);
});
test("session: a band cell hovered and left: the session's lines and where it stands (St.top) unchanged, lines a few columns either side of its width too", () => {
	// Lines 117 to 123 columns wide (words of 4 and a space), around the session's text width at 252 columns.
	const lw = (n: number) => `${"abcd ".repeat(Math.floor(n / 5))}${"x".repeat(n % 5)}\n`;
	const P = [...head("system"), ...words("You are a helpful cook.\n", 1), ...end, ...head("user"), ...range(40).flatMap((i) => words(lw(117 + (i % 7)), 2)), ...end, ...head("assistant"), T("<think>", 0), T("\n", 0)];
	const live: Live = { base: "http://h", clientId: "", level: "on", connected: true, attn: true };
	onEvent(live, { type: "start", rid: "r", model: "m" });
	onEvent(live, { type: "prompt", rid: "r", n: P.length, tokens: P });
	const L = [[300, 0.4], [700, 0.2]];
	["Flour", " and", " milk."].forEach((text, i) => onEvent(live, { type: "token", rid: "r", i, id: i, text, p: 0.9, entropy: 0, alts: [], n_layers: 8,
		attn: { layers: [3, 7], L: [L, L], Lreads: [4, 4], reads: 4, spread: 6 } }));
	const r = live.reply!, G = attnColumns(r, 2, ALL, 252, 59, "truecolor")!.grid!, cell = (j: number) => Math.floor((j - G.A0) / G.per);
	const S: AttnState = { ...ALL }, text = () => {
		const c = attnColumns(r, 2, S, 252, 59, "truecolor")!;
		return { lines: c.left!.slice(1).map((l) => plain(l).slice(0, c.lw - 8)), top: S.top };
	};
	// Hovering scrolls the view to the cell's tokens, never lays the session out again nor moves where it stands.
	const before = text(), full = attnDoc(r)!.sess!.full;
	for (const hover of [`g:0:-1:${cell(300)}`, `g:0:-1:${cell(500)}`, `g:0:-1:${cell(700)}`, "b:9", undefined]) {
		S.hover = hover;
		const now = text();
		assert.ok(attnDoc(r)!.sess!.full === full && now.top === before.top, `${hover ?? "left"}: laid out once, St.top ${before.top} → ${now.top}`);
	}
	assert.deepEqual(text(), before, "left: the same lines, the same place");
});
test("session folded: a band cell hovered in a long question mostly folded away: the bracket from its first line (a gap's) to its last, the share by its heaviest", () => {
	// 12,000 lines: ~52 tokens a cell; x6000 read (heaviest) and x5990; the hovered cell shows its heaviest ±20, the rest gaps.
	const { r, x0 } = asked(12000, [[6000, 0.4], [5990, 0.1]]), G = attnColumns(r, 2, ALL, 252, 59, "truecolor")!.grid!, b = Math.floor((x0 + 6000 - G.A0) / G.per);
	assert.ok(G.per > 41, `${G.per} a cell`);
	const c = attnColumns(r, 2, { ...ALL, fold: true, hover: `g:0:-1:${b}` }, 252, 120, "truecolor")!, L = c.left!.map(plain);
	const marks = L.flatMap((l, y) => (l.slice(-8, -1).trim() ? [[y, l.slice(-8, -1).trimEnd()] as const] : []));
	const reads = / · reads (\S+) /.exec(plain(c.band[1]))?.[1], ys = marks.map(([y]) => y);
	assert.ok(marks.length > 2 && ys.every((y, x) => !x || y === ys[x - 1] + 1), `one run of lines: ${marks.map(([y, m]) => `${y}${m}`)}`);
	assert.ok(marks[0][1] === "┐" && marks.at(-1)![1].startsWith("┘") && marks.filter(([, m]) => m.endsWith(` ${reads}`)).length === 1, L.join("\n"));
	const at = marks.find(([, m]) => m.endsWith(` ${reads}`))![0];
	assert.match(L[at], /^ {2}x6000 /, "the share by the heaviest's line");
	assert.ok([ys[0], ys.at(-1)!].some((y) => /⋯ [\d,]+ tok/.test(L[y])), "a corner on a gap line: the cell's tokens folded there");
});

test("session: laid out once a width; stepping redraws without laying out again", () => {
	const r = session().reply!, S = { ...ALL };
	left(r, 9, S);
	const full = attnDoc(r)!.sess!.full!;
	for (let cur = 8; cur >= 0; cur--) left(r, cur, S);
	assert.equal(attnDoc(r)!.sess!.full, full);
});

test("session keys: z toggles folded, enter opens the first fold in view, the wheel over it scrolls the text and never steps; ←/→ follow again", () => {
	const live = session(), d = new Dock({ terminal: { rows: 63 }, requestRender() {} }, { fg: (_c: string, s: string) => s, bg: (_c: string, s: string) => s, bold: (s: string) => s }, { live, captions: false } as any);
	d.handleInput("v");
	const lines = () => d.render(255).map(plain);
	assert.ok(lines().some((l) => l.includes(" SESSION ")));
	assert.ok(lines().at(-1)!.includes("z folded"));
	d.handleInput("z");
	assert.ok(d.attn.fold && lines().some((l) => l.includes("folded to its reads")));
	d.handleInput("z");
	lines();
	d.handleInput("\r");
	assert.ok(d.attn.open?.has(at("You ")), "enter: the system opened");
	assert.ok(lines().some((l) => /◆ system \d+ tok ▾/.test(l)));
	d.handleInput("\r");
	assert.ok(!d.attn.open!.has(at("You ")), "and closed");
	const m = (x: number, y: number, type: "wheel" | "press" = "wheel", wheelDelta = 1) => d.handleMouse({ type, button: type === "press" ? "left" : "none", wheelDelta, x, y, screenX: 0, screenY: 0, width: 255, height: 63, shift: false, alt: false, ctrl: false } as any);
	d.handleInput("\x1b[D");
	const was = lines()[0];
	m(10, lines().findIndex((l) => l.includes(" SESSION ")) + 5);   // under the band
	assert.equal(d.attn.scroll, 3, "the wheel scrolls the session");
	assert.equal(lines()[0], was, "the token stays");
	d.handleInput("\x1b[D");
	assert.equal(d.attn.scroll, undefined, "a step follows again");
});

test("session: a click on an earlier reply's token opens that reply (placed by its fed ids: placedAt) inside the session (the frame: later turns drawn, faint and clickable), stepped to the token past a gap and pinned; a click on the newest reply back to it; nowhere placed, the reason said and nothing opened; f the stream again", async () => {
	// Where an earlier reply is placed: an exact prefix of the context (the server's lookup.placed); outside it, none.
	assert.deepEqual(placedAt([{ trace: "a", start: 5, n: 3 }], 7), { trace: "a", i: 2 });
	assert.equal(placedAt([{ trace: "a", start: 5, n: 3 }], 8), undefined);
	assert.equal(placedAt(undefined, 6), undefined);
	// One its template rendered again (a newline after its first token): its token i past the inserted one (`shift`),
	// that one its next; its span to its last.
	const re = [{ trace: "a", start: 5, n: 3 }, { trace: "b", start: 9, n: 6, exact: false, shift: [[11, 1]] }];
	assert.deepEqual([9, 10, 11, 14].map((p) => placedAt(re, p)?.i), [0, 1, 1, 4]);
	assert.equal(placedAt(re, 12)?.trace, "b");
	assert.equal(placedAt(re, 15), undefined);
	const live = session(), r = live.reply!, s0 = PROMPT.findIndex(([t], j) => t === "<think>" && PROMPT[j + 1]?.[0] === " "), n = PROMPT.findIndex(([t], j) => j > s0 && t === "<|im_end|>") - s0;
	let placed: unknown[] = [{ trace: "old", start: s0, n }];
	const calls: number[] = [];
	// The earlier reply as its trace replays it: its prompt, its tokens with attention, its </think> never sent (a gap in i).
	const earlier = (): Live["reply"] => {
		const o: Live = { base: "http://h", clientId: "", level: "on", connected: true, attn: true };
		onEvent(o, { type: "start", rid: "old", model: "m" });
		onEvent(o, { type: "prompt", rid: "old", n: s0, tokens: PROMPT.slice(0, s0) });
		PROMPT.slice(s0, s0 + n).forEach(([text], i) => text !== "</think>" && onEvent(o, { type: "token", rid: "old", i, id: i, text, p: 0.9, entropy: 0, alts: [], n_layers: 8,
			attn: { layers: [3, 7], L: [[[3, 0.5]], [[4, 0.4]]], Lreads: [4, 4], top: [[3, 0.5]], reads: 4, spread: 6 } }));
		onEvent(o, { type: "end", rid: "old", n_tokens: n, trace_id: "old" });
		return o.reply;
	};
	const host: any = { live, captions: false, pick: async () => void (live.pinned = live.frame = undefined),
		openAt: async (f: Live["reply"], p: number) => {
			calls.push(p);
			const x = placedAt(placed, p);
			if (!x) throw new Error("no saved reply there");
			openIn(live, f!, earlier()!);
			return x.i;
		} };
	const d = new Dock({ terminal: { rows: 63 }, requestRender() {} }, { fg: (_c: string, s: string) => s, bg: (_c: string, s: string) => s, bold: (s: string) => s }, host);
	d.handleInput("v");
	const render = () => d.render(255).map(plain);
	render();
	const spot = (tag: string) => {
		for (let y = 0; y < 59; y++) for (let x = 0; x < 125; x++) if ((d as any).attnAt.tagAt(x, y) === tag) return [x + 2, y + 2];
		throw new Error(`${tag} not drawn`);
	};
	const mouse = (type: "move" | "click", [x, y]: number[]) => d.handleMouse({ type, button: type === "click" ? "left" : "none", x, y, screenX: 0, screenY: 0, width: 255, height: 63, shift: false, alt: false, ctrl: false } as any);
	const found = at("Found "), user = at("Read ");
	// Hovered: where it is, that a click opens it. A user's token is not an earlier reply's: no p: tag, nothing asked.
	mouse("move", spot(`p:${found}`));
	assert.match(sessionTitle(render()), /reply 2's answer · click: open it/);
	assert.throws(() => spot(`p:${user}`));
	// Clicked: that reply shown, stepped to the token (its i past the gap: index one less).
	mouse("click", spot(`p:${found}`));
	assert.match(render()[0], /opening…/);
	await new Promise((ok) => setTimeout(ok, 0));
	const o = shownReply(live)!, i = found - s0;
	assert.ok(o.rid === "old" && calls[0] === found && d.sel === o.tokens.findIndex((t) => t.i === i) && d.sel === i - 1, `${d.sel} ${i}`);
	assert.ok(live.frame?.r === r && live.frame.streamed && d.attn.pin, "inside the frame, pinned");
	let L = render();
	assert.match(L[0], new RegExp(`paused at #${d.sel}\\b`));
	// The whole session still: the later turn and the newest reply drawn after it, the focus pinned (pink) in the earlier reply.
	assert.match(sessionTitle(L), /SESSION {3}turn 1 · reply 2 · /);
	assert.ok(L.some((l) => /❯ What goes in\?/.test(l)) && L.some((l) => /● Answer/.test(l)), L.join("\n"));
	const fl = d.render(255).find((l) => plain(l).includes("● Found it."));
	assert.ok(fl?.includes(`${PINK_BG}\x1b[4m\x1b[1mFound`), `the focus pinned (pink), bold and underlined, in the earlier reply: ${JSON.stringify(fl)}`);
	// Its own tokens step (r:), the later reply's open it again (p:): one past the earlier reply's, then back on the newest.
	spot(`r:${found}`);
	const newest = PROMPT.length + 6;   // **Flour** in the answer
	mouse("move", spot(`p:${newest}`));
	assert.match(sessionTitle(render()), /reply 3's answer · click: open it/);
	mouse("click", spot(`p:${newest}`));
	assert.ok(shownReply(live) === r && !live.pinned && !live.frame && d.sel === r.tokens.findIndex((t) => t.i === 6) && d.attn.pin, "back on the newest, there, pinned");
	L = render();
	assert.match(sessionTitle(L), /SESSION {3}turn 2 · reply 3 · /);
	// Again into the earlier, then f: the stream again.
	mouse("click", spot(`p:${found}`));
	await new Promise((ok) => setTimeout(ok, 0));
	assert.ok(shownReply(live)!.rid === "old" && calls.length === 2);
	d.handleInput("f");
	await new Promise((ok) => setTimeout(ok, 0));
	assert.ok(shownReply(live) === r && !live.pinned);
	// Not placed (a sibling whose ids differ is never in the server's list): said, nothing opened.
	placed = [];
	render();
	mouse("click", spot(`p:${found}`));
	await new Promise((ok) => setTimeout(ok, 0));
	assert.ok(shownReply(live) === r && render()[0].includes("no saved reply there"));
});


test("session: a saved reply's prompt rows it lacks read by range (rowAsks, GET /api/traces/ID/attn): from its trace where it read them, before that from the earlier reply that did; hovered and pinned as any prompt token, an earlier reply's token hovered too (a click still opens it); a row none read: nothing", async () => {
	const live = session(), r = live.reply!, CTX = PROMPT.length, s0 = PROMPT.findIndex(([t], j) => t === "<think>" && PROMPT[j + 1]?.[0] === " ");
	const n = PROMPT.findIndex(([t], j) => j > s0 && t === "<|im_end|>") - s0, what = at("What "), user = at("Read "), found = at("Found ");
	onEvent(live, { type: "end", rid: "r", n_tokens: REPLY.length, trace_id: "now" });
	// This reply read from `what` on (the rest from the engine's cache); the earlier reply read its whole prompt and its
	// tokens; the rows between (that reply's end, the user's head): none read them.
	const readFrom = what, placed = [{ trace: "old", read_from: 0, to: s0 + n }];
	// The fake server: row q's sources q - 1 (this reply's trace) or q - 2 (the earlier one's), as GET .../attn answers.
	const row = (q: number, back: number, layers = [3, 7]) => ({ layers, L: layers.map(() => [[q - back, 0.6], [0, 0.2]]), Lreads: layers.map(() => 3), top: [[q - back, 0.6], [0, 0.2]], reads: 3, spread: 4 });
	const asked: { trace: string; from: number; to: number }[] = [];
	const serve = (a: { trace: string; from: number; to: number }) => ({ at: a.from, rows: Array.from({ length: a.to - a.from }, (_, k) => row(a.from + k, a.trace === "now" ? 1 : 2)) });
	// What it asks: each row once, by whose trace read it, within ROW_BLOCK blocks; rows none read never.
	const q = structuredClone(r) as Reply;
	q.rows = undefined;
	const all = rowAsks(q, "now", readFrom, placed, [[0, CTX + 5]], 1000);
	const by = new Map<number, string>();
	for (const a of all) {
		assert.ok(a.to > a.from && Math.floor(a.from / ROW_BLOCK) === Math.floor((a.to - 1) / ROW_BLOCK), `${a.from}-${a.to} in one block`);
		for (let x = a.from; x < a.to; x++) {
			assert.ok(!by.has(x), `row ${x} asked twice`);
			by.set(x, a.trace);
		}
	}
	for (let x = 0; x < CTX - 1; x++) assert.equal(by.get(x), x >= readFrom ? "now" : x < s0 + n ? "old" : undefined, `row ${x}`);
	assert.deepEqual(rowAsks(q, "now", readFrom, placed, [[0, CTX]], 1000), [], "asked once");
	// The prompt_attn event's rows are not asked again; at most `most` calls.
	const p = structuredClone(r) as Reply;
	(p.rows = undefined), (p.promptAttn = { at: readFrom, steps: Array.from({ length: CTX - 1 - readFrom }, () => undefined) });
	assert.ok(rowAsks(p, "now", readFrom, placed, [[0, CTX]], 1000).every((a) => a.trace === "old"));
	assert.equal(rowAsks(structuredClone(r) as Reply, "now", 0, [], [[0, CTX]], 1).length, 1);
	// Taken: rows of the reply's layers kept, null rows and another model's layers not.
	const t = { ...structuredClone(r), rows: { got: new Map(), asked: new Set<string>(), kept: new Map() } } as Reply;
	assert.ok(takeRows(t, "old:0", { at: 0, rows: [row(0, 2), null, row(2, 2, [1, 2])] }) && promptRow(t, 0)?.src[0] === -2 && !promptRow(t, 1) && !promptRow(t, 2));
	assert.ok(!takeRows(t, "x:0", { at: -1, rows: [] }) && !takeRows(t, "x:0", { error: "no such route", missing: true }));
	// Kept: every row read, however many (a passage reads all of its own together).
	for (let k = 0; k < 5; k++) takeRows(t, `big:${k * ATTN_ROWS_MAX}`, { at: k * ATTN_ROWS_MAX, rows: Array.from({ length: ATTN_ROWS_MAX }, (_, x) => row(k * ATTN_ROWS_MAX + x, 1)) });
	assert.ok(t.rows!.got.size === 5 * ATTN_ROWS_MAX && t.rows!.kept.has("big:0") && t.rows!.got.has(0) && t.rows!.got.has(5 * ATTN_ROWS_MAX - 1));

	// In the dock: the session's tokens in view asked for (host.fillRows, as top.ts), drawn when they come.
	const host: any = { live, captions: false,
		fillRows: (x: Reply, shown: [number, number][]) => {
			for (const a of rowAsks(x, x.traceId!, readFrom, placed, shown)) asked.push(a), void Promise.resolve().then(() => takeRows(x, `${a.trace}:${a.from}`, serve(a)));
		},
		openAt: async () => 0 };
	const d = new Dock({ terminal: { rows: 63 }, requestRender() {} }, { fg: (_c: string, s: string) => s, bg: (_c: string, s: string) => s, bold: (s: string) => s }, host);
	d.handleInput("v");
	const render = () => d.render(255).map(plain);
	render();
	assert.ok(asked.length && asked.every((a) => a.to <= CTX - 1), "asked for the prompt rows in view");
	await new Promise((ok) => setTimeout(ok, 0));
	for (let k = 0, m = -1; k < 8 && m !== asked.length; k++) (m = asked.length), render(), await new Promise((ok) => setTimeout(ok, 0));
	const tags = () => {
		const m = new Map<string, number[]>();
		for (let y = 0; y < 59; y++) for (let x = 0; x < 125; x++) {
			const g = (d as any).attnAt.tagAt(x, y);
			if (g && !m.has(g)) m.set(g, [x + 2, y + 2]);
		}
		return m;
	};
	const mouse = (type: "move" | "click", [x, y]: number[]) => d.handleMouse({ type, button: type === "click" ? "left" : "none", x, y, screenX: 0, screenY: 0, width: 255, height: 63, shift: false, alt: false, ctrl: false } as any);
	const of = (j: number, s: string[]) => new RegExp(`token ${j.toLocaleString("en")} · \\d+ sources read`).test(s.join("\n"));
	render();
	const T1 = tags();
	// A user's token read by the earlier reply: its row (sources j - 2), hovered and pinned as any prompt token.
	assert.ok(T1.has(`r:${user}`), "tagged: it has a row now");
	assert.equal(promptRow(r, user - 1)?.src[0], user - 3, "the earlier reply's row");
	mouse("move", T1.get(`r:${user}`)!);
	assert.ok(of(user, render()), "hovered: its sources");
	mouse("click", T1.get(`r:${user}`)!);
	assert.ok(d.attn.pin && d.attn.at === user, "pinned");
	d.handleInput("\x1b");
	// One this reply read: its own trace's row (sources j - 1).
	const own = what + 2;
	assert.equal(promptRow(r, own - 1)?.src[0], own - 2, "its own trace's row");
	// None read the user's head before the question: no row, no tag, hovering it nothing.
	assert.ok(!promptRow(r, what - 1) && !T1.has(`r:${what}`));
	// An earlier reply's token: hovered its row's sources, a click still opens that reply.
	mouse("move", T1.get(`p:${found}`)!);
	const L = render();
	assert.ok(of(found, L) && /click: open it/.test(sessionTitle(L)), "hovered: its sources, still opened by a click");
});

test("session: a saved reply shown while another is being written on the server asks nothing of its own accord (its attention, its prompt rows, its session's replies) until that one ends; s still asks", () => {
	const live = session(), r = live.reply!;
	onEvent(live, { type: "end", rid: "r", n_tokens: REPLY.length, trace_id: "now" });
	r.attnLate = true;
	delete r.tokens[0].attn;   // a token without attention: filled from its trace
	live.pinned = r;           // shown (s), the stream running on beneath it: another client's reply
	onEvent(live, { type: "start", rid: "w", model: "m", client: "pi-2" });
	onEvent(live, { type: "token", rid: "w", i: 0, id: 0, text: "x", p: 0.9, entropy: 0, alts: [], n_layers: 8 });
	const asked: string[] = [];
	const host: any = { live, captions: false, openAt: async () => 0,
		fillAttn: () => asked.push("attn"), fillRows: () => asked.push("rows"), fillSession: () => asked.push("session"),
		sessions: async () => (asked.push("sessions"), []) };
	const d = new Dock({ terminal: { rows: 63 }, requestRender() {} }, { fg: (_c: string, s: string) => s, bg: (_c: string, s: string) => s, bold: (s: string) => s }, host);
	d.handleInput("v");
	const draw = () => (d.render(255), (d as any).fullLines("MAP", 120, 20, r, 0, false, 0));   // the attention screen, MAP full size
	draw();
	assert.deepEqual(asked, []);
	d.handleInput("s");   // asked for: through
	assert.deepEqual(asked, ["sessions"]);
	d.handleInput("\x1b");
	onEvent(live, { type: "end", rid: "w", n_tokens: 1, trace_id: "t-w" });
	draw();
	assert.deepEqual(asked.slice(1).sort(), ["attn", "rows", "session"]);
});

test("session: a drag inside an earlier reply opened in the frame, onto the later turns' tokens: the passage within the reply shown, drawn", async () => {
	const live = session(), s0 = PROMPT.findIndex(([t], j) => t === "<think>" && PROMPT[j + 1]?.[0] === " "), n = PROMPT.findIndex(([t], j) => j > s0 && t === "<|im_end|>") - s0;
	const o: Live = { base: "http://h", clientId: "", level: "on", connected: true, attn: true };
	onEvent(o, { type: "start", rid: "old", model: "m" });
	onEvent(o, { type: "prompt", rid: "old", n: s0, tokens: PROMPT.slice(0, s0) });
	PROMPT.slice(s0, s0 + n).forEach(([text], i) => onEvent(o, { type: "token", rid: "old", i, id: i, text, p: 0.9, entropy: 0, alts: [], n_layers: 8,
		attn: { layers: [3, 7], L: [[[3, 0.5]], [[4, 0.4]]], Lreads: [4, 4], top: [[3, 0.5]], reads: 4, spread: 6 } }));
	onEvent(o, { type: "end", rid: "old", n_tokens: n, trace_id: "old" });
	const host: any = { live, captions: false, openAt: async (f: Reply) => (openIn(live, f, o.reply!), 1) };
	const d = new Dock({ terminal: { rows: 63 }, requestRender() {} }, { fg: (_c: string, s: string) => s, bg: (_c: string, s: string) => s, bold: (s: string) => s }, host);
	d.handleInput("v");
	const render = () => d.render(255).map(plain);
	render();
	const spot = (tag: string) => {
		for (let y = 0; y < 59; y++) for (let x = 0; x < 125; x++) if ((d as any).attnAt.tagAt(x, y) === tag) return [x + 2, y + 2];
		throw new Error(`${tag} not drawn`);
	};
	const mouse = (type: "press" | "drag" | "release" | "click", [x, y]: number[]) => d.handleMouse({ type, button: "left", x, y, screenX: 0, screenY: 0, width: 255, height: 63, shift: false, alt: false, ctrl: false } as any);
	const found = at("Found ");
	mouse("click", spot(`p:${found}`));
	await new Promise((ok) => setTimeout(ok, 0));
	assert.ok(live.frame && shownReply(live)!.rid === "old");
	render();
	const NTOK = attnDoc(shownReply(live), true)!.NTOK, later = PROMPT.length + 6;   // the newest reply's **Flour**
	mouse("press", spot(`r:${found}`));
	mouse("drag", spot(`p:${later}`));
	mouse("release", spot(`p:${later}`));
	const sel = d.attn.sel!, L = render();
	assert.ok(sel && Math.max(...sel) < NTOK && Math.min(...sel) === found, `the passage ${sel} within the reply's ${NTOK}`);
	assert.ok(!L.some((l) => /(?<![\w-])top: (?!its )/.test(l)) && L.some((l) => / of \d+ tokens/.test(l)), L.join("\n"));
});

// A band cell hovered: its tokens pink in the session, a bracket by the lines they are on, the hover line's share beside.
/** A user's message: 300 lines of a token (x0 …), then 135 of 8 (a0 … h0): ~1,400 tokens, 7 a band cell; a reply
 * of 3 tokens, each the same row: cell 1 (the system's last token "cook.", the template, x0) reads cook. and x0, and
 * the template's <|im_end|> there (with `a` its heaviest); x100; x203 (a cell's last); c44 (a cell of a line); L3 and L7
 * apart, each layer's row summing to under 1; the mean row their mean. Of all attention (2 pairs a row): cell 1 30%
 * (L3 20%, L7 40%), x100 10%, x203 10%, c44 15% (L3 20%, L7 10%). */
function longUser() {
	const P = [...head("system"), ...words("You are a helpful cook.\n", 1), ...end, ...head("user"), ...range(300).map((i) => T(`x${i}\n`, 2)),
		...range(135).flatMap((i) => words(`a${i} b${i} c${i} d${i} e${i} f${i} g${i} h${i}\n`, 2)), ...end, ...head("assistant"), T("<think>", 0), T("\n", 0)];
	const live: Live = { base: "http://h", clientId: "", level: "on", connected: true, attn: true }, j = (s: string) => P.findIndex(([t]) => t.startsWith(s));
	onEvent(live, { type: "start", rid: "r", model: "m" });
	onEvent(live, { type: "prompt", rid: "r", n: P.length, tokens: P });
	const L3 = [[j("<|im_end|>"), 0.45], [j("cook."), 0.1], [j("x0\n"), 0.1], [j("x100\n"), 0.05], [j("x203\n"), 0.05], [j("c44 "), 0.2]];
	const L7 = [[j("cook."), 0.1], [j("x0\n"), 0.3], [j("x100\n"), 0.15], [j("x203\n"), 0.15], [j("c44 "), 0.1]], top = new Map<number, number>();
	for (const [s, w] of [...L3, ...L7]) top.set(s, (top.get(s) ?? 0) + w / 2);
	["Flour", " and", " milk."].forEach((text, i) => onEvent(live, { type: "token", rid: "r", i, id: i, text, p: 0.9, entropy: 0, alts: [], n_layers: 8,
		attn: { layers: [3, 7], L: [L3, L7], Lreads: [4, 4], top: [...top].sort((a, b) => b[1] - a[1]), reads: 4, spread: 6 } }));
	return { r: live.reply!, j };
}
test("session: a band cell hovered: a bracket down the lines its tokens are on (] for one, ┐ │ ┘ for more), the hover line's share by its heaviest token's line, else the middle one in view; none where not read", () => {
	const { r, j } = longUser(), G = attnColumns(r, 2, ALL, 252, 59, "truecolor")!.grid!, cell = (s: string) => Math.floor((j(s) - G.A0) / G.per);
	assert.ok(G.per === 7 && G.A0 === 0 && cell("x0\n") === 1, `${G.per} a cell from ${G.A0}`);
	/** The hover line's share and the session's lines (the bracket's columns: the 7 before the scroll mark), hovering a cell. */
	const hover = (b: number, S: AttnState = { ...ALL }) => {
		const c = attnColumns(r, 2, Object.assign(S, { hover: `g:0:-1:${b}` }), 252, 59, "truecolor")!, L = c.left!.map(plain);
		for (const l of c.left!) assert.equal(visibleWidth(l), c.lw);
		return { reads: / · reads (\S+) /.exec(plain(c.band[1]))?.[1], L, marks: L.flatMap((l, y) => (l.slice(-8, -1).trim() ? [[y, l.slice(-8, -1).trimEnd()]] : [])), c };
	};
	// One line: ] and the share.
	const one = hover(cell("c44 "));
	assert.equal(one.reads, "15%");
	assert.deepEqual(one.marks.map(([, m]) => m), ["] 15%"]);
	assert.match(one.L[one.marks[0][0] as number], /^ {2}a44 b44 c44 d44 e44 f44 g44 h44 +\] 15%/);
	// Seven lines (x99 to x105): corners at the ends, the share (├) by the heaviest token's line (x100).
	const many = hover(cell("x100\n")), ys = many.marks.map(([y]) => y as number);
	assert.deepEqual(many.marks.map(([, m]) => m), ["┐", "├ 10%", "│", "│", "│", "│", "┘"], many.L.join("\n"));
	assert.equal(many.reads, "10%");
	assert.deepEqual(ys.map((y) => many.L[y].trim().split(/\s/)[0]), range(7).map((i) => `x${99 + i}`));
	// The scroll mark kept in the last column; the text's columns less the bracket's.
	assert.ok(many.L.slice(1).every((l) => /[▐ ]$/.test(l)) && many.L.some((l) => l.endsWith("▐")));
	// Over a fold: cell 1 (the system's last token, the template, x0): from the system's fold line (closed: x0 is not in
	// it) by the turn's rule to x0, the share on x0's line (its heaviest).
	const fold = hover(1), fy = fold.marks.map(([y]) => y as number);
	assert.deepEqual(fold.marks.map(([, m]) => m), ["┐", "│", "│", "┘ 30%"], fold.L.join("\n"));
	assert.ok(/^◆ system \d+ tok ▸/.test(fold.L[fy[0]]) && /turn 1/.test(fold.L[fy[2]]) && /^❯ x0 /.test(fold.L[fy[3]]), fold.L.join("\n"));
	// z, folded to the reads: from the system's text (short: whole), not its share's line over it.
	const z = hover(1, { ...ALL, fold: true }), zy = z.marks.map(([y]) => y as number);
	assert.ok(z.marks.length === 4 && /^ {2}You are a helpful cook\./.test(z.L[zy[0]]) && /of its attention/.test(z.L[zy[0] - 1]) && /^❯ x0 /.test(z.L[zy.at(-1)!]) && z.marks.some(([, m]) => / 30%$/.test(m as string)), z.L.join("\n"));
	assert.ok(one.c.left!.some((l) => l.includes("\x1b[38;2;255;105;180m]") && l.includes("\x1b[1m 15%")), "in the hover's pink, the share bold");
	// Not read: no bracket.
	const none = hover(cell("x150\n"));
	assert.ok(none.reads === undefined && /· not read/.test(plain(none.c.band[1])) && !none.marks.length, none.marks.join());
	// Part scrolled out (x203 the cell's last token, x197 to x203): the top two lines above the view, no top corner, the
	// share on x203's line (the corner).
	const b = cell("x203\n");
	assert.equal(j("x203\n") % G.per, G.per - 1);
	assert.equal(hover(b).marks.length, 7);
	const part = hover(b, { ...ALL, scroll: 3 + 199 });   // x_i on line 3 + i (under the system's fold, a blank, the rule)
	assert.deepEqual(part.marks.map(([, m]) => m), ["│", "│", "│", "│", "┘ 10%"], part.L.join("\n"));
	assert.match(part.L[1], /^ {2}x199 /);
	// Its heaviest on no line (with a, the template's <|im_end|>): the share by the middle line in view, the hover line's.
	const tpl = hover(1, { ...ALL, sinks: true });
	assert.ok(/heaviest +⟨end⟩ .* · template/.test(plain(tpl.c.band[1])), plain(tpl.c.band[1]));
	assert.deepEqual(tpl.marks.map(([, m]) => m), ["┐", `├ ${tpl.reads}`, "│", "┘"], tpl.L.join("\n"));
});
test("session: the bracket's share is the hover line's, as the layers chosen change it", () => {
	const { r, j } = longUser(), G = attnColumns(r, 2, ALL, 252, 59, "truecolor")!.grid!, b = Math.floor((j("c44 ") - G.A0) / G.per);
	const seen = new Set<string>();
	for (const layer of [-1, 0, 1]) {
		const c = attnColumns(r, 2, { ...ALL, layer, hover: `g:0:-1:${b}` }, 252, 59, "truecolor")!, L = c.left!.map(plain);
		const reads = / · reads (\S+) /.exec(plain(c.band[1]))?.[1], mark = L.map((l) => /\] (\S+) *.$/.exec(l)?.[1]).find(Boolean);
		assert.ok(reads && mark === reads, `layer ${layer}: hover line ${reads}, bracket ${mark}`);
		seen.add(reads);
	}
	assert.equal(seen.size, 3, [...seen].join(" "));
});
/** Token 2 pinned at layer setting `layer`: the sources list's entries summed over cell `b`'s tokens (undefined: none
 * listed), and the lower block's cell b's share on its hover line (undefined: not read). */
function cellAndList(r: Reply, layer: number, b: number) {
	const S = { ...ALL, layer, pin: true }, c = attnColumns(r, 2, S, 252, 59, "truecolor")!, R = c.right.map(plain), G = c.grid!;
	const y0 = R.findIndex((l) => / sources read/.test(l));
	let sum: number | undefined;
	for (let y = y0 + 1; y > 0 && y < R.length; y++) {
		const t = c.tagAt(c.lw + 3 + c.rw - 1, y + c.band.length);
		if (!t || !/^s:\d+:t$/.test(t)) break;
		if (Math.floor((+t.split(":")[1] - G.A0) / G.per) === b) sum = (sum ?? 0) + +/([\d.]+)%/.exec(R[y])![1];
	}
	const band = / · reads (\S+) /.exec(plain(attnColumns(r, 2, { ...S, hover: `g:1:-1:${b}` }, 252, 59, "truecolor")!.band[1]))?.[1];
	return { list: sum === undefined ? undefined : `${+sum.toFixed(2)}%`, band };
}
test("session: one base: a hovered cell's share is the sum of its tokens' entries in the sources list, at all layers and at one", () => {
	const { r, j } = longUser(), G = attnColumns(r, 2, ALL, 252, 59, "truecolor")!.grid!;
	assert.ok(Math.floor((j("cook.") - G.A0) / G.per) === 1 && Math.floor((j("x0\n") - G.A0) / G.per) === 1);
	assert.deepEqual([-1, 0].map((layer) => cellAndList(r, layer, 1)), [{ list: "30%", band: "30%" }, { list: "20%", band: "20%" }]);
	// A source past one layer's 25 (x500: L3's 26th, its weight there not sent) and heavy at another (L7 .5); the
	// engine's mean row, its true mean over both, says more (.26) and is not what top reads: 25% in the list and cell.
	const P = [...head("system"), ...words("You are a helpful cook.\n", 1), ...end, ...head("user"), ...range(1000).map((i) => T(`x${i}\n`, 2)), ...end, ...head("assistant"), T("<think>", 0), T("\n", 0)];
	const live: Live = { base: "http://h", clientId: "", level: "on", connected: true, attn: true }, x = (i: number) => P.findIndex(([t]) => t === `x${i}\n`);
	onEvent(live, { type: "start", rid: "r", model: "m" });
	onEvent(live, { type: "prompt", rid: "r", n: P.length, tokens: P });
	const L3 = range(25).map((i) => [x(100 + i * 10), 0.02]), L7 = [[x(500), 0.5]];
	["Flour", " and", " milk."].forEach((text, i) => onEvent(live, { type: "token", rid: "r", i, id: i, text, p: 0.9, entropy: 0, alts: [], n_layers: 8,
		attn: { layers: [3, 7], L: [L3, L7], Lreads: [4, 4], top: [[x(500), 0.26], ...L3.map(([j, w]) => [j, w / 2])], reads: 4, spread: 6 } }));
	const g = attnColumns(live.reply, 2, ALL, 252, 59, "truecolor")!.grid!, b = Math.floor((x(500) - g.A0) / g.per);
	assert.deepEqual([-1, 0, 1].map((layer) => cellAndList(live.reply!, layer, b)), [{ list: "25%", band: "25%" }, { list: undefined, band: undefined }, { list: "50%", band: "50%" }]);
});
test("session: one base: TOTALS and the set-aside line make 100% of all attention: template aside, and ranked (a)", () => {
	const { r } = longUser();
	for (const sinks of [false, true]) {
		const c = attnColumns(r, 2, { ...ALL, sinks }, 252, 59, "truecolor")!, R = c.right.map(plain);
		const aside = R.find((l) => /^(set aside|template ranked) · /.test(l)) ?? "", got = (k: string) => +(new RegExp(`${k} ([\\d.]+)%`).exec(aside)?.[1] ?? 0);
		const y0 = R.findIndex((l) => / TOTALS /.test(l));
		let totals = 0;
		for (let y = y0 + 1; y > 0 && y < R.length && /%/.test(R[y]); y++) totals += +/([\d.]+)%/.exec(R[y])![1];
		// Each row (2 pairs): TOTALS 1.3 (65%), the template's ⟨end⟩ .45 (22.5%: in TOTALS with a, else on the line); 1.75
		// kept (not recorded 12.5%).
		const sum = totals + got("template") + got("not recorded");
		assert.ok(Math.abs(totals - (sinks ? 87.5 : 65)) <= 1 && Math.abs(sum - 100) <= 1 && /· template \d/.test(aside) !== sinks, `a ${sinks}: ${totals} + ${aside}: ${sum}`);
	}
});

/** The 64k needle's shape, small: a long question of ledger lines (subword tokens: " pre" "imal"), the needle line
 * "Marlowe added pickled ginger soup." at line 30; the reply reads the needle's "led" (its window from the "."
 * ending the line before), a token whose window ends on " pre", and one whose window starts on "imal". */
function needle() {
	const line = (i: number) => [T("The", 2), T(" town", 2), T(" pre", 2), T("imal", 2), T(" ledger", 2), T(" kept", 2), T(` records${i}`, 2), T(".", 2), T("\n", 2)];
	const NEEDLE = [T("Mar", 2), T("lowe", 2), T(" added", 2), T(" pick", 2), T("led", 2), T(" ginger", 2), T(" soup", 2), T(".", 2), T("\n", 2)];
	const body = range(100).flatMap((i) => (i === 30 ? NEEDLE : line(i)));
	const P = [...head("system"), ...words("You are a helpful cook.\n", 1), ...end, ...head("user"), ...body, ...end, ...head("assistant"), T("<think>", 0), T("\n", 0)];
	const u0 = P.findIndex(([t], j) => t === "The" && P[j - 1]?.[0] === "\n" && P[j - 2]?.[0] === "user"), L = (i: number) => u0 + 9 * i;
	const reads: [number, number][] = [[L(30) + 4, 0.5], [L(49) + 5, 0.3], [L(70) + 0, 0.3]];
	const live: Live = { base: "http://h", clientId: "", level: "on", connected: true, attn: true };
	onEvent(live, { type: "start", rid: "r", model: "m" });
	onEvent(live, { type: "prompt", rid: "r", n: P.length, tokens: P });
	["Pickled", " ginger", "."].forEach((text, i) => onEvent(live, { type: "token", rid: "r", i, id: i, text, p: 0.9, entropy: 0, alts: [], n_layers: 8,
		attn: { layers: [3, 7], L: [reads, reads], Lreads: [4, 4], top: reads, reads: 4, spread: 6 } }));
	return { r: live.reply!, u0, n: body.length };
}
test("session folded: a read passage's edges on whole words; no line of punctuation alone; the turn's ❯ on its first line; the gaps sum to the message", () => {
	const { r, u0, n } = needle(), c = attnColumns(r, 2, { ...ALL, fold: true }, 252, 400, "truecolor")!, L = c.left!.map(plain).map((l) => l.trimEnd());
	const y0 = L.findIndex((l) => /^── {2}turn 1/.test(l)), q = L.slice(y0, L.findIndex((l, y) => y > y0 && /^\S/.test(l) && !/^❯/.test(l)));
	const shown = q.slice(1).filter((l) => l && !/^ +⋯/.test(l)), gaps = q.flatMap((l) => (/^ +⋯ ([\d,]+) tok/.exec(l) ? [+RegExp.$1.replace(/,/g, "")] : []));
	assert.equal(shown[0], "❯ Marlowe added pickled ginger soup.", `the needle's line first, ❯ on it, not "." alone:\n${q.join("\n")}`);
	assert.ok(shown.every((l) => /[a-z0-9]/i.test(l)), `no line without a word:\n${q.join("\n")}`);
	assert.ok(!shown.some((l) => /(^| )pre$|^ *imal/.test(l)), `no word cut ("pre" | "imal"):\n${q.join("\n")}`);
	// The gaps and the tokens drawn make the message's tokens exactly.
	const drawn = new Set<number>();
	for (let y = y0; y < y0 + q.length; y++) for (let x = 0; x < c.lw; x++) {
		const t = c.tagAt(x, y + c.band.length), j = /^[pst]:(\d+)/.exec(t ?? "")?.[1];
		if (j !== undefined && +j >= u0 && +j < u0 + n) drawn.add(+j);
	}
	assert.equal(gaps.reduce((a, b) => a + b, 0) + drawn.size, n, `${gaps} + ${drawn.size} drawn`);
});

test("attention screen: a passage in a prompt a cache served, its rows lent by no trace: the head says so; lent, or after the cache's end: nothing", () => {
	const live = session(), r = live.reply!, what = at("What "), user = at("Read ");
	onEvent(live, { type: "end", rid: "r", n_tokens: REPLY.length, trace_id: "now" });
	const d = new Dock({ terminal: { rows: 63 }, requestRender() {} }, { fg: (_c: string, s: string) => s, bg: (_c: string, s: string) => s, bold: (s: string) => s }, { live, captions: false } as any);
	d.handleInput("v");
	const head = (sel: [number, number]) => {
		(d as any).attn.sel = sel;
		return d.render(255).map(plain).slice(0, 2).join("\n");
	};
	const note = `prompt read from cache: no row before ${what}`;
	assert.ok(!head([user, user + 2]).includes("prompt read from cache"), "no cache: nothing");
	r.cached = { from: what, lenders: [] };
	assert.ok(head([user, user + 2]).includes(note), head([user, user + 2]));
	assert.ok(!head([what + 1, what + 2]).includes("prompt read from cache"), "past the cache: its own rows");
	r.cached = { from: what, lenders: [{ trace: "old", read_from: 0, to: what }] };
	assert.ok(!head([user, user + 2]).includes("prompt read from cache"), "lent: nothing");
	r.cached = { from: what, lenders: [{ trace: "old", read_from: 0, to: user }] };
	assert.ok(head([user, user + 2]).includes(note), "lent only before it");
});
