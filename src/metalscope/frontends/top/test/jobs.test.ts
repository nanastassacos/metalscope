import assert from "node:assert/strict";
import { test } from "node:test";
import { visibleWidth } from "@earendil-works/pi-tui";
import { DOCK_MIN_ROWS } from "../board.ts";
import { Dock } from "../dock.ts";
import { type JobLook, type LearnState, STOP_LABEL, calibrationOutcome, isStopKey, jobBlock, jobChip, jobEntryLines, jobOutcome, keyLabel, learnWidgetLines, nextStep,
	progressBar } from "../jobs.ts";
import type { Live, TokenEvent } from "../state.ts";
import { CAL, LOW } from "./fixtures/concepts.ts";

/** A theme whose colours are codes the test can find; the plain text without them. */
const TH = { fg: (c: string, s: string) => `\x1b[3${{ success: 2, accent: 6, dim: 7, error: 1, warning: 3, muted: 5 }[c] ?? 9}m${s}\x1b[39m`, bold: (s: string) => `\x1b[1m${s}\x1b[22m` };
const plain = (s: string) => s.replace(/\x1b\[[0-9;]*m/g, "");
const look = (width = 140): JobLook => ({ width, th: TH });

// -- the block's lines (in top's `:` forms) --------------------------------------------------------------------------

test("progressBar fills proportionally", () => {
	assert.equal(progressBar(0.5, 10), "█████░░░░░");
	assert.equal(progressBar(2, 4), "████");
	assert.equal(progressBar(NaN, 4), "░░░░");
});

test("a ds4 learn job: chat paused while it holds the lock", () => {
	const st: LearnState = { kind: "learn", job: "j", name: "crunchy", phase: "connecting", progress: 0.02, window: "ds4",
		steps: [{ label: "hold ds4", status: "running", detail: "connecting", started: 990 }] };
	for (const phase of ["locking", "connecting", "presence", "selection sweep", "test sweep", "releasing"])
		assert.match(learnWidgetLines({ ...st, phase }, 1000)[0], / · chat paused$/, phase);
	for (const phase of ["writing", "calibrating"]) assert.doesNotMatch(learnWidgetLines({ ...st, phase }, 1000)[0], /chat paused/, phase);
	assert.match(learnWidgetLines({ ...st, window: "llama", phase: "presence" }, 1000)[0], / · chat paused$/);
	assert.doesNotMatch(learnWidgetLines({ ...st, window: undefined, served_was_loaded: false, phase: "presence" }, 1000)[0], /chat paused/);
});

test("learnWidgetLines with steps: one line per step, results once done, progress while running", () => {
	const st: LearnState = { kind: "learn", job: "j", name: "righteous", phase: "selection sweep", progress: 0.56, eta: 1000 + 6 * 60, served_was_loaded: true,
		steps: [
			{ label: "corpus", status: "done", summary: "16 pairs, 60 items · content · contrast: secular moral pragmatism", started: 0, ended: 97 },
			{ label: "items", status: "done", summary: "13 usable of 60 (9 against, 4 favour) · 38 already chosen, 2 never", started: 97, ended: 100 },
			{ label: "selection", status: "running", n: 965, total: 1440, started: 400 },
			{ label: "unload", status: "running", detail: "waiting for memory", started: 990 },
			{ label: "fluency", status: "pending" },
			{ label: "test", status: "skipped" },
		] };
	const lines = learnWidgetLines(st, 1000);
	assert.equal(lines[0], "learning righteous · ███████████░░░░░░░░░ 56% · about 6 min left · chat paused");
	assert.equal(lines[1], "  ✓ corpus      16 pairs, 60 items · content · contrast: secular moral pragmatism · 1m 37s");
	assert.equal(lines[2], "  ✓ items       13 usable of 60 (9 against, 4 favour) · 38 already chosen, 2 never · 3s");
	assert.equal(lines[3], "  ▸ selection   ███████████░░░░░ 965/1440 · 10m 00s");
	assert.equal(lines[4], "  ▸ unload      waiting for memory · 10s");
	assert.equal(lines[5], "  · fluency");
	assert.equal(lines[6], "  – test");
	assert.doesNotMatch(learnWidgetLines({ ...st, phase: "writing" }, 1000)[0], /chat paused/);
});

test("the stop key: option+x on a Mac, alt+x elsewhere; alt+x as pi-tui parses it, or ≈ (Option+x where Option is not Alt), plain or Kitty's; never a release", () => {
	assert.equal(keyLabel("darwin"), "option+x");
	assert.equal(keyLabel("linux"), "alt+x");
	assert.equal(STOP_LABEL, keyLabel(process.platform));
	for (const k of ["\x1bx", "\x1b[120;3u", "≈", "\x1b[8776u", "\x1b[8776;1u", "\x1b[8776;1:2u"]) assert.ok(isStopKey(k), JSON.stringify(k));
	for (const k of ["x", "\x1b[120;3:3u", "\x1b[8776;1:3u", "≈≈", "\x1b[200~≈\x1b[201~", "\x03", "\x1bi", ""]) assert.ok(!isStopKey(k), JSON.stringify(k));
});

/** A learn job running: five steps done, selection running, four to come. */
const RUN: LearnState = (() => {
	const steps = ["corpus", "unload", "load model", "presence", "items", "selection", "fluency", "test", "calibrate"].map((label, i) =>
		({ label, status: i < 5 ? "done" : i === 5 ? "running" : "pending", summary: i === 2 ? null : `${label} result`, started: 100 * i, ended: i < 5 ? 100 * i + 2 : null,
			...(i === 5 ? { n: 7, total: 18, detail: "selection sweep" } : {}) } as const));
	return { kind: "learn", job: "j", name: "pirate", phase: "selection sweep", progress: 0.56, eta: 1000 + 21 * 60, served_was_loaded: true,
		steps: [...steps, { label: "reload", status: "pending" }] };
})();

test("the block's lines: the theme's colours, the spinner on the running step, the stop key (or the stop asked) on the head line, every step, cut never wrapped", () => {
	const lk = { width: 98, th: TH, spin: "⠹", key: "option+x" };
	const lines = learnWidgetLines(RUN, 1000, lk);
	assert.equal(lines.length, 11);
	assert.deepEqual(lines.map(plain).slice(0, 4), [
		"learning pirate · ███████████░░░░░░░░░ 56% · about 21 min left · chat paused · option+x stop",
		"  ✓ corpus      corpus result · 2s",
		"  ✓ unload      unload result · 2s",
		"  ✓ load model  2s"]);
	assert.equal(plain(lines[6]), "  ⠹ selection   ██████░░░░░░░░░░ 7/18 · selection sweep · 8m 20s");
	assert.equal(plain(lines[7]), "  · fluency");
	assert.match(lines[0], /^\x1b\[1mlearning pirate\x1b\[22m · /);
	assert.match(lines[0], /\x1b\[37m · \x1b\[39moption\+x\x1b\[37m stop\x1b\[39m$/);
	assert.match(lines[6], /^ {2}\x1b\[36m⠹\x1b\[39m selection /);
	// Narrow: the bar shrinks first, then the key goes, then the time left, then the name is cut.
	const at = (width: number, more: Partial<JobLook> = {}) => learnWidgetLines(RUN, 1000, { ...lk, width, ...more }).map(plain);
	assert.equal(at(30)[0], "learning … · 56% · chat paused");
	assert.equal(at(60)[0], "learning pirate · ██░░ 56% · about 21 min left · chat paused");
	assert.equal(at(76)[0], "learning pirate · ██░░ 56% · about 21 min left · chat paused · option+x stop");
	assert.equal(at(28)[6], "  ⠹ selection   · 8m 20s");
	// The stop asked: in the key's place, kept at any width; the bar and the time left give way to it.
	const ask = { t: "stop? y", c: "warning" };
	assert.equal(at(98, { ask })[0], "learning pirate · ███████████░░░░░░░░░ 56% · about 21 min left · chat paused · stop? y");
	assert.equal(at(50, { ask })[0], "learning pirate · ██░░ 56% · chat paused · stop? y");
	assert.match(learnWidgetLines(RUN, 1000, { ...lk, ask })[0], /\x1b\[33mstop\? y\x1b\[39m$/);
	for (const key of ["option+x", "C"]) for (const a of [undefined, ask]) for (let width = 1; width <= 160; width++) {
		const cut = learnWidgetLines({ ...RUN, warning: "x".repeat(120) }, 1000, { ...lk, width, key, ask: a });
		assert.ok(cut.every((l) => visibleWidth(l) <= width), `${width}\n${cut.map(plain).join("\n")}`);
		if (a && width >= 46) assert.match(plain(cut[0]), / · stop\? y$/, String(width));
	}
	// A job just launched: its first state has no steps yet.
	assert.deepEqual(learnWidgetLines({ kind: "calibrate", job: "c", name: "pirate", phase: "starting", progress: 0, outcome: null }, 1000, lk).map(plain),
		["calibrating pirate · ░░░░░░░░░░░░░░░░░░░░ 0% · option+x stop"]);
	// A failed step: ✗ in the error colour. Text from the job made safe.
	const failed = learnWidgetLines({ ...RUN, warning: "slow\nvery\x07", steps: [{ label: "items", status: "failed", summary: "no item\nmoved\x1b[2J", started: 0, ended: 3 }] }, 1000, lk);
	assert.match(failed[2], /^ {2}\x1b\[31m✗\x1b\[39m items {7}no item moved·\[2J\x1b\[37m · 3s\x1b\[39m$/);
	assert.equal(plain(failed[1]), "  ⚠ slow very·");
});

test("jobBlock: cut short, a running job keeps its head line, its running step, what the stop said, its warning, then the steps nearest the running one", () => {
	const lk = { width: 117, th: TH, spin: "⠹", key: "option+x" };
	const all = learnWidgetLines(RUN, 1000, lk);
	assert.deepEqual(jobBlock(RUN, 1000, lk, 99), all);
	assert.deepEqual(jobBlock(RUN, 1000, lk, 0), []);
	assert.deepEqual(jobBlock(RUN, 1000, lk, 1), [all[0]]);
	assert.deepEqual(jobBlock(RUN, 1000, lk, 2), [all[0], all[6]]);
	assert.deepEqual(jobBlock(RUN, 1000, lk, 4), [all[0], all[5], all[6], all[7]]);
	const note = { text: "stopping learn pirate: the model is reloaded when it has stopped", c: "dim" };
	const noted = jobBlock(RUN, 1000, lk, 99, note).map(plain);
	assert.equal(noted.length, all.length + 1);
	assert.equal(noted[1], "  stopping learn pirate: the model is reloaded when it has stopped");
	assert.deepEqual(jobBlock(RUN, 1000, lk, 3, note).map(plain), [plain(all[0]), noted[1], plain(all[6])]);
	assert.deepEqual(jobBlock({ ...RUN, warning: "slow" }, 1000, lk, 3).map(plain), [plain(all[0]), "  ⚠ slow", plain(all[6])]);
	// No step running (between two): the next one to come counts as the place.
	const between = { ...RUN, steps: RUN.steps!.map((s) => (s.status === "running" ? { ...s, status: "pending" as const } : s)) };
	assert.deepEqual(jobBlock(between, 1000, lk, 2).map(plain), [plain(all[0]), "  · selection"]);
	// Ended: its head line, its command, then its last steps.
	const ended = jobBlock(LEARNED, 0, lk, 99);
	assert.deepEqual(jobBlock(LEARNED, 0, lk, 2), [ended[0], ended.at(-1)]);
	assert.deepEqual(jobBlock(LEARNED, 0, lk, 3), [ended[0], ended.at(-2), ended.at(-1)]);
	assert.deepEqual(jobBlock(LEARNED, 0, lk, 99, note), ended);                              // the stop's note only while it runs
});

test("the header's chip where the block has no room: the job, its percent and time left; the stop asked, its question", () => {
	assert.equal(jobChip(RUN, 1000), "learning pirate 56% · 21 min left");
	assert.equal(jobChip({ ...RUN, eta: null, progress: undefined }, 1000), "learning pirate 0%");
	assert.equal(jobChip(RUN, 1000, "stop learning pirate? y"), "stop learning pirate? y");
});

const LEARNED = {
	kind: "learn", job: "pirate-1", name: "pirate", model: "M", phase: "done", outcome: "done", started: 0, updated: 4788,
	description: "talking like a pirate", corpus: { pairs: 16, items: 60, kind: "style", contrast: "plain English", stored: false, source: "write" },
	steps: [
		{ label: "corpus", status: "done", summary: "16 pairs, 60 items · style · contrast: plain English", detail: "writing the task items", started: 0, ended: 303 },
		{ label: "unload", status: "done", summary: "M unloaded · 98 GB free", started: 303, ended: 304 },
		{ label: "load model", status: "done", summary: null, started: 304, ended: 309 },
		{ label: "presence", status: "done", summary: "held-out d′ 3.58 at L2 (p 0.005)", started: 309, ended: 312 },
		{ label: "test", status: "done", summary: "+2.18 log-odds over control · picked more often, 25% to 44% (a random direction: 28%)", started: 312, ended: 362 },
		{ label: "reload", status: "done", summary: "M is back", started: 362, ended: 364 },
		{ label: "calibrate", status: "done", summary: "16/18 good @0.4", started: 364, ended: 4615 },
	],
	result: { steerable: true, reason: null, layer: 0, steer: { layer: 20, strength: 0.4, basis: "chat" },
		calibration: { ...CAL, strengths: [...CAL.strengths, { dose: 1, good: 0, turns: 18, attempts: 30, failed: { tool: 0, thinking: 12, short: 0 }, coherence: null, runaway: 12.6 }] } },
} as unknown as LearnState;

test("a finished learn job: the head line, the steps that say something of the result, its doses for calibrate, the dose :steer uses", () => {
	const lines = jobEntryLines(LEARNED, look());
	assert.deepEqual(lines.map(plain), [
		"✓ learned pirate · 16/18 good @0.4 · 1h 19m",
		"  ✓ corpus      16 pairs, 60 items · style · contrast: plain English · 5m 03s",
		"  ✓ presence    held-out d′ 3.58 at L2 (p 0.005) · 3s",
		"  ✓ test        +2.18 log-odds over control · picked more often, 25% to 44% (a random direction: 28%) · 50s",
		"  ✓ calibrate   0.2 2/18 · 0.3 11/18 · 0.4 16/18 · 0.6 15/18 · 0.8 4/18 · 1 ran 13x the plain length, not graded · 1h 10m",
		"  :steer pirate uses dose 0.4",
	]);
	assert.equal(lines[0], "\x1b[32m✓\x1b[39m \x1b[1mlearned pirate\x1b[22m\x1b[37m · 16/18 good @0.4\x1b[39m\x1b[37m · 1h 19m\x1b[39m");
	assert.equal(lines[5], "  \x1b[36m:steer pirate\x1b[39m\x1b[35m uses dose 0.4\x1b[39m");
	const cal = (calibration: any, steer: any = null) => ({ ...LEARNED, result: { ...(LEARNED.result as any), calibration, steer } }) as LearnState;
	const failed = jobEntryLines(cal({ error: "HTTP 500: busy" }), look()).map(plain);
	assert.equal(failed[0], "✓ learned pirate · not calibrated · 1h 19m");
	assert.deepEqual(failed.slice(-2), ["  ✓ calibrate   16/18 good @0.4 · 1h 10m", "  :concept calibrate pirate runs it again"]);
	for (let width = 1; width <= 160; width++) assert.ok(jobEntryLines(LEARNED, look(width)).every((l) => visibleWidth(l) <= width), String(width));
});

test("a failed or stopped job: ✗, how it ended and why; how to run it again in top's words", () => {
	const failed = { ...LEARNED, phase: "failed", outcome: "failed", error: "the model gave no JSON after 3 tries", updated: 217, result: null,
		steps: [{ label: "corpus", status: "failed", summary: null, started: 0, ended: 217 }, { label: "unload", status: "pending" }] } as LearnState;
	assert.deepEqual(jobEntryLines(failed, look()).map(plain), ["✗ learn pirate failed · the model gave no JSON after 3 tries · 3m 37s", '  :concept learn pirate "talking like a pirate" starts it again']);
	assert.equal(plain(jobEntryLines({ ...failed, outcome: "interrupted", error: null, updated: undefined }, look())[0]), "✗ learn pirate interrupted");
	const again = (more: object) => nextStep({ ...failed, description: undefined, corpus: undefined, ...more } as LearnState).join("");
	assert.equal(again({ corpus: { source: "shipped", stored: true } }), ":concept learn pirate starts it again");
	assert.equal(again({ supplied: "/u/texts/pirate" }), ":concept learn pirate --corpus /u/texts/pirate starts it again");
	assert.equal(again({}), ":concept learn pirate <what it means> starts it again");
	assert.equal(again({ kind: "calibrate" }), ":concept calibrate pirate runs it again");
});

test("a calibrate job: its lines running, its outcome and its finished lines", () => {
	const running: LearnState = { kind: "calibrate", job: "a-calibrate-1", name: "anime-nerd", phase: "calibrating", progress: 0.5, eta: 1000 + 4 * 60,
		started: 900, steps: [{ label: "calibrate", status: "running", n: 25, total: 51, started: 900 }] };
	const w = learnWidgetLines(running, 1000);
	assert.match(w[0], /^calibrating anime-nerd · █{10}░{10} 50% · about 4 min left$/);
	assert.match(w[1], /▸ calibrate .* 25\/51 · 1m 40s$/);
	const done: LearnState = { ...running, outcome: "done", phase: "done", updated: 2770, result: { calibration: CAL },
		steps: [{ label: "calibrate", status: "done", summary: "16/18 good @0.4", started: 900, ended: 2770 }] };
	assert.equal(jobOutcome(done), "16/18 good @0.4");
	assert.equal(jobOutcome({ ...done, result: { calibration: LOW } }), "8/18 good @0.2");
	assert.equal(calibrationOutcome({ error: "stopped" }), "not calibrated");
	assert.deepEqual(jobEntryLines(done, look()).map(plain), ["✓ calibrated anime-nerd · 16/18 good @0.4 · 31m 10s",
		"  ✓ calibrate   0.2 2/18 · 0.3 11/18 · 0.4 16/18 · 0.6 15/18 · 0.8 4/18 · 31m 10s", "  :steer anime-nerd uses dose 0.4"]);
	const lens = { kind: "lens-learn", job: "l", name: "M", phase: "done", outcome: "done", result: { lens: "M-1", windows: 11, heldout: { hit10: 0.214, logit_hit10: 0.148 } } } as LearnState;
	assert.equal(jobOutcome(lens), "11 windows · hit@10 0.214 vs logit lens 0.148");
	assert.equal(plain(jobEntryLines(lens, look()).at(-1)!), "  :jlens use M-1");
	// One that stopped: the forms to use what it fitted or to fit on.
	assert.deepEqual(nextStep({ ...lens, outcome: "interrupted", result: undefined, source: "/c", fit: { lens: "M-2" } } as LearnState),
		[":jlens use M-2", " · ", ":jlens learn /c until HH:MM", " resumes the fit"]);
	assert.deepEqual(nextStep({ ...lens, outcome: "failed", result: undefined } as LearnState), [":jlens learn until HH:MM", " starts it again"]);
});

// -- the block in top's dock ---------------------------------------------------------------------------------------

const ev = (i: number): TokenEvent => ({ i, id: 42, text: ` w${i}`, p: 0.8, entropy: 0.6, alts: [[" x", 0.1]], n_layers: 24 });
const KEY = { down: "\x1b[B", right: "\x1b[C", esc: "\x1b", enter: "\r" };
const tick = () => new Promise((r) => setTimeout(r, 0));

/** top's dock with a job on its host (`job`: what the last poll kept; set it to change it), a reply of a few tokens,
 * in a terminal of `rows`; `stops` the jobs stopped (host.cancelJob, answering `answer`). */
function jobDock(rows = 60, over: Record<string, any> = {}) {
	const live: Live = { base: "", clientId: "", level: "on", connected: true, reply: { rid: "r", tokens: [ev(0), ev(1), ev(2)], done: true, prefill: 3, model: "Flash" } };
	const terminal = { rows };
	const s = { job: undefined as LearnState | undefined, stops: [] as string[], answer: { text: "stopping learn pirate: the model is reloaded when it has stopped", level: "info" } };
	const host: any = { live, captions: false, job: () => s.job, cancelJob: async () => (s.stops.push(s.job!.job), s.answer), ...over };
	const d = new Dock({ terminal, requestRender() {} }, TH, host);
	return { d, live, terminal, s, host };
}
/** The running job now: the clock and spinner are the real ones. */
const running = (): LearnState => {
	const now = Date.now() / 1000;
	return { ...RUN, eta: now + 21 * 60, steps: RUN.steps!.map((x) => ({ ...x, started: x.started == null ? x.started : now - 1000 + x.started, ended: x.ended == null ? x.ended : now - 1000 + x.ended })) };
};
const rows = (d: Dock, width = 120) => d.render(width).map((l) => plain(l).slice(2).trimEnd());
const isHead = (l: string) => l.startsWith("learning pirate");

test("the block on the board: its lines at the foot over the key line's rule, the page drawn as in a terminal that much shorter, no chip in the header", () => {
	const { d, s, terminal } = jobDock(60);
	const without = rows(d);
	s.job = running();
	d.invalidate();
	const lines = rows(d), at = lines.findIndex(isHead), n = 11;
	assert.equal(lines.length, 60);
	assert.match(lines[at], new RegExp(`^learning pirate · █+░+ 56% · about 21 min left · chat paused · ${STOP_LABEL.replace("+", "\\+")} stop$`));
	assert.match(lines[at + 6], /^ {2}[⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏] selection {3}█+░+ 7\/18 · selection sweep · 8m 20s$/);
	assert.equal(lines[at + n - 1], "  · reload");
	assert.match(lines[at + n], /^─+$/);                                               // the key line's rule under it
	assert.equal(at + n, 58);
	assert.equal(lines[59], without[59]);                                               // the key line, the last
	assert.doesNotMatch(lines[0], /pirate/);
	// Above the block: the board exactly as a terminal 11 lines shorter draws it.
	s.job = undefined;
	terminal.rows = 60 - n;
	d.invalidate();
	const shorter = rows(d);
	assert.deepEqual([...lines.slice(0, at), ...lines.slice(at + n)], shorter);
	// Every line the screen's width, at every width the dock draws.
	s.job = running();
	for (const [w, r] of [[44, 40], [60, 50], [100, 60], [120, 36], [200, 70]]) {
		terminal.rows = r;
		d.invalidate();
		const out = d.render(w);
		assert.equal(out.length, r);
		for (const l of out) assert.equal(visibleWidth(l), w, `${w}x${r}: ${JSON.stringify(plain(l))}`);
		assert.ok(out.some((l) => isHead(plain(l).slice(2))), `${w}x${r}`);
	}
	d.dispose();
});

test("the block on the attention screen, the Steer page and the idle screen: over the footer, each page drawn as that much shorter", () => {
	const pages: [string, (d: Dock, live: Live) => void][] = [
		["attention", (d) => void (d.attnPage = true)],
		["steer", (d) => void (d.steerPage = true)],
		["idle", (_d, live) => void (live.reply = undefined)],
	];
	for (const [name, open] of pages) {
		const { d, s, terminal, live } = jobDock(56, { steering: async () => ({ error: "none here" }) });
		open(d, live);
		s.job = running();
		const lines = rows(d), at = lines.findIndex(isHead), n = 11;
		assert.ok(at > 0, name);
		const key = name === "steer" ? "C" : STOP_LABEL;
		assert.ok(lines[at].endsWith(` · ${key} stop`), `${name}: ${lines[at]}`);   // the key that works on the page shown
		assert.equal(at + n, name === "idle" ? 55 : 54, name);                         // over the key line (and its rule)
		s.job = undefined;
		terminal.rows = 56 - n;
		d.invalidate();
		assert.deepEqual([...lines.slice(0, at), ...lines.slice(at + n)], rows(d), name);
		d.dispose();
	}
});

test("a short terminal: the block cut so the page keeps the least dock's rows (the running step and head line last), none at that height, the header's chip then", () => {
	const { d, s, terminal } = jobDock(30);
	s.job = running();
	let lines = rows(d);
	const at = lines.findIndex(isHead);
	assert.equal(at, 30 - 3 - (30 - DOCK_MIN_ROWS));                                      // 7 lines over the rule and the one-panel board's two key lines
	assert.deepEqual(lines.slice(at + 1, at + 7).map((l) => l.slice(4).split(" ")[0]), ["load", "presence", "items", "selection", "fluency", "test"]);
	assert.doesNotMatch(lines[0], /pirate/);
	terminal.rows = DOCK_MIN_ROWS + 1;
	d.invalidate();
	lines = rows(d);
	assert.equal(lines.filter((l) => l.includes("pirate")).length, 1);                 // the head line alone
	assert.ok(isHead(lines[DOCK_MIN_ROWS + 1 - 4]));
	terminal.rows = DOCK_MIN_ROWS;
	d.invalidate();
	lines = rows(d);
	assert.ok(!lines.some(isHead));
	assert.match(lines[0], /learning pirate 56% · 21 min left$/);                        // the chip remains
	terminal.rows = 12;                                                                    // the mini dock: neither
	d.invalidate();
	assert.ok(!rows(d).some((l) => l.includes("pirate")));
	d.dispose();
});

test("a job that ends: its result stays in the block until a key (which does its own), or a new job; the spinner stops", async () => {
	const { d, s, live } = jobDock(60);
	s.job = running();
	rows(d);
	assert.ok((d as any).spin, "the spinner turns while it runs");
	s.job = { ...LEARNED, job: "j" };
	d.invalidate();
	let lines = rows(d);
	const at = lines.findIndex((l) => l.startsWith("✓ learned pirate"));
	assert.deepEqual(lines.slice(at, at + 6), [
		"✓ learned pirate · 16/18 good @0.4 · 1h 19m",
		"  ✓ corpus      16 pairs, 60 items · style · contrast: plain English · 5m 03s",
		"  ✓ presence    held-out d′ 3.58 at L2 (p 0.005) · 3s",
		"  ✓ test        +2.18 log-odds over control · picked more often, 25% to 44% (a random direction: 28%) · 50s",
		"  ✓ calibrate   0.2 2/18 · 0.3 11/18 · 0.4 16/18 · 0.6 15/18 · 0.8 4/18 · 1 ran 13x the plain length, not g… · 1h 10m",
		"  :steer pirate uses dose 0.4"]);
	assert.match(lines[at + 6], /^─+$/);
	assert.equal((d as any).spin, undefined);
	assert.doesNotMatch(lines[0], /pirate/);
	d.handleInput("h");                                                                    // a key: put away, and it steps a token
	lines = rows(d);
	assert.ok(!lines.some((l) => l.includes("pirate")));
	assert.equal(d.sel, 1);
	assert.equal(live.reply!.tokens.length, 3);
	s.job = { ...running(), job: "j2" };                                                   // a new job: shown
	d.invalidate();
	assert.ok(rows(d).some(isHead));
	d.dispose();
	await tick();
});

test("the stop key from any page asks in the block, y stops; what the stop said there, a failure too; C on the Steer page; not typed into the `:` line", async () => {
	const { d, s } = jobDock(60, { command: async () => ({ text: "", level: "info" }) });
	s.job = running();
	const head = () => rows(d).find(isHead)!;
	for (const key of ["\x1bx", "≈"]) {
		d.handleInput(key);
		assert.match(head(), / · stop\? y$/, JSON.stringify(key));
		assert.equal(rows(d).filter((l) => /stop\?/.test(l)).length, 1);
		d.handleInput(KEY.down);                                                           // any other key: called off
		assert.ok(head().endsWith(`${STOP_LABEL} stop`));
	}
	d.handleInput("y");
	await tick();
	assert.deepEqual(s.stops, []);
	// Typed into the `:` line, the stop key asks; the field keeps what was typed.
	d.handleInput(":");
	d.handleInput("s");
	d.handleInput("≈");
	assert.match(head(), / · stop\? y$/);
	assert.match(rows(d).at(-1)!, /^:s/);
	d.handleInput("y");
	await tick();
	assert.deepEqual(s.stops, ["j"]);
	let lines = rows(d), at = lines.findIndex(isHead);
	assert.match(lines[at], / · stopping…$/);
	assert.equal(lines[at + 1], "  stopping learn pirate: the model is reloaded when it has stopped");
	assert.ok(!lines.slice(0, at).some((l) => /stopping/.test(l)));
	d.handleInput(KEY.esc);
	assert.ok(!rows(d).some((l) => l.startsWith("  stopping learn")));                   // until a key
	assert.match(head(), / · stopping…$/);
	// A stop refused: said in the block in the error colour, the stop key offered again.
	s.answer = { text: "the server said no", level: "error" };
	(d as any).stopping = undefined;
	d.handleInput("≈");
	d.handleInput("y");
	await tick();
	lines = rows(d);
	at = lines.findIndex(isHead);
	assert.equal(lines[at + 1], "  the server said no");
	assert.ok(d.render(120).some((l) => l.includes((d as any).theme.fg("error", "the server said no"))));
	assert.ok(lines[at].endsWith(`${STOP_LABEL} stop`));
	// C asks on the Steer page alone; on the board it is not the stop's.
	d.handleInput("C");
	assert.ok(!head().includes("stop? y"));
	d.steerPage = true;
	d.handleInput("C");
	assert.match(head(), / · stop\? y$/);
	// A `:` command that starts a job says nothing on the `:` line: the block says it.
	d.steerPage = false;
	d.handleInput(KEY.down);
	d.handleInput(":");
	d.handleInput("x");
	d.handleInput(KEY.enter);
	await tick();
	assert.ok(!/^:|…/.test(rows(d).at(-1)!), rows(d).at(-1)!);
	d.dispose();
});

test("the spinner's tick draws the block's lines alone into the last frame; anything else new, a whole draw", () => {
	const { d, s, host } = jobDock(60);
	let clock = 0;
	host.now = () => clock;
	s.job = running();
	let paints = 0;
	const paint = (d as any).paint.bind(d);
	(d as any).paint = (w: number, h: number) => (paints++, paint(w, h));
	const first = d.render(120);
	assert.equal(paints, 1);
	clock += 1000;
	(d as any).spun = true;
	const spun = d.render(120);
	assert.equal(paints, 1);
	assert.equal(spun.length, 60);
	const at = spun.findIndex((l) => isHead(plain(l).slice(2)));
	assert.deepEqual(spun.slice(0, at), first.slice(0, at));
	assert.deepEqual(spun.slice(at + 11), first.slice(at + 11));
	d.invalidate();
	d.render(120);
	assert.equal(paints, 2);
	d.dispose();
});
