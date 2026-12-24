import assert from "node:assert/strict";
import { test } from "node:test";
import { type LensLearnPlan, type LensStatus, LENS_SUBCOMMANDS, lensLearnAsk, lensLearnNoFit, lensStatusText, lensUseText, parseLensArgs, resolveLensPath } from "../jlens.ts";

test("parseLensArgs: status, help alone; learn [PATH] until HH:MM | windows N [fresh]; use NAME; on, off; errors in top's words", () => {
	assert.deepEqual(parseLensArgs(""), { cmd: "status" });
	for (const c of ["status", "help"] as const) assert.deepEqual(parseLensArgs(c), { cmd: c });
	assert.deepEqual(parseLensArgs("STATUS"), { cmd: "status" });
	assert.deepEqual(parseLensArgs("learn until 07:30"), { cmd: "learn", until: "07:30" });
	assert.deepEqual(parseLensArgs("learn until 7:05"), { cmd: "learn", until: "07:05" });
	assert.deepEqual(parseLensArgs("learn ~/my notes/pi until 23:59 fresh"), { cmd: "learn", path: "~/my notes/pi", until: "23:59", fresh: true });
	assert.deepEqual(parseLensArgs("learn book.txt windows 3"), { cmd: "learn", path: "book.txt", windows: 3 });
	assert.deepEqual(parseLensArgs("learn windows 2 until 06:00"), { cmd: "learn", windows: 2, until: "06:00" });
	assert.deepEqual(parseLensArgs("use m-learned-20261015"), { cmd: "use", name: "m-learned-20261015" });
	assert.deepEqual(parseLensArgs("use help"), { cmd: "help" });                       // help, not a lens named help
	assert.deepEqual(parseLensArgs("off"), { cmd: "use", name: "logit" });               // the server's name for the logit lens
	assert.deepEqual(parseLensArgs("ON"), { cmd: "use", name: "jlens" });                // the server picks which J-lens
	const err = (args: string) => {
		const a = parseLensArgs(args);
		assert.equal(a.cmd, "error");
		return (a as { error: string }).error;
	};
	assert.equal(err("learn"), "say until when: :jlens learn [PATH] until HH:MM (or windows N); the model is unloaded until then");
	assert.equal(err("learn until 7pm"), 'until takes a time, HH:MM (24-hour), not "7pm"');
	assert.equal(err("learn until 24:00"), 'until takes a time, HH:MM (24-hour), not "24:00"');
	assert.equal(err("learn windows 0"), 'windows takes a count from 1 to 10000, not "0"');
	assert.equal(err("learn until 07:30 ~/notes"), '"~/notes" after the path: :jlens learn [PATH] until HH:MM (or windows N)');
	assert.equal(err("use a b"), ":jlens use takes one lens name (:jlens lists them)");
	assert.equal(err("use ../x"), '"../x" is not a lens name');
	assert.equal(err("on x"), ":jlens on takes no arguments");
	assert.equal(err("status now"), ":jlens status takes no arguments");
	assert.equal(err("fit"), 'unknown subcommand "fit"');
	assert.deepEqual(LENS_SUBCOMMANDS, ["status", "on", "off", "use", "learn", "help"]);
	assert.equal(resolveLensPath("~/notes", "/work", "/Users/me"), "/Users/me/notes");
	assert.equal(resolveLensPath("docs", "/work", "/Users/me"), "/work/docs");
	assert.equal(resolveLensPath("/abs/book.txt", "/work", "/Users/me"), "/abs/book.txt");
});

const SERVED = "Flash";
const LEARNED = { name: `${SERVED}-learned-20261015`, in_use: false, hit10: 0.231 };
const SHIPPED = { name: "Flash-4bit", in_use: true };
const LOGIT = { name: "logit", in_use: false, hit10: 0.148, logit: true };
const TWO: LensStatus = { model: SERVED, installed: true, path: "/l/Flash-4bit", candidates: [LEARNED, LOGIT, SHIPPED] };

test("lensStatusText: one line, the J-lens in use, the others best first, what goes further", () => {
	assert.equal(lensStatusText(TWO), `J-lens for Flash: Flash-4bit · also: ${SERVED}-learned-20261015 hit@10 0.231`);
	assert.equal(lensStatusText({ ...TWO, candidates: [SHIPPED] }), "J-lens for Flash: Flash-4bit");
	assert.equal(lensStatusText({ model: "m", installed: true, path: "/l/m/neuronpedia" }), "J-lens for m: neuronpedia");
	const off: LensStatus = { model: SERVED, installed: false, path: null, candidates: [LEARNED, { ...LOGIT, in_use: true }, { ...SHIPPED, in_use: false }] };
	assert.equal(lensStatusText(off), `J-lens off for Flash (the logit lens) · lenses: ${SERVED}-learned-20261015 hit@10 0.231 · Flash-4bit · :jlens on`);
	assert.equal(lensStatusText({ model: "m", installed: false, path: null }), "no J-lens for m: :jlens learn until HH:MM");
	assert.equal(lensStatusText({ model: SERVED, installed: false, path: null, candidates: [LEARNED] }),
		`no J-lens for Flash · lenses: ${SERVED}-learned-20261015 hit@10 0.231 · :jlens use NAME`);
});

test("lensUseText: one line, from the next token, once tracing starts, or what the model reads where the lens did not load", () => {
	assert.equal(lensUseText({ model: SERVED, lens: LEARNED.name, was: "Flash-4bit", live: LEARNED.name }), `J-lens for Flash: ${LEARNED.name} (was Flash-4bit) · from the next token`);
	assert.equal(lensUseText({ model: SERVED, lens: "logit", was: "Flash-4bit", live: "logit" }), "J-lens off for Flash (was Flash-4bit) · from the next token");
	assert.equal(lensUseText({ model: SERVED, lens: "Flash-4bit", was: "Flash-4bit" }), "J-lens for Flash: Flash-4bit · read once tracing starts");
	assert.equal(lensUseText({ model: SERVED, lens: "Flash-4bit", was: "logit", live: "logit" }), "Flash-4bit did not load: Flash reads logit (the server log says why)");
});

const PLAN: LensLearnPlan = { model: SERVED, until: "07:30", windows: null, estimate: { d_model: 2560, layers: 48, min_per_window: 45, overhead_min: 14.4 },
	windows_estimate: 9, source: null, kind: "default", resume: 0, lens: `${SERVED}-learned-20261014` };

test("lensLearnAsk: on what, until when, the model unloaded, about how many windows · y starts", () => {
	assert.equal(lensLearnAsk(PLAN), "jlens learn on the default corpus until 07:30: Flash unloaded, chat paused, about 9 windows · y starts");
	assert.equal(lensLearnAsk({ ...PLAN, kind: "txt", source: "/me/book.txt", until: null, windows: 3, windows_estimate: 3, resume: 5 }),
		"jlens learn on /me/book.txt 3 windows: Flash unloaded, chat paused, about 3 windows, resumes 5 done · y starts");
	assert.equal(lensLearnAsk({ ...PLAN, resume: 5 }, true), lensLearnAsk(PLAN));               // fresh: the 5 done are not resumed
	assert.equal(lensLearnAsk({ ...PLAN, windows: 1, windows_estimate: null }), "jlens learn on the default corpus until 07:30 or 1 window: Flash unloaded, chat paused · y starts");
});

test("a lens learn whose deadline no window fits before is said before it is asked", () => {
	const p = { model: "M", until: "17:10", windows_estimate: 0, kind: "default", lens: "M-learned", estimate: { d_model: 1, layers: 1, min_per_window: 76.6, overhead_min: 5 } } as const;
	assert.equal(lensLearnNoFit(p), "no window fits before 17:10 (about 77 min a window)");
	assert.equal(lensLearnNoFit({ ...p, windows_estimate: 3 }), undefined);
	assert.equal(lensLearnNoFit({ ...p, until: null, windows: 2, windows_estimate: 2 }), undefined);
});
