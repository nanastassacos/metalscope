import assert from "node:assert/strict";
import { test } from "node:test";
import { JOB_MINUTES, calibrationTag, doseRow, fittingCalibration, jobMinutes, learnTime, notLearnedText, parseLibrary, parseConceptArgs, parseConcepts,
	parseLearnArgs, sayWhatText } from "../concept.ts";
import { CAL, LOW, calConcept, chatConcept, terseJson } from "./fixtures/concepts.ts";
import { answerText, parseExamples, parseSteering } from "../steerpage.ts";
import { addSpans, timeSpan } from "../args.ts";

test("timeSpan: minutes up to 90, hours past it, to the half hour", () => {
	assert.equal(timeSpan([5, 35]), "5 to 35 min");
	assert.equal(timeSpan([60, 90]), "60 to 90 min");
	assert.equal(timeSpan([20, 120]), "20 min to 2 h");
	assert.equal(timeSpan([180, 360]), "3 to 6 h");
	assert.equal(timeSpan(addSpans([60, 90], [180, 360])), "4 to 7.5 h");   // a ds4 learn and its calibration
	assert.equal(timeSpan([26, 26]), "26 min");                                 // one measured figure
	assert.equal(timeSpan([90, 90]), "90 min");
	assert.equal(timeSpan([180, 180]), "3 h");
});

test("job times: the served model's measured figure from the one table, the backend's range for any other model", () => {
	assert.deepEqual(jobMinutes("omlx", "Qwen3.6-35B-A3B-MLX-4bit"), { learn: [5, 5], calibrate: [20, 20], whole: [26, 26], measured: "Qwen3.6" });
	assert.equal(learnTime("omlx", "Qwen3.6-35B-A3B-MLX-4bit"), "26 min (measured on Qwen3.6)");
	assert.equal(learnTime("omlx", "Qwen3.6-35B-A3B"), "26 min (measured on Qwen3.6)");     // a checkpoint's name too
	assert.equal(learnTime("ds4", "DeepSeek-V4.1-Flash-ds4-q2"), "4 to 7.5 h (measured on DeepSeek V4.1)");
	// Others: the range, and where.
	assert.equal(learnTime("omlx", "Qwen3.8-Flash-Next-oQ4e-mtp"), "25 min to 2.5 h on oMLX");
	assert.equal(learnTime("omlx"), "25 min to 2.5 h on oMLX");
	assert.equal(learnTime("ds4", "Qwen3.8-Flash-Next-ds4-q4k"), "4 to 7.5 h on ds4");
	// A measured row belongs to its backend: Qwen3.6 on ds4 is not the oMLX run.
	assert.equal(jobMinutes("ds4", "Qwen3.6-35B-A3B").measured, undefined);
	// Every backend has a range row (a model of its own never falls through).
	for (const b of ["omlx", "ds4", "llama"] as const) assert.ok(JOB_MINUTES.some((r) => r.backend === b && !r.model), b);
});

test("a pulled concept's strings (title, description, its test chats) are shown with their control characters as ·", () => {
	const osc = "\x1b]8;;http://x\x07";
	const [c] = parseConcepts({ concepts: [{ name: "calm", title: `${osc}Calm`, error: osc }] });
	assert.deepEqual([c.title, c.error], ["·]8;;http://x·Calm", "·]8;;http://x·"]);
	const [s] = parseSteering({ concepts: [{ name: "calm", title: `${osc}Calm`, description: osc }] }, "m").concepts;
	assert.deepEqual([s.title, s.description], ["·]8;;http://x·Calm", "·]8;;http://x·"]);
	const ex = parseExamples({ conversations: [{ title: osc, turns: [{ user: osc, plain: { text: osc }, steered: { text: osc } }] }] });
	assert.deepEqual([ex.turns[0].conv, ex.turns[0].user, ex.turns[0].plain.text, ex.turns[0].steered.text], Array(4).fill("·]8;;http://x·"));
});

test("a test chat's reply without its thinking, in either format's marks (<think>…</think>, Mistral 5 Nano's [THINK]…[/THINK])", () => {
	assert.equal(answerText("<think>hm</think>\n\nPancakes."), "Pancakes.");
	assert.equal(answerText("<think>hm[/THINK]Pancakes."), "Pancakes.");                   // calibrate's _shown on Nano
	assert.equal(answerText("[THINK]hm[/THINK]Pancakes.[THINK]again[/THINK]"), "Pancakes.");
	assert.equal(answerText("[THINK]still going"), "(no answer, only thinking)");
	// Muse Glimmer's marks hold regex characters (|): read as text, so a plain < | > in an answer stays
	assert.equal(answerText(" to=self<|message|>hm<|eom|><|start|>assistant to=user<|message|>Pancakes."), "Pancakes.");
	assert.equal(answerText("Flip at 3 > 2 | message <once>."), "Flip at 3 > 2 | message <once>.");
	assert.equal(answerText("Plain."), "Plain.");
	// One rule with grading (draw.ts thinkChanges): a mark the answer quotes after its thinking ended stays
	assert.equal(answerText("hm</think>Use </think> to close."), "Use </think> to close.");
	assert.equal(answerText("Mix.<think>hm</think> Flip."), "Mix. Flip.");
});

test("the fluency edge: parsed; null without a ladder", () => {
	const parsed = parseConcepts({ concepts: [
		{ name: "fluffy", reader: { layer: 3, strength: 0.4 }, generation: { edge: 1.6 } },
		{ name: "nogen", reader: { layer: 3, strength: 0.4 } },
	] });
	assert.equal(parsed[0].generation!.edge, 1.6);
	assert.equal(parsed[1].generation, null);
});

test("parseConcepts: a chat calibration (version 4) is kept when well formed; else null", () => {
	const c = calConcept(CAL).calibration!;
	assert.deepEqual({ ...c, strengths: c.strengths.length }, { layer: 20, dose: 0.4, good: 16, turns: 18, strengths: 5 });
	assert.deepEqual(c.strengths[4], { dose: 0.8, good: 4, turns: 18, coherence: 1.6 });
	assert.deepEqual(calConcept({ ...CAL, strengths: [{ ...CAL.strengths[4], coherence: null, runaway: 12.3 }] }).calibration!.strengths,
		[{ dose: 0.8, good: 4, turns: 18, coherence: null, runaway: 12.3 }]);
	// Not well formed: none, an older version 3, a layer that isn't a number, no turns, no good count.
	for (const bad of [null, { ...CAL, version: 3 }, { ...CAL, layer: "20" }, { ...CAL, turns: 0 }, { ...CAL, good: undefined }])
		assert.equal(calConcept(bad).calibration, null, JSON.stringify(bad));
	const partial = { ...CAL, strengths: [CAL.strengths[0], { ...CAL.strengths[1], good: undefined }] };
	assert.equal(calConcept(partial).calibration!.strengths.length, 1);         // a dose missing a count is left out
});

test("fittingCalibration: kept only when made steering at the layer :steer steers now", () => {
	const c = calConcept(CAL);
	assert.equal(fittingCalibration(c), c.calibration);                                     // reader L20, made at L20
	assert.equal(fittingCalibration(calConcept(CAL, 22)), null);                            // the reader moved to L22
	assert.equal(fittingCalibration(calConcept(null)), null);
	assert.equal(fittingCalibration({ ...c, reader: null }), null);                          // no steer layer
});

test("calibrationTag: good replies at the default dose, or why there are none", () => {
	assert.equal(parseConcepts(terseJson(null))[0].steer, null);
	assert.equal(calibrationTag(chatConcept()), " · chat: 16/18 good @0.4");
	assert.equal(calibrationTag(chatConcept(LOW)), " · chat: 8/18 good @0.2");
	assert.equal(calibrationTag(calConcept(CAL, 22)), " · calibrated at L20, now L22: re-run :concept calibrate fluffy");
	assert.equal(calibrationTag(calConcept(null)), " · not calibrated for chat");
	assert.equal(calibrationTag({ ...calConcept(null), reader: null }), "");   // nothing to steer: no tag
});

test("doseRow: every dose tried, ascending, good replies of how many; a runaway dose says so; the default dose not dim", () => {
	const cal = calConcept({ ...CAL, strengths: [CAL.strengths[3], { ...CAL.strengths[4], good: 0, coherence: null, runaway: 12.6 }, CAL.strengths[2],
		{ ...CAL.strengths[1], runaway: 7 }] }).calibration!;
	const row = doseRow(cal);
	assert.equal(row.map((p) => p.t).join(""), "0.3 11/18, ran 7x the plain length · 0.4 16/18 · 0.6 15/18 · 0.8 ran 13x the plain length, not graded");
	assert.deepEqual(row.filter((p) => !p.c).map((p) => p.t), ["0.4 16/18"]);
});

/** The library as the server sends it (web.py _library); one without a name is dropped. */
const LIBRARY = { library: [
	{ name: "angry", title: "Angry", description: "Feeling angry.", writer: "Claude Fable 5.1 (by hand)", texts: "texts: hand-written by Claude Fable 5.1 (2026-10-06)" },
	{ name: "joyful", title: "Joyful", description: "Feeling joyful: delight.", writer: "Claude Fable 5.1 (by hand)", texts: "texts: hand-written by Claude Fable 5.1 (2026-10-06)" },
	{ title: "no name" }] };

test("notLearnedText: a library concept says how to learn it and how long; another name, what is learned here", () => {
	const list = { model: "m", concepts: [chatConcept()], library: parseLibrary(LIBRARY) };
	assert.deepEqual(list.library, ["angry", "joyful"]);
	assert.equal(notLearnedText("joyful", list, "omlx"), "joyful is not learned on m yet: :concept learn joyful, about 25 min to 2.5 h on oMLX");
	assert.equal(notLearnedText("joyful", list), "joyful is not learned on m yet: :concept learn joyful");   // no job times (a backend without them)
	assert.equal(notLearnedText("joyful", list, "ds4"), "joyful is not learned on m yet: :concept learn joyful, about 4 to 7.5 h on ds4");
	// A model with a measured time: that figure, not the backend's range.
	assert.equal(notLearnedText("joyful", { ...list, model: "DeepSeek-V4.1-Flash-ds4-q2" }, "ds4"),
		"joyful is not learned on DeepSeek-V4.1-Flash-ds4-q2 yet: :concept learn joyful, about 4 to 7.5 h (measured on DeepSeek V4.1)");
	assert.equal(notLearnedText("nope", list), "nope is not learned on m and is not in the library (learned here: fluffy)");
	assert.equal(notLearnedText("nope", { ...list, concepts: [] }), "nope is not learned on m and is not in the library (learned here: none)");
});

test("parseLearnArgs: a name and a description", () => {
	assert.deepEqual(parseLearnArgs('crunchy "crisp, brittle textures"'), { kind: "start", name: "crunchy", description: "crisp, brittle textures" });
	assert.deepEqual(parseLearnArgs("crunchy crisp textures that snap"), { kind: "start", name: "crunchy", description: "crisp textures that snap" });
	assert.deepEqual(parseLearnArgs(""), { kind: "help" });
	assert.equal(parseLearnArgs(`${"a".repeat(96)} x`).kind, "start");
	assert.deepEqual(parseLearnArgs(`${"a".repeat(97)} x`),
		{ kind: "error", message: `"${"a".repeat(97)}" is not a usable name: letters, digits, _ . - only, at most 96 characters` });
	// No description: a library concept, learned from its texts or its saved description (the server says which).
	assert.deepEqual(parseLearnArgs("fluffy"), { kind: "start", name: "fluffy", description: "" });
	assert.match(sayWhatText("crunchy"), /^say what crunchy means: :concept learn crunchy <one line, .*> \(no description is saved for it\)$/);
	assert.equal(parseLearnArgs("../x something").kind, "error");
	// A name that reads as a number is refused: :steer would take it as a dose, so it could never be steered.
	for (const n of ["1984", "1e3", "0.5"])
		assert.deepEqual(parseLearnArgs(`${n} a year`), { kind: "error", message: `"${n}" reads as a number, and :steer takes a number as a dose, so it cannot name a concept: pick a name with a letter in it` }, n);
	assert.equal(parseLearnArgs("r2d2 robot voice").kind, "start");             // digits beside letters are fine
});

test("parseLearnArgs: --corpus DIR after the rest; --pass is gone", () => {
	assert.deepEqual(parseLearnArgs("kept --corpus ~/my texts/kept"), { kind: "start", name: "kept", description: "", corpus: "~/my texts/kept" });
	for (const [args, why] of [["kept --corpus", "needs a value"], ["kept --pass 9", "unknown option"], ["kept --dose 3", "unknown option"]])
		assert.match((parseLearnArgs(args) as { message: string }).message, new RegExp(why), args);
	assert.match((parseConceptArgs("calibrate anime-nerd --pass 12") as { error: string }).error, /unknown option "--pass" \(this takes none\)/);
});

test("parseConceptArgs: the library, its jobs, and errors", () => {
	assert.deepEqual(parseConceptArgs(""), { cmd: "list" });
	for (const c of ["list", "help"] as const) assert.deepEqual(parseConceptArgs(c), { cmd: c });
	// The job words (jobs, cancel): here they are names, never a subcommand.
	assert.deepEqual(parseConceptArgs("jobs"), { cmd: "overview", name: "jobs" });
	assert.deepEqual(parseConceptArgs("show"), { cmd: "overview", name: "show" });       // not a subcommand: a name, refused by learn
	assert.match((parseConceptArgs("show fluffy") as any).error, /unknown subcommand "show"/);
	assert.deepEqual(parseConceptArgs("example"), { cmd: "overview", name: "example" });     // no subcommand now: a name
	assert.match((parseConceptArgs("example scaly") as any).error, /unknown subcommand "example"/);
	assert.deepEqual(parseConceptArgs('learn otaku "dramatic anime speech"'), { cmd: "learn", name: "otaku", description: "dramatic anime speech" });
	assert.deepEqual(parseConceptArgs("calibrate anime-nerd"), { cmd: "calibrate", name: "anime-nerd" });
	// help: alone, for one subcommand either way round, or a subcommand missing its name.
	assert.deepEqual(parseConceptArgs("help"), { cmd: "help" });
	for (const a of ["calibrate help", "help calibrate", "calibrate", "CALIBRATE Help"]) assert.deepEqual(parseConceptArgs(a), { cmd: "help" }, a);
	assert.deepEqual(parseConceptArgs("learn"), { cmd: "help" });
	assert.deepEqual(parseConceptArgs("learn fluffy"), { cmd: "learn", name: "fluffy", description: "" });     // a library concept
	assert.deepEqual(parseConceptArgs("learn kind speech that will help you"), { cmd: "learn", name: "kind", description: "speech that will help you" });
	assert.deepEqual(parseConceptArgs("angry"), { cmd: "overview", name: "angry" });      // a bare name: its overview
	for (const [bad, why] of [["adopt x", /unknown subcommand "adopt"/], ["list all", /:concept list takes no arguments/], ["help adopt", /:concept help takes one subcommand/],
		["calibrate help now", /help goes alone: :concept calibrate help/],
		["calibrate a/b", /not a concept name/], ["calibrate list", /"list" is a subcommand, not a concept: :concept list/],
		["calibrate jobs", /"jobs" is a command word, not a concept$/], ["calibrate list", /"list" is a subcommand/], ["learn list", /"list" is a command word/],
		["calibrate anime-nerd 0.4", /:concept calibrate takes one concept \(it searches the doses itself\)/]] as [string, RegExp][]) {
		const r = parseConceptArgs(bad);
		assert.equal(r.cmd, "error", bad);
		if (r.cmd !== "error") continue;
		assert.match(r.error, why, bad);
	}
});

test("command words cannot name a concept; descriptions keep inner quotes; subcommands in any case", () => {
	for (const n of ["list", "status", "help", "show", "off", "none", "jobs", "cancel", "replay"]) {
		const a = parseLearnArgs(`${n} something it means`);
		assert.equal(a.kind, "error", n);
		if (a.kind === "error") assert.match(a.message, new RegExp(`^"${n}" is a command word, so it cannot name a concept`), n);
	}
	for (const n of ["hold", "meter", "dose", "until"]) assert.equal(parseLearnArgs(`${n} something it means`).kind, "start", n);   // not :steer words
	// :concept learn status: a reserved name.
	const r = parseConceptArgs("learn status means x");
	assert.equal(r.cmd, "error");
	if (r.cmd === "error") assert.match(r.error, /^"status" is a command word/);
	assert.deepEqual(parseLearnArgs('x "a" "b"'), { kind: "start", name: "x", description: '"a" "b"' });
	assert.deepEqual(parseLearnArgs('x "dramatic, high intensity"'), { kind: "start", name: "x", description: "dramatic, high intensity" });
	assert.deepEqual(parseConceptArgs("LIST"), { cmd: "list" });
	assert.deepEqual(parseConceptArgs('calibrate "fluffy"'), { cmd: "calibrate", name: "fluffy" });
	assert.deepEqual(parseConceptArgs('"fluffy"'), { cmd: "overview", name: "fluffy" });
	const u = parseConceptArgs("fluffy now");
	assert.equal(u.cmd, "error");
	if (u.cmd === "error") assert.equal(u.error, 'unknown subcommand "fluffy"');
});
