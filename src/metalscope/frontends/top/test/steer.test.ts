import assert from "node:assert/strict";
import { test } from "node:test";
import { type ConceptInfo, parseConcepts } from "../concept.ts";
import { type SteerPart, brokeText, parseSteerArgs, steerFromProfile, steerFromWordOp, steerHeader, steerLabel, steerState, steeringText } from "../steer.ts";
import { calConcept, chatConcept, info, terseJson } from "./fixtures/concepts.ts";

const errOf = (a: ReturnType<typeof parseSteerArgs>) => ("error" in a ? a.error : undefined);

test("parseSteerArgs: forms and errors", () => {
	assert.deepEqual(parseSteerArgs(""), { cmd: "status" });
	assert.deepEqual(parseSteerArgs("off"), { cmd: "off" });
	assert.deepEqual(parseSteerArgs("fluffy"), { cmd: "set", parts: [{ name: "fluffy" }] });
	assert.deepEqual(parseSteerArgs("fluffy 1.5"), { cmd: "set", parts: [{ name: "fluffy", dose: 1.5 }] });
	assert.deepEqual(parseSteerArgs("fluffy@0.4"), { cmd: "set", parts: [{ name: "fluffy", dose: 0.4 }] });
	assert.deepEqual(parseSteerArgs("fluffy@0.001"), { cmd: "set", parts: [{ name: "fluffy", dose: 0.001 }] });
	assert.match(errOf(parseSteerArgs("fluffy 9"))!, /dose/);
	assert.match(errOf(parseSteerArgs("flu ffy"))!, /dose/);             // two words: the second is read as a dose (or a mode)
	assert.match(errOf(parseSteerArgs("fl/uffy"))!, /not a concept name/);
	// A number where a concept goes is a dose with no concept: refused, never a word vector named "0.5".
	for (const [bad, head] of [["0.5", "0.5"], ["fluffy +0.5", "0.5"], ["fluffy + 0.5", "0.5"], ["0.5@0.4", "0.5"], ["fluffy 0.4 + -1", "-1"]])
		assert.match(errOf(parseSteerArgs(bad))!, new RegExp(`^${head.replace(".", "\\.")} is a dose, not a concept: `), bad);
	assert.equal(errOf(parseSteerArgs("fluffy +0.5")), "0.5 is a dose, not a concept: a dose follows its concept, :steer fluffy 0.5 or :steer fluffy@0.5");
	assert.deepEqual(parseSteerArgs("r2d2 0.5"), { cmd: "set", parts: [{ name: "r2d2", dose: 0.5 }] });   // digits in a name are fine
	// A dose below 0.001 changes nothing: refused.
	for (const tiny of ["fluffy@0.0001", "fluffy 0.0005", "a@0.4+b@0.0009"]) assert.match(errOf(parseSteerArgs(tiny))!, /below 0\.001: too small to change anything$/, tiny);
	assert.match(errOf(parseSteerArgs("fluffy@0"))!, /dose must be a number from 0\.001 to 4/);
	assert.deepEqual(parseSteerArgs("status"), { cmd: "status" });
	assert.deepEqual(parseSteerArgs("list"), { cmd: "set", error: ":steer list is not a form: the concepts are :concept list" });
	assert.deepEqual(parseSteerArgs("help"), { cmd: "help" });
	assert.equal(errOf(parseSteerArgs("fluffy 0.5 extra")), '"extra" is not a dose');
});

test("parseSteerArgs: combinations and per-concept dose; misplaced words are errors", () => {
	assert.deepEqual(parseSteerArgs("angry+robotic"), { cmd: "set", parts: [{ name: "angry" }, { name: "robotic" }] });
	assert.deepEqual(parseSteerArgs("angry@0.4+robotic@0.8"), { cmd: "set", parts: [{ name: "angry", dose: 0.4 }, { name: "robotic", dose: 0.8 }] });
	assert.deepEqual(parseSteerArgs("angry + robotic@0.8"), { cmd: "set", parts: [{ name: "angry" }, { name: "robotic", dose: 0.8 }] });
	assert.deepEqual(parseSteerArgs("angry 0.4 + robotic dose:0.8"), { cmd: "set", parts: [{ name: "angry", dose: 0.4 }, { name: "robotic", dose: 0.8 }] });
	// The server's name rule: letters, digits, _ . -, not starting with . or -.
	assert.deepEqual(parseSteerArgs("doubt-48"), { cmd: "set", parts: [{ name: "doubt-48" }] });
	assert.deepEqual(parseSteerArgs("ice-cream"), { cmd: "set", parts: [{ name: "ice-cream" }] });   // a word the server may cut (commands.test.ts)
	// Two words, quoted or not, are no word steer: the second is read as a dose.
	for (const bad of ['"ice cream"', "ice cream", "“ice cream”"]) assert.equal(errOf(parseSteerArgs(bad)), `"cream" is not a dose`, bad);
	assert.deepEqual(parseSteerArgs("_x.y"), { cmd: "set", parts: [{ name: "_x.y" }] });
	for (const bad of [".hidden", "-.x", "-"]) assert.match(errOf(parseSteerArgs(bad))!, /not a concept name/, bad);
	// A word after a concept that is not a dose is an error, whatever it is: steering is constant, the dose its only setting.
	for (const [bad, word] of [["fluffy hold:0.6", "hold:0.6"], ["fluffy@0.4 hold", "hold"], ["fluffy meter:9", "meter:9"], ["robotic + fluffy fade", "fade"],
		["fluffy constant", "constant"], ["hold fluffy", "fluffy"]] as [string, string][])
		assert.equal(errOf(parseSteerArgs(bad)), `"${word}" is not a dose`, bad);
	// :steer's own words go alone.
	for (const [bad, why] of [["off junk", /off goes alone: :steer off/], ["list all", /:steer list is not a form: the concepts are :concept list/], ["fluffy + off", /off goes alone, not as a concept/],
		["fluffy help", /help goes alone/]] as [string, RegExp][])
		assert.match(errOf(parseSteerArgs(bad))!, why, bad);
	for (const [bad, why] of [
		["angry+", /empty concept/], ["angry+angry", /appears twice/], ["angry pulse", /^"pulse" is not a dose$/],
		["angry@0.4 0.5", /dose is given once/], ["angry 0.4 dose:0.5", /dose is given once/], ["a+b+c+d+e+f+g+h+i", /at most 8/],
		["fluffy dose:9", /dose must be a number from 0\.001 to 4/], ["fluffy dose:0.0001", /below 0\.001/], ["fl/uffy hold:1", /not a concept name/],
	] as [string, RegExp][]) {
		const e = errOf(parseSteerArgs(bad));
		assert.ok(e, bad);
		assert.match(e!, why, bad);
	}
});

test("steerHeader and labels: constant parts, the random control; what the Steer page says", () => {
	const part = (name: string, layer: number, strength: number): SteerPart => ({ name, model: "m", layer, strength, source: "profile" });
	const one = steerState([part("angry", 24, 0.4)], "m");
	assert.equal(steerHeader(one), "angry@0.4/24");
	const control = (s: typeof one) => steerHeader({ ...s, parts: s.parts.map((p) => ({ ...p, control: true })) });
	assert.equal(control(one), "random~angry@0.4/24");
	assert.equal(steerLabel(one), "angry@0.4 L24");
	const two = steerState([part("angry", 24, 0.4), part("robotic", 20, 0.8)], "m");
	assert.equal(steerHeader(two), "angry@0.4/24+robotic@0.8/20");
	assert.equal(control(two), "random~angry@0.4/24+random~robotic@0.8/20");
	assert.equal(steerLabel(two), "angry@0.4 L24 + robotic@0.8 L20");
	// Three parts in the order typed; never a per-part setting.
	const three = steerState([part("robotic", 24, 0.8), part("angry", 24, 0.4), part("fluffy", 20, 0.8)], "m");
	assert.equal(steerHeader(three), "robotic@0.8/24+angry@0.4/24+fluffy@0.8/20");
	assert.equal(control(three), "random~robotic@0.8/24+random~angry@0.4/24+random~fluffy@0.8/20");
	assert.doesNotMatch(steerHeader(three), /:meter=/);
	assert.equal(steerLabel(three), "robotic@0.8 L24 + angry@0.4 L24 + fluffy@0.8 L20");
	assert.equal(steeringText(two), "steering angry@0.4 L24 + robotic@0.8 L20");
	assert.equal(steeringText(steerState(two.parts, "m", "few traces"), true), "steering angry@0.4 L24 + robotic@0.8 L20 · warning: few traces");
	assert.equal(steeringText(two, true), steeringText(two));
});

test("the word edit: a word removed or swapped, its forms and header", () => {
	assert.deepEqual(parseSteerArgs("-soccer"), { cmd: "set", parts: [{ name: "soccer", op: "remove" }] });
	assert.deepEqual(parseSteerArgs("soccer>rugby"), { cmd: "set", parts: [{ name: "soccer", op: "remove" }, { name: "rugby", op: "swap" }] });
	assert.deepEqual(parseSteerArgs("soccer>rugby 0.5"), { cmd: "set", parts: [{ name: "soccer", op: "remove" }, { name: "rugby", op: "swap", dose: 0.5 }] });
	assert.deepEqual(parseSteerArgs("-soccer + calm@0.3"), { cmd: "set", parts: [{ name: "soccer", op: "remove" }, { name: "calm", dose: 0.3 }] });
	for (const [bad, why] of [["-soccer 0.3", /takes no dose/], ["-soccer@0.3", /takes no dose/], ["soccer>", /a swap is OLD>NEW/], [">rugby", /a swap is OLD>NEW/],
		["a>b>c", /a swap is OLD>NEW/], ["soccer>soccer", /soccer appears twice/], ["-soccer + soccer", /appears twice/], ["a>b+c>d+e>f+g>h+i", /at most 8/]] as [string, RegExp][])
		assert.match(errOf(parseSteerArgs(bad))!, why, bad);
	const made = { name: "soccer", band: [18, 44] as [number, number] };
	const off = steerFromWordOp({ name: "soccer", op: "remove" }, made, "m");
	const on = steerFromWordOp({ name: "rugby", op: "swap" }, { ...made, name: "rugby" }, "m");
	assert.deepEqual([off.layer, off.band, off.strength, on.layer, on.strength, on.band], [18, [18, 44], 0, 31, 0.7, undefined]);
	const swap = steerState([off, on], "m");
	assert.equal(steerHeader(swap), "remove~soccer/18-44+rugby@0.7/31");
	assert.equal(steerFromWordOp({ name: "rugby", op: "swap", dose: 0.5 }, { ...made, name: "rugby" }, "m").strength, 0.5);
});

test("steerFromProfile: the reader's layer and dose; a concept without a layer, or not read, an error", () => {
	const s = steerFromProfile(info);
	assert.ok(!("error" in s));
	if ("error" in s) return;
	assert.equal(s.layer, 20);
	assert.equal(s.strength, 0.8);
	assert.equal(steerHeader(steerState([s], "m")), "fluffy@0.8/20");
	// No steer layer: it can't be steered here, and learning it again would be refused (its profile exists).
	const noReader = steerFromProfile({ ...info, reader: null });
	assert.deepEqual(noReader, { error: "fluffy can't be steered on m: :concept learn found no layer where it moves the model. :concept fluffy has what was measured; :concept lists the others." });
	assert.ok("error" in steerFromProfile({ ...info, error: "boom" }));
	// Server JSON with holes never reaches the arithmetic.
	const parsed = parseConcepts({ model: "m", concepts: [{ name: "x", reader: { layer: 3, strength: 0.4, concept: null }, steer: { layer: 3, strength: 0.4, basis: "chat" } }, { name: "bad", error: "KeyError" }, { name: "noreader", reader: { layer: null } }] });
	assert.equal(parsed.length, 3);
	assert.deepEqual(parsed[0].reader, { layer: 3 });
	const holed = parseConcepts({ concepts: [{ name: "z", reader: { layer: 3, strength: null } }] });
	assert.equal(holed[0].reader, null);                                     // a reader without its dose is not well formed
	const sparse = steerFromProfile(parsed[0]);
	assert.ok(!("error" in sparse) && sparse.strength === 0.4);
	assert.equal(parsed[1].error, "KeyError");
	assert.equal(parsed[2].reader, null);
});

test("steer default dose: parsed (nullable), used by :steer; not calibrated, a dose given steers", () => {
	const [t] = parseConcepts(terseJson({ layer: 8, strength: 0.4, basis: "chat" }));
	assert.deepEqual(t.steer, { layer: 8, strength: 0.4, basis: "chat" });
	for (const bad of [undefined, null, { layer: 8, strength: null, basis: "chat" }])
		assert.equal(parseConcepts(terseJson(bad))[0].steer, null);
	assert.deepEqual(parseConcepts(terseJson({ layer: 8, strength: 0.5, basis: "chat" }))[0].steer, { layer: 8, strength: 0.5, basis: "chat" });
	const s = steerFromProfile(t);
	assert.ok(!("error" in s));
	if ("error" in s) return;
	assert.equal(s.strength, 0.4);
	assert.equal(steerHeader(steerState([s], "m")), "terse@0.4/8");
	// Not calibrated: no default. Without a dose, no steer and one line saying what to do; with one, the steer.
	const [plain] = parseConcepts(terseJson(null, null));
	assert.deepEqual(steerFromProfile(plain), { error: "terse isn't calibrated on this model: give a dose (:steer terse 0.4) or run :concept calibrate terse." });
	const ps = steerFromProfile(plain, 0.8);
	assert.ok(!("error" in ps) && ps.strength === 0.8);
});

test("brokeText: a dose at or past the one where replies broke in :concept learn's test, over the calibration's; else nothing", () => {
	const edged = calConcept(null);                                             // not calibrated, its replies broke at 1.6
	assert.equal(brokeText(edged, 1.6), "fluffy's replies broke at dose 1.6 in :concept learn's test: expect damage at 1.6");
	assert.equal(brokeText(edged, 2), "fluffy's replies broke at dose 1.6 in :concept learn's test: expect damage at 2");
	assert.equal(brokeText(chatConcept(), 2), brokeText(edged, 2));              // calibrated: a dose of your own past it
	for (const [c, dose] of [[edged, 0.8], [{ ...edged, generation: null }, 4], [{ ...edged, generation: { edge: null } }, 4],
		[chatConcept(), 0.4], [chatConcept(), 0.5],                             // the default; a dose not tried in chat
		[{ ...chatConcept(), generation: { edge: 0.4 } }, 0.4]] as [ConceptInfo, number][])   // the calibration's own pick, past learn's edge
		assert.equal(brokeText(c, dose), undefined, `${dose}`);
});

test(":steer: words that go alone, words that are not forms, quotes", () => {
	assert.equal(errOf(parseSteerArgs("none")), ":steer none is not a form: :steer off");
	assert.match(errOf(parseSteerArgs("fluffy list"))!, /^:steer list is not a form: the concepts are :concept list/);
	assert.match(errOf(parseSteerArgs("fluffy + list"))!, /^:steer list is not a form: the concepts are :concept list/);
	assert.match(errOf(parseSteerArgs("fluffy + none"))!, /^:steer none is not a form: :steer off/);
	assert.deepEqual(parseSteerArgs('"fluffy" 0.4'), { cmd: "set", parts: [{ name: "fluffy", dose: 0.4 }] });
});
