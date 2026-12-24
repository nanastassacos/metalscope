/**
 * :concept's pure logic, and the concept profiles the other commands read.
 *
 * A concept profile (made by :concept learn) gives a steering vector a validated layer and dose. The server lists
 * profiles at /scope/api/concepts: this module parses them (`parseConcepts`, with their chat calibrations) and
 * :concept's arguments, and says how long a learn takes and the row of doses a calibrate result shares. steer.ts builds
 * a steer from a profile; jobs.ts shows the learn and calibrate jobs. No terminal or network code here, so it is testable.
 */

import { NAME, NAME_MAX, addSpans, parseNumber, sig3, timeSpan, unquote } from "./args.ts";
import { type Part, clean } from "./draw.ts";

/** One profiled concept as the server summarises it (concepts.summarize). */
export interface ConceptInfo {
	name: string;
	title: string;
	model: string;
	reader: { layer: number } | null; // the layer a steer pushes it at; null: no reader
	generation: { edge: number | null } | null; // where :concept learn's ladder broke; null: no ladder
	steer: SteerDose | null; // the default :steer dose (concepts.steer_dose); null when not calibrated on this model
	calibration?: Calibration | null; // the chat calibration in conversation (learn/calibrate.py); null when none
	error?: string;
}

/** One dose of a chat calibration: its good replies of `turns`, the mean coherence the grader gave (0-3; null: none
 * graded). `runaway`: its replies ran this many times the plain length (a runaway dose is graded only when needed:
 * ranAway). */
export interface ChatStrength {
	dose: number;
	good: number;
	turns: number;
	coherence: number | null;
	runaway?: number;
}

/** A concept's chat calibration on the served model (learn/calibrate.py, its calibration.json):
 * conversations behind a plain system prompt at each dose tried, graded blind by the served model. `dose` is the default :steer
 * uses: the one with the most good replies (`good` of `turns` there; the lower on a tie). `layer`: the steer layer it was
 * made at. */
export interface Calibration {
	layer: number;
	dose: number;
	good: number;
	turns: number;
	strengths: ChatStrength[];
}

/** The default :steer dose: the chat calibration's. Only a concept calibrated on this model has one. */
export interface SteerDose {
	layer: number;
	strength: number;
	basis: "chat";
}

/** The dose `:steer <concept>` uses when none is given: the server's `steer` (concepts.steer_dose); null when not
 * calibrated on this model. */
export function defaultDose(info: ConceptInfo): number | null {
	return info.steer?.strength ?? null;
}

export type LearnBackend = "omlx" | "ds4" | "llama";
type Span = readonly [number, number];

/** How long :concept learn and :concept calibrate take, in minutes: the one table the times shown come from. A row with a
 * `model` is measured (October 2026 runs) and applies to a served model whose name starts
 * with it; the backend's row without one is the range for every other model there.
 * - `learn`: learn before its calibration. On oMLX the time its own copy holds the GPU, the served model unloaded
 *   (Qwen3.6 the low end, Flash Next the high); on ds4 the corpus and the measuring.
 * - `calibrate`: the chat calibration, after learn or alone (Flash Next 5-15 min a dose, 5-7 doses and the grading).
 * - `whole`: learn's whole job, the two together (their sum when not given).
 * ds4's range is V4.1's, the only runs measured there; llama's spans its three measured models (December 2026 runs,
 * the job's own log: learn until "calibrating", then the calibration). */
export const JOB_MINUTES: { backend: LearnBackend; model?: string; name?: string; learn: Span; calibrate: Span; whole?: Span }[] = [
	{ backend: "omlx", model: "Qwen3.6-35B-A3B", name: "Qwen3.6", learn: [5, 5], calibrate: [20, 20], whole: [26, 26] },
	{ backend: "ds4", model: "DeepSeek-V4.1-Flash", name: "DeepSeek V4.1", learn: [60, 90], calibrate: [180, 360] },
	{ backend: "omlx", learn: [5, 35], calibrate: [20, 120] },
	{ backend: "ds4", learn: [60, 90], calibrate: [180, 360] },
	{ backend: "llama", model: "Qwen3.5-2B", name: "Qwen3.5 2B", learn: [2, 2], calibrate: [18, 18], whole: [20, 20] },
	{ backend: "llama", model: "Qwen3.6-35B-A3B", name: "Qwen3.6 35B", learn: [6, 6], calibrate: [44, 44], whole: [51, 51] },
	{ backend: "llama", model: "Qwen3.8-Flash-Next", name: "Flash Next", learn: [19, 19], calibrate: [35, 35], whole: [54, 54] },
	{ backend: "llama", learn: [2, 19], calibrate: [18, 44] },
];

/** Whether the table has times for this engine. */
export const timed = (engine: string | undefined): engine is LearnBackend => JOB_MINUTES.some((r) => r.backend === engine);

/** The times for `model` on `backend`: its measured row, else the backend's range. `measured`: the model's name when
 * measured. */
export function jobMinutes(backend: LearnBackend, model?: string): { learn: Span; calibrate: Span; whole: Span; measured?: string } {
	const m = (model ?? "").toLowerCase();
	const row = JOB_MINUTES.find((r) => r.backend === backend && (!r.model || (m && m.startsWith(r.model.toLowerCase()))))!;
	return { learn: row.learn, calibrate: row.calibrate, whole: row.whole ?? addSpans(row.learn, row.calibrate), measured: row.name };
}

/** A time as it is shown: "26 min (measured on Qwen3.6)", or the range and the backend, "25 min to 2.5 h on oMLX". */
function timeOn(span: Span, backend: LearnBackend, measured: string | undefined): string {
	return `${timeSpan(span)}${measured ? ` (measured on ${measured})` : ` on ${backend === "omlx" ? "oMLX" : backend}`}`;
}

/** :concept learn's whole job, learn and its calibration, for `model` on `backend` (jobMinutes, timeOn). */
export function learnTime(backend: LearnBackend, model?: string): string {
	const t = jobMinutes(backend, model);
	return timeOn(t.whole, backend, t.measured);
}

/** A chat calibration as a tag, as calibrate.summary_text writes it: "16/18 good @0.4". */
export function chatTag(c: { good: number; turns: number; dose: number }): string {
	return `${c.good}/${c.turns} good @${sig3(c.dose)}`;
}

/** The concept's calibration when it was made where :steer steers now, its reader layer. null otherwise: no calibration,
 * or one made at another layer (the profile changed since). */
export function fittingCalibration(info: ConceptInfo): Calibration | null {
	const cal = info.calibration;
	return cal && cal.layer === info.reader?.layer ? cal : null;
}

/** Where a concept's chat calibration stands, as a tag: " · chat: 16/18 good @0.4", " · calibrated at L15, now L18:
 * re-run …", " · not calibrated for chat"; "" for a concept with no steer layer. */
export function calibrationTag(c: ConceptInfo): string {
	if (!c.reader) return "";
	const cal = c.calibration;
	if (!cal) return " · not calibrated for chat";
	if (!fittingCalibration(c)) return ` · calibrated at L${cal.layer}, now L${c.reader.layer}: re-run :concept calibrate ${c.name}`;
	return ` · chat: ${chatTag(cal)}`;
}

/** A dose whose replies ran `times` the plain length: "ran 12x the plain length", ", not graded" without grades. */
export function ranAway(times: number, graded: boolean): string {
	return `ran ${Math.round(times)}x the plain length${graded ? "" : ", not graded"}`;
}

/** A chat calibration's doses as the parts of a line, ascending: "0.1 0/18 · 0.3 7/18, ran 7x the plain length · 0.4
 * ran 13x the plain length, not graded" (good replies of how many, then whether its replies ran away; a runaway dose
 * not graded: ranAway alone); the default dose in the normal colour, the others dim: a learn or calibrate result's
 * calibrate step (jobs.ts). */
export function doseRow(cal: Calibration): Part[] {
	const said = (s: ChatStrength) => (s.runaway && s.coherence === null ? ranAway(s.runaway, false)
		: `${s.good}/${s.turns}${s.runaway ? `, ${ranAway(s.runaway, true)}` : ""}`);
	return [...cal.strengths].sort((a, b) => a.dose - b.dose).flatMap((s, i) => [...(i ? [{ t: " · ", c: "dim" }] : []),
		{ t: `${sig3(s.dose)} ${said(s)}`, c: s.dose === cal.dose ? undefined : "dim" }]);
}

/** GET /scope/api/concepts for one model, as the commands read it. */
export interface ConceptList {
	model: string;
	concepts: ConceptInfo[];
	library: string[]; // the library's concepts not learned on this model yet (parseLibrary)
	norms_note?: string; // a warning when the dose units came from few or short traces (steer.norms_note)
}

/** The names of the library's concepts not learned on this model yet (web.py _library): shipped texts, this model's own
 * texts, or a description alone (each model writes its own texts from it), so :concept learn NAME needs no
 * description. */
export function parseLibrary(json: any): string[] {
	const list = Array.isArray(json?.library) ? json.library : [];
	return list.map((c: any) => c?.name).filter((n: any) => typeof n === "string" && n);
}

/** What :concept says of a concept that is not learned on this model. One in the library: how to learn it and how
 * long that takes for the model on `backend` ("joyful is not learned on M yet: :concept learn joyful, about 25 min to
 * 2.5 h on oMLX", learnTime; no time without a backend); else that it is neither, with the concepts learned here. */
export function notLearnedText(name: string, list: ConceptList, backend?: LearnBackend): string {
	if (list.library.includes(name))
		return `${name} is not learned on ${list.model} yet: :concept learn ${name}${backend ? `, about ${learnTime(backend, list.model)}` : ""}`;
	const learned = list.concepts.map((c) => c.name);
	return `${name} is not learned on ${list.model} and is not in the library (learned here: ${learned.join(", ") || "none"})`;
}

/** `words` split at --corpus DIR: what comes before it, and the directory as typed (steering.ts makes it absolute; up
 * to the next option, so a path may have spaces); an error for another option or a missing directory. */
function takeCorpus(words: string[]): { rest: string[]; corpus?: string } | { error: string } {
	const isFlag = (w: string) => w.startsWith("--"), at = words.findIndex(isFlag);
	if (at < 0) return { rest: words };
	let corpus = "";
	for (let i = at, end: number; i < words.length; i = end) {
		if (words[i] !== "--corpus") return { error: `unknown option "${words[i]}" (this takes --corpus)` };
		for (end = i + 1; end < words.length && !isFlag(words[end]); ) end++;
		if (end === i + 1) return { error: "--corpus needs a value: --corpus DIR" };
		corpus = unquote(words.slice(i + 1, end).join(" "));
	}
	return { rest: words.slice(0, at), corpus };
}

export type LearnArgs =
	| { kind: "start"; name: string; description: string; corpus?: string }
	| { kind: "help" }
	| { kind: "error"; message: string };

/** :concept's subcommands. */
export const CONCEPT_SUBCOMMANDS = ["list", "learn", "calibrate", "help"];

/** Words a new concept may not be named: a concept called "list" or "off" could not be named to :concept or :steer
 * (each would read it as its own word). The server refuses the same (learn/plan.py RESERVED_NAMES). */
const RESERVED_NAMES = [...new Set([...CONCEPT_SUBCOMMANDS, "show", "status", "jobs", "cancel", "replay", "off", "none"])];

/** What :concept learn NAME says when NAME has no texts and no saved description, and none was given. */
export function sayWhatText(name: string): string {
	return `say what ${name} means: :concept learn ${name} <one line, e.g. "crisp, brittle textures that crackle"> (no description is saved for it)`;
}

/** What follows `:concept learn`: `NAME description… [--corpus DIR]` (quotes around the description
 * optional), or help. The description may be left out: a library concept is learned from its texts or its saved
 * description (the server says which, `LearnPlan`), supplied ones (--corpus) have their own. */
export function parseLearnArgs(args: string): LearnArgs {
	const s = args.trim();
	if (!s || s === "help") return { kind: "help" };
	const [quoted, ...words] = s.split(/\s+/);
	const name = unquote(quoted);
	if (!NAME.test(name) || name.length > NAME_MAX)
		return { kind: "error", message: `"${name}" is not a usable name: letters, digits, _ . - only, at most ${NAME_MAX} characters` };
	// :steer reads a number as a dose (steer.ts), so a concept named 1984 could be learned and never steered.
	if (parseNumber(name) !== undefined) return { kind: "error", message: `"${name}" reads as a number, and :steer takes a number as a dose, so it cannot name a concept: pick a name with a letter in it` };
	if (RESERVED_NAMES.includes(name.toLowerCase())) return { kind: "error", message: `"${name}" is a command word, so it cannot name a concept: pick another name` };
	const f = takeCorpus(words);
	if ("error" in f) return { kind: "error", message: f.error };
	let description = f.rest.join(" ").trim();
	const wrapped = description.match(/^["“'](.*)["”']$/);
	if (wrapped && !/["“”]/.test(wrapped[1])) description = wrapped[1].trim();     // one pair of quotes around the whole line
	return { kind: "start", name, description, ...(f.corpus !== undefined ? { corpus: f.corpus } : {}) };
}

/** What :concept learn NAME would do, as GET /scope/api/concept/learn answers (learn/plan.py learn_plan): whose
 * texts it uses (`source`): the model's own, written before ("own"), the ones in --corpus ("corpus"), metalscope's
 * library texts copied for the model ("shipped"), else the served model writes its own ("write") from `description`
 * (the one given, else the saved one; "" none). `taken`: why it cannot be learned on this model (read first: a plan
 * refused early says "write"). */
export interface LearnPlan {
	name: string;
	source: "own" | "corpus" | "shipped" | "write";
	description: string;
	taken: string | null;
}

export type ConceptArgs =
	| { cmd: "list" }
	| { cmd: "help" }
	| { cmd: "overview"; name: string }       // :concept NAME: the concept's overview
	| { cmd: "learn"; name: string; description: string; corpus?: string }
	| { cmd: "calibrate"; name: string }
	| { cmd: "error"; error: string };

/** `:concept` (alone: list) · NAME (its overview) · list · learn NAME [<what it means>] [--corpus DIR] · calibrate NAME ·
 * help [SUB]. Every subcommand answers `help` as its next word (`:concept calibrate help`), and one that needs a name
 * and has none shows the help too. */
export function parseConceptArgs(args: string): ConceptArgs {
	const [raw, ...words] = (args || "").trim().split(/\s+/).filter(Boolean);
	const cmd = raw?.toLowerCase();
	const rest = cmd === "learn" ? words : words.map(unquote);
	const sub = cmd && CONCEPT_SUBCOMMANDS.includes(cmd) && cmd !== "help" ? cmd : undefined;
	const err = (error: string): ConceptArgs => ({ cmd: "error", error });
	if (sub && rest[0]?.toLowerCase() === "help") return rest.length === 1 ? { cmd: "help" } : err(`help goes alone: :concept ${sub} help`);
	switch (cmd) {
		case undefined:
		case "list":
			return rest.length ? err(":concept list takes no arguments") : { cmd: "list" };
		case "help": {
			const topic = rest[0]?.toLowerCase();
			if (topic && (rest.length > 1 || !CONCEPT_SUBCOMMANDS.includes(topic) || topic === "help"))
				return err(`:concept help takes one subcommand (${CONCEPT_SUBCOMMANDS.filter((c) => c !== "help").join(", ")})`);
			return { cmd: "help" };
		}
		case "learn": {
			const a = parseLearnArgs(rest.join(" "));
			if (a.kind === "help") return { cmd: "help" };
			if (a.kind === "error") return err(a.message);
			return { cmd: "learn", name: a.name, description: a.description, ...(a.corpus !== undefined ? { corpus: a.corpus } : {}) };
		}
		case "calibrate": {
			const flag = rest.find((w) => w.startsWith("--")), n = rest[0];
			if (flag) return err(`unknown option "${flag}" (this takes none)`);
			if (rest.length > 1) return err(":concept calibrate takes one concept (it searches the doses itself)");
			if (!n) return { cmd: "help" };
			if (CONCEPT_SUBCOMMANDS.includes(n)) return err(`"${n}" is a subcommand, not a concept: :concept ${n}`);
			if (RESERVED_NAMES.includes(n.toLowerCase())) return err(`"${n}" is a command word, not a concept`);
			return NAME.test(n) ? { cmd: "calibrate", name: n } : err(`"${n}" is not a concept name (letters, digits, _ . -)`);
		}
		default: {
			const bare = unquote(raw);                      // a lone concept name: its overview
			if (!words.length && NAME.test(bare)) return { cmd: "overview", name: bare };
			return err(`unknown subcommand "${raw}"`);
		}
	}
}

/** A number from the server, else null. */
const num = (x: any): number | null => (typeof x === "number" && Number.isFinite(x) ? x : null);
/** Whether each of `keys` in `o` is a number. */
const nums = (o: any, keys: readonly string[]) => !!o && keys.every((k) => num(o[k]) !== null);
/** One dose of a calibration from the server, or null when not well formed. */
function parseStrength(s: any): ChatStrength | null {
	if (!nums(s, ["dose", "good", "turns"])) return null;
	return { dose: s.dose, good: s.good, turns: s.turns, coherence: num(s.coherence), ...(num(s.runaway) !== null ? { runaway: s.runaway } : {}) };
}

/** The calibration.json version top reads (models.CALIBRATION_VERSION). */
const CALIBRATION_VERSION = 4;

/** A concept's calibration from the server (calibration.json), or null when absent, of another version (ignored) or
 * not well formed. */
export function parseCalibration(c: any): Calibration | null {
	if (!c || c.version !== CALIBRATION_VERSION || !nums(c, ["layer", "default_dose", "good", "turns"]) || !c.turns) return null;
	return { layer: c.layer, dose: c.default_dose, good: c.good, turns: c.turns,
		strengths: Array.isArray(c.strengths) ? c.strengths.map(parseStrength).filter((s: ChatStrength | null): s is ChatStrength => s !== null) : [] };
}

/** The server's concept list, with missing numbers made explicit so the UI never does arithmetic on null. */
export function parseConcepts(json: any): ConceptInfo[] {
	const list = Array.isArray(json?.concepts) ? json.concepts : [];
	return list.map((c: any): ConceptInfo => {
		return { name: String(c.name ?? "?"), title: clean(String(c.title ?? c.name ?? "?")), model: String(c.model ?? json?.model ?? ""),
			reader: nums(c.reader, ["layer", "strength"]) ? { layer: c.reader.layer } : null,   // one without its dose is not well formed
			generation: c.generation ? { edge: num(c.generation.edge) } : null,
			steer: c.steer && num(c.steer.layer) !== null && num(c.steer.strength) !== null
				? { layer: c.steer.layer, strength: c.steer.strength, basis: "chat" } : null,
			calibration: parseCalibration(c.calibration),
			error: c.error ? clean(String(c.error)) : undefined };
	});
}
