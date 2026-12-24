/**
 * Steering's pure logic: parsing the `:` line's steer forms, building a steer from a concept profile or a word, the
 * X-Scope-Steer header and its inverse (the server's standing steer read back), and its labels. A steer is one or more
 * parts, each a concept's direction at its layer and dose, added to the residual at every token while on (steering.ts
 * sets it). No network code here.
 */

import { DOSE_RANGE, MIN_DOSE, NAME, parseDose, parseNumber, sig3, unquote } from "./args.ts";
import { type ConceptInfo, defaultDose } from "./concept.ts";

/** One vector of a steer: a concept at its layer and dose, or (the word edit only) a lens word vector. */
export interface SteerPart {
	name: string;
	model: string; // the model its vector came from, as the server named it (informational: nothing compares it)
	layer: number;
	strength: number;
	source: "profile" | "words"; // validated by a profile, or a lens word vector built for the word edit
	band?: [number, number]; // a removal: the word projected out over these layers (layer is the first, strength 0)
	control?: boolean; // the matched random control (random~): a standing steer read back may hold one (parseSteerText)
}

/** What is being added to the residual on every request while on: one or more parts, summed, each the full dose at
 * every token, prompt and reply (thinking included). */
export interface SteerState {
	model: string; // the served model selected when it was set (its served name, not the checkpoint): the header is sent only while it is selected
	parts: SteerPart[];
	note?: string; // a warning when it was set: a dose where replies broke (brokeText), the server's about the dose units (norms_note)
}

const MAX_PARTS = 8; // steer.MAX_PARTS

/** One concept as typed after :steer: its name and a dose if given; `-word` a removal, `old>new` a swap (old removed, new
 * pushed): the word edit's forms, which :steer itself refuses (a word changes one token, not a whole reply). */
export interface SteerWant {
	name: string;
	dose?: number;
	op?: "remove" | "swap";
}

export type SteerArgs =
	| { cmd: "off" | "status" | "help" }
	| { cmd: "set"; parts?: SteerWant[]; error?: string };

const tooSmall = (s: string) => {
	const d = parseNumber(s);
	return d !== undefined && d > 0 && d < MIN_DOSE;
};

/** :steer's own words: each goes alone, never as a concept or after one. */
const STEER_WORDS = ["off", "status", "help"];
/** Words that are not :steer forms, each with the form it means. */
const NOT_STEER: Record<string, string> = { list: ":steer list is not a form: the concepts are :concept list", none: ":steer none is not a form: :steer off" };

/** `:steer fluffy`, `:steer fluffy 1.5`, `:steer fluffy@1.5`, `:steer fluffy dose:1.5`, `:steer angry+robotic`,
 * `:steer angry@0.4 + robotic 0.8`. Concepts are joined by +; each one's dose follows its name. `:steer list` is an
 * error naming :concept list. `:steer off`, `:steer help`, each alone; alone or `status`: what is on. */
export function parseSteerArgs(args: string): SteerArgs {
	const text = unquote(args || "").trim();
	const words = text.split(/\s+/).filter(Boolean);
	const err = (error: string): SteerArgs => ({ cmd: "set", error });
	if (!words.length) return { cmd: "status" };
	if (NOT_STEER[words[0]]) return err(NOT_STEER[words[0]]);
	if (STEER_WORDS.includes(words[0])) {
		if (words.length > 1) return err(`${words[0]} goes alone: :steer ${words[0]}`);
		return { cmd: words[0] as "off" | "status" | "help" };
	}
	const segments = text.split("+").map((s) => s.trim());
	const parts: SteerWant[] = [];
	for (const seg of segments) {
		if (!seg) return err(`an empty concept around "+": :steer angry + robotic`);
		let [head, ...rest] = seg.split(/\s+/);
		if (STEER_WORDS.includes(head)) return err(`${head} goes alone, not as a concept: :steer ${head}`);
		if (NOT_STEER[head]) return err(NOT_STEER[head]);
		let op: SteerWant["op"];
		if (head.includes(">")) {
			const [old, into, ...more] = head.split(">");
			if (more.length || !NAME.test(old) || !into) return err("a swap is OLD>NEW");
			if (parts.some((p) => p.name === old)) return err(`${old} appears twice`);
			parts.push({ name: old, op: "remove" });
			[head, op] = [into, "swap"];
		} else if (head.startsWith("-") && parseNumber(head) === undefined) {
			if (rest.length || head.includes("@")) return err(`${head} takes no dose`);
			[head, op] = [head.slice(1), "remove"];
		}
		const at = head.indexOf("@");
		const name = at >= 0 ? head.slice(0, at) : head;
		// A number where a concept goes (:steer 0.5, :steer fluffy +0.5): a dose with no concept before it, not a word.
		if (parseNumber(name) !== undefined) return err(`${name} is a dose, not a concept: a dose follows its concept, :steer fluffy ${name} or :steer fluffy@${name}`);
		if (!NAME.test(name)) return err(`"${name}" is not a concept name (letters, digits, _ . -, not starting with . or -)`);
		if (parts.some((p) => p.name === name)) return err(`${name} appears twice`);
		const want: SteerWant = op ? { name, op } : { name };
		const setDose = (s: string): string | undefined => {
			if (want.dose !== undefined) return `${name}'s dose is given once`;
			if (tooSmall(s)) return `dose ${s} is below ${MIN_DOSE}: too small to change anything`;
			want.dose = parseDose(s);
			return want.dose === undefined ? `dose must be ${DOSE_RANGE}` : undefined;
		};
		if (at >= 0) {
			const e = setDose(head.slice(at + 1));
			if (e) return err(e);
		}
		for (const w of rest) {
			const m = w.match(/^dose:(.*)$/);
			if (m || /^[\d.+-]/.test(w)) {
				const e = setDose(m ? m[1] : w);
				if (e) return err(e);
			} else if (STEER_WORDS.includes(w)) return err(`${w} goes alone: :steer ${w}`);
			else if (NOT_STEER[w]) return err(NOT_STEER[w]);
			else return err(`"${w}" is not a dose`);
		}
		parts.push(want);
	}
	if (parts.length > MAX_PARTS) return err(`at most ${MAX_PARTS} concepts in one steer`);
	return { cmd: "set", parts };
}

/** A steer state from its parts, for the served model selected when it was set; `note` its warning, if any. */
export function steerState(parts: SteerPart[], model: string, note?: string | null): SteerState {
	return note ? { model, parts, note } : { model, parts };
}

/** The X-Scope-Steer header for a state (steer.parse_header grammar), always explicit about layers so the server
 * looks nothing up: each part as `name@dose/L`, joined by +; a removal (the word edit's) as `remove~name/a-b`; a
 * matched random control (SteerPart.control) as `random~name`. */
export function steerHeader(s: SteerState): string {
	return s.parts.map((p) => p.band ? `remove~${p.name}/${p.band[0]}-${p.band[1]}`
		: `${p.control ? "random~" : ""}${p.name}${Number.isFinite(p.strength) ? `@${+p.strength.toFixed(3)}` : ""}${p.layer >= 0 ? `/${p.layer}` : ""}`).join("+");
}

/** A steer as the server gives it back (steer.parse_header's grammar: steerHeader's, the server's accepted text), as
 * its parts for `model`; steerHeader's inverse. A part with no layer has layer -1 (the server's own), a list of
 * layers its first; options after `;` dropped. Undefined for none ("", null) or a text it cannot read. */
export function parseSteerText(text: string | null | undefined, model: string): SteerState | undefined {
	const head = (text ?? "").split(";")[0].trim();
	if (!head) return undefined;
	const parts: SteerPart[] = [];
	for (const raw of head.split("+").map((x) => x.trim())) {
		const m = raw.match(/^(remove~|random~)?([^@/]+)(?:@([^/]+))?(?:\/([\d,-]+))?$/);
		const layers = m?.[4]?.split(/[,-]/).map(Number) ?? [];
		if (!m || !NAME.test(m[2]) || layers.some((l) => !Number.isInteger(l))) return undefined;
		const [, kind, name, dose] = m, strength = dose === undefined ? NaN : Number(dose);
		if (dose !== undefined && !Number.isFinite(strength)) return undefined;
		if (kind === "remove~") {
			if (!layers.length) return undefined;
			parts.push({ name, model, layer: layers[0], band: [layers[0], layers.at(-1)!], strength: 0, source: "words" });
		} else parts.push({ name, model, layer: layers[0] ?? -1, strength, source: "profile", ...(kind ? { control: true } : {}) });
	}
	return steerState(parts, model);
}

/** "angry@0.4 L24 + fluffy@0.8 L20": each part's dose and layer. Short enough for the header chip and a reply's title. */
export function steerLabel(s: SteerState): string {
	return s.parts.map((p) => `${p.control ? "random~" : ""}${p.name}${Number.isFinite(p.strength) ? `@${+p.strength.toFixed(3)}` : ""}${p.layer >= 0 ? ` L${p.layer}` : ""}`).join(" + ");
}

/** "steering angry@0.4 L24": what is on, as `:steer status` says it; `warn`: its warning after it
 * (SteerState.note). */
export const steeringText = (s: SteerState, warn = false) => `steering ${steerLabel(s)}${warn && s.note ? ` · warning: ${s.note}` : ""}`;

/** The warning for concept `info` steered at `dose`: at or past the dose its replies broke at in :concept learn's test,
 * and over the one its chat calibration picked, where it has one; undefined otherwise. */
export function brokeText(info: ConceptInfo, dose: number): string | undefined {
	const edge = info.generation?.edge ?? null;
	return edge !== null && dose >= edge && dose > (defaultDose(info) ?? 0)
		? `${info.name}'s replies broke at dose ${sig3(edge)} in :concept learn's test: expect damage at ${sig3(dose)}` : undefined;
}

/** A steer part from a learned concept, at the default dose (`defaultDose`) or at `dose` (absolute); without a dose, a
 * concept not calibrated on this model is an error (it has no default). */
export function steerFromProfile(info: ConceptInfo, dose?: number): SteerPart | { error: string } {
	if (info.error) return { error: `${info.name}: its profile could not be read (${info.error})` };
	if (!info.reader) return { error: `${info.name} can't be steered on ${info.model || "this model"}: :concept learn found no layer where it moves the model. :concept ${info.name} has what was measured; :concept lists the others.` };
	const def = defaultDose(info);
	if (dose === undefined && def === null) {
		const cal = info.calibration;
		const why = cal ? `'s calibration was made at L${cal.layer}, it steers at L${info.reader.layer} now` : ` isn't calibrated on this model`;
		return { error: `${info.name}${why}: give a dose (:steer ${info.name} 0.4) or run :concept calibrate ${info.name}.` };
	}
	const strength = (dose ?? def)!;
	return { name: info.name, model: info.model, layer: info.reader.layer, strength, source: "profile" };
}

/** Why :steer takes no word: the server's refusal of a whole-reply steer by one (steer.WORD_EDIT_ONLY). */
export const WORD_EDIT_ONLY = "a word changes one token (the word edit), not a whole reply";
/** The dose a swap's new word is pushed at, at one token only: written 5 of 12 at 0.7, 2 of 12 at 0.35, every
 * reply fluent (ds4, Flash Next, 2026-11-15); held on every token, 0.7 loops. */
export const EDIT_SWAP_DOSE = 0.7;

/** The word edit's words by token: a word vector's name, the token's id and text (wordBody sends the text, the name goes in
 * the header). */
export type WordIds = Record<string, { id: number; text: string }>;

/** A lens token's word vector name in the word edit: always its id (`tok104495`), so a number, a concept's name or
 * 初步 goes as the token shown, the header and the file on disk stay ASCII, and no word vector of that name is
 * overwritten; null for whitespace. */
export function tokenName(text: string, id: number): string | null {
	return text.trim() ? `tok${id}` : null;
}

/** /api/steer/words's body for the word edit: a word, by its token when `tok` (the server checks the id is that
 * text). */
export const wordBody = (model: string, name: string, tok?: { id: number; text: string }) =>
	({ model, name, words: [tok?.text ?? name], ...(tok ? { ids: [tok.id] } : {}) });

/** Where a swap pushes its new word: the band's middle (L31 of 48). */
export const pushLayer = ([a, b]: [number, number]) => Math.round((a + b) / 2);

/** A word vector (/api/steer/words: `band` the edit band) as the word edit takes it: a removal (`-word`, a
 * swap's old word: projected out over the band) or a swap's new word (pushed at pushLayer, EDIT_SWAP_DOSE unless
 * given). */
export function steerFromWordOp(want: SteerWant, made: { name: string; band: [number, number] }, model: string): SteerPart {
	const [a, b] = made.band;
	if (want.op === "swap") return { name: made.name, model, layer: pushLayer(made.band), strength: want.dose ?? EDIT_SWAP_DOSE, source: "words" };
	return { name: made.name, model, layer: a, band: [a, b], strength: 0, source: "words" };
}
