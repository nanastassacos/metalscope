/**
 * :jlens's pure logic (steering.ts runs the `:` line's jlens): parsing its arguments, the one line it says for the
 * served model's Jacobian lens (GET /scope/api/lens, jlens.status on the server) with every lens that could be its,
 * ranked, what the line asks before a learn unloads the model, and what :jlens use answers.
 */

import { homedir } from "node:os";
import { isAbsolute, join } from "node:path";
import { NAME, f3 } from "./args.ts";

/** A lens that is or could be the served model's (jlens.candidates): the one in use and its checkpoint's other lenses
 * (the ones in its folder: fitted by :jlens learn, installed for it); and, when there is any, the logit lens (name
 * "logit"). */
export interface LensCandidate {
	name: string;
	in_use: boolean;
	hit10?: number | null;             // held-out hit@10 in the workspace band (a learned lens: on its corpus)
	logit?: boolean;                   // the logit lens (J = I): in use when the model reads no J-lens
}

/** What :jlens off and :jlens on ask for: the server's names for the plain logit lens and for the model's J-lens
 * (jlens.LOGIT, jlens.JLENS: the one in use, else the one it used last, else the best scored). */
const LOGIT = "logit";
const JLENS = "jlens";

/** The served model's lens as GET /scope/api/lens returns it (src/metalscope/jlens/ status). */
export interface LensStatus {
	model: string;
	installed: boolean;
	path: string | null;
	candidates?: LensCandidate[];      // ranked by held-out hit@10, unscored ones last
}

/** What :jlens learn would do, as GET /scope/api/lens/learn returns it (learn/spawn.py lens_learn_plan). */
export interface LensLearnPlan {
	model: string;
	until?: string | null;
	windows?: number | null;
	estimate?: { d_model: number; layers: number; min_per_window: number; overhead_min: number } | null;
	windows_estimate?: number | null;
	source?: string | null;            // a directory or a .txt; none: the default corpus
	kind: "default" | "dir" | "txt";
	resume?: number;                   // windows an earlier fit of this model on this corpus got through
	lens: string;                      // the directory it writes (lenses/<model>-learned-<date>)
}

/** :jlens's subcommands. */
export const LENS_SUBCOMMANDS = ["status", "on", "off", "use", "learn", "help"];

export type LensArgs =
	| { cmd: "status" | "help" }
	| { cmd: "learn"; path?: string; until?: string; windows?: number; fresh?: boolean }
	| { cmd: "use"; name: string }
	| { cmd: "error"; error: string };

const HHMM = /^([01]?\d|2[0-3]):[0-5]\d$/;
const LEARN_FORM = ":jlens learn [PATH] until HH:MM (or windows N)";

/** `:jlens` (alone: status) · status · on · off · use NAME · learn [PATH] until HH:MM | windows N [fresh] · help.
 * off turns the served model's J-lens off (the logit lens alone), on back on (the server's "logit" and "jlens"); use
 * NAME picks a J-lens. learn's PATH is everything before its first keyword (until, windows, fresh), so it may hold spaces; it needs a
 * deadline or a count, since the model stays unloaded until then. */
export function parseLensArgs(args: string): LensArgs {
	const [raw, ...rest] = (args || "").trim().split(/\s+/).filter(Boolean);
	const cmd = raw?.toLowerCase();
	const err = (error: string): LensArgs => ({ cmd: "error", error });
	if (cmd === undefined) return { cmd: "status" };
	if (!LENS_SUBCOMMANDS.includes(cmd)) return err(`unknown subcommand "${raw}"`);
	if (cmd === "learn") return parseLearn(rest, err);
	if (cmd === "on" || cmd === "off") {
		if (rest.length) return err(`:jlens ${cmd} takes no arguments`);
		return { cmd: "use", name: cmd === "on" ? JLENS : LOGIT };
	}
	if (cmd === "use") {
		if (rest.length === 1 && rest[0].toLowerCase() === "help") return { cmd: "help" };   // not a lens named help
		if (rest.length !== 1) return err(":jlens use takes one lens name (:jlens lists them)");
		if (!NAME.test(rest[0])) return err(`"${rest[0]}" is not a lens name`);
		return { cmd: "use", name: rest[0] };
	}
	if (rest.length) return err(`:jlens ${cmd} takes no arguments`);
	return { cmd: cmd as "status" | "help" };
}

function parseLearn(words: string[], err: (msg: string) => LensArgs): LensArgs {
	const keys = new Set(["until", "windows", "fresh"]);
	const first = words.findIndex((w) => keys.has(w.toLowerCase()));
	const pathWords = first < 0 ? words : words.slice(0, first);
	const out: { cmd: "learn"; path?: string; until?: string; windows?: number; fresh?: boolean } = { cmd: "learn" };
	if (pathWords.length) out.path = pathWords.join(" ");
	for (let i = first < 0 ? words.length : first; i < words.length; i++) {
		const k = words[i].toLowerCase();
		if (k === "fresh") out.fresh = true;
		else if (k === "until") {
			const t = words[++i];
			if (!t || !HHMM.test(t)) return err(`until takes a time, HH:MM (24-hour), not "${t ?? ""}"`);
			out.until = t.padStart(5, "0");
		} else if (k === "windows") {
			const n = Number(words[++i]);
			if (!Number.isInteger(n) || n < 1 || n > 10000) return err(`windows takes a count from 1 to 10000, not "${words[i] ?? ""}"`);
			out.windows = n;
		} else return err(`"${words[i]}" after the path: ${LEARN_FORM}`);
	}
	if (!out.until && !out.windows) return err(`say until when: ${LEARN_FORM}; the model is unloaded until then`);
	return out;
}

/** A path as typed, made absolute for the server (another process, another working directory). */
export function resolveLensPath(path: string, cwd: string, home = homedir()): string {
	if (path === "~" || path.startsWith("~/")) return join(home, path.slice(1));
	return isAbsolute(path) ? path : join(cwd, path);
}

/** A lens with its held-out hit@10 where it has one: "M-learned-20261015 hit@10 0.231". */
const tag = (c: LensCandidate) => (c.hit10 != null ? `${c.name} hit@10 ${f3(c.hit10)}` : c.name);

/** What :jlens says, one line: the J-lens in use (or none, or off), then the model's other J-lenses, best held-out
 * hit@10 first, and the command that goes further. */
export function lensStatusText(st: LensStatus): string {
	const cs = st.candidates ?? [], js = cs.filter((c) => !c.logit), on = js.find((c) => c.in_use);
	const others = js.filter((c) => c !== on), list = others.length ? ` · ${on ? "also" : "lenses"}: ${others.map(tag).join(" · ")}` : "";
	if (st.installed) return `J-lens for ${st.model}: ${on ? tag(on) : st.path?.split("/").pop()}${list}`;
	if (cs.some((c) => c.logit && c.in_use)) return `J-lens off for ${st.model} (the logit lens)${list}${js.length ? " · :jlens on" : ""}`;
	return `no J-lens for ${st.model}${list}${js.length ? " · :jlens use NAME" : ": :jlens learn until HH:MM"}`;
}

/** What :jlens learn asks before it unloads the model: on what, until when, about how many windows · y starts;
 * `fresh`: an earlier fit is not resumed, whatever the plan found. */
export function lensLearnAsk(p: LensLearnPlan, fresh = false): string {
	const on = p.kind === "default" ? "the default corpus" : p.source;
	const stop = [p.until ? `until ${p.until}` : "", p.windows ? `${p.until ? "or " : ""}${p.windows} window${p.windows === 1 ? "" : "s"}` : ""].filter(Boolean).join(" ");
	const about = p.windows_estimate != null ? `, about ${p.windows_estimate} window${p.windows_estimate === 1 ? "" : "s"}` : "";
	const resume = p.resume && !fresh ? `, resumes ${p.resume} done` : "";
	return `jlens learn on ${on} ${stop}: ${p.model} unloaded, chat paused${about}${resume} · y starts`;
}

/** A deadline no window fits before (the job would start, unload the model and fail): said in place of the question. */
export const lensLearnNoFit = (p: LensLearnPlan): string | undefined => p.until && p.windows_estimate === 0
	? `no window fits before ${p.until}${p.estimate ? ` (about ${Math.round(p.estimate.min_per_window)} min a window)` : ""}` : undefined;

/** What POST /scope/api/lens/use answers (jlens.use, and the loaded model's switch). */
export interface LensUseResult {
	model: string;
	lens: string;                      // "logit": the logit lens
	was: string | null;
	live?: string | null;              // the lens the loaded model now reads; null: its hooks are not installed yet
}

/** What :jlens use (on, off) says it did, one line: from the next token, from when tracing starts, or (the lens
 * failed to load on the server) what the model reads instead. */
export function lensUseText(r: LensUseResult): string {
	const was = r.was && r.was !== r.lens ? ` (was ${r.was})` : "";
	const now = r.lens === LOGIT ? `J-lens off for ${r.model}${was}` : `J-lens for ${r.model}: ${r.lens}${was}`;
	if (r.live == null) return `${now} · read once tracing starts`;
	if (r.live !== r.lens) return `${r.lens} did not load: ${r.model} reads ${r.live} (the server log says why)`;
	return `${now} · from the next token`;
}
