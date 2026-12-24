/**
 * The GPU job's block: while a job runs on the server shown, a head line
 * (the job, its bar, percent and time left, the stop key) and a line a step; once it ends, its result (the steps that
 * say something of it, the command that goes further), until a key. A job is the server's `concept learn`,
 * `concept calibrate` or `jlens learn` (src/metalscope/learn/), its state from GET /scope/api/jobs (`latest`);
 * steering.ts polls it, dock.ts draws the block at the foot of every page.
 */

import { decodeKittyPrintable, isKeyRelease, matchesKey, visibleWidth } from "@earendil-works/pi-tui";
import { f3, sig3 } from "./args.ts";
import { type LearnPlan, chatTag, doseRow, parseCalibration } from "./concept.ts";
import { type Ink, type Part, commandLine, cut, cutTo, giving, partsLine } from "./draw.ts";

/** A learn job that stopped early, before any calibration (learn/decide.py CANT_STEER). */
const CANT_STEER = "can't be steered";

/** A job's state as /scope/api/jobs returns it (src/metalscope/learn/job.py), the fields top reads. */
export interface LearnState {
	kind: "learn" | "calibrate" | "lens-learn";
	job: string;
	name: string;
	phase: string;
	progress?: number;
	started?: number;
	eta?: number | null;
	warning?: string | null;                // a phase far past its usual time (learn/job.py Job._pace), until the next phase
	outcome?: "done" | "failed" | "interrupted" | null;
	error?: string | null;
	updated?: number;
	served_was_loaded?: boolean | null;
	window?: string;                        // a learn job on a hosted engine names it (learn/window.py ServedWindow); absent: oMLX
	corpus?: { stored?: boolean; source?: LearnPlan["source"] };
	description?: string;
	supplied?: string;                      // a learn job's --corpus folder
	fit?: { lens: string } | null;          // a lens-learn job's last finished window: the lens it wrote
	source?: string | null;                 // a lens-learn job's own text; none: the default corpus
	steps?: LearnStep[];                    // none in a job's first state (learn/spawn.py's stub)
	result?: LearnResult | CalibrateResult | LensLearnResult | null;
}

/** A lens-learn job's result (lens_fit_gpu.run): the lens, its windows in all, its held-out hit@10 against the logit lens. */
export interface LensLearnResult {
	lens: string;
	windows: number;
	heldout?: { hit10: number; logit_hit10: number } | null;
}

/** A calibrate job's result: the calibration alone. */
export interface CalibrateResult {
	calibration: LearnCalibration;
}

type AnyResult = LearnResult | CalibrateResult | LensLearnResult;
const isLearnResult = (r: AnyResult): r is LearnResult => "steerable" in r;
const isLensLearnResult = (r: AnyResult): r is LensLearnResult => "windows" in r && "lens" in r;

/** Each kind of job as the block names it, what it is doing while it runs and what it did once done. */
const KINDS: Record<string, { label: string; doing: string; done: string }> = {
	learn: { label: "learn", doing: "learning", done: "learned" },
	calibrate: { label: "calibrate", doing: "calibrating", done: "calibrated" },
	"lens-learn": { label: "jlens learn", doing: "learning a lens for", done: "learned a lens for" },
};
const kindLabel = (kind: string) => KINDS[kind]?.label ?? kind;
/** A job as the head line names it: "learning crunchy". */
export const doing = (st: Pick<LearnState, "kind" | "name">) => `${KINDS[st.kind]?.doing ?? st.kind} ${st.name}`;
/** A job before its own colon: "learn crunchy". */
export const jobName = (st: Pick<LearnState, "kind" | "name">) => `${kindLabel(st.kind)} ${st.name}`;

/** One line of the block (src/metalscope/learn/job.py STEPS): its status, its one-line result once done, the current
 * sub-phase and progress while it runs. */
export interface LearnStep {
	label: string;
	status: "pending" | "running" | "done" | "failed" | "skipped";
	summary?: string | null;
	detail?: string | null;
	n?: number | null;
	total?: number | null;
	started?: number | null;
	ended?: number | null;
}

/** A learn job's result (learn/job.py LearnJob.measured): `steerable` false when it stopped early, `reason` why. */
export interface LearnResult {
	steerable: boolean;
	reason: string | null;
	calibration?: LearnCalibration;
	steer?: { layer: number; strength: number; basis: "chat" } | null;   // the dose a steer now uses; null when not calibrated
}

/** The chat calibration's result (learn/calibrate.py): the default dose and its good replies of how many, or `error`. */
export interface LearnCalibration {
	version?: number;
	default_dose?: number | null;
	good?: number;
	turns?: number;
	error?: string;
	[key: string]: unknown;
}

const GPU_PHASES = new Set(["locking", "unloading", "waiting for memory", "loading the model", "connecting", "presence", "measuring the items",
	"selection sweep", "fluency ladder", "test sweep", "building the corpus", "scoring the logit lens", "sizing the batch", "fitting",
	"releasing", "reloading"]);

/** A text progress bar of `width` cells. */
export function progressBar(frac: number, width = 20): string {
	const f = Math.max(0, Math.min(1, frac || 0));
	const full = Math.round(f * width);
	return "█".repeat(full) + "░".repeat(width - full);
}

function minutesLeft(eta: number | null | undefined, now: number): string {
	if (!eta) return "";
	const m = Math.max(1, Math.round((eta - now) / 60));
	return `about ${m} min left`;
}

/** A duration as "45s", "3m 12s" or (an overnight lens fit) "6h 05m". */
export function duration(seconds: number): string {
	const s = Math.max(0, Math.round(seconds));
	if (s >= 3600) return `${Math.floor(s / 3600)}h ${String(Math.floor((s % 3600) / 60)).padStart(2, "0")}m`;
	return s < 60 ? `${s}s` : `${Math.floor(s / 60)}m ${String(s % 60).padStart(2, "0")}s`;
}

const MARK: Record<LearnStep["status"], string> = { done: "✓", running: "▸", pending: "·", failed: "✗", skipped: "–" };

/** The key that stops the running job from any page, and its label: option+x on a Mac, alt+x elsewhere. */
const STOP_KEY = "alt+x";
export const keyLabel = (platform: string) => (platform === "darwin" ? "option+x" : "alt+x");
export const STOP_LABEL = keyLabel(process.platform);
/** Option+x where the terminal does not send Option as Alt (Terminal.app and iTerm2 by default): ≈ on US, UK and most
 * Latin layouts. */
const OPTION_X = "≈";
/** Raw terminal input that is the stop key: alt+x, or ≈ (plain or Kitty's); never a key release. */
export const isStopKey = (data: string) =>
	!isKeyRelease(data) && (matchesKey(data, STOP_KEY) || data === OPTION_X || decodeKittyPrintable(data) === OPTION_X);
/** The braille spinner turned in place of the running step's ▸. */
export const SPIN = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏";
/** The spinner's frame time, in ms. */
export const SPIN_MS = 100;

/** How the block is drawn: `width` columns, the theme, the spinner's frame, the stop key's label (`key`: " · KEY
 * stop" ends the head line where it fits whole), or in its place `ask`, kept whatever the width (the stop asked). */
export interface JobLook {
	width: number;
	th: Ink;
	spin?: string;
	key?: string;
	ask?: Part;
}
const PLAIN: JobLook = { width: 116, th: { fg: (_c, s) => s, bold: (s) => s } };

const drop = () => "";

/** One step as a line: mark, label, then its result and time (done, dim; failed, ✗ in the error colour), or its
 * progress: the detail gives way first, then the bar, then n/total, the clock kept (running); a step not reached, dim.
 * `row`: parts drawn in place of a finished step's result, the last giving way first (a calibration's doses). */
function stepLine(s: LearnStep, now: number, look: JobLook, row?: Part[]): string {
	const { th, width } = look, label = s.label;
	if (s.status === "pending" || s.status === "skipped") return partsLine([{ t: `  ${MARK[s.status]} ${label}`, c: "dim" }], [], width, th);
	const spin = s.status === "running" && look.spin;
	const mark: Part[] = [{ t: "  " }, { t: spin || MARK[s.status], c: spin ? "accent" : s.status === "done" ? "success" : s.status === "failed" ? "error" : undefined },
		{ t: ` ${label.padEnd(11)}` }];
	if (s.status === "running") {
		const detail = s.detail ?? "", frac = (s.n ?? 0) / (s.total || 1);
		const clock: Part[] = [{ t: s.started != null ? ` · ${duration(now - s.started)}` : "" }];
		if (!s.total) return partsLine([...mark, { t: ` ${detail || "…"}`, fit: (w) => (w < 3 ? "" : ` ${cut(detail || "…", w - 1)}`) }, ...clock], [3], width, th);
		return partsLine([...mark, { t: ` ${progressBar(frac, 16)}`, fit: (w) => (w < 5 ? "" : ` ${progressBar(frac, w - 1)}`) },
			{ t: ` ${s.n ?? 0}/${s.total}`, fit: drop }, { t: detail && ` · ${detail}`, fit: (w) => (w < 6 ? "" : ` · ${cut(detail, w - 3)}`) }, ...clock],
		[5, 3, 4], width, th);
	}
	// A step done in under a second: no time.
	const res = s.summary ?? "", took = s.started != null && s.ended != null && s.ended - s.started >= 1 ? duration(s.ended - s.started) : "";
	const shown = row ?? (res ? [{ t: res, c: s.status === "failed" ? undefined : "dim" }] : []);
	return partsLine([...mark, { t: " " }, ...giving(shown), { t: took && (shown.length ? ` · ${took}` : took), c: "dim" }],
		shown.map((_, i) => mark.length + shown.length - i), width, th).trimEnd();
}

/** The block's lines while a job runs: a head line (the name bold, the overall bar and percent, the time left, whether
 * chat is paused, then " · KEY stop" or the question `look.ask`; the bar gives way first, then the key, then the time
 * left, then the name), the job's warning when a phase runs far past its usual time, then every step (stepLine). A
 * job's first state has no steps yet. */
export function learnWidgetLines(st: LearnState, now = Date.now() / 1000, look: JobLook = PLAIN): string[] {
	const { th, width } = look, steps = st.steps ?? [], p = st.progress ?? 0;
	// Chat pauses while oMLX's model is unloaded (until it is back), or while a hosted engine holds chat for the job.
	const holds = !!st.window || (st.served_was_loaded && st.phase !== "reloading");
	const paused = holds && GPU_PHASES.has(st.phase) ? " · chat paused" : "";
	const left = minutesLeft(st.eta, now);
	const hint: Part[] = look.key ? [{ t: " · ", c: "dim" }, { t: look.key }, { t: " stop", c: "dim" }] : [];
	const parts: Part[] = [{ t: doing(st), c: "bold", fit: cutTo(doing(st)) },
		{ t: ` · ${progressBar(p)} `, fit: (w) => ` · ${w < 5 ? "" : `${progressBar(p, w - 4)} `}` }, { t: `${Math.round(100 * p)}%` },
		{ t: left && ` · ${left}`, fit: drop }, { t: paused }];
	// The key only where the rest fits whole beside a bar of four; the question always.
	const whole = [...parts, ...hint].reduce((n, q, i) => n + visibleWidth(i === 1 ? q.fit!(8) : q.t), 0) <= width;
	const tail = look.ask ? [{ t: " · ", c: "dim" }, look.ask] : whole ? hint : [];
	const head = partsLine([...parts, ...tail], [1, 3, 0], width, th);
	const warn = st.warning ? [partsLine([{ t: `  ⚠ ${st.warning}` }], [], width, th)] : [];
	return [head, ...warn, ...steps.map((s) => stepLine(s, now, look))];
}

/** A finished job in a few words: a learn or calibrate job's chat finding (one that stopped early: "can't be
 * steered"), a lens fit's windows, else how it ended. */
export function jobOutcome(st: LearnState): string {
	const r = st.result;
	if (!r || st.outcome !== "done") return `${st.outcome ?? "not finished"}${st.error ? ` (${st.error})` : ""}`;
	if (isLearnResult(r)) return r.steerable ? calibrationOutcome(r.calibration) : CANT_STEER;
	if (isLensLearnResult(r)) return fitOutcome(r.windows, r.heldout?.hit10, r.heldout?.logit_hit10);
	return "calibration" in r ? calibrationOutcome(r.calibration) : st.outcome;
}

/** A lens fit in a few words: "11 windows · hit@10 0.214 vs logit lens 0.148". */
function fitOutcome(windows: number | null | undefined, hit10?: number | null, logit?: number | null): string {
	return `${windows ?? 0} window${windows === 1 ? "" : "s"}` + (hit10 != null && logit != null ? ` · hit@10 ${f3(hit10)} vs logit lens ${f3(logit)}` : "");
}

/** A chat calibration in a few words, as a tag (chatTag): "16/18 good @0.4", "not calibrated". */
export function calibrationOutcome(c: Pick<LearnCalibration, "default_dose" | "good" | "turns" | "error"> | null | undefined): string {
	if (!c || c.error || c.default_dose == null || c.good == null || c.turns == null) return "not calibrated";
	return chatTag({ good: c.good, turns: c.turns, dose: c.default_dose });
}

/** The steps a result leaves out: they say nothing of it (the model unloaded, loaded, reloaded; a hosted engine held
 * and released; a lens fit's batch sized). */
const SILENT = new Set(["unload", "load model", "reload", "release", "batch"]);
/** A step the result shows: one that ran and says something of the result (a failed one only with a summary). */
const shown = (s: LearnStep) => !SILENT.has(s.label) && !s.label.startsWith("hold ") && (s.status === "done" || (s.status === "failed" && !!s.summary));

/** What `:concept learn NAME` needs after it to run a failed learn job again: nothing for texts on the model, --corpus
 * for supplied ones, else its description. */
function againArgs(st: LearnState): string {
	const src = st.corpus?.source;
	if (src === "own" || src === "shipped" || (!src && st.corpus?.stored)) return "";
	if (st.supplied) return ` --corpus ${st.supplied}`;
	const d = st.description?.trim();
	return !d ? " <what it means>" : d.includes('"') ? ` ${d}` : ` "${d}"`;
}

/** The one command that goes further from a finished job, as command forms and their words (commandLine), top's `:`
 * forms: the dose `:steer` now uses, or (not calibrated) `:concept calibrate`; the lens to use (`:jlens use`); a job that did not finish, how to run it again. Nothing for a learn job that can't be steered. */
export function nextStep(st: LearnState): string[] {
	const r = st.result;
	const fit = `:jlens learn ${st.source ? `${st.source} ` : ""}until HH:MM`;
	if (st.outcome !== "done") return st.kind === "calibrate" ? [`:concept calibrate ${st.name}`, " runs it again"]
		: st.kind === "lens-learn" ? (st.fit ? [`:jlens use ${st.fit.lens}`, " · ", fit, " resumes the fit"] : [fit, " starts it again"])
		: st.kind === "learn" ? [`:concept learn ${st.name}${againArgs(st)}`, " starts it again"] : [];
	if (!r) return [];
	if (isLensLearnResult(r)) return [`:jlens use ${r.lens}`];
	if (isLearnResult(r)) return !r.steerable ? [] : r.steer ? [`:steer ${st.name}`, ` uses dose ${sig3(r.steer.strength)}`] : [`:concept calibrate ${st.name}`, " runs it again"];
	const dose = !r.calibration?.error ? r.calibration?.default_dose : null;
	return dose == null ? [] : [`:steer ${st.name}`, ` uses dose ${sig3(dose)}`];
}

/** A finished job's lines: a head line (✓ and what it did, bold, then its outcome and its whole time, dim; a job that
 * did not finish or a learn job that can't be steered: ✗, and why), the steps that say something of the result
 * (stepLine; the calibrate step its doses: doseRow; a failed step that says the head's error again, left out), then
 * the one command that goes further (nextStep). */
export function jobEntryLines(st: LearnState, look: JobLook): string[] {
	const { th, width } = look, r = st.outcome === "done" ? st.result : null, error = st.error ?? "";
	const cant = !!r && isLearnResult(r) && !r.steerable, done = st.outcome === "done" && !cant;
	const what = done ? `${KINDS[st.kind]?.done ?? kindLabel(st.kind)} ${st.name}` : cant ? jobName(st) : `${jobName(st)} ${st.outcome ?? "not finished"}`;
	const said = done ? jobOutcome(st) : cant ? (r as LearnResult).reason || CANT_STEER : error;
	const took = st.started != null && st.updated != null ? ` · ${duration(st.updated - st.started)}` : "";
	const head = partsLine([{ t: done ? "✓" : "✗", c: done ? "success" : cant ? "warning" : "error" }, { t: " " }, { t: what, c: "bold", fit: cutTo(what) },
		{ t: said && ` · ${said}`, c: "dim", fit: (w) => (w < 5 ? "" : ` · ${cut(said, w - 3)}`) }, { t: took, c: "dim" }], [3, 2], width, th);
	const again = (s: LearnStep) => st.outcome !== "done" && s.status === "failed" && !!error && !!s.summary && (s.summary.includes(error) || error.includes(s.summary));
	// A calibration that ran: its doses in place of its calibrate step's summary.
	const c = r && "calibration" in r && r.calibration && !r.calibration.error ? parseCalibration(r.calibration) : null;
	const steps = (st.steps ?? []).filter((s) => shown(s) && !again(s)).map((s) => stepLine(s, 0, look, c && s.label === "calibrate" ? doseRow(c) : undefined));
	const next = nextStep(st);
	return [head, ...steps, ...(next.length ? [commandLine(next, width, th)] : [])];
}

/** The header's chip where the block has no room: "calibrating calm 40% · 3 min left", or the stop asked. */
export function jobChip(st: LearnState, now = Date.now() / 1000, ask?: string): string {
	if (ask) return ask;
	const left = typeof st.eta === "number" ? ` · ${Math.max(1, Math.round((st.eta - now) / 60))} min left` : "";
	return `${doing(st)} ${Math.round(100 * (Number(st.progress) || 0))}%${left}`;
}

/** The block: a running job's lines (learnWidgetLines) with `note` (what its stop said) under the head line, or a
 * finished job's (jobEntryLines); in at most `most` lines. Cut short, the lines that go first are those furthest from
 * what is happening: a running job keeps its head line, then its running step, the note, the warning, then the steps
 * nearest the running one; a finished one its head line, its command, then its last steps. */
export function jobBlock(st: LearnState, now: number, look: JobLook, most: number, note?: { text: string; c: string }): string[] {
	if (most < 1) return [];
	let lines: string[], rank: number[];
	if (st.outcome == null) {
		const ls = learnWidgetLines(st, now, look), steps = st.steps ?? [], warn = st.warning ? 1 : 0;
		const at = Math.max(0, steps.findIndex((s) => s.status === "running" || s.status === "pending"));
		const noteLine = note?.text ? [partsLine([{ t: "  " }, { t: note.text, c: note.c, fit: cutTo(note.text) }], [1], look.width, look.th)] : [];
		lines = [ls[0], ...noteLine, ...ls.slice(1)];
		rank = [0, ...noteLine.map(() => 2), ...(warn ? [3] : []), ...steps.map((s, i) => (s.status === "running" ? 1 : 4 + Math.abs(i - at)))];
	} else {
		lines = jobEntryLines(st, look);
		const n = lines.length, cmd = nextStep(st).length ? n - 1 : -1;
		rank = lines.map((_, i) => (i === 0 ? 0 : i === cmd ? 1 : 2 + n - i));
	}
	if (lines.length <= most) return lines;
	const keep = new Set(rank.map((r, i) => [r, i]).sort((a, b) => a[0] - b[0] || a[1] - b[1]).slice(0, most).map(([, i]) => i));
	return lines.filter((_, i) => keep.has(i));
}
