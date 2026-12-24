/**
 * top's steering against the server it shows (its host's calls: top.ts). The steer `top` shows is the server's
 * standing steer for the model watched (GET/POST /scope/api/steer, status `steers`), applied to every request for that
 * model that carries no steer of its own. Here: setting it (parts resolved from the concept list, steerFromProfile),
 * the Steer page's data, delete and link, the `:` line's commands (steer, concept and jlens, through their parsers), the
 * GPU job running (GET /scope/api/jobs) and its stop, and the word edit sent as top's own request (its answer read and
 * dropped: the reply comes on the live feed). No terminal: `api` asks the server (scopeJson), tests stand in for it.
 */

import { resolve } from "node:path";
import { calibrationTag, type ConceptInfo, type ConceptList, chatTag, fittingCalibration, learnTime, type LearnPlan, notLearnedText, parseConceptArgs, parseConcepts, parseLibrary,
	sayWhatText, timed } from "./concept.ts";
import type { DockHost, Said } from "./dock.ts";
import { type LearnState, jobName } from "./jobs.ts";
import { LABELS } from "./draw.ts";
import { type LensLearnPlan, lensLearnAsk, lensLearnNoFit, lensStatusText, lensUseText, parseLensArgs, resolveLensPath } from "./jlens.ts";
import { capsOf, hostOf, notRunning } from "./server.ts";
import type { Edited, Live } from "./state.ts";
import { type SteerPart, type SteerState, WORD_EDIT_ONLY, brokeText, parseSteerArgs, parseSteerText, steerFromProfile, steerFromWordOp, steerHeader, steerState, steeringText, wordBody } from "./steer.ts";
import { type Examples, type LinkOffer, keepOffer, linkedNote, parseExamples, parseSteering } from "./steerpage.ts";

type Note = { text: string; level: string };

/** The `:` line's forms, its help. */
export const COMMAND_HELP = "steer NAME [DOSE] [+ NAME …] · steer off · steer status · concept [NAME] · concept learn NAME [--corpus PATH] · concept calibrate NAME"
	+ " · jlens [on|off|use NAME] · jlens learn [PATH] until HH:MM";

/** The steer a server's map (status or GET /scope/api/steer `steers`) holds for `model`: by its name, else by its last
 * path part. */
export function steerFor(steers: unknown, model: string): string | undefined {
	if (!steers || typeof steers !== "object") return undefined;
	const m = steers as Record<string, unknown>, short = (k: string) => k.split("/").pop();
	const v = m[model] ?? Object.entries(m).find(([k]) => short(k) === short(model))?.[1];
	return typeof v === "string" ? v : undefined;
}

/** The job to show from GET /scope/api/jobs' answer (`latest`): one running, or one ended that `ran` (the jobs seen
 * running here) holds; none else. Each one seen running joins `ran`. */
export function jobOf(res: any, ran: Set<string>): LearnState | undefined {
	const st = res?.latest;
	if (!st || typeof st !== "object" || typeof st.job !== "string" || typeof st.name !== "string") return undefined;
	if (st.outcome == null) return ran.add(st.job), st;
	return ran.has(st.job) ? st : undefined;
}

/** What top.ts hands the steering calls: the server shown's routes (`api`: scopeJson there, a refusal as { error }),
 * its Live, the model watched (and the shown reply's, `replyModel`: the edit's), its engine (status `engine`: the job
 * times), its address and top's client id (the edit), a fetch (tests stand in), a draw, and `stopped`: its name while
 * it is stopped (nothing asked of it). */
export interface SteerServer {
	api(path: string, body?: unknown, ms?: number): Promise<any>;
	live(): Live;
	model(): string;
	replyModel?(): string;
	engine(): string | undefined;
	base(): string;
	auth(url: string): Record<string, string>;
	asker: string;
	fetch?: typeof fetch;
	changed(): void;
	stopped?(): string | undefined;
}

/** A word edit's or a link's answers can take long: a word vector reads the J-lens, a link reads it again. */
const WORDS_MS = 60_000, LINK_MS = 120_000;

/** top's steering calls (the dock's host: DockHost's steering, steerChats, steer, deleteConcept, linkOffer, link,
 * edit, command, job and cancelJob), and `took`: a status or GET /scope/api/steer's map put into a Live (`changes`
 * counts the steers set here: a status asked before one is not taken, top.ts). */
export function steerCalls(o: SteerServer) {
	const chats = new Map<string, Promise<Examples | { error: string }>>();   // the Steer page's test chats, for the session
	let offer: { model: string; got: Promise<any> } | undefined;   // the model's link offer, kept while it lasts (keepOffer)
	let job: LearnState | undefined;   // the job at the last poll: running, or ended after it was seen running (jobOf)
	const ran = new Set<string>();
	const err = (text: string): Note[] => [{ text, level: "error" }];
	const said = (n: Note[]): Said => {
		const e = n.find((x) => x.level === "error" || x.level === "warning");
		const x = e ?? n.at(-1) ?? { text: "", level: "info" };
		return { text: x.text, level: x.level };
	};
	const q = () => encodeURIComponent(o.model());
	/** What a request that got no answer says. */
	const silent = (e: any) => ({ error: `${hostOf(o.base())} did not answer: ${String(e?.message ?? e)}` });
	const ask = async (path: string, body?: unknown, ms?: number): Promise<any> => {
		const off = o.stopped?.();
		if (off) return { error: notRunning(off) };
		try {
			return await o.api(path, body, ms);
		} catch (e: any) {
			return silent(e);
		}
	};
	/** The engine watched, where learn's times are known for it. */
	const learnsOn = () => {
		const e = o.engine();
		return timed(e) ? e : undefined;
	};
	/** The watched model's concept list, or why there is none. */
	const conceptList = async (): Promise<ConceptList | { error: string }> => {
		const model = o.model(), raw = await ask(`/api/concepts?model=${q()}`);
		if (raw?.error) return { error: raw.error };
		return { model: typeof raw?.model === "string" ? raw.model : model, concepts: parseConcepts(raw), library: parseLibrary(raw),
			norms_note: typeof raw?.norms_note === "string" && raw.norms_note ? raw.norms_note : undefined };
	};
	/** The job on the server shown, asked again (the status poll's, top.ts); a failure keeps the last. */
	const jobs = async () => {
		const res = o.stopped?.() ? undefined : await ask("/api/jobs");   // stopped: none
		if (res?.error) return;
		const was = JSON.stringify(job);
		job = jobOf(res, ran);
		if (JSON.stringify(job) !== was) o.changed();
	};
	const calls = {
		changes: 0,
		jobs,
		/** The standing steer `text` for `model` into `live` (another model's: none); `note` its warning (SteerState.note). */
		took(live: Live, model: string, text: string | null | undefined, note?: string) {
			const s = parseSteerText(text, model);
			live.steer = s && note ? { ...s, note } : s;
		},
		/** The model's standing steer set to `text` ("": none): the server's accepted one shown, or its refusal. */
		async put(text: string, note?: string): Promise<SteerState | { error: string }> {
			const model = o.model(), res = await ask("/api/steer", { model, steer: text });
			if (res?.error || typeof res !== "object") return { error: res?.error ?? "no answer" };
			calls.changes++;
			calls.took(o.live(), model, typeof res.steer === "string" ? res.steer : steerFor(res.steers, model) ?? (res.steer === null ? "" : text), note);
			o.changed();
			return o.live().steer ?? steerState([], model);
		},
	};
	/** steer ARGS against the server's standing steer: off clears it, status says it, a steer is resolved from the
	 * concept list (steerFromProfile) and set. */
	const steer = async (args: string): Promise<Note[]> => {
		const p = parseSteerArgs(args), model = o.model();
		if ("error" in p && p.error) return err(p.error);
		if (p.cmd === "help") return [{ text: COMMAND_HELP, level: "info" }];
		if (p.cmd === "status") {
			const s = o.live().steer;
			return [{ text: s?.parts.length ? steeringText(s) : "steer: off", level: "info" }];
		}
		if (p.cmd === "off") {
			const r = await calls.put("");
			return "error" in r ? err(r.error) : [{ text: "steer: off", level: "info" }];
		}
		const wants = p.cmd === "set" ? p.parts ?? [] : [];
		if (wants.some((w) => w.op)) return err(WORD_EDIT_ONLY);
		if (!wants.length) return err("no concept given");
		const list = await conceptList();
		if ("error" in list) return err(list.error);
		const parts: SteerPart[] = [], warnings: string[] = [];
		for (const want of wants) {
			const info = list.concepts.find((c) => c.name === want.name);
			if (!info) return err(list.library.includes(want.name) ? notLearnedText(want.name, list, learnsOn())
				: `${want.name} is not a concept here: :concept lists them`);
			const s = steerFromProfile(info, want.dose);
			if ("error" in s) return err(s.error);
			parts.push(s);
			const broke = brokeText(info, s.strength);
			if (broke) warnings.push(broke);
		}
		const r = await calls.put(steerHeader(steerState(parts, model)), [...warnings, list.norms_note].filter(Boolean).join("; "));
		if ("error" in r) return err(r.error);
		return [{ text: steeringText(r, true), level: r.note ? "caution" : "info" }];
	};
	/** :concept ARGS: the list, one concept, a learn job (asked first: y), a calibration. */
	const concept = async (args: string): Promise<Said> => {
		const a = parseConceptArgs(args), model = o.model();
		if (a.cmd === "error") return said(err(a.error));
		if (a.cmd === "help") return { text: COMMAND_HELP, level: "info" };
		if (a.cmd === "calibrate") {
			const res = await ask("/api/concept/calibrate", { name: a.name, model });
			if (res?.error) return said(err(`calibrate: ${res.error}`));
			await calls.jobs();
			return { text: "", level: "info" };   // the job's block says the rest
		}
		if (a.cmd === "learn") {
			const corpus = a.corpus ? resolve(process.cwd(), a.corpus) : undefined;
			const plan: LearnPlan & { error?: string } = await ask(`/api/concept/learn?name=${encodeURIComponent(a.name)}&model=${q()}${corpus ? `&corpus=${encodeURIComponent(corpus)}` : ""}`);
			if (plan?.error) return said(err(`learn: ${plan.error}`));
			if (plan?.taken) return said(err(`learn ${a.name}: ${plan.taken}`));
			if (plan?.source === "write" && !a.description && !plan.description) return said(err(sayWhatText(a.name)));
			const engine = o.engine() ?? "omlx", time = timed(engine) ? `, about ${learnTime(engine, model)}` : "";
			const texts = plan?.source === "own" ? "its own texts" : plan?.source === "shipped" ? "metalscope's texts" : plan?.source === "corpus" ? `the texts in ${corpus}`
				: `texts ${model} writes`;
			const pause = engine === "omlx" ? `${model} unloaded, chat paused` : "chat refused while it measures";
			return { text: `learn ${a.name} on ${model} from ${texts}: ${pause}${time} · y starts`, level: "warning", confirm: async () => {
				const res = await ask("/api/concept/learn", { name: a.name, description: a.description, model, corpus });
				if (res?.error) return said(err(`learn: ${res.error}`));
				await calls.jobs();
				return { text: "", level: "info" };   // the job's block says the rest
			} };
		}
		const list = await conceptList();
		if ("error" in list) return said(err(list.error));
		const tag = (c: ConceptInfo) => { const cal = fittingCalibration(c); return cal ? `${c.name} ${chatTag(cal)}` : c.name; };
		if (a.cmd === "list") return { text: list.concepts.length ? `${list.concepts.length} on ${list.model}: ${list.concepts.filter((c) => !c.error).map(tag).join(" · ")}`
			: `none learned on ${list.model}: :concept learn NAME`, level: "info" };
		const c = list.concepts.find((x) => x.name === a.name);
		if (!c) return said(err(notLearnedText(a.name, list, learnsOn())));
		return { text: `${c.name}: ${c.title}${c.reader ? ` · steers at L${c.reader.layer}` : " · no steer layer"}${calibrationTag(c)}`, level: "info" };
	};
	/** :jlens ARGS: the served model's lens, one line; on, off and use switch it; learn a job (asked first: y). */
	const jlens = async (args: string): Promise<Said> => {
		const a = parseLensArgs(args), model = o.model();
		if (a.cmd === "error") return said(err(a.error));
		if (a.cmd === "help") return { text: COMMAND_HELP, level: "info" };
		if (a.cmd === "use") {
			const res = await ask("/api/lens/use", { model, name: a.name });
			return res?.error ? said(err(`jlens: ${res.error}`)) : { text: lensUseText(res), level: "info" };
		}
		if (a.cmd === "learn") {
			const path = a.path ? resolveLensPath(a.path, process.cwd()) : undefined;
			const p = new URLSearchParams({ model });
			if (a.until) p.set("until", a.until);
			if (a.windows) p.set("windows", String(a.windows));
			if (path) p.set("path", path);
			const plan: LensLearnPlan & { error?: string } = await ask(`/api/lens/learn?${p}`);
			if (plan?.error) return said(err(`jlens learn: ${plan.error}`));
			const none = lensLearnNoFit(plan);
			if (none) return said(err(`jlens learn: ${none}`));
			return { text: lensLearnAsk(plan, a.fresh), level: "warning", confirm: async () => {
				const res = await ask("/api/lens/learn", { model, path, until: a.until, windows: a.windows, fresh: a.fresh });
				if (res?.error) return said(err(`jlens learn: ${res.error}`));
				await calls.jobs();
				return { text: "", level: "info" };   // the job's block says the rest
			} };
		}
		const st = await ask(`/api/lens?model=${q()}`);
		return st?.error ? said(err(st.error)) : { text: lensStatusText(st), level: "info" };
	};
	const host: Required<Pick<DockHost, "steering" | "steerChats" | "steer" | "deleteConcept" | "linkOffer" | "link" | "edit" | "command" | "job" | "cancelJob">> = {
		// The Steer page's concepts, with the layer a steer pushes each at (the concept list's, as steer resolves it).
		steering: async () => {
			const model = o.model();
			const [steering, concepts] = await Promise.all([ask(`/api/steering?model=${q()}&served=${q()}`), ask(`/api/concepts?model=${q()}`)]);
			if (steering?.error) return { error: steering.error };
			const layers: Record<string, number | null> = {};
			if (!concepts?.error) for (const c of parseConcepts(concepts)) layers[c.name] = c.reader?.layer ?? null;
			return parseSteering(steering, model, layers);
		},
		// A concept's test chats at `dose` (none: its picked one), once a session.
		steerChats: (name: string, dose?: number) => {
			const key = `${o.model()}\u0000${name}\u0000${dose ?? ""}`;
			let got = chats.get(key);
			if (!got) {
				got = ask(`/api/steering/${encodeURIComponent(name)}/chats?model=${q()}${dose === undefined ? "" : `&dose=${dose}`}`)
					.then((res) => (res?.error ? (chats.delete(key), { error: res.error as string }) : parseExamples(res)));
				chats.set(key, got);
			}
			return got;
		},
		steer,
		// d, y on the Steer page: the concept taken out of the standing steer first where it is in it, then its data on
		// the checkpoint to the trash.
		deleteConcept: async (name: string) => {
			const on = o.live().steer?.parts.filter((p) => !p.band) ?? [];
			if (on.some((p) => p.name === name)) {
				const rest = on.filter((p) => p.name !== name);
				const r = await calls.put(rest.length ? steerHeader(steerState(rest, o.model())) : "");
				if ("error" in r) return err(r.error);
			}
			const res = await ask("/api/concept/delete", { name, model: o.model() });
			if (res?.error) return err(res.error);
			for (const k of [...chats.keys()]) if (k.split("\u0000")[1] === name) chats.delete(k);
			return [{ text: res?.definition === true ? `${name}'s description deleted` : `${name} deleted on ${res?.checkpoint ?? o.model()}: moved to the trash`, level: "info" }];
		},
		// The model's link offer, kept for the session once it lasts; another model's dropped.
		linkOffer: () => {
			const model = o.model(), had = offer;
			if (had && had.model === model) return had.got;
			const drop = () => void (offer?.got === got && (offer = undefined));
			const got: Promise<any> = ask(`/api/model/link?model=${q()}`).then((json) => (json?.error ? (drop(), null) : (keepOffer(json) || drop(), json)));
			offer = { model, got };
			return got;
		},
		// l, y on the Steer page: the model linked to the offer's candidate (the page picks one: its first).
		link: async (x: LinkOffer) => {
			const c = x.candidates[0];
			if (!x.model || !c) return undefined;
			const res = await ask("/api/model/link", { model: x.model, checkpoint: c.name }, LINK_MS);
			offer = undefined;
			return res?.error ? err(res.error) : [{ text: linkedNote(res, c), level: "info" }];
		},
		// The word edit, where the server takes it (status `chat`: the model's `edit`; else its caps' edit_at): the
		// edit's steer built from word vectors (a word vector a word: POST /scope/api/steer/words), then the reply
		// answered again from its token as top's own request (X-Scope-Edit); its answer is read and dropped, the reply
		// coming on the live feed (Live.edit: state.ts continues).
		edit: async (args, ids, at) => {
			const model = o.replyModel?.() ?? o.model(), st = await ask("/api/status");
			if (st?.error) return err(st.error);
			const mine = st?.chat?.[model] ?? Object.entries(st?.chat ?? {}).find(([k]) => k.split("/").pop() === model)?.[1];
			if (!((mine as any)?.edit ?? capsOf(st).includes("edit_at"))) return err(LABELS.editHere);
			const p = parseSteerArgs(args);
			if (p.cmd !== "set" || p.error || !p.parts?.length || p.parts.some((w) => !w.op)) return err(("error" in p && p.error) || LABELS.editNot);
			const parts: SteerPart[] = [];
			for (const want of p.parts) {
				const tok = ids[want.name];
				const made = await ask("/api/steer/words", wordBody(model, want.name, tok), WORDS_MS);
				if (made?.error) return err(`a word vector for ${tok?.text ?? want.name} could not be made: ${made.error}`);
				if (made?.cut?.length) return err(`${want.name} is more than one token: the edit takes a one-token word`);
				parts.push(steerFromWordOp(want, made, made.model ?? model));
			}
			const live = o.live(), header = steerHeader(steerState(parts, model));
			const r = [live.reply, live.prev].find((x) => x?.rid === at.rid);
			const edit: Edited = { ...at, steer: header, model };
			live.edit = edit;
			const url = `${o.base()}/v1/chat/completions`, over = () => ((edit.over = true), o.changed());
			let res: Response;
			try {
				res = await (o.fetch ?? fetch)(url, { method: "POST", headers: { ...o.auth(url), "content-type": "application/json", "X-Scope-Edit": `${at.rid}@${at.at} ${header}`,
					"X-Scope-Trace": "on", "X-Scope-Trace-Client": o.asker }, body: JSON.stringify({ model: r?.model ?? model, messages: [{ role: "user", content: "" }], stream: true }) });
			} catch (e: any) {
				over();
				return err(silent(e).error);
			}
			if (!res.ok) {
				over();
				return err(String((await res.json().catch(() => ({})))?.detail ?? `HTTP ${res.status}`));
			}
			// Read to its end and dropped: the reply comes on the live feed; cut off, the live feed says what came.
			const rd = res.body?.getReader();
			void (async () => {
				while (rd && !(await rd.read()).done);
			})().catch(() => {}).finally(over);
			return [];
		},
		// The `:` line: the steer, concept and jlens forms (a slash typed is dropped).
		command: async (line: string) => {
			const text = line.replace(/^\//, "").trim(), head = text.split(/\s+/)[0] ?? "", rest = text.slice(head.length).trim();
			if (!text || head === "help") return { text: COMMAND_HELP, level: "info" };
			if (head === "steer") return said(await steer(rest));
			if (head === "concept") return concept(rest);
			if (head === "jlens") return jlens(rest);
			return { text: `no command "${head}": steer, concept or jlens (:help)`, level: "error" };
		},
		job: () => job,
		// The running job stopped.
		cancelJob: async () => {
			const j = job;
			if (!j || j.outcome != null) return { text: "no job is running", level: "info" };
			const res = await ask(`/api/jobs/${encodeURIComponent(j.job)}/cancel`, {});
			if (res?.error) return { text: res.error, level: "error" };
			await calls.jobs();
			const after = j.kind === "calibrate" ? "" : `: the model is reloaded when it has stopped${j.kind === "lens-learn" ? "; the windows done are kept" : ""}`;
			return { text: res?.cancelled ? `stopping ${jobName(j)}${after}` : "it had already stopped", level: "info" };
		},
	};
	return Object.assign(calls, { host });
}
