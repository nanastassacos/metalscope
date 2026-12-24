import assert from "node:assert/strict";
import { test } from "node:test";
import { visibleWidth } from "@earendil-works/pi-tui";
import { Dock } from "../dock.ts";
import { dockTheme } from "../draw.ts";
import { type Live, type TokenEvent, onEvent } from "../state.ts";
import { parseSteerText, steerHeader, steerLabel, steerState } from "../steer.ts";
import { COMMAND_HELP, jobOf, steerCalls, steerFor } from "../steering.ts";
import { jobChip } from "../jobs.ts";
import { LENS_LINK, parseExamples, parseSteering, reading } from "../steerpage.ts";
import { STEER_KEY } from "../board.ts";

const dt = dockTheme();
const plain = (s: string) => s.replace(/\x1b\[[0-9;]*m/g, "");
const COLOURS: Record<string, number> = { success: 2, muted: 8, dim: 7, accent: 6, warning: 3, error: 1 };
const theme = {
	fg: (c: string, s: string) => `\x1b[38;5;${COLOURS[c] ?? 15}m${s}\x1b[39m`,
	bg: (_c: string, s: string) => `\x1b[48;5;236m${s}\x1b[49m`,
	bold: (s: string) => `\x1b[1m${s}\x1b[22m`,
};
const tick = () => new Promise((r) => setTimeout(r, 0));
const ticks = async (n = 4) => { for (let k = 0; k < n; k++) await tick(); };

// -- the steer text read back ----------------------------------------------------------------------------------------

test("parseSteerText: steerHeader's inverse, by round trip; the server's accepted forms; none or unreadable: undefined", () => {
	for (const h of ["calm@0.4/8", "calm@0.4/8+robotic@0.25/24", "remove~tok104495/18-44+tok7@0.7/31", "random~calm@0.4/8"]) {
		const s = parseSteerText(h, "M")!;
		assert.equal(steerHeader(s), h, h);
		assert.equal(s.model, "M");
	}
	const made = steerState([{ name: "a", model: "M", layer: 3, strength: 0.123456, source: "profile" }, { name: "w", model: "M", layer: 18, band: [18, 44], strength: 0, source: "words" }], "M");
	assert.equal(steerHeader(parseSteerText(steerHeader(made), "M")!), steerHeader(made));
	// The server's accepted text: a part without layers (its vector's own), a list of layers, options.
	const s = parseSteerText("calm@0.4+robotic@0.3/3,7-9;positions=decode", "M")!;
	assert.deepEqual(s.parts.map((p) => [p.name, p.strength, p.layer]), [["calm", 0.4, -1], ["robotic", 0.3, 3]]);
	assert.equal(steerLabel(s), "calm@0.4 + robotic@0.3 L3");
	assert.equal(steerLabel(parseSteerText("calm", "M")!), "calm");
	assert.equal(steerLabel(parseSteerText("random~calm@0.4/8", "M")!), "random~calm@0.4 L8");
	for (const bad of ["", null, undefined, "  ", "calm@x/8", "../x@0.4", "remove~x", "a@0.4/8+"]) assert.equal(parseSteerText(bad as any, "M"), undefined, String(bad));
});

test("a reply's steer from its start: the accepted text labelled; none named, not steered (top's sentSteer)", () => {
	const live: Live = { base: "", clientId: "", level: "on", connected: true, sentSteer: "" };
	onEvent(live, { type: "start", rid: "a", model: "M", steer: "calm@0.4/8+robotic@0.3/24" });
	assert.equal(live.reply!.steer, "calm@0.4 L8 + robotic@0.3 L24");
	onEvent(live, { type: "start", rid: "b", model: "M" });
	assert.equal(live.reply!.steer, "");
	onEvent(live, { type: "start", rid: "c", model: "M", steer: "\x1b[31mweird text" });
	assert.equal(live.reply!.steer, "·[31mweird text");                                    // unreadable: as sent, made safe
	onEvent(live, { type: "start", rid: "d", model: "M", steer: "calm@0.4/8 FAILED" });      // a saved reply's
	assert.equal(live.reply!.steer, "calm@0.4 L8 FAILED");
});

// -- the server, mocked per the contract ----------------------------------------------------------------------------------

const concept = (name: string, layer: number | null, dose: number | null, good = 15) => ({
	name, title: `${name[0].toUpperCase()}${name.slice(1)}`, description: `Sounding ${name}.`, model: "Flash",
	reader: layer === null ? null : { layer, strength: 0.4, concept: 1, control: 0 }, generation: layer === null ? null : { edge: 1.6 },
	steer: dose === null || layer === null ? null : { layer, strength: dose, basis: "chat" },
	calibration: dose === null || layer === null ? null : { version: 4, layer, default_dose: dose, good, turns: 18, strengths: [{ dose, good, turns: 18, coherence: 2.5 }] } });
const CONCEPTS = { model: "Flash", steer_enabled: true, concepts: [concept("calm", 8, 0.6), concept("robotic", 24, 0.3), concept("doubt", null, null), concept("terse", 8, null)],
	library: [{ name: "joyful", title: "Joyful", description: "Glad." }] };

/** A server per the contract: the standing steers, the concept list, jobs; `refuse` a steer it turns down (400). */
function server(o: { refuse?: string; norms?: string; chat?: any; caps?: string[]; job?: any } = {}) {
	const steers: Record<string, string> = {}, asked: [string, any][] = [];
	let job = o.job ?? null;
	const api = async (path: string, body?: unknown) => {
		asked.push([path, body]);
		if (path === "/api/steer" && body) {
			const { model, steer } = body as any;
			if (o.refuse && steer.includes(o.refuse)) return { error: `${o.refuse} has no strength table on ${model}` };
			if (steer) steers[model] = steer; else delete steers[model];
			return { enabled: true, model, steer: steers[model] ?? null, steers: { ...steers } };
		}
		if (path.startsWith("/api/steer?")) return { enabled: true, steers: { ...steers } };
		if (path.startsWith("/api/concepts?")) return { ...CONCEPTS, norms_note: o.norms };
		if (path.startsWith("/api/status")) return { chat: o.chat ?? { Flash: { edit: true } }, caps: o.caps ?? [], steers: { ...steers } };
		if (path === "/api/steer/words") return { name: (body as any).name, model: "Flash", layers: [18, 44], words: (body as any).words, cut: [], band: [18, 44] };
		if (path === "/api/concept/calibrate") return (job = { job: "cal-1", kind: "calibrate", name: (body as any).name, progress: 0, eta: null, outcome: null }), { job: "cal-1" };
		if (path.startsWith("/api/concept/learn?")) return { name: "joyful", source: "shipped", texts: "texts by metalscope", description: "", taken: null };
		if (path === "/api/concept/learn") return (job = { job: "learn-1", kind: "learn", name: (body as any).name, progress: 0.1, outcome: null }), { job: "learn-1" };
		if (path === "/api/jobs") return { latest: job, jobs: [] };
		if (path.endsWith("/cancel")) return (job = job && { ...job, outcome: "interrupted" }), { cancelled: true };
		if (path.startsWith("/api/lens?")) return { model: "Flash", installed: true, path: "/l/Flash-4bit", lenses_dir: "/l", candidates: [{ name: "Flash-4bit", in_use: true, why: "in use" }] };
		if (path === "/api/lens/use") return (body as any).name === "nope" ? { error: "no lens nope for Flash" } : { model: "Flash", lens: (body as any).name, was: "Flash-4bit", live: (body as any).name };
		if (path.startsWith("/api/lens/learn?")) return path.includes("path=") && path.includes("missing")
			? { error: "/work/missing does not exist" } : { model: "Flash", until: "07:30", windows: null, windows_estimate: 9, resume: 5, kind: "default", lens: "Flash-learned-20261215" };
		if (path === "/api/lens/learn") return (job = { job: "lens-1", kind: "lens-learn", name: "Flash", progress: 0, outcome: null }), { job: "lens-1" };
		if (path === "/api/concept/delete") return { checkpoint: "Flash" };
		if (path.startsWith("/api/steering?")) return STEERING;
		if (path.startsWith("/api/model/link")) return body ? { checkpoint: (body as any).checkpoint, concepts: 3, lenses: 1 } : { model: "Flash", candidates: [] };
		return { error: "no such route", missing: true };
	};
	return { api, steers, asked };
}

/** top's steering calls on a mocked server, for the model Flash; `sent` the edit's requests (fetch); `stopped` the
 * server's name while it is stopped. */
function wired(o: Parameters<typeof server>[0] & { stopped?: string } = {}) {
	const srv = server(o);
	const live: Live = { base: "http://127.0.0.1:8009", clientId: "", level: "on", connected: true, sentSteer: "",
		reply: { rid: "r1", tokens: [], done: true, prefill: 0, model: "Flash" } };
	const sent: { url: string; init: any }[] = [];
	let draws = 0;
	const fetchMock = (async (url: string, init: any) => (sent.push({ url, init }), new Response("data: [DONE]\n\n", { status: 200 }))) as any;
	const calls = steerCalls({ api: srv.api, live: () => live, model: () => "Flash", engine: () => "ds4", base: () => live.base, auth: () => ({}), asker: "top-1",
		fetch: fetchMock, changed: () => void draws++, stopped: () => o.stopped });
	return { ...srv, live, calls, host: calls.host, sent, draws: () => draws };
}

test("LENS with no J-lens names the Steer page's own key as where to link one", () => {
	for (const said of LENS_LINK) assert.ok(said.includes(` ${STEER_KEY} to link `), said);
});

test("a stopped server: nothing asked of it or sent; the Steer page, : commands and the word edit say it is not running", async () => {
	const w = wired({ stopped: "ds4" }), no = { text: "ds4 is not running", level: "error" };
	assert.deepEqual(await w.host.steering(), { error: "ds4 is not running" });
	assert.deepEqual(await w.host.steer("calm"), [no]);
	assert.deepEqual(await w.host.command("concept list"), no);
	assert.deepEqual(await w.host.command("jlens"), no);
	assert.deepEqual(await w.host.edit("-cat", {} as any, { rid: "r1", at: 0 } as any), [no]);
	assert.deepEqual([w.asked, w.sent], [[], []]);
});

test("jobs: a stopped server shows none, the last server's put away", async () => {
	let off: string | undefined;
	const live = { base: "http://127.0.0.1:8009", clientId: "", level: "on", connected: true, sentSteer: "" } as Live;
	const api = async (path: string) => (path === "/api/jobs" ? { latest: { job: "j1", name: "calm", kind: "learn", outcome: null } } : {});
	const s = steerCalls({ api, live: () => live, model: () => "Flash", engine: () => "omlx", base: () => live.base, auth: () => ({}), asker: "t", changed: () => {}, stopped: () => off });
	await s.jobs();
	assert.equal(s.host.job!()?.job, "j1");
	off = "ds4";
	await s.jobs();
	assert.equal(s.host.job!(), undefined);
});

test("ctrl+n (serverChanged): a `:` command's y and the job's stop? y pending are called off", async () => {
	const confirmed: string[] = [];
	const { d } = steerDock({ command: async () => ({ text: "learn x · y starts", level: "warning", confirm: async () => (confirmed.push("x"), { text: "", level: "info" }) }) });
	await tick();
	d.handleInput(":");
	for (const k of "concept learn x") d.handleInput(k);
	d.handleInput(KEY.enter);
	await ticks();
	(d as any).jobAsk = "j";
	d.serverChanged();
	d.handleInput("y");
	await ticks();
	assert.deepEqual([confirmed, (d as any).jobAsk], [[], undefined]);
});

test("steer: parts resolved from the concept list, the standing steer set (POST /api/steer) and shown as the server accepted it", async () => {
	const w = wired();
	const said = await w.host.steer("calm + robotic 0.25");
	assert.deepEqual(w.asked.find(([p]) => p === "/api/steer")![1], { model: "Flash", steer: "calm@0.6/8+robotic@0.25/24" });
	assert.equal(steerLabel(w.live.steer!), "calm@0.6 L8 + robotic@0.25 L24");
	assert.deepEqual(said, [{ text: "steering calm@0.6 L8 + robotic@0.25 L24", level: "info" }]);
	assert.equal(w.calls.changes, 1);
	assert.ok(w.draws() > 0);
	assert.deepEqual(await w.host.steer("status"), [{ text: "steering calm@0.6 L8 + robotic@0.25 L24", level: "info" }]);
	assert.deepEqual(await w.host.steer("off"), [{ text: "steer: off", level: "info" }]);
	assert.equal(w.live.steer, undefined);
	assert.deepEqual(w.steers, {});
	assert.deepEqual(await w.host.steer("status"), [{ text: "steer: off", level: "info" }]);
});

test("steer: a warning where replies broke at the dose asked, before the server's own; nothing else said of a dose", async () => {
	const w = wired(), said = async (x: typeof w, args: string) => (await x.host.steer(args))[0];
	const broke = "calm's replies broke at dose 1.6 in :concept learn's test: expect damage at 2";
	assert.deepEqual(await said(w, "calm 2"), { text: `steering calm@2 L8 · warning: ${broke}`, level: "caution" });
	for (const args of ["calm", "calm 0.5", "terse 0.4"]) assert.doesNotMatch((await said(w, args)).text, / · /, args);
	assert.deepEqual(await said(wired({ norms: "few traces" }), "calm 2"), { text: `steering calm@2 L8 · warning: ${broke}; few traces`, level: "caution" });
});

test("steer: refusals and errors in top's words, nothing changed; at most 8 parts", async () => {
	const w = wired({ refuse: "robotic" });
	await w.host.steer("calm");
	const was = w.live.steer;
	const err = async (args: string) => (await w.host.steer(args))[0];
	assert.deepEqual(await err("robotic"), { text: "robotic has no strength table on Flash", level: "error" });           // the server's 400 detail
	assert.equal(w.live.steer, was);
	assert.match((await err("doubt")).text, /^doubt can't be steered on Flash: :concept learn found no layer/);
	assert.match((await err("terse")).text, /give a dose \(:steer terse 0\.4\) or run :concept calibrate terse\.$/);
	assert.equal((await err("joyful")).text, "joyful is not learned on Flash yet: :concept learn joyful, about 4 to 7.5 h on ds4");
	assert.equal((await err("nope")).text, "nope is not a concept here: :concept lists them");
	assert.equal((await err("-word")).text, "a word changes one token (the word edit), not a whole reply");
	assert.equal((await err(Array.from({ length: 9 }, (_, i) => `c${i}`).join(" + "))).text, "at most 8 concepts in one steer");
	assert.equal((await err("calm 9")).text, "dose must be a number from 0.001 to 4");
	assert.equal(w.live.steer, was);
});

test("the status poll's map: the model's steer by name or by its last path part; another model's, none", () => {
	assert.equal(steerFor({ Flash: "calm@0.4/8" }, "Flash"), "calm@0.4/8");
	assert.equal(steerFor({ "org/Flash": "calm@0.4/8" }, "Flash"), "calm@0.4/8");
	assert.equal(steerFor({ Other: "calm@0.4/8" }, "Flash"), undefined);
	assert.equal(steerFor(undefined, "Flash"), undefined);
	const w = wired();
	w.calls.took(w.live, "Flash", "calm@0.4/8");
	assert.equal(steerLabel(w.live.steer!), "calm@0.4 L8");
	w.calls.took(w.live, "Flash", undefined);
	assert.equal(w.live.steer, undefined);
});

test("the `:` line's commands: help, concept list, one concept, calibrate, learn asked first (y), unknown words", async () => {
	const w = wired();
	const cmd = (line: string) => w.host.command(line);
	assert.equal((await cmd("")).text, COMMAND_HELP);
	assert.equal((await cmd("help")).text, COMMAND_HELP);
	assert.equal((await cmd("steer help")).text, COMMAND_HELP);
	assert.deepEqual(await cmd("fly away"), { text: 'no command "fly": steer, concept or jlens (:help)', level: "error" });
	assert.match((await cmd("concept list")).text, /^4 on Flash: calm 15\/18 good @0\.6 · robotic 15\/18 good @0\.3 · doubt · terse$/);
	assert.equal((await cmd("concept calm")).text, "calm: Calm · steers at L8 · chat: 15/18 good @0.6");
	assert.equal((await cmd("/steer calm")).text, "steering calm@0.6 L8");                       // a slash typed: dropped
	assert.equal((await cmd("concept nope")).level, "error");
	assert.equal((await cmd("concept joyful")).text, "joyful is not learned on Flash yet: :concept learn joyful, about 4 to 7.5 h on ds4");
	assert.equal((await cmd("concept delete calm")).level, "error");                               // not a form: the Steer page's d deletes
	assert.deepEqual(await cmd("concept calibrate calm"), { text: "", level: "info" });             // started: the job's block says it
	assert.equal(jobChip(w.host.job()!), "calibrating calm 0%");
	const learn = await cmd("concept learn joyful");
	assert.equal(learn.text, "learn joyful on Flash from metalscope's texts: chat refused while it measures, about 4 to 7.5 h on ds4 · y starts");
	assert.ok(!w.asked.some(([p, b]) => p === "/api/concept/learn" && b));                        // nothing started yet
	assert.deepEqual(await learn.confirm!(), { text: "", level: "info" });
	assert.deepEqual(w.asked.find(([p, b]) => p === "/api/concept/learn" && b)![1], { name: "joyful", description: "", model: "Flash", corpus: undefined });
	assert.equal(w.host.job()?.name, "joyful");
});

test("the `:` line's jlens: status, on, off, use, learn asked first (y) and shown as the job; errors in top's words", async () => {
	const w = wired();
	const cmd = (line: string) => w.host.command(line);
	assert.deepEqual(await cmd("jlens"), { text: "J-lens for Flash: Flash-4bit", level: "info" });
	assert.equal((await cmd("jlens status")).text, "J-lens for Flash: Flash-4bit");
	assert.ok(w.asked.some(([p]) => p === "/api/lens?model=Flash"));
	assert.equal((await cmd("jlens help")).text, COMMAND_HELP);
	assert.match(COMMAND_HELP, /jlens \[on\|off\|use NAME\] · jlens learn \[PATH\] until HH:MM$/);
	assert.deepEqual(await cmd("jlens off"), { text: "J-lens off for Flash (was Flash-4bit) · from the next token", level: "info" });
	assert.deepEqual(w.asked.at(-1), ["/api/lens/use", { model: "Flash", name: "logit" }]);
	await cmd("jlens on");
	assert.deepEqual(w.asked.at(-1), ["/api/lens/use", { model: "Flash", name: "jlens" }]);
	assert.equal((await cmd("jlens use Flash-x")).text, "J-lens for Flash: Flash-x (was Flash-4bit) · from the next token");
	assert.deepEqual(await cmd("jlens use nope"), { text: "jlens: no lens nope for Flash", level: "error" });
	assert.deepEqual(await cmd("jlens learn"), { text: "say until when: :jlens learn [PATH] until HH:MM (or windows N); the model is unloaded until then", level: "error" });
	assert.deepEqual(await cmd("jlens learn missing until 07:30"), { text: "jlens learn: /work/missing does not exist", level: "error" });
	const learn = await cmd("jlens learn until 07:30 fresh");
	assert.equal(learn.text, "jlens learn on the default corpus until 07:30: Flash unloaded, chat paused, about 9 windows · y starts");
	assert.match((await cmd("jlens learn until 07:30")).text, /about 9 windows, resumes 5 done · y starts$/);   // without fresh
	assert.equal(learn.level, "warning");
	assert.deepEqual(w.asked.at(-1), ["/api/lens/learn?model=Flash&until=07%3A30", undefined]);
	assert.ok(!w.asked.some(([p, b]) => p === "/api/lens/learn" && b));                           // nothing started yet
	assert.deepEqual(await learn.confirm!(), { text: "", level: "info" });                        // started: the job's block says it
	assert.deepEqual(w.asked.find(([p, b]) => p === "/api/lens/learn" && b)![1], { model: "Flash", path: undefined, until: "07:30", windows: undefined, fresh: true });
	assert.equal(w.host.job()?.kind, "lens-learn");
	assert.equal(jobChip(w.host.job()!), "learning a lens for Flash 0%");
	const own = await cmd("jlens learn ~/notes windows 2");
	assert.match(w.asked.at(-1)![0], /^\/api\/lens\/learn\?model=Flash&windows=2&path=%2F.+%2Fnotes$/);   // ~ made absolute for the server
	assert.equal(own.level, "warning");
});

test("jobs: GET /api/jobs' latest kept whole while it runs, and once ended only where it was seen running; cancel posts the running job's", async () => {
	const ran = new Set<string>();
	const running = { job: "j", kind: "calibrate", name: "calm", progress: 0.4, eta: 1000 + 180, outcome: null, steps: [] };
	assert.equal(jobOf({ latest: { ...running, outcome: "done" } }, ran), undefined);            // ended before top saw it run: not shown
	assert.deepEqual(jobOf({ latest: running }, ran), running);
	assert.equal(jobChip(running as any, 1000), "calibrating calm 40% · 3 min left");
	assert.deepEqual(jobOf({ latest: { ...running, outcome: "done" } }, ran), { ...running, outcome: "done" });
	assert.equal(jobOf({ latest: null }, ran), undefined);
	assert.equal(jobOf({ latest: { job: 3 } }, ran), undefined);
	const w = wired({ job: { job: "j9", kind: "learn", name: "calm", progress: 0.5, outcome: null } });
	await w.calls.jobs();
	assert.equal(jobChip(w.host.job()!), "learning calm 50%");
	const draws = w.draws();
	await w.calls.jobs();
	assert.equal(w.draws(), draws);                                                              // nothing new: no draw
	assert.deepEqual(await w.host.cancelJob(), { text: "stopping learn calm: the model is reloaded when it has stopped", level: "info" });
	assert.ok(w.asked.some(([p]) => p === "/api/jobs/j9/cancel"));
	assert.equal(w.host.job()?.outcome, "interrupted");                                         // seen running: its end kept
	assert.deepEqual(await w.host.cancelJob(), { text: "no job is running", level: "info" });
});

test("delete: the concept taken out of the standing steer first, the rest kept; then the delete posted", async () => {
	const w = wired();
	await w.host.steer("calm + robotic");
	const said = await w.host.deleteConcept("calm");
	assert.equal(w.steers.Flash, "robotic@0.3/24");
	assert.deepEqual(w.asked.at(-1), ["/api/concept/delete", { name: "calm", model: "Flash" }]);
	assert.deepEqual(said, [{ text: "calm deleted on Flash: moved to the trash", level: "info" }]);
});

test("the LENS word edit: the word vector made, the edit sent as top's own request (X-Scope-Edit), its reply taken from the live stream", async () => {
	const w = wired();
	const said = await w.host.edit("-tok7", { tok7: { id: 7, text: " soccer" } }, { rid: "r1", at: 5 });
	assert.deepEqual(said, []);
	assert.deepEqual(w.asked.find(([p]) => p === "/api/steer/words")![1], { model: "Flash", name: "tok7", words: [" soccer"], ids: [7] });
	assert.equal(w.sent.length, 1);
	const { url, init } = w.sent[0];
	assert.equal(url, "http://127.0.0.1:8009/v1/chat/completions");
	assert.equal(init.headers["X-Scope-Edit"], "r1@5 remove~tok7/18-44");
	assert.equal(init.headers["X-Scope-Trace-Client"], "top-1");
	assert.equal(init.headers["X-Scope-Steer"], undefined);                                     // the standing steer applies
	assert.equal(JSON.parse(init.body).stream, true);
	assert.ok(w.live.edit && !w.live.edit.answered);
	// The re-answered reply on the live stream continues r1 from token 5: it takes the edit.
	w.live.reply!.tokens = [0, 1, 2, 3, 4, 5, 6].map((i) => ({ i, id: i, text: ` t${i}`, p: 0.9, entropy: 0, alts: [], n_layers: 48 }) as TokenEvent);
	onEvent(w.live, { type: "start", rid: "r2", model: "Flash", client: "top-1", edit: { of: "r1", at: 5 } });
	assert.equal(w.live.reply!.of, "r1");
	assert.ok(w.live.edit?.answered);
	await ticks();
	assert.ok(w.live.edit?.over);                                                               // its HTTP answer read and dropped
	// A swap: the old word removed, the new pushed at the band's middle.
	const v = wired();
	await v.host.edit("tok7>tok9@0.7", { tok7: { id: 7, text: " soccer" }, tok9: { id: 9, text: " rugby" } }, { rid: "r1", at: 2, want: "rugby" });
	assert.equal(v.sent[0].init.headers["X-Scope-Edit"], "r1@2 remove~tok7/18-44+tok9@0.7/31");
	// Where the server cannot: said, nothing sent.
	const no = wired({ chat: { Flash: { edit: false } } });
	assert.deepEqual(await no.host.edit("-tok7", {}, { rid: "r1", at: 5 }), [{ text: "this server cannot edit one token of this model", level: "error" }]);
	assert.equal(no.sent.length, 0);
	const caps = wired({ chat: {}, caps: ["edit_at"] });                                         // the model not listed: the server's caps
	assert.deepEqual(await caps.host.edit("-tok7", {}, { rid: "r1", at: 5 }), []);
});

// -- the dock: the Steer page, the chips, the `:` line ---------------------------------------------------------------------

const row = (dose: number, good: number) => ({ dose, good, turns: 18, style: Math.min(3, dose * 6), coherence: Math.max(0, 3 - dose * 3), graded: 18 });
function chatConcept(name: string, layer: number, pick: number, goods: [number, number][]) {
	return { name, title: `${name[0].toUpperCase()}${name.slice(1)} register`, description: `Sounding ${name}.`,
		chat: { default_dose: pick, good: goods.find(([d]) => d === pick)?.[1] ?? 0, turns: 18, layer,
			plain: { dose: 0, good: 0, turns: 18, coherence: 3, graded: 18, style: 0.1 }, strengths: goods.map(([d, g]) => row(d, g)) }, chat_stale: false };
}
const STEERING = { model: "Flash", checkpoint: "Flash", concepts: [
	{ name: "doubt", title: "Doubt", description: "Hedging.", chat: null, chat_stale: false },
	chatConcept("calm", 8, 0.6, [[0.2, 3], [0.4, 7], [0.6, 9], [0.8, 4]]),
	chatConcept("robotic", 24, 0.3, [[0.1, 2], [0.2, 9], [0.3, 15], [0.4, 12], [0.6, 3]]),
	chatConcept("joyful", 16, 0.3, [[0.2, 9], [0.3, 14], [0.4, 16], [0.6, 11]]),
] };
const CHATS = { dose: 0.3, conversations: [{ title: "A chat", turns: [{ turn: 1, user: "Hey!", plain: { text: "Hi.", grade: { style: 0, coherence: 3 } },
	steered: { text: "Status: nominal.", grade: { style: 2, coherence: 3 }, good: true } }] }] };
const tok = (i: number): TokenEvent => ({ i, id: i, text: " w", p: 0.9, entropy: 0.1, alts: [], n_layers: 48 } as any);
const KEY = { up: "\x1b[A", down: "\x1b[B", right: "\x1b[C", left: "\x1b[D", enter: "\r", esc: "\x1b", bs: "\x7f" };

/** top's dock on the Steer page; `applied` what it set (host.steer's args), the standing steer as the server would
 * hold it (live.steer). */
function steerDock(over: Record<string, any> = {}, rows = 44) {
	const live: Live = { base: "http://x", clientId: "", level: "on", connected: true, dense: "", reply: { rid: "r", tokens: [tok(0), tok(1), tok(2)], done: true, prefill: 1, model: "Flash" } } as any;
	const applied: string[] = [], commands: string[] = [];
	const host: any = { live, captions: false, steerModel: () => "Flash",
		steering: async () => parseSteering(STEERING, "Flash"),
		steerChats: async () => parseExamples(CHATS),
		steer: async (args: string) => (applied.push(args), [{ text: `set ${args}`, level: "info" }]),
		command: async (line: string) => (commands.push(line), { text: `ran ${line}`, level: "info" }),
		...over };
	const d = new Dock({ terminal: { rows }, requestRender() {} }, theme, host);
	return { d, host, live, applied, commands };
}
const text = (d: Dock, width = 104) => d.render(width).map((l) => plain(l).replace(/^ {2}/, "").replace(/\s+$/, ""));
const on = (live: Live, ...parts: [string, number, number][]) =>
	void (live.steer = steerState(parts.map(([name, strength, layer]) => ({ name, strength, layer, model: "Flash", source: "profile" as const })), "Flash"));

test("top: 6 opens the Steer page where the host steers; its keys; 6 the board again", async () => {
	const { d } = steerDock();
	await tick();
	assert.ok(!d.steerPage);
	d.handleInput("6");
	assert.ok(d.steerPage);
	const lines = text(d);
	assert.ok(lines.some((l) => /^▸ robotic/.test(l)), lines.join("\n"));
	assert.match(text(d, 200).at(-1)!, /↑\/↓ concept · ←\/→ dose · enter steer · x off · c calibrate · d delete · n\/N turn/);
	d.handleInput("6");
	assert.ok(!d.steerPage);
});

test("Steer page: enter adds the concept to the steer on, or changes its dose; dose 0 and x take it out; x elsewhere, all off", async () => {
	const { d, live, applied } = steerDock();
	await tick();
	d.handleInput("6");
	d.handleInput(KEY.enter);                                                                    // robotic at its pick, nothing on
	await tick();
	assert.deepEqual(applied, ["robotic 0.3"]);
	on(live, ["calm", 0.6, 8]);
	d.handleInput(KEY.enter);                                                                    // added after calm
	await tick();
	assert.equal(applied.at(-1), "calm 0.6 + robotic 0.3");
	on(live, ["calm", 0.6, 8], ["robotic", 0.3, 24]);
	assert.match(text(d, 160).find((l) => l.includes("Robotic register"))!, /on at 0\.3/);
	assert.match(text(d, 160).at(-1)!, /enter steer · x remove ·/);
	d.handleInput(KEY.right);
	d.handleInput(KEY.enter);                                                                    // its dose changed, in place
	await tick();
	assert.equal(applied.at(-1), "calm 0.6 + robotic 0.4");
	for (let k = 0; k < 6; k++) d.handleInput(KEY.left);
	assert.ok(text(d).join("\n").includes("enter takes it out of the steer"));
	d.handleInput(KEY.enter);                                                                    // no steering: out
	await tick();
	assert.equal(applied.at(-1), "calm 0.6");
	d.handleInput("x");                                                                          // x on a concept in it: out
	await tick();
	assert.equal(applied.at(-1), "calm 0.6");
	d.handleInput(KEY.down);                                                                     // joyful: not in it
	d.handleInput("x");
	await tick();
	assert.equal(applied.at(-1), "off");
	on(live, ["calm", 0.6, 8]);
	d.handleInput(KEY.up);
	d.handleInput(KEY.up);                                                                       // calm, the last part: out is off
	d.handleInput("x");
	await tick();
	assert.equal(applied.at(-1), "off");
	const n = applied.length;
	live.steer = undefined;
	for (let k = 0; k < 6; k++) d.handleInput(KEY.left);
	d.handleInput(KEY.enter);                                                                    // no steering, nothing on: nothing sent
	await tick();
	assert.equal(applied.length, n);
	assert.deepEqual(reading(parseSteering(STEERING, "Flash").concepts[0], { dose: 0, good: 0, turns: 18, style: 0, sense: 3 }, ["calm"]), ["muted", "what the model does on its own"]);
});

test("Steer page: the server's refusal is its note in red; through top's steer calls, 8 parts at most", async () => {
	const w = wired({ refuse: "robotic" });
	const { d } = steerDock({ steer: w.host.steer, live: w.live });
	await tick();
	d.handleInput("6");
	d.handleInput(KEY.enter);
	await ticks();
	assert.ok(d.render(200).some((l) => l.includes(dt.fg("error", "robotic has no strength table on Flash"))), text(d, 200).join("\n"));
	on(w.live, ...Array.from({ length: 8 }, (_, i) => [`c${i}`, 0.3, 8] as [string, number, number]));
	d.handleInput(KEY.up);
	d.handleInput(KEY.enter);
	await ticks();
	assert.ok(text(d, 200).join("\n").includes("at most 8 concepts in one steer"));
});

test("Steer page: c calibrates the concept under the cursor (the `:` line's command); C, y stop the running job", async () => {
	let job: any = { job: "j1", kind: "calibrate", name: "calm", phase: "calibrating", progress: 0.4, eta: Date.now() / 1000 + 180, outcome: null,
		steps: [{ label: "calibrate", status: "running", n: 7, total: 18, started: Date.now() / 1000 - 60 }] };
	const stops: string[] = [];
	const { d, commands } = steerDock({ job: () => job, cancelJob: async () => (stops.push(job.job), { text: "stopping calibrate calm", level: "info" }) });
	await tick();
	d.handleInput("6");
	d.handleInput("c");
	await ticks();
	assert.deepEqual(commands, ["concept calibrate robotic"]);
	assert.ok(text(d).join("\n").includes("✓ ran concept calibrate robotic"));
	// The job in its block over the key line's rule, the stop key named there; not in the header.
	const head = (ls = text(d)) => ls.find((l) => l.startsWith("calibrating calm"))!;
	const lines = text(d), at = lines.indexOf(head(lines));
	assert.match(head(lines), /^calibrating calm · █+░+ 40% · about 3 min left · C stop$/);
	assert.match(lines[at + 1], /^ {2}[⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏] calibrate {3}█+░+ 7\/18 · 1m 0\ds$/);
	assert.match(lines[at + 2], /^─+$/);
	assert.equal(at + 3, lines.length - 1);                                                      // the key line under it
	assert.doesNotMatch(lines[0], /calibrating/);
	// C asks in the block, nowhere else; any other key calls it off.
	d.handleInput("C");
	assert.match(head(), / 40% · about 3 min left · stop\? y$/);
	assert.equal(text(d).filter((l) => /stop/.test(l)).length, 1);
	d.handleInput(KEY.down);
	assert.match(head(), / · C stop$/);
	d.handleInput("y");
	await ticks();
	assert.deepEqual(stops, []);
	d.handleInput("C");
	d.handleInput("y");
	await ticks();
	assert.deepEqual(stops, ["j1"]);
	// Stopping: said in the block, under its head line, until a key.
	const ls = text(d), h = ls.indexOf(head(ls));
	assert.match(ls[h], / · stopping…$/);
	assert.equal(ls[h + 1], "  stopping calibrate calm");
	assert.ok(!ls.slice(0, h).some((l) => /stopping/.test(l)));
	d.handleInput(KEY.down);
	assert.ok(!text(d).includes("  stopping calibrate calm"));
	assert.match(head(), / · stopping…$/);                                                      // until it has stopped
});

test("Steer page: l picks a candidate to link (l the next), y links it", async () => {
	const linked: string[] = [];
	const offer = { model: "Flash", shape: { n_layers: 48, width: 4096 }, candidates: [{ name: "A", concepts: 3, lenses: 1 }, { name: "B", concepts: 1, lenses: 0 }] };
	const { d } = steerDock({ steering: async () => ({ model: "Flash", concepts: [] }), linkOffer: async () => ({ ...offer, candidates: offer.candidates.map((c) => ({ ...c })) }),
		link: async (o: any) => (linked.push(o.candidates[0].name), [{ text: `linked to ${o.candidates[0].name}`, level: "info" }]) });
	await ticks();
	d.handleInput("6");
	await ticks();
	d.handleInput("l");
	assert.ok(text(d).join("\n").includes("y links Flash to A · l the next"));
	d.handleInput("l");
	assert.ok(text(d).join("\n").includes("y links Flash to B · l the next"));
	d.handleInput("y");
	await ticks();
	assert.deepEqual(linked, ["B"]);
	d.handleInput("l");
	d.handleInput(KEY.down);                                                                     // called off
	d.handleInput("y");
	await ticks();
	assert.deepEqual(linked, ["B"]);
});

test("the header's STEER chip while the model has a standing steer; each reply's steered X", async () => {
	const { d, live } = steerDock();
	await tick();
	assert.doesNotMatch(text(d)[0], /STEER|no steering/);
	on(live, ["calm", 0.6, 8]);
	live.reply!.steer = "calm@0.6 L8";
	d.invalidate();
	const lines = text(d);
	assert.match(lines[0], / STEER calm@0\.6 L8$/);
	assert.ok(lines.some((l) => /^REPLY {2}steered calm@0\.6 L8/.test(l)), lines.join("\n"));
	live.reply!.steer = "";
	d.invalidate();
	assert.ok(text(d).some((l) => /^REPLY {2}not steered/.test(l)));
});

test("the `:` line: from any page, typed with ⌫, esc closes it; enter runs it, what it said stays until the next key; y where it asks", async () => {
	const confirmed: string[] = [];
	const { d, commands } = steerDock({ command: async (line: string) => (commands.push(line),
		line === "concept learn x" ? { text: "learn x · y starts", level: "warning", confirm: async () => (confirmed.push("x"), { text: "learning x", level: "info" }) }
			: line === "bad" ? { text: "no command", level: "error" } : { text: `ran ${line}\nsecond line`, level: "info" }) });
	await tick();
	const last = () => text(d).at(-1)!;
	for (const k of [":", "s", "t", "e", "e", "r", KEY.bs, "r", " ", "o", "f", "f"]) d.handleInput(k);
	assert.equal(last(), ":steer off");
	d.handleInput(KEY.esc);
	assert.notEqual(last(), ":steer off");
	assert.deepEqual(commands, []);
	d.handleInput(":");
	for (const k of "steer status") d.handleInput(k);
	d.handleInput(KEY.enter);
	await ticks();
	assert.deepEqual(commands, ["steer status"]);
	assert.equal(last(), "ran steer status · second line");                                     // one line
	d.handleInput("6");                                                                           // the next key: gone, and it does its own
	assert.ok(d.steerPage);
	assert.notEqual(last(), "ran steer status · second line");
	d.handleInput(":");                                                                           // on the Steer page too
	for (const k of "bad") d.handleInput(k);
	d.handleInput(KEY.enter);
	await ticks();
	assert.ok(d.render(104).at(-1)!.includes(dt.fg("error", "no command")));
	d.handleInput(":");
	for (const k of "concept learn x") d.handleInput(k);
	d.handleInput(KEY.enter);
	await ticks();
	d.handleInput("n");                                                                           // not y: nothing started
	await ticks();
	assert.deepEqual(confirmed, []);
	d.handleInput(":");
	for (const k of "concept learn x") d.handleInput(k);
	d.handleInput(KEY.enter);
	await ticks();
	d.handleInput("y");
	await ticks();
	assert.deepEqual(confirmed, ["x"]);
	assert.equal(last(), "learning x");
	// The mini dock and the attention screen take it too; a long line keeps the screen's width, its end in view.
	d.handleInput(KEY.esc);
	d.handleInput("6");
	d.handleInput("m");
	d.handleInput(":");
	for (const k of "steer " + "verylongname ".repeat(20)) d.handleInput(k);
	for (const width of [44, 70, 104]) {
		const lines = d.render(width);
		for (const l of lines) assert.equal(visibleWidth(l), width);
		assert.match(plain(lines.at(-1)!), /^ {2}:\S*( verylongname)+ \s*$/);
	}
});

test("the `:` line: not while a LENS word is typed; a host without commands has none", async () => {
	const { d } = steerDock({ command: undefined });
	await tick();
	d.handleInput(":");
	assert.doesNotMatch(text(d).at(-1)!, /^:/);
	const live: Live = { base: "", clientId: "", level: "on", connected: true, reply: { rid: "r", tokens: [tok(0)], done: true, prefill: 1 } };
	const e = new Dock({ terminal: { rows: 44 }, requestRender() {} }, theme, { live, captions: false, command: async () => ({ text: "", level: "info" }) } as any);
	(e as any).edit = { rid: "r", at: 0, i: 0, row: 0, field: "", fill: -1 };
	assert.equal((e as any).cmdKey(":"), false);
});

test("Steer page: d asks, y deletes through the host (any other key calls it off); at small docks every line keeps its width, the chips and the job line too", async () => {
	const deleted: string[] = [];
	const job = { job: "j", kind: "learn", name: "joyful", phase: "selection sweep", progress: 0.12, eta: Date.now() / 1000 + 2400, outcome: null,
		steps: [{ label: "corpus", status: "done", summary: "16 pairs", started: 0, ended: 90 }, { label: "selection", status: "running", n: 3, total: 9, detail: "sweep", started: 100 }] };
	const terminal = { rows: 23 };
	const { d, live } = steerDock({ job: () => job, cancelJob: async () => ({ text: "", level: "info" }),
		deleteConcept: async (name: string) => (deleted.push(name), [{ text: `${name} deleted on Flash: moved to the trash`, level: "info" }]) }, 23);
	(d as any).piTui = { terminal, requestRender() {} };
	(d as any).tui = { terminal, requestRender() {} };
	await tick();
	d.handleInput("6");
	d.handleInput("d");
	assert.ok(text(d, 160).join("\n").includes("y deletes robotic on Flash"));
	d.handleInput(KEY.down);
	d.handleInput("y");
	await ticks();
	assert.deepEqual(deleted, []);
	d.handleInput(KEY.up);
	d.handleInput("d");
	d.handleInput("y");
	await ticks();
	assert.deepEqual(deleted, ["robotic"]);
	on(live, ["calm", 0.6, 8], ["joyful", 0.3, 16]);
	for (const [width, rows] of [[44, 23], [60, 30], [104, 44]]) {
		terminal.rows = rows;
		for (const page of [true, false]) for (const cmd of [false, true]) {
			d.steerPage = page;
			if (cmd) d.handleInput(":");
			const lines = d.render(width);
			assert.equal(lines.length, rows);
			for (const l of lines) assert.equal(visibleWidth(l), width, `${width}x${rows}: ${JSON.stringify(plain(l))}`);
			if (cmd) d.handleInput(KEY.esc);
		}
	}
});
