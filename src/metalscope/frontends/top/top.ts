/**
 * The dock full-screen in a terminal of its own. It follows every client's traced replies on every known
 * metalscope server and shows one server's. Beside watching: g's engram inspection, the server's standing steer for
 * the model watched (the Steer page, 6; the `:` line), its GPU jobs, and the LENS word edit, sent as top's own request
 * (steering.ts).
 *
 *   node top.mjs [SERVER]     SERVER: omlx, ds4, llama or a URL (else METALSCOPE_URL, else the first of them that
 *                             answers; none does: it waits for one)
 *
 * The header lists the known servers (the one followed, those answering, those not), asked every PROBE_MS.
 * Keys beside the dock's own: ctrl+c leaves, ctrl+n shows the next server, with its replies: those since top started and
 * its newest saved ones from before (state.ts catchUp). The dock's o picks one of its sessions (picker.ts), f follows the
 * stream again. A stopped server (while another answers) shows its saved ones, read from the one that answers.
 */

import { randomUUID } from "node:crypto";
import { ProcessTerminal, TuiAltScreen, getTerminalColorMode, isKeyRelease, matchesKey } from "@earendil-works/pi-tui";
import { Dock, type DockHost } from "./dock.ts";
import { engramCalls } from "./lookup.ts";
import { nextServer, notRunning, readAt, readsFor, scopeAuth, scopeJson, servers, shownModelOf, statusOf, watchedOf } from "./server.ts";
import { steerCalls, steerFor } from "./steering.ts";
import { isOf } from "./picker.ts";
import { BOARD_ASKS, type Level, type Live, type Reply, ROW_ASKS, catchUp, fillAttn, fillSession, makeFollower, openIn, placedAt, readsAt, rowAsks, savedReply, shownReply, takeRows, writing } from "./state.ts";

/** How many of a server's newest sessions o asks for (web.py SESSIONS_MAX). */
const SESSIONS_ASKED = 200;

/** How often the known servers are asked whether they answer, in ms (not one writing a reply: its stream says so). */
const PROBE_MS = 3000;
/** How often a catch-up waiting for a reply's end looks again, in ms (state.ts catchUp). */
const WAIT_MS = 500;
/** The Node top needs (pi-tui's). */
const NODE_MIN = [22, 19];

/** A status's tracing mode as the dock's Level ("on" where it does not say). */
const levelOf = (status: any): Level => (status?.mode === "off" ? "off" : "on");

async function main() {
	const [major, minor] = process.versions.node.split(".").map(Number);
	if (major < NODE_MIN[0] || (major === NODE_MIN[0] && minor < NODE_MIN[1])) {
		console.error(`metalscope top needs Node ${NODE_MIN.join(".")} or later, not ${process.versions.node}`);
		process.exit(1);
	}
	let known: ReturnType<typeof servers>;
	try {
		known = servers(process.argv[2] ?? process.env.METALSCOPE_URL);
	} catch (e) {
		console.error((e as Error).message);
		process.exit(1);
	}
	const list = known.list;
	// What the board shows is asked of the stream from the start: routing, the lens top 10s, the writes; attention only
	// while the attention screen is shown (it costs the engine a step's time and sends each whole prompt), and of the
	// server shown. Every known server is followed, each into a state of its own, so moving to one shows the replies it
	// had since `top` started; the dock reads the state of the one shown (host.live).
	// Each starts holding its stream's events (held) until its server's saved replies are in (catchUpOne).
	// g asks as a client of top's own: the server tells only the asker its readings' progress, and
	// the stream follows every client's, so the others' are dropped (Live.asker).
	const asker = `top-${randomUUID().slice(0, 8)}`;
	// sentSteer "": a reply whose start names no steer ran unsteered (Reply.steer; state.ts onEvent).
	const lives: Live[] = list.map((s) => ({ base: s.base, clientId: "", asker, level: "on", connected: false, experts: true, lens: true, writes: true, attn: false, held: [], sentSteer: "" }));
	const followers = lives.map((l) => makeFollower(l));
	// Steering, jobs and the word edit on the server shown (steering.ts).
	const steering = steerCalls({
		api: (path, body, ms) => getJson(path, undefined, ms ?? (body === undefined ? 5000 : 15000), body),
		live: () => lives[at],
		model: () => watched(at),
		replyModel: () => shownModel(at),
		engine: () => list[at].status?.engine,
		base: () => lives[at].base,
		auth: (url) => scopeAuth(url),
		asker,
		changed: () => lives[at].requestRender?.(),
		stopped: () => stopped(at),
	});
	// Server i's name while it is stopped and another answers (Live.reads): nothing computes for it.
	const stopped = (i: number) => (lives[i].reads ? list[i].name : undefined);
	// Server i's saved replies and their readings, read where they can be (server.ts readAt).
	const readJson = (i: number, path: string, ms = 15000) => scopeJson(...readAt(list[i], lives[i].reads, path), ms);
	// The shown reply's model on server i (the LENS word edit's, LENS's steps'), and the one watched (server.ts).
	const shownModel = (i: number) => shownModelOf(list[i], shownReply(lives[i])?.model);
	const watched = (i: number) => watchedOf(list[i], !!stopped(i), shownReply(lives[i])?.model);
	// Each known server asked for its status (its tracing mode the dock's level, its standing steer for the model
	// watched: not one asked for before a steer was set here, steering.ts changes); the ones that came up. A stopped
	// one's saved replies read from another (readsFor), no steer shown on it (its next status's again).
	const probe = async () => {
		const was = list.map((s) => s.up);
		await Promise.all(list.map(async (s, i) => {
			if (writing(lives[i])) return;
			const changes = steering.changes, status = await statusOf(s.base);
			s.up = !!status;
			if (status) (s.status = status), (lives[i].level = levelOf(status));
			if (status && steering.changes === changes && status.steers && typeof status.steers === "object")
				steering.took(lives[i], watched(i), steerFor(status.steers, watched(i)), lives[i].steer?.note);
		}));
		const reads = readsFor(list, lives.map((l) => l.connected));
		lives.forEach((l, i) => (l.reads = reads[i]) && (l.steer = undefined));
		return { changed: list.some((s, i) => s.up !== was[i]), came: list.flatMap((s, i) => (s.up && !was[i] ? [i] : [])) };
	};
	await probe();
	let at = known.at >= 0 ? known.at : Math.max(0, list.findIndex((s) => s.up));
	let found = known.at >= 0 || !!list[at].up;   // a server was named, or one answered
	let attnOn = false;   // the attention screen shown (host.attnShown)
	// A server's attention asked for of its stream while it is the one shown and the screen is.
	const askAttn = (i: number) => {
		const want = attnOn && i === at;
		if (lives[i].attn === want) return;
		lives[i].attn = want;
		followers[i].resubscribe();
	};
	const moveTo = (i: number) => {
		const from = at;
		at = i;
		found = true;
		if (from !== i) dock.serverChanged(), askAttn(from), askAttn(i);
		lives[at].requestRender?.();
	};

	const terminal = new ProcessTerminal();
	const tui = new TuiAltScreen(terminal);
	// Leaving: g's readings under way called off first (the server's one slot freed), a second at most.
	let quitting = false;
	const quit = () => {
		if (quitting) return;
		quitting = true;
		const stops = [...host.looked!].flatMap(([trace, x]) => (x.ask ? [host.stopLookup!(trace, x.ask)] : []));
		followers.forEach((f) => f.stop());
		dock.dispose();
		tui.stop();
		void Promise.race([Promise.allSettled(stops), new Promise((r) => setTimeout(r, 1000))]).then(() => process.exit(0));
	};
	const getJson = (path: string, base = lives[at].base, ms = 5000, body?: unknown) => scopeJson(base, path, ms, body);
	const filled = new Map<Live, Set<string>>();   // the sessions whose earlier replies MAP asked for, by server
	const placedOf = new WeakMap<Reply, Promise<any>>();   // a saved reply's earlier ones in its context (openAt, fillRows), asked once
	// GET /api/traces/ID/placed for saved reply r of server i, asked once (again after a failure or a non-answer).
	const placed = (r: Reply, i: number) => {
		const ask = placedOf.get(r) ?? readJson(i, `/api/traces/${encodeURIComponent(r.traceId!)}/placed`);
		placedOf.set(r, ask);
		return ask.then((got) => (Array.isArray(got?.replies) || placedOf.delete(r), got), (e) => (placedOf.delete(r), Promise.reject(e)));
	};
	const rowsPlaced = new WeakMap<Reply, Promise<any>>();   // fillRows' answer from placed: asked once, failed or not (no retries on a draw)
	let rowsAsking = 0;   // fillRows' /attn calls under way (at most ROW_ASKS)
	let filling = "";   // the session whose fill runs
	const host: DockHost = {
		get live() {
			return lives[at];
		},
		captions: false,
		now: () => performance.now(),
		steerModel: () => watched(at),
		flags: () => list[at].status?.chat?.[shownReply(lives[at])?.model ?? ""] ?? {},
		...steering.host,   // the Steer page, the `:` line, the jobs, the LENS word edit
		...engramCalls(() => list[at], asker, scopeJson, { base: () => readsAt(lives[at]), stopped: () => stopped(at) }),   // g
		// LENS's - +: the server's lens steps for the model shown; `step` sets the one its next traced replies read
		// (every client's)
		lensLayers: (step?: number) => {
			if (stopped(at)) return Promise.resolve({ error: notRunning(stopped(at)!) });
			const model = shownModel(at);
			return step === undefined ? getJson(`/api/lens/layers?model=${encodeURIComponent(model)}`)
				: getJson("/api/lens/layers", undefined, 5000, { model, step });
		},
		layoutChanged: () => tui.requestRender(),
		attnShown: (on) => {
			attnOn = on;
			lives.forEach((_, i) => askAttn(i));
		},
		// A reply's prompt and attention from its saved trace (asked once a reply): the screen draws it when it comes.
		fillAttn: (r: Reply) => {
			const live = lives[at];
			void readJson(at, `/api/traces/${encodeURIComponent(r.traceId!)}/events?attn=true`)
				.then((a) => (r.attnFrom = fillAttn(r, a?.events) ? "loaded" : "none"), () => (r.attnFrom = "none"))
				.finally(() => live.requestRender?.());
		},
		// Its prompt rows in view it lacks: by range from its trace or one that read the same tokens (rowAsks, placed's
		// lenders; where placed has no answer, its own trace's alone); where a prompt cache served some, that and the
		// lenders kept on it (Reply.cached: the dock says when a passage's rows none lend); `heads`' with their heads'
		// weights (rowAsks). placed and each range asked
		// once, failed or not (no retries on a draw); at most ROW_ASKS under way, the rest asked on the draw after one
		// ends; none while a reply is being written (the dock asks on the draw after its end).
		fillRows: (r: Reply, shown: [number, number][], heads?: [number, number]) => {
			const i = at, live = lives[i];
			if (!r.traceId || !r.attnLayers || !r.prompt) return;
			const ask = rowsPlaced.get(r) ?? placed(r, i).catch(() => undefined);
			rowsPlaced.set(r, ask);
			void ask.then((got) => {
				if (Number.isInteger(got?.read_from) && got.read_from > 0 && !r.cached) (r.cached = { from: got.read_from, lenders: got.lenders }), live.requestRender?.();
				if (writing(live)) return;
				for (const a of rowAsks(r, r.traceId!, Number.isInteger(got?.read_from) ? got.read_from : 0, got?.lenders, shown, ROW_ASKS - rowsAsking, heads)) {
					rowsAsking++;
					void readJson(i, `/api/traces/${encodeURIComponent(a.trace)}/attn?from=${a.from}&to=${a.to}${a.heads === false ? "&heads=0" : ""}`)
						.catch(() => undefined).then((x) => takeRows(r, `${a.trace}:${a.from}`, x, a.heads !== false))
						.finally(() => (rowsAsking--, live.requestRender?.()));
				}
			});
		},
		// o: the server's sessions (the newest SESSIONS_ASKED; picker.ts lists those it can open); one picked shown by
		// its newest reply (Live.pinned, read whole as catchUp reads one), the stream's own session, or none (f), the
		// stream followed again.
		sessions: async () => {
			const a = await readJson(at, `/api/sessions?last=${SESSIONS_ASKED}`, 5000);
			if (!Array.isArray(a?.sessions)) throw new Error(a?.error ?? "no sessions");
			return a.sessions;
		},
		pick: async (s) => {
			const live = lives[at], streamed = shownReply({ reply: live.reply, prev: live.prev });
			if (!s || isOf(s, streamed)) live.pinned = live.frame = undefined;
			else {
				const asks = `?${BOARD_ASKS}${attnOn ? "&attn=true" : ""}`;
				const a = await readJson(at, `/api/traces/${encodeURIComponent(s.trace!)}/events${asks}`, 60000), r = savedReply(live, a?.events);
				if (!r) throw new Error(a?.error ?? "that session's reply could not be read");
				(live.pinned = r), (live.frame = undefined);
			}
			dock.serverChanged();
			live.requestRender?.();
		},
		// The attention screen's click on an earlier reply's token in the session (context position `p` of the frame `r`,
		// the session's newest reply drawn): that reply, found by its fed token ids beginning r's context (placedAt: asked
		// once a frame), shown with its attention (Live.pinned) inside the frame (Live.frame); its token i. Throws why
		// not: nothing there, unsaved, not readable here, no attention.
		openAt: async (r: Reply, p: number) => {
			const i = at, live = lives[i];
			if (!r.traceId) throw new Error("this reply is not saved yet");
			const got = await placed(r, i), x = placedAt(got?.replies, p);
			if (!x) throw new Error(got?.missing ? "the server needs a restart to open earlier replies" : got?.error ?? "no saved reply there");
			const a = await readJson(i, `/api/traces/${encodeURIComponent(x.trace)}/events?${BOARD_ASKS}&attn=true`, 60000), s = savedReply(live, a?.events);
			if (!s) throw new Error(a?.error ?? "that reply could not be read");
			if (!s.prompt || !s.tokens.some((t) => t.attn)) throw new Error("that reply has no attention saved");
			openIn(live, r, s);
			live.requestRender?.();
			return x.i;
		},
		// MAP full size: the shown reply's session's earlier replies, once a session a server; a session left, or a reply
		// being written, stops its fill (asked again when shown again, after its end).
		fillSession: (r: Reply) => {
			const i = at, live = lives[i], key = `${r.client ?? ""} ${r.conversation}`, done = filled.get(live) ?? new Set<string>();
			if (!r.conversation || done.has(key)) return;
			filled.set(live, done.add(key));
			filling = key;
			let cut = false;
			void fillSession(live, (path) => readJson(i, path), r, () => filling === key && !(cut = writing(live)))
				.then(() => (filling !== key || cut) && done.delete(key));
		},
		looked: new Map(),
		servers: () => list.map((s, i) => ({ name: s.name, up: !!s.up, here: i === at, busy: writing(lives[i]) })),
	};
	// The terminal's colours (24-bit, or 256 in tmux without Tc and older terminals): dockTheme asks once.
	const dock = new Dock(tui, { getColorMode: () => getTerminalColorMode() }, host);
	dock.capturesViewportInput = true;   // the page keys step the tokens, not pi-tui's scrolling
	// The terminal given back however top ends: a signal, or a throw (said once the screen is the shell's again).
	const fail = (e: unknown) => {
		try {
			tui.stop();
		} catch {
			// the terminal as it is
		}
		console.error("metalscope top:", e);
		process.exit(1);
	};
	process.on("uncaughtException", fail);
	process.on("unhandledRejection", fail);
	for (const sig of ["SIGTERM", "SIGHUP", "SIGINT"] as const) process.on(sig, quit);
	// A server not shown draws its name alone: its tokens change nothing on screen, its replies' starts and ends do.
	lives.forEach((l, i) => (l.requestRender = (progress?: boolean) => {
		if (progress && i !== at) return;
		if (!progress) dock.invalidate();
		tui.requestRender();
	}));
	tui.addInputListener((data) => {
		if (isKeyRelease(data)) return undefined;   // a terminal that reports releases sends each key twice
		if (matchesKey(data, "ctrl+c")) quit();
		if (matchesKey(data, "ctrl+n")) {
			// The next server, in the picker's order (a stopped one too, while one answers).
			const next = nextServer(list, at);
			if (next !== undefined) moveTo(next);
			return { consume: true };
		}
		return undefined;
	});
	tui.addChild(dock as any);
	tui.setFocus(dock as any);
	// A server's saved replies, asked each time it comes up (at the start of every server, so one that is down lets
	// its stream's events through); its stream's events held from now until they are in, or until a reply being written
	// shows (then asked after its end).
	const catchUpOne = (i: number) => {
		const l = lives[i];
		l.held ??= [];
		void catchUp(l, (path) => readJson(i, path), { attn: !!l.attn, wait: WAIT_MS });
	};
	list.forEach((_, i) => catchUpOne(i));
	void steering.jobs();
	followers.forEach((f) => f.restart());
	tui.start();
	// The picker kept true: a server started later shows as up. Started with none answering, the first that does is
	// followed; a server once followed is kept while it is away (a model swapped under it), and ctrl+n leaves it. One
	// that came back: its stream opened again at once (not after its backoff), its events held from before that, and
	// what it saved meanwhile caught up.
	let probing = false;
	setInterval(async () => {
		if (probing) return;
		probing = true;
		const { changed, came } = await probe();
		void steering.jobs();
		probing = false;
		for (const i of came) {
			lives[i].held ??= [];
			followers[i].restart();
			catchUpOne(i);
		}
		if (came.length) lives.forEach((l, i) => l.reads && catchUpOne(i));   // a stopped server's, read from one that came
		const first = list.findIndex((s) => s.up);
		if (!found && first >= 0) moveTo(first);
		else if (changed) lives[at].requestRender?.();
	}, PROBE_MS);
}

void main();
