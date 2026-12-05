/**
 * The dock full-screen in a terminal of its own, outside Pi. It follows every client's traced replies on every known
 * metalscope server and shows one server's (watch only: no steer, no edit, no engram inspection).
 *
 *   node top.mjs [SERVER]     SERVER: omlx, ds4, llama or a URL (else METALSCOPE_URL, else the first of them that
 *                             answers; none does: it waits for one)
 *
 * The header lists the known servers (the one followed, those answering, those not), asked every PROBE_MS.
 * Keys beside the dock's own: ctrl+c leaves, ctrl+n shows the next server that answers, with its replies: those since
 * top started and its newest saved ones from before (state.ts catchUp).
 */

import { ProcessTerminal, TuiAltScreen, isKeyRelease, matchesKey } from "@earendil-works/pi-tui";
import { Dock, type DockHost } from "./dock.ts";
import { capsOf, scopeAuth, servers } from "./server.ts";
import { type Level, type Live, type Reply, catchUp, fillAttn, makeFollower, shownReply } from "./state.ts";

const statusOf = async (base: string): Promise<any> => {
	try {
		const res = await fetch(`${base}/scope/api/status`, { headers: scopeAuth(base), signal: AbortSignal.timeout(1500) });
		return res.ok ? await res.json() : undefined;
	} catch {
		return undefined;
	}
};

/** How often the known servers are asked whether they answer, in ms. */
const PROBE_MS = 3000;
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
	const lives: Live[] = list.map((s) => ({ base: s.base, clientId: "", level: "on", connected: false, experts: true, lens: true, writes: true, attn: false, held: [] }));
	const followers = lives.map((l) => makeFollower(l));
	// Each known server asked for its status (its tracing mode the dock's level); the ones that came up.
	const probe = async () => {
		const was = list.map((s) => s.up);
		await Promise.all(list.map(async (s, i) => {
			const status = await statusOf(s.base);
			s.up = !!status;
			if (status) (s.status = status), (lives[i].level = levelOf(status));
		}));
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
	const quit = () => {
		followers.forEach((f) => f.stop());
		dock.dispose();
		tui.stop();
		process.exit(0);
	};
	const getJson = async (path: string, base = lives[at].base, ms = 5000, body?: unknown) => {
		const res = await fetch(`${base}/scope${path}`, {
			headers: { ...scopeAuth(base), ...(body === undefined ? {} : { "content-type": "application/json" }) },
			signal: AbortSignal.timeout(ms), ...(body === undefined ? {} : { method: "POST", body: JSON.stringify(body) }) });
		if (res.status === 404) return { error: "no such route", missing: true };
		if (!res.ok) return { error: `HTTP ${res.status}` };
		return res.json();
	};
	const host: DockHost = {
		get live() {
			return lives[at];
		},
		captions: false,
		close: quit,
		unfocus: () => {},
		alone: true,
		now: () => performance.now(),
		steerModel: () => shownReply(lives[at])?.model ?? list[at].status?.models?.[0]?.name ?? "",
		flags: () => ({ ...(list[at].status?.chat?.[shownReply(lives[at])?.model ?? ""] ?? {}), edit: false }),
		caps: () => capsOf(list[at].status).filter((c) => c !== "lookup"),
		// LENS's - +: the server's lens steps for the model shown; `step` sets the one its next traced replies read (as
		// Pi's dock does: every client's)
		lensLayers: (step?: number) => {
			const model = shownReply(lives[at])?.model ?? list[at].status?.models?.[0]?.name ?? "";
			return step === undefined ? getJson(`/api/lens/layers?model=${encodeURIComponent(model)}`)
				: getJson("/api/lens/layers", undefined, 5000, { model, step });
		},
		roomChanged: () => {},
		layoutChanged: () => tui.requestRender(),
		attnShown: (on) => {
			attnOn = on;
			lives.forEach((_, i) => askAttn(i));
		},
		// A reply's prompt and attention from its saved trace (asked once a reply): the screen draws it when it comes.
		fillAttn: (r: Reply) => {
			const live = lives[at];
			void getJson(`/api/traces/${encodeURIComponent(r.traceId!)}/events?attn=true`, live.base, 15000)
				.then((a) => (r.attnFrom = fillAttn(r, a?.events) ? "loaded" : "none"), () => (r.attnFrom = "none"))
				.finally(() => live.requestRender?.());
		},
		looked: new Map(),
		servers: () => list.map((s, i) => ({ name: s.name, up: !!s.up, here: i === at, busy: !!lives[i].reply && !lives[i].reply!.done })),
	};
	const dock = new Dock(tui, undefined, host);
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
			// The next server that answers, in the picker's order.
			for (let k = 1; k < list.length; k++) {
				const i = (at + k) % list.length;
				if (list[i].up) {
					moveTo(i);
					break;
				}
			}
			return { consume: true };
		}
		return undefined;
	});
	tui.addChild(dock as any);
	tui.setFocus(dock as any);
	dock.stepIn(-1);
	// A server's saved replies, asked each time it comes up (at the start of every server, so one that is down lets
	// its stream's events through); its stream's events held from now until they are in.
	const catchUpOne = (i: number) => {
		const l = lives[i];
		l.held ??= [];
		void catchUp(l, (path) => getJson(path, l.base, 15000), { attn: !!l.attn });
	};
	list.forEach((_, i) => catchUpOne(i));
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
		probing = false;
		for (const i of came) {
			lives[i].held ??= [];
			followers[i].restart();
			catchUpOne(i);
		}
		const first = list.findIndex((s) => s.up);
		if (!found && first >= 0) moveTo(first);
		else if (changed) lives[at].requestRender?.();
	}, PROBE_MS);
}

void main();
