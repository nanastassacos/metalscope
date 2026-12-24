/**
 * The metalscope servers `top` talks to: where oMLX's, ds4's and llama.cpp's answer, the key oMLX's routes ask for, and what a
 * server says of its models.
 */

import { readFileSync } from "node:fs";
import { homedir } from "node:os";
import { join } from "node:path";

/** Where `metalscope ds4 serve` puts its proxy by default. */
export const DS4_URL = "http://127.0.0.1:8009";
/** Where `metalscope llama serve` puts its proxy by default. */
export const LLAMA_URL = "http://127.0.0.1:8011";

export interface Candidate {
	base: string;
	key: string;
}

/** Where oMLX's server answers, and its key, from its settings (127.0.0.1:8008 without them). */
export function omlxServer(settingsPath = join(homedir(), ".omlx", "settings.json")): Candidate {
	try {
		const s = JSON.parse(readFileSync(settingsPath, "utf8"));
		const host = ["0.0.0.0", "::"].includes(s.server?.host) ? "127.0.0.1" : s.server?.host ?? "127.0.0.1";
		return { base: `http://${host}:${s.server?.port ?? 8008}`, key: s.auth?.api_key ?? "" };
	} catch {
		return { base: "http://127.0.0.1:8008", key: "" };
	}
}

/** A server `top` can follow: its name in the header's picker, its address, whether it answered the last probe and the
 * last status it gave. */
export interface Server {
	name: string;
	base: string;
	up?: boolean;
	status?: any;
}

/** The servers `top` knows, oMLX's, ds4's then llama.cpp's, and the one it starts on (-1: the first that answers). `given`: one of
 * their names, or an address (another server's is added under its host); anything else throws. */
export function servers(given?: string, omlx: Candidate = omlxServer()): { list: Server[]; at: number } {
	const list: Server[] = [{ name: "omlx", base: omlx.base }, { name: "ds4", base: DS4_URL }, { name: "llama", base: LLAMA_URL }];
	if (!given) return { list, at: -1 };
	const base = given.replace(/\/$/, "");
	let at = list.findIndex((s) => s.name === given || s.base === base);
	if (at < 0) {
		if (!/^https?:\/\//.test(base)) throw new Error(`no server named ${given}: ${list.map((s) => s.name).join(", ")} or a URL`);
		at = list.push({ name: hostOf(base), base }) - 1;
	}
	return { list, at };
}

/** The key a request to metalscope's routes at `url` carries: oMLX's, to oMLX's own address only (its /scope routes
 * ask for the key its API does, while one is set); none to any other server. */
export function scopeAuth(url: string, omlx: Candidate = omlxServer()): Record<string, string> {
	try {
		return omlx.key && new URL(url).origin === new URL(omlx.base).origin ? { Authorization: `Bearer ${omlx.key}` } : {};
	} catch {
		return {};
	}
}

/** A served model as its server reports it (status `chat`): `tested`: metalscope was run on its family on this engine;
 * `edit`: the server takes top's one-token edit for it. */
export interface ModelFlags {
	tested?: boolean;
	edit?: boolean;
}

/** A server's address without its scheme: "127.0.0.1:8008". */
export const hostOf = (base: string) => base.replace(/^https?:\/\//, "");

/** What a stopped server's computing actions say. */
export const notRunning = (name: string) => `${name} is not running`;

/** A server's engine (web.py `engine`): its last status's, else its name where that is one. */
export const engineOf = (s: Server): string | undefined => s.status?.engine ?? (["omlx", "ds4", "llama"].includes(s.name) ? s.name : undefined);

const hostname = (base: string) => URL.parse(base)?.hostname ?? base;

/** Where each server's saved replies are read while it is stopped (Live.reads): a server that answers on its host, for
 * one whose engine is known (engineOf: the other lists its replies by it); none while it answers or its stream is
 * `connected` (one writing a reply is not probed). */
export const readsFor = (list: Server[], connected: boolean[]): (string | undefined)[] =>
	list.map((s, i) => (s.up || connected[i] || !engineOf(s) ? undefined : list.find((h) => h.up && hostname(h.base) === hostname(s.base))?.base));

/** Where server `s`'s route `path` is read: at its address, or while it is stopped at `reads`, its engine's sessions or
 * replies (web.py `engine`). */
export const readAt = (s: Server, reads: string | undefined, path: string): [string, string] =>
	!reads ? [s.base, path] : [reads, /^\/api\/(sessions|replies)\?/.test(path) ? `${path}&engine=${encodeURIComponent(engineOf(s) ?? "")}` : path];

/** ctrl+n: the server after `at`, in the picker's order (a stopped one too); none while none answers. */
export const nextServer = (list: Server[], at: number) => (list.some((s) => s.up) ? (at + 1) % list.length : undefined);

/** The model on server `s` a reply of `model` shows: that, else the server's first; its short name. */
export const shownModelOf = (s: Server, model?: string) => (model ?? s.status?.models?.[0]?.name ?? "").split("/").pop() ?? "";

/** The model watched on server `s` (the Steer page's, the `:` line's): none while it is stopped; the shown one
 * (shownModelOf) while the server has it loaded or has none loaded, else the server's first. */
export function watchedOf(s: Server, stopped: boolean, model?: string): string {
	if (stopped) return "";
	const names: string[] = (s.status?.models ?? []).map((m: any) => String(m?.name ?? "").split("/").pop());
	const shown = shownModelOf(s, model);
	return !names.length || names.includes(shown) ? shown : names[0];
}

/** A server's caps as its status gives them; none without a status. */
export const capsOf = (st: { caps?: unknown } | undefined): string[] => (Array.isArray(st?.caps) ? st.caps : []);

/** JSON from metalscope's routes at `base` (`${base}/scope${path}`), POSTed with `body` where given, given up after
 * `ms` (or on `ms`, a signal); a refusal as { error: the server's detail }, a 404 as { error, missing }. */
export async function scopeJson(base: string, path: string, ms: number | AbortSignal = 5000, body?: unknown): Promise<any> {
	const res = await fetch(`${base}/scope${path}`, {
		headers: { ...scopeAuth(base), ...(body === undefined ? {} : { "content-type": "application/json" }) },
		signal: typeof ms === "number" ? AbortSignal.timeout(ms) : ms, ...(body === undefined ? {} : { method: "POST", body: JSON.stringify(body) }) });
	if (res.status === 404) return { error: "no such route", missing: true };
	if (!res.ok) return { error: (await res.json().catch(() => ({})))?.detail ?? `HTTP ${res.status}` };
	return res.json();
}

/** A server's status (GET /scope/api/status, `json` asking: scopeJson), given up after `ms`; undefined where it does not
 * answer or refuses. */
export const statusOf = (base: string, ms = 1500, json = scopeJson): Promise<any> =>
	json(base, "/api/status", ms).then((st) => (st && !st.error ? st : undefined), () => undefined);
