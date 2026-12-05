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

/** A served model as its server reports it (status `chat`): its thinking controls; `tested`: metalscope was run on its
 * family on this engine; `edit`: the server takes the dock's one-token edit for it. */
export interface ModelFlags {
	reasoning?: boolean;
	thinking_format?: string | null;
	tested?: boolean;
	edit?: boolean;
}

/** A server's address without its scheme: "127.0.0.1:8008". */
export const hostOf = (base: string) => base.replace(/^https?:\/\//, "");

/** A server's caps as its status gives them; none without a status. */
export const capsOf = (st: { caps?: unknown } | undefined): string[] => (Array.isArray(st?.caps) ? st.caps : []);
