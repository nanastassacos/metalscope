/**
 * State: the live token stream from the metalscope server and the reply being followed.
 * `Live` is the small context shared by the stream, the dock and top.ts; everything else takes what it needs as
 * arguments.
 */

import { clean, thinkEnd as thinkEndOf } from "./draw.ts";
import { scopeAuth } from "./server.ts";
import { parseSteerText, steerLabel } from "./steer.ts";

/** Tracing: off or on. */
export type Level = "off" | "on";

export interface TokenEvent {
	i: number;
	id: number;
	text: string; // as drawn (draw.ts clean)
	kind?: 0 | 4; // 0 a chat template token (livestream.template_text, as the prompt's kind 0), 4 the reply's (none: 4)
	raw?: string; // as the model wrote it, where cleaning changed it: the reply's text is rebuilt from `raw ?? text`
	p: number | null; // probability of the emitted token (null: below the recorded top-k)
	entropy: number;
	alts: [string, number][]; // runners-up, likeliest first (the output top 10 less the written token: livestream.N_ALTS)
	n_layers: number | null;
	// The lens's top-1 at every layer read, shallow to deep: [layer, token id, its text].
	// The J-lens where one is on, else the logit lens; settle is computed from the same list.
	lens?: [number, number, string][];
	lens_by?: "logit" | "jlens"; // which lens read `lens` (metalscope jlens off NAME turns the J-lens off, jlens on NAME on)
	lens_logit?: [number, number, string][]; // with a J-lens: the logit lens's, read beside it (the dock's s shows it)
	// MoE routing, sent only while the dock shows experts (Live.experts): the top-k experts of the forward this
	// token was fed into, every MoE layer in order, flattened [L * k]; each one's share of its layer's mix, 0-255; k.
	// Kept as typed arrays (onEvent), on every token of a reply.
	experts?: Uint16Array;
	expert_w?: Uint8Array;
	expert_k?: number;
	// Each read layer's top 3 with probabilities and the written token's probability there, sent only while the dock
	// shows LENS (Live.lens: the stream's lens10 and lens10_logit, packed by packLens): `top` the lens of
	// `lens`, `top_logit` the logit lens beside it. Kept on every token of a reply.
	top?: LensTop;
	top_logit?: LensTop;
	// What each layer changed in each residual stream while this token was chosen (the stream's `writes`), and where each
	// layer read from (`reads`), sent only while the dock shows STREAM (Live.writes); decided as they came against the
	// reply's usual (packWrites) and kept in brief: `strikes` spikes (hc)'s, [layer, stream, beam length] a layer
	// struck; `wholeStrikes` spikes (layers)'s, as `strikes` from each layer's whole write (stream 0; one stream: the
	// same); `largest` largest (hc)'s, a layer its stream and brightness (packLargest); `layers` largest (layers)'s, as
	// `largest`, each layer by the writes' `shares` (shareLayers); `readStrikes` spikes (reads)'s, as `strikes` with a source for
	// the stream.
	strikes?: Uint16Array;
	wholeStrikes?: Uint16Array;
	largest?: Uint16Array;
	layers?: Uint16Array;
	readStrikes?: Uint16Array;
	attn?: AttnStep; // where it looked (the stream's `attn`, Live.attn; packAttn): kept on every token of a reply
}

/** A token's attention (the stream's `attn`, packed by packAttn): per layer of Reply.attnLayers its top `A` sources,
 * heaviest first (`src` [L * A] absolute positions, -1 none; `w` their weights, head means); each layer's reads (exp
 * of its heads' mean entropy) and their mean (`reads`); NaN where unknown. The stream's mean row (`top`, `spread`) is
 * not kept: every share is of the layers' own rows. With the stream's `H` (settings attn_heads): `H` heads a layer and
 * `hw` [L * H * A] each head's weight on its layer's sources, at src's places, in HWQ units (their mean over the heads
 * is `w`): 2 bytes a weight, 8 kB a row at 10 layers of 16 heads. Where the heads have sinks (the stream's `Lsink`,
 * V4.1): `hsink` each layer's weight on them, out of every key's; with the heads, `hs` [L * H] each head's (HWQ units,
 * the stream's `Hs`). */
export interface AttnStep {
	A: number;
	src: Int32Array;
	w: Float32Array;
	Lreads: Float32Array;
	reads: number;
	hsink?: Float32Array;
	H?: number;
	hw?: Uint16Array;
	hs?: Uint16Array;
	hwCut?: boolean;
}
/** A head's weight 1 in AttnStep.hw (a weight within 1/2^17 of the stream's float16). */
export const HWQ = 65535;
let F16Q: Uint16Array | undefined;
/** Each float16 (its bits) as AttnStep.hw's: its value within [0, 1] (NaN 0) × HWQ, rounded; made once. */
function f16q(): Uint16Array {
	if (F16Q) return F16Q;
	F16Q = new Uint16Array(65536);
	for (let b = 0; b < 32768; b++) {   // the sign bit set: 0
		const e = b >> 10, m = b & 1023, v = e === 0 ? m * 2 ** -24 : e === 31 ? (m ? 0 : 1) : (1 + m / 1024) * 2 ** (e - 15);
		F16Q[b] = Math.round(Math.min(1, v) * HWQ);
	}
	return F16Q;
}

/** Each head's share at layer `L` (an index of Reply.attnLayers) of the sources `has` picks (by source and row index), over `rows` × 1 pairs: its
 * weight on them summed over the rows, over the rows' number (top's base, all of the attention). Their mean over the
 * heads is the layer's share of those sources. Undefined where a row has no heads or a different number of them. */
export function headShares(rows: AttnStep[], L: number, has: (j: number, row: number) => boolean): Float64Array | undefined {
	const H = rows[0]?.H;
	if (!H || rows.some((st) => !st.hw || st.H !== H)) return;
	const out = new Float64Array(H);
	rows.forEach((st, r) => addHeads(out, 0, st, L, (j) => has(j, r)));
	for (let h = 0; h < H; h++) out[h] /= HWQ * rows.length;
	return out;
}
/** Row `st`'s heads' weights (HWQ units) at layer `L` on the sources `has` picks, added to out[o + h] for each head h:
 * headShares' sum, and the reply so far's heads grid's (attention.ts soFarGrid) as it grows. */
export function addHeads(out: Float64Array, o: number, st: AttnStep, L: number, has: (j: number) => boolean) {
	const A = st.A, H = st.H ?? 0, hw = st.hw!;
	for (let x = 0; x < A; x++) {
		const j = st.src[L * A + x];
		if (j < 0 || !has(j)) continue;
		for (let h = 0; h < H; h++) out[o + h] += hw[(L * H + h) * A + x];
	}
}

/** A reply's prompt rows read by range (rowAsks, takeRows): row q's by q; the ranges asked ("trace:from"); those
 * kept, oldest first; the rows asked with their heads'
 * weights (`heads`, rows a..b-1), the ranges asked with them for it (`hk`), those not come yet, their rows (`wait`),
 * and the rows beside it that came with them (`along`). */
export interface Rows {
	got: Map<number, AttnStep>;
	asked: Set<string>;
	kept: Map<string, [number, number]>;
	heads?: [number, number];
	hk?: Set<string>;
	wait?: Map<string, number>;
	along?: Set<AttnStep>;
}

/** A reply's prompt (the stream's "prompt" event): each token's text (clean) and region kind, 0 template or special, 1
 * system, 2 user, 3 tool, 4 an earlier reply. */
export interface Prompt {
	text: string[];
	kind: Uint8Array;
}

/** A token's lens read-out in brief (packLens): per read layer `l[r]`, its three likeliest tokens (`id`, `w`, `p` at
 * r * 3 + rank; id -1 none) and the written token's probability (`wp[r]`); probabilities as the stream's byte,
 * round(-ln p * 20), 255 = none (outside the layer's top 10). */
export interface LensTop {
	l: number[];
	id: Int32Array;
	w: string[];
	p: Uint8Array;
	wp: Uint8Array;
}

/** A LensTop probability byte as a probability, null for none. */
export const lensP = (b: number) => (b >= 255 ? null : Math.exp(-b / 20));

// What a kept token costs on the heap (measured 2026-11-19, two lenses of 24 layers): about 4.8 KB with no cap, 3.8 KB
// of it the lens top 1s (`lens`, `lens_logit`); up to three replies are held (Live.reply, Live.prev, an edit's base).
// The lens top 3s add about 6 KB a token, routing about 1.5 KB (a 48-layer, top-10 model). All of it is kept on every
// token of a reply: what a panel totals or shows of a token is never a part of the reply's under the whole's name.

// Attention is kept on every token of a reply: the screen's totals are of the whole reply (measured 2026-12-20 without
// the heads' weights, 25 sources a layer: 3.0 KB a token on 10 layers, 3.5 on 12, 9.2 on 40, 11.7 on 52; the longest
// reply saved then, 18,785 tokens on 10, is 57 MB). One answer's rows (prompt_attn, a range of saved rows) are at most
// ATTN_ROWS_MAX; a prompt longer than MAX_PROMPT tokens is not kept (its texts about 40 bytes a token).
export const ATTN_ROWS_MAX = 4096, MAX_PROMPT = 1 << 19;
// Each head's weights (AttnStep.hw) are kept, over all of a reply's rows, in this many bytes (keepHw): about 16,800 rows
// on 10 layers of 16 heads (8 kB a row), 1,008 on 40 layers of 64 with sinks (133,120 B a row); its newest tokens'
// first, its prompt rows' let go before.
export const HW_KEEP = 128 << 20;
// A saved reply's prompt rows read by range (GET /api/traces/ID/attn, rowAsks): ROW_BLOCK rows a call, every one read
// kept (about 3 KB a row on 10 layers without the heads' weights, which keep to HW_KEEP: a passage reads all its rows
// together, however long), at most ROW_ASKS calls asked at once.
export const ROW_BLOCK = 128, ROW_ASKS = 8;
// With the heads' weights, an answer's rows are as many as keep it near this many bytes (4 MiB: 24 rows on 40 layers of 64).
export const ASK_BYTES = 4 << 20;

export interface Reply {
	rid: string;
	tokens: TokenEvent[];
	// Its rows holding head weights (keepHw): its tokens' (hwQ), its prompt rows' (hwP, let go first); their bytes, the
	// prompt rows' (hwPre), a row's (the newest's); hwVer bumped at each change.
	hwQ?: HwQ;
	hwP?: HwQ;
	hwBytes?: number;
	hwPre?: number;
	hwRow?: number;
	hwVer?: number;
	done: boolean;
	end?: number; // once done: past its last token's i (its end's count; addToken drops a token from there)
	traceId?: string;
	capped?: number; // its saved trace stops before this token (the server's trace cap, event "capped")
	prefill: number;
	steer?: string; // the steer it ran under, as steerLabel shows it ("" = none); undefined when unknown (adopted mid-stream)
	model?: string; // the served model's name, from "start" (undefined when adopted mid-stream)
	client?: string; // the client that asked for it (its events' `client`): with `conversation`, EXPERTS' session (expert.ts)
	conversation?: string; // its session's conversation and its turn in it, from "start" (MAP's session: sameSession)
	turn?: number;
	thinkOpen?: boolean; // the thinking's state its prompt left (its first token's `think`; an edit's, its base's): undefined, not known
	routed?: boolean; // some token carried expert routing
	maxExpert?: number; // the highest expert id seen (the dock's grid size before the server says it)
	moeLayers?: number[]; // each MoE layer's model layer, from 0 (the stream's expert_layers; undefined: not sent, an older server)
	askedExperts?: boolean; // its start and every token came through a stream that asked for routing (onEvent `from`)
	askedWrites?: boolean;  // the same for the writes (Live.writes)
	usual?: Usual;          // its writes so far, the usual each token's are weighed against (packWrites)
	wholeUsual?: Usual;     // the same of each layer's whole write, on a model writing several streams
	readUsual?: Usual;      // and its reads
	prompt?: Prompt;        // its prompt ("prompt", streams with Live.attn)
	promptAttn?: { at: number; steps: (AttnStep | undefined)[] };   // its prompt rows' ("prompt_attn"): row at + k's, the next token's
	rows?: Rows;            // its other prompt rows, read by range from its saved trace or an earlier one's (rowAsks)
	cached?: { from: number; lenders: unknown };   // a prompt cache served its rows before `from`; the traces lending them (placed's)
	attnLayers?: number[];  // the layers its tokens' attention is from (packAttn)
	// Its routing from its saved trace (the dock's loadRouting, for a reply traced before the stream was asked for
	// routing): "loading", "loaded", or why there is none.
	routingFrom?: string;   // also "again": not saved yet when last asked, to be asked again
	routingTries?: number;  // how many times its routing was not found (the dock gives up after ROUTING_RETRY_MS)
	// An edit's reply (the dock's word edit, "start"'s `edit`): it continues reply `of`, whose tokens before `at` it
	// holds; its own tokens come `at` on (`from`: added to each one's i). `parts`: the replies its earlier tokens
	// came from, oldest first.
	of?: string;
	from?: number;
	parts?: Part[];
	edit?: Edited;
	unfinished?: boolean;   // done without its end: its stream went away (follow), its server restarted
	attnFrom?: string;      // its prompt and attention from its saved trace (top.ts fillAttn): "loading", "loaded" or "none"
	attnLate?: boolean;     // its prompt came after tokens of its own: those came without attention (attnGap)
}

/** Where a joined reply's tokens from `from` on came from: reply `rid`. */
export interface Part {
	from: number;
	rid: string;
}

/** A word edit in the dock: the reply `rid`, its token `at` (TokenEvent.i), the edit's steer header, for the served
 * model `model`; `want` a swap's new word. top sends it as its own request (steering.ts edit): `answered` once a reply
 * took it (onEvent), `over` once its HTTP answer ended. The edited reply's copy has `was`: the token the edited reply's
 * model liked best there (its top 1, the id when it was the token written). */
export interface Edited {
	rid: string;
	at: number;
	steer: string;
	model: string;
	want?: string;
	over?: boolean;
	answered?: boolean;
	base?: Reply; // the reply edited, once a reply took the edit: a retry's reply continues it again (onEvent)
	was?: { id?: number; text: string };
	told?: boolean; // the dock said what came of it (draw.ts LABELS.edited)
	toldEnd?: string; // the reply whose end it looked at for a tool call (an edit's two replies share this Edited)
}

// Tool call openers (edit.py TOOL_OPENERS): ds4-server's, Inkling 2's, Mistral 5 Nano's, Muse Glimmer's; an edit's reply
// stops at one.
export const TOOL_OPENERS = ["<tool_call>", "<tool_calls>", "<｜DSML｜ calls>", "<｜DSML｜tool_calls>", "<DSML｜tool_calls>", "<|content_invoke_tool_json|>", "[TOOL_CALLS]", "<atem:function_calls>"];

/** What the stream, the dock and top.ts share. */
export interface Live {
	base: string; // the metalscope server's URL (top.ts: one Live a known server)
	reads?: string; // its server stopped: another server's URL, where its saved replies are read (the store is shared; readsAt)
	clientId: string; // the client whose replies the live stream follows ("": every client's, top's)
	level: Level;
	reply?: Reply; // the reply being followed (the last one, once done)
	prev?: Reply; // the last reply with tokens before it: shown while the next reads its prompt (shownReply)
	aside?: Map<string, Reply>; // replies started without tokens when another's event came (onEvent), by rid: each taken back, its start kept, on its next event; let go at its end
	connected: boolean;
	requestRender?: (progress?: boolean) => void; // progress: only a token or the prompt's count is new (the dock may wait: Dock.render)
	steer?: import("./steer.ts").SteerState; // the standing steer, while on
	sentSteer?: string; // the steer the latest traced request went out with ("" = none): the next reply's Reply.steer
	experts?: boolean; // ask the stream for each token's expert routing (top: always)
	lens?: boolean; // ask the stream for each read layer's top 10 (top: always)
	attn?: boolean; // ask the stream for the prompt and each token's attention (top)
	writes?: boolean; // ask the stream for each token's writes and reads (top: always)
	// The last word on a model's writes and reads: its layers (`L`) and how many streams it writes into (`k`) and sources
	// it reads from (`rk`; 0: none sent), and whether the writes came with their `shares`, from a token with either, L 0
	// once a token of a reply asked for them came without and none of that reply's had any (a model that records none:
	// STREAM not drawn). Kept until the next.
	streams?: { model: string; L: number; k: number; rk: number; shares: boolean };
	dense?: string; // a model whose reply (2 own tokens or more) streamed with routing asked for and none came: EXPERTS not drawn, routing not asked of its traces
	ended?: string[]; // the replies whose end arrived, newest last (ENDED_KEPT): a second stream's copies of their events are dropped
	edit?: Edited; // the dock's word edit, until the next run after its own starts
	map?: MapReply[]; // this session's ended replies, oldest first, as the full-size MAP draws them (keepMap)
	// g's readings: the newest progress the stream sent, when it came (performance.now) and the most of both readings
	// the bar showed for its ask (the dock's bar: never back, in any dock)
	lookup?: import("./lookup.ts").LookupProgress & { at: number; most: number };
	asker?: string; // the client g asks as where the stream follows every client's (top): only its readings' progress kept
	held?: [any, EventSource][]; // the stream's events while the server's saved replies are fetched (catchUp): taken after them
	pinned?: Reply; // a saved session's reply shown instead of the stream's (top's o; f follows the stream again)
	// While pinned is an earlier reply of the session opened on the attention screen (top's openAt): the newest reply the
	// session pane still draws (`r`), the stream's (`streamed`: going back follows the stream) or the one picked
	frame?: { r: Reply; streamed: boolean };
}

/** Where `live`'s saved replies are read: its server, or while that is stopped the server in Live.reads. */
export const readsAt = (live: Pick<Live, "base" | "reads">) => live.reads ?? live.base;

/** A reply's steer as its "start" names it (the server's accepted text; a saved reply's FAILED or PARTIAL kept) the
 * way the dock labels a steer (steerLabel); as sent where it cannot be read. */
const steerShown = (text: string, model: unknown) => {
	const [, head, marks] = text.match(/^(.*?)((?: FAILED| PARTIAL)*)$/)!;
	const s = parseSteerText(head, typeof model === "string" ? model : "");
	return s ? steerLabel(s) + marks : clean(text);
};

/** The index of the token that ends the thinking (draw.ts thinkEnd from `open`, the prompt's state), -1 without one. */
export const thinkEnd = (toks: { text: string }[], open?: boolean): number => thinkEndOf(toks.map((t) => t.text), open);

/** A reply as the full-size MAP keeps it (Live.map): each token's probability in 200ths rounded down, a byte (null 0;
 * 50% and 90% stay on their side of the colours' edges), where its thinking ends (thinkEnd), its model; `replaced`
 * the replies whose place it took (edited ones, an edit's earlier tries), oldest first; `trace` its saved trace, `from`
 * an edit's first own token, `jumps` where token k is not reply token k ([k, its i] pairs: a token never streamed before
 * it, a special one such as Qwen's </think>, or missing) (engram inspection: lookup.ts keptLevel); its session and turn
 * (Reply's: MAP full size draws the shown reply's session, its turns marked). */
export interface MapReply {
	rid: string;
	replaced?: string[];
	model?: string;
	client?: string;
	conversation?: string;
	turn?: number;
	p: Uint8Array;
	think: number;
	trace?: string;
	from?: number;
	jumps?: number[];
}
/** The tokens Live.map keeps (a byte each, 1 MB): past it the oldest replies go, from the picture and its counts. */
export const MAP_KEPT = 1 << 20;

/** Reply `r` as Live.map keeps it. */
export function mapReply(r: Pick<Reply, "rid" | "model" | "traceId" | "from" | "client" | "conversation" | "turn" | "thinkOpen"> & { tokens: { text: string; p: number | null; i: number }[] }): MapReply {
	const jumps: number[] = [];
	r.tokens.forEach((t, k) => t.i !== (k ? r.tokens[k - 1].i + 1 : 0) && jumps.push(k, t.i));
	return { rid: r.rid, model: r.model, p: Uint8Array.from(r.tokens, (t) => Math.floor((t.p ?? 0) * 200)), think: thinkEnd(r.tokens, r.thinkOpen),
		...(r.traceId ? { trace: r.traceId } : {}), ...(r.from ? { from: r.from } : {}), ...(jumps.length ? { jumps } : {}),
		...(r.client ? { client: r.client } : {}), ...(r.conversation ? { conversation: r.conversation } : {}), ...(r.turn !== undefined ? { turn: r.turn } : {}) };
}

/** Whether MAP entry or reply `a` is of `b`'s session: the same client and conversation. */
export const sameSession = (a: Pick<Reply, "client" | "conversation">, b: Pick<Reply, "client" | "conversation">) =>
	a.client === b.client && a.conversation === b.conversation;
/** Live.map's replies of reply `r`'s session, oldest first: what MAP full size draws. */
export const sessionOf = (map: MapReply[] = [], r: Reply) => map.filter((m) => sameSession(m, r));

/** The replies an edit's reply joins (the one it edits, those its earlier tokens came from). */
const joins = (r: Reply) => [...(r.of === undefined ? [] : [r.of]), ...(r.parts ?? []).map((p) => p.rid)];
/** Whether reply `r` is reply `rid` or continues it (an edit's reply: joins). */
export const joined = (r: Reply, rid: string) => r.rid === rid || joins(r).includes(rid);

/** Whether reply `r` has tokens of its own (an edit's reply: past the ones it continues). */
const ownTokens = (r?: Reply) => !!r?.tokens.length && (r.from === undefined || r.tokens[r.tokens.length - 1].i >= r.from);

/** Where reply `r` (the one shown, ended or not) goes among the session's replies: over its own copy, or one it joins
 * or one that took that one's place (an edit retried; `replace`), else last. Nowhere (-1) without tokens of its own (an
 * edit's reply before its first token, or ended without one) or once a later reply took its place. */
export function mapPlace(map: MapReply[], r?: Reply): { at: number; replace: boolean } {
	if (!r || !ownTokens(r) || map.some((x) => x.replaced?.includes(r.rid))) return { at: -1, replace: false };
	const ids = joins(r), at = map.findIndex((x) => x.rid === r.rid || ids.some((id) => x.rid === id || !!x.replaced?.includes(id)));
	return at < 0 ? { at: map.length, replace: false } : { at, replace: true };
}

/** `map` as Live.map, the oldest replies dropped while it holds more than MAP_KEPT tokens. */
function setMap(live: Live, map: MapReply[]) {
	let n = map.reduce((s, x) => s + x.p.length, 0);
	while (map.length > 1 && n > MAP_KEPT) n -= map.shift()!.p.length;
	live.map = map;
}

/** Reply `r` ended: into Live.map where mapPlace puts it (taking over what the one it replaces had replaced). */
function keepMap(live: Live, r: Reply) {
	const map = [...(live.map ?? [])], { at, replace } = mapPlace(map, r);
	if (at < 0) return;
	const m = mapReply(r);
	if (replace) {
		const x = map[at], replaced = [...new Set([...(x.replaced ?? []), ...(x.rid === r.rid ? [] : [x.rid]), ...joins(r)])];
		map[at] = replaced.length ? { ...m, replaced } : m;
	} else map.push(m);
	setMap(live, map);
}

// The ended replies remembered (Live.ended): more than a stream switch's overlap can hold.
const ENDED_KEPT = 16;

/** What the board shows of a saved reply, asked of its events (the live stream's asks: liveUrl). */
export const BOARD_ASKS = "experts=true&lens=true&writes=true";

/** The live stream's URL for `live`: its client's replies (none: every client's), with expert routing, the lens top
 * 10s, the writes and the attention while each is asked for. */
export function liveUrl(live: Pick<Live, "base" | "clientId" | "experts" | "lens" | "writes" | "attn">): string {
	const asks = [live.clientId && `client=${live.clientId}`, live.experts && "experts=true", live.lens && "lens=true", live.writes && "writes=true",
		live.attn && "attn=true"].filter(Boolean).join("&");
	return `${live.base}/scope/api/live${asks ? `?${asks}` : ""}`;
}

/** A reply's writes (or reads) so far (Reply.usual, readUsual), `n` tokens of `L` layers into `k` streams (from `k`
 * sources): each layer and stream's running mean and sum of squared deviations (Welford's). */
export interface Usual {
	n: number;
	L: number;
	k: number;
	mean: Float64Array;
	m2: Float64Array;
}
/** The spikes views (and reads): a layer is struck where it changed a stream (read a source) more than WRITE_Z
 * standard deviations over its usual in the reply before this token (writeSd), from the reply's WRITE_WARM + 1th token
 * with them on; its beam a cell longer for every WRITE_PER past that, up to WRITE_BEAM cells. */
export const WRITE_Z = 2, WRITE_WARM = 12, WRITE_PER = 0.6, WRITE_BEAM = 6;
/** A stream that took under this share of its layer's write for the token never strikes: the recording does not resolve
 * it (the server subtracts two 16-bit streams; such a cell records a third of its size or 0). It still counts in the usual. */
export const WRITE_FLOOR = 0.01;
/** The spread a new value is weighed against, from `n` earlier ones (their squared deviations summed `m2`): the sample
 * deviation widened for the mean's own error, var = m2 / (n - 1) * (1 + 1 / n), so a short usual strikes no more than a
 * long one. */
export const writeSd = (m2: number, n: number) => (n > 1 ? Math.sqrt((m2 / (n - 1)) * (1 + 1 / n)) : 0);
export const beamOf = (z: number) => 1 + Math.min(WRITE_BEAM - 1, Math.floor((z - WRITE_Z) / WRITE_PER));

/** A layer's `largest` entry (TokenEvent.largest): its largest stream and its brightness (0-1) in 32 steps. */
export const packLargest = (stream: number, v: number) => (stream << 5) | Math.round(v * 31);
export const unpackLargest = (x: number): [stream: number, v: number] => [x >> 5, (x & 31) / 31];

/** The faintest a layer with a share is drawn (largest (layers)), so it stays apart from an unlit one. */
export const SHARE_FLOOR = 0.1;
/** A token's `shares` (livestream._writes: each layer's write over the residual it read, layer 0 0) as its `layers`
 * (packLargest, stream 0): every layer as bright as its share over the token's largest (half the share, half as
 * bright), SHARE_FLOOR at least; a share of 0 dark. Undefined when malformed. */
export function shareLayers(x: unknown): Uint16Array | undefined {
	if (!Array.isArray(x) || !x.length || x.length > 2047 || !x.every((v) => typeof v === "number" && Number.isFinite(v) && v >= 0)) return undefined;
	const top = Math.max(...x);
	return Uint16Array.from(x, (v) => (v > 0 ? packLargest(0, Math.max(SHARE_FLOOR, v / top)) : 0));
}

/** A layer's whole raw contribution from its `k` streams' at layer `l` of `x` (layer-major): the root of their
 * squares' sum (as livestream._writes' shares take it). */
export function wholeWrite(x: ArrayLike<number>, l: number, k: number): number {
	let s = 0;
	for (let j = l * k; j < (l + 1) * k; j++) s += x[j] * x[j];
	return Math.sqrt(s);
}

/** One flow of token event `t` (`list` [L * k] layer-major, shallow to deep, `k` its streams or sources), dropped from
 * the event, decided against usual `u` before it and then added to it (a new usual where `u` is of another shape):
 * `strikes` (a layer whose stream z is over WRITE_Z and whose share of the layer is WRITE_FLOOR or more, the highest
 * z's stream where several are) and `largest` (each layer's largest stream, as bright as the layer's whole (wholeWrite)
 * against its usuals' whole: 0.1 + 0.9 * whole / usual / 2, at most 1; no usual yet 0.55; the writes' only, `big`), by
 * decide. A stream's share of the layer: of its whole (wholeWrite) for the writes, of their sum for the reads.
 * Undefined when malformed. */
function decideFlow(u: Usual | undefined, t: any, list: "writes" | "reads", kOf: "write_k" | "read_k", big: boolean) {
	const x = t[list], k = t[kOf];
	delete t[list];
	delete t[kOf];
	if (!Array.isArray(x) || !Number.isInteger(k) || k < 1 || k > 2047 || !x.length || x.length % k
		|| !x.every((v: any) => typeof v === "number" && Number.isFinite(v) && v >= 0)) return undefined;
	return { ...decide(u, x, k, big), x, k };
}
function decide(u: Usual | undefined, x: number[], k: number, big: boolean) {
	const L = x.length / k;
	if (!u || u.L !== L || u.k !== k) u = { n: 0, L, k, mean: new Float64Array(L * k), m2: new Float64Array(L * k) };
	const strikes: number[] = [], largest = big ? new Uint16Array(L) : undefined;
	for (let l = 0; l < L; l++) {
		let top = 0, hit = -1, z = WRITE_Z;
		// The layer's whole: the writes' wholeWrite (and of their usuals), the reads' sum of shares.
		const total = big ? wholeWrite(x, l, k) : x.slice(l * k, (l + 1) * k).reduce((a, v) => a + v, 0);
		const usual = big ? wholeWrite(u.mean, l, k) : 0;
		for (let s = 0; s < k; s++) {
			const j = l * k + s, v = x[j], sd = writeSd(u.m2[j], u.n);
			if (v > x[l * k + top]) top = s;
			if (u.n >= WRITE_WARM && sd > 0 && v >= WRITE_FLOOR * total && (v - u.mean[j]) / sd > z) [hit, z] = [s, (v - u.mean[j]) / sd];
		}
		if (hit >= 0) strikes.push(l, hit, beamOf(z));
		if (largest) largest[l] = packLargest(top, !u.n ? 0.55 : 0.1 + 0.9 * Math.min(1, usual > 0 ? total / usual / 2 : 0.5));
	}
	u.n++;
	for (let j = 0; j < x.length; j++) {
		const d = x[j] - u.mean[j];
		u.mean[j] += d / u.n;
		u.m2[j] += d * (x[j] - u.mean[j]);
	}
	return { u, strikes: Uint16Array.from(strikes), largest };
}

/** Token event `t`'s writes (`writes`, `write_k`, `shares`) and reads (`reads`, `read_k`: each layer's shares of its
 * sources) decided in place against reply `r`'s usuals (decideFlow): `strikes` and `largest` from the writes,
 * `wholeStrikes` the same way from each layer's streams as one (one stream: `strikes`), `layers`
 * from their shares (shareLayers, its layers the writes'), `readStrikes` from the reads; the raw lists dropped, each whole
 * when malformed. Whether it had either. */
export function packWrites(r: Reply, t: any): boolean {
	const lit = shareLayers(t.shares);
	delete t.shares;
	const w = decideFlow(r.usual, t, "writes", "write_k", true), rd = decideFlow(r.readUsual, t, "reads", "read_k", false);
	if (w) [r.usual, t.strikes, t.largest, t.wholeStrikes] = [w.u, w.strikes, w.largest, w.strikes];
	if (w && w.k > 1) {   // the streams' writes as one: the root of their squares' sum, a layer's whole write
		const whole = decide(r.wholeUsual, Array.from({ length: w.u.L }, (_, l) => wholeWrite(w.x, l, w.k)), 1, false);
		[r.wholeUsual, t.wholeStrikes] = [whole.u, whole.strikes];
	}
	if (w && lit?.length === w.u.L) t.layers = lit;
	if (rd) [r.readUsual, t.readStrikes] = [rd.u, rd.strikes];
	return !!(w || rd);
}

/** A token event's lens10 / lens10_logit (livestream._lens10: per read layer the top k as indices `c` into distinct
 * ids `i` and words `w`, probability bytes `p`) packed in place as top / top_logit; dropped when malformed. */
export function packLens(t: any): void {
	for (const [from, to] of [["lens10", "top"], ["lens10_logit", "top_logit"]] as const) {
		const x = t[from];
		delete t[from];
		if (!x || !Array.isArray(x.l) || !Array.isArray(x.i) || !Array.isArray(x.w) || !Array.isArray(x.c) || !Array.isArray(x.p)) continue;
		const L = x.l.length, k = x.k;
		if (!Number.isInteger(k) || k < 1 || x.c.length !== L * k || x.p.length !== L * k || x.i.length !== x.w.length) continue;
		const id = new Int32Array(L * 3).fill(-1), w: string[] = new Array(L * 3).fill(""), p = new Uint8Array(L * 3).fill(255);
		const wp = new Uint8Array(L).fill(255);
		let ok = true;
		for (let r = 0; r < L && ok; r++)
			for (let j = 0; j < k; j++) {
				const c = x.c[r * k + j], b = x.p[r * k + j];
				if (!Number.isInteger(c) || c < 0 || c >= x.i.length || !Number.isInteger(b) || b < 0 || b > 255) { ok = false; break; }
				if (j < 3) {
					id[r * 3 + j] = x.i[c];
					w[r * 3 + j] = clean(String(x.w[c]));
					p[r * 3 + j] = b;
				}
				if (x.i[c] === t.id && wp[r] === 255) wp[r] = b;
			}
		if (ok) t[to] = { l: x.l.map(Number), id, w, p, wp } as LensTop;
	}
}

const pairs = (x: unknown): x is [number, number][] =>
	Array.isArray(x) && x.every((p) => Array.isArray(p) && Number.isInteger(p[0]) && typeof p[1] === "number" && Number.isFinite(p[1]));
const num = (x: unknown): x is number => typeof x === "number" && Number.isFinite(x);
/** An entropy's reads, or null where it was NaN (JSON's null). */
const reads = (x: unknown) => x === null || num(x);

/** A token event's attention (livestream `attn`: layers, per layer [[src, w]], top, Lreads, reads, spread) packed in
 * place as an AttnStep, its layers into reply `r` (attnLayers); dropped when malformed. A reads null (its entropy NaN)
 * is kept as NaN: unknown, the rest of the attention kept. */
export function packAttn(r: Reply, t: any): void {
	const a = t.attn;
	delete t.attn;
	if (!a || !Array.isArray(a.layers) || !a.layers.length || !a.layers.every(Number.isInteger)) return;
	const nl = a.layers.length;
	if (!Array.isArray(a.L) || a.L.length !== nl || !a.L.every(pairs) || !Array.isArray(a.Lreads) || a.Lreads.length !== nl
		|| !a.Lreads.every(reads) || !reads(a.reads)) return;
	const A = Math.max(1, ...a.L.map((l: unknown[]) => l.length)), src = new Int32Array(nl * A).fill(-1), w = new Float32Array(nl * A);
	a.L.forEach((l: [number, number][], L: number) => l.forEach(([j, v], x) => ((src[L * A + x] = j), (w[L * A + x] = v))));
	t.attn = { A, src, w, Lreads: Float32Array.from(a.Lreads, (x: number | null) => x ?? NaN), reads: a.reads ?? NaN } as AttnStep;
	// The heads' sinks' weight a layer (Lsink: ds4's V4.1), where whole; else left out, the rest kept.
	if (Array.isArray(a.Lsink) && a.Lsink.length === nl && a.Lsink.every((x: unknown) => num(x) && (x as number) >= 0 && (x as number) <= 1))
		t.attn.hsink = Float32Array.from(a.Lsink);
	// Each head's weights on its layer's sources (with settings attn_heads): `Hn` heads a layer, `Hb` a layer's as one
	// base64 string of float16s (little-endian, head by head, on the layer's sources in L's order); kept where every
	// layer's string holds Hn weights for each of its sources, else left out, the rest kept.
	const H = a.Hn, hb = a.Hb;
	if (Number.isInteger(H) && H > 0 && Array.isArray(hb) && hb.length === nl && hb.every((s: unknown) => typeof s === "string")) {
		const hw = new Uint16Array(nl * H * A), q = f16q();
		const ok = hb.every((s: string, L: number) => {
			const b = Buffer.from(s, "base64"), k = a.L[L].length;
			if (b.length !== 2 * H * k) return false;
			for (let h = 0; h < H; h++) for (let x = 0; x < k; x++) hw[(L * H + h) * A + x] = q[b.readUInt16LE(2 * (h * k + x))];
			return true;
		});
		if (ok) Object.assign(t.attn, { H, hw });
		// Each head's weight on its sink (Hs, where the heads have sinks: one base64 string of float16 [layers, Hn]).
		const hsb = ok && typeof a.Hs === "string" ? Buffer.from(a.Hs, "base64") : undefined;
		if (hsb?.length === 2 * nl * H) t.attn.hs = Uint16Array.from({ length: nl * H }, (_, i) => q[hsb.readUInt16LE(2 * i)]);
	}
	if (r.attnLayers?.join() !== a.layers.join()) r.attnLayers = a.layers.map(Number);
}

/** Rows holding head weights, as they came: those before `at` let go, `gone` let go in all (compacted past half). */
interface HwQ { q: AttnStep[]; at: number; gone: number }

/** The bytes step st's head weights hold: their weights and each head's sink. */
const hwSize = (st: AttnStep) => (st.hw?.byteLength ?? 0) + (st.hs?.byteLength ?? 0);

/** Step st's head weights (a prompt row's: `pre`) counted against reply `r`'s HW_KEEP (fitHw, unless `fit` false). */
function keepHw(r: Reply, st: AttnStep, pre = false, fit = true) {
	const n = hwSize(st);
	(pre ? (r.hwP ??= { q: [], at: 0, gone: 0 }) : (r.hwQ ??= { q: [], at: 0, gone: 0 })).q.push(st);
	r.hwBytes = (r.hwBytes ?? 0) + n;
	if (pre) r.hwPre = (r.hwPre ?? 0) + n;
	r.hwRow = n;
	r.hwVer = (r.hwVer ?? 0) + 1;
	if (fit) fitHw(r, pre);
}
/** Reply r's prompt rows holding head weights queued to be let go: those of Rows.heads last, those that came with them
 * (Rows.along) before them, the rest first. */
function headsLast(r: Reply) {
	const P = r.hwP, hs = r.rows?.heads, along = r.rows?.along, inH = new Set<AttnStep>();
	if (!P || !hs) return;
	for (let x = Math.max(0, hs[0]); x < hs[1]; x++) {
		const st = promptRow(r, x);
		if (st?.hw) inH.add(st);
	}
	const by = (k: number) => P.q.filter((o) => o.hw && (inH.has(o) ? 2 : along?.has(o) ? 1 : 0) === k);
	(P.q = [...by(0), ...by(1), ...by(2)]), (P.at = P.gone = 0);
	if (along) for (const o of along) if (!o.hw) along.delete(o);
}
/** Reply r's head weights within HW_KEEP: its prompt rows' let go first, the oldest first; then (not for a prompt row:
 * `pre`) its tokens', the oldest first, marked hwCut. */
function fitHw(r: Reply, pre: boolean) {
	for (const Q of pre ? [r.hwP] : [r.hwP, r.hwQ]) {
		while (Q && r.hwBytes! > HW_KEEP && Q.at < Q.q.length) {
			const o = Q.q[Q.at++];
			if (o.hw) dropHw(r, o, Q === r.hwP), (o.hwCut = Q !== r.hwP);
		}
	}
}
/** Step st's head weights (a prompt row's: `pre`) let go: no longer counted; its queue compacted once half is gone. */
function dropHw(r: Reply, st: AttnStep | undefined, pre: boolean) {
	if (!st?.hw) return;
	const Q = pre ? r.hwP : r.hwQ;
	const n = hwSize(st);
	r.hwBytes = (r.hwBytes ?? 0) - n;
	if (pre) r.hwPre = (r.hwPre ?? 0) - n;
	st.hw = st.H = st.hs = undefined;
	r.hwVer = (r.hwVer ?? 0) + 1;
	if (Q && ++Q.gone * 2 > Q.q.length) (Q.q = Q.q.filter((o) => o.hw)), (Q.at = Q.gone = 0);
}

/** A "prompt" event's tokens ([[text, kind]]) into reply `r`; a malformed or too long one (MAX_PROMPT) left out. */
function takePrompt(r: Reply, ev: any) {
	const x = ev.tokens;
	if (!Array.isArray(x) || x.length > MAX_PROMPT || !x.every((p) => Array.isArray(p) && typeof p[0] === "string" && Number.isInteger(p[1]) && p[1] >= 0 && p[1] <= 4)) return;
	r.prompt = { text: x.map((p) => clean(p[0])), kind: Uint8Array.from(x, (p) => p[1]) };
	if (ownTokens(r)) r.attnLate = true;   // attention asked for after it started (the stream sends the prompt then)
}

/** A "prompt_attn" event's rows (each a token's `attn`, or null) into reply `r`; a malformed or too long one left out. */
function takePromptAttn(r: Reply, ev: any) {
	if (!Number.isInteger(ev.at) || ev.at < 0 || !Array.isArray(ev.rows) || ev.rows.length > ATTN_ROWS_MAX) return;
	r.promptAttn = { at: ev.at, steps: ev.rows.map((attn: unknown) => {
		const x: any = { attn };
		packAttn(r, x);
		if (x.attn?.hw) keepHw(r, x.attn, true);
		return x.attn;
	}) };
}

/** Prompt row q's attention (prompt token q + 1's): the prompt_attn event's, else one read by range. */
export function promptRow(r: Pick<Reply, "promptAttn" | "rows">, q: number): AttnStep | undefined {
	const pa = r.promptAttn, s = pa && q >= pa.at ? pa.steps[q - pa.at] : undefined, g = r.rows?.got.get(q);
	return s && (s.hw || !g?.hw) ? s : g ?? s;   // one read by range with its heads' weights before one without
}

/** The trace among /api/traces/ID/placed's `lenders` ({trace, read_from, to}) that holds row q, if any. */
export const lentAt = (lenders: unknown, q: number): string | undefined =>
	Array.isArray(lenders) ? lenders.find((x) => typeof x?.trace === "string" && num(x.read_from) && num(x.to) && x.read_from <= q && q < x.to)?.trace : undefined;

/** The prompt rows reply `r` lacks for its prompt tokens shown (`shown`: [a, b) ranges of context positions), as GET
 * /api/traces/ID/attn calls ({trace, from, to}, within ROW_BLOCK-aligned blocks, at most `most`), each marked asked:
 * rows from its saved trace (`own`) where it read them (`readFrom` on), before that from a reply that read the same
 * tokens up to them (`lenders`: /api/traces/ID/placed's, each its rows read_from..to - 1). Rows none read: none.
 * `heads: false` but on the rows shown with their heads' weights (`heads`: prompt tokens a..b-1, a passage's), where
 * HW_KEEP has room for all of them beside r's tokens' (asked again with them where shown without, prompt_attn's
 * too; the prompt rows' held let go oldest first, those of `heads` last); with them (r.hwRow), as many rows a call as
 * keep an answer near ASK_BYTES. */
export function rowAsks(r: Reply, own: string, readFrom: number, lenders: unknown, shown: [number, number][], most = ROW_ASKS, heads?: [number, number]) {
	const R: Rows = (r.rows ??= { got: new Map(), asked: new Set(), kept: new Map() }), CTX = r.prompt?.text.length ?? 0, pa = r.promptAttn;
	const traceOf = (q: number): string | undefined => (q >= readFrom ? own : lentAt(lenders, q));
	const hr = r.hwRow ?? 0, per = hr ? Math.max(8, Math.min(ROW_BLOCK, Math.floor(ASK_BYTES / (hr * 1.34 + 3000)))) : ROW_BLOCK;
	const [ha, hb] = heads ? [heads[0] - 1, heads[1] - 1] : [0, 0], hk = (R.hk ??= new Set()), wait = (R.wait ??= new Map());
	const hw = (x: number) => !!promptRow(r, x)?.hw;
	let lack = 0, held = 0;
	for (let x = Math.max(0, ha); x < Math.min(hb, CTX - 1); x++) {
		const st = promptRow(r, x);
		if (st?.hw) held += hwSize(st);
		else lack++;
	}
	if (heads && (R.heads?.[0] !== ha || R.heads[1] !== hb)) (R.heads = [ha, hb]), hk.clear(), R.along?.clear(), headsLast(r);
	// Asked with them only where all of them fit beside the tokens' (the heads grid reads them all; the other prompt
	// rows' let go for them): the rows yet to come with them.
	const free = HW_KEEP - ((r.hwBytes ?? 0) - (r.hwPre ?? 0)) - held;
	let room = !hr ? Infinity : lack * hr > free ? 0 : free - hr * [...wait.values()].reduce((a, n) => a + n, 0);   // bytes
	const out: { trace: string; from: number; to: number; heads?: false }[] = [];
	for (const [a, b] of shown) {
		const e1 = Math.min(b, CTX) - 1;    // prompt tokens a..b-1: rows a-1..b-2
		for (let b0 = Math.floor(Math.max(0, a - 1) / ROW_BLOCK) * ROW_BLOCK; b0 < e1 && out.length < most; b0 += ROW_BLOCK) {
			for (let q = b0, e = Math.min(b0 + ROW_BLOCK, CTX - 1); q < e && out.length < most;) {
				const t = traceOf(q);
				let z = q + 1;
				while (z < e && z < q + per && traceOf(z) === t) z++;
				const key = `${t}:${q}`, covered = pa && q >= pa.at && z <= pa.at + pa.steps.length, from = q;
				const h0 = Math.max(from, ha), h1 = Math.min(z, hb);   // its rows shown with their heads
				q = z;
				if (!t) continue;
				if (h0 < h1 && !hk.has(key) && !wait.has(key)) {
					let all = true;
					for (let x = h0; x < h1 && all; x++) all = hw(x);
					if (all) hk.add(key);
					else if (room >= (h1 - h0) * hr) {
						R.asked.add(key), hk.add(key), wait.set(key, h1 - h0), (room -= (h1 - h0) * hr);
						out.push({ trace: t, from, to: z });
						continue;
					}
				}
				if (!covered && !R.asked.has(key)) R.asked.add(key), out.push({ trace: t, from, to: z, heads: false });
			}
		}
	}
	return out;
}

/** GET /api/traces/ID/attn's answer (`ans`: {at, rows}) for the range asked as `key` (with heads' weights unless
 * `heads` false) into reply `r`'s rows: each row a token's `attn` (packAttn), kept where it is of r's layers, its heads
 * within Rows.heads and where asked with them for it (headsLast). Whether any came. */
export function takeRows(r: Reply, key: string, ans: any, heads?: boolean): boolean {
	const R = r.rows;
	if (heads !== false) R?.wait?.delete(key);
	if (!R || !Number.isInteger(ans?.at) || ans.at < 0 || !Array.isArray(ans.rows) || ans.rows.length > ATTN_ROWS_MAX) return false;
	const of: Pick<Reply, "attnLayers"> = {}, layers = r.attnLayers?.join();
	let got = false;
	const hs = R.heads, mine = !hs || !!R.hk?.has(key);
	ans.rows.forEach((attn: unknown, k: number) => {
		const x: any = { attn };
		packAttn(of as Reply, x);
		const q = ans.at + k, was = R.got.get(q), within = !!hs && q >= hs[0] && q < hs[1];
		if (!x.attn || of.attnLayers?.join() !== layers) return;
		if (!mine && !within) x.attn.hw = x.attn.H = undefined;   // asked for rows shown with them before
		if (was?.hw && (!x.attn.hw || !within)) return;   // a row with its heads kept for the same
		dropHw(r, was, true);
		R.got.set(q, x.attn), (got = true);
		if (x.attn.hw) keepHw(r, x.attn, true, !hs), hs && !within && (R.along ??= new Set()).add(x.attn);
	});
	if (hs) headsLast(r), fitHw(r, true);   // those within it the last let go, those that came with them before
	R.kept.delete(key);
	R.kept.set(key, [ans.at, ans.at + ans.rows.length]);
	return got;
}

/** `layers` (the stream's expert_layers, the routing route's layers) where it names `L` model layers, ascending. */
export const moeLayers = (layers: unknown, L: number): number[] | undefined =>
	Array.isArray(layers) && layers.length === L && layers.every((l, i) => Number.isInteger(l) && l >= (i ? layers[i - 1] + 1 : 0)) ? layers : undefined;

/** A token event's routing as typed arrays (in place); dropped when malformed. Its expert_layers onto reply `r`. */
export function packRouting(t: any, r?: Reply): void {
	const ids = t.experts, w = t.expert_w, k = t.expert_k, layers = t.expert_layers;
	delete t.experts;
	delete t.expert_w;
	delete t.expert_k;
	delete t.expert_layers;
	if (!Array.isArray(ids) || !Array.isArray(w) || ids.length !== w.length || !Number.isInteger(k) || k < 1 || !ids.length || ids.length % k) return;
	// Values too: an id or weight that is not a whole number in range (a stray -1) drops the routing, not the token.
	if (!ids.every((e: any) => Number.isInteger(e) && e >= 0 && e <= 0xffff) || !w.every((x: any) => Number.isInteger(x) && x >= 0 && x <= 255)) return;
	t.experts = Uint16Array.from(ids);
	t.expert_w = Uint8Array.from(w);
	t.expert_k = k;
	if (r) r.moeLayers = moeLayers(layers, ids.length / k) ?? r.moeLayers;
}

/** The reply the dock shows: the one being followed once it has a token of its own (an edit's answer: its first new
 * one, or its end), else the last one that had (between the requests of one answer, a tool call's result being read,
 * an edit being answered, the dock keeps what it showed). */
export function shownReply(live: Pick<Live, "reply" | "prev" | "pinned">): Reply | undefined {
	if (live.pinned) return live.pinned;
	return ownTokens(live.reply) || (live.reply?.done && live.reply.tokens.length) ? live.reply : live.prev ?? live.reply;
}

/** Whether a reply is being written on `live`'s server: the one followed or the one before it, or one of the events
 * held (Live.held), started and neither ended nor cut off. top's automatic asks wait meanwhile: the server answers them
 * in the process that writes. */
export function writing(live: Pick<Live, "reply" | "prev" | "held" | "ended">): boolean {
	const ended = new Set(live.ended), on = new Set([live.reply, live.prev].flatMap((r) => (r && !r.done ? [r.rid] : [])));
	for (const [ev] of live.held ?? []) {
		if (ev?.type === "cut") on.clear();
		else if (ev?.type === "end") ended.add(ev.rid), on.delete(ev.rid);
		else if (typeof ev?.rid === "string" && ev.type !== "capped" && ev.type !== "lookup" && !ended.has(ev.rid)) on.add(ev.rid);
	}
	return on.size > 0;
}

/** Reply `r`'s end says it had `n` tokens of its own (an edit's reply keeps the ones it continues too): `end` past the
 * last, by index (pipelined decode can announce a token past the stop: dropped, now and when it comes). */
function upTo(r: Reply, n: unknown) {
	if (typeof n !== "number") return;   // an end that does not say: every token kept
	const end = (r.end = (r.from ?? 0) + n);
	r.tokens = r.tokens.filter((t) => t.i < end || void dropHw(r, t.attn, false));   // a cut token's heads let go
}

/** The text at `j` of each row (an alternative's [text, p], a lens read's [layer, id, text]) cleaned in place (the
 * event is freshly parsed); anything else left as it is. */
function cleanAt(rows: unknown, j: number) {
	if (Array.isArray(rows)) for (const row of rows) if (Array.isArray(row) && typeof row[j] === "string") row[j] = clean(row[j]);
}

/** Token event `ev` into reply `r` in its place by `i` (while the subscription changes, makeFollower, the old stream
 * can bring one after the new one's later ones, or after the end); the other stream's copy, or one past the end,
 * dropped. Whether it was taken. */
function addToken(live: Live, r: Reply, ev: any, from: EventSource): boolean {
	if (typeof ev.text !== "string" || typeof ev.i !== "number") return false;   // a malformed frame must not disturb the word state
	ev.i += r.from ?? 0;
	if (!from.experts) r.askedExperts = false;   // a token from a stream without routing: no verdict on the model
	if (!from.writes) r.askedWrites = false;     // nor, without writes, on its streams
	const toks = r.tokens;
	let at = toks.length;
	while (at > 0 && toks[at - 1].i > ev.i) at--;
	if ((at > 0 && toks[at - 1].i === ev.i) || (r.end !== undefined && ev.i >= r.end)) return false;
	// The model's text is drawn as it comes: cleaned once here (the lens top 3s in packLens); `raw` kept where that
	// changed it, for the reply's text as the server has it.
	const text = clean(ev.text);
	if (text !== ev.text) ev.raw = ev.text;
	ev.text = text;
	cleanAt(ev.alts, 0);
	cleanAt(ev.lens, 2);
	cleanAt(ev.lens_logit, 2);
	packRouting(ev, r);
	packLens(ev);
	packAttn(r, ev);
	if (ev.attn?.hw) keepHw(r, ev.attn);
	// The writes: a token with them says the model has streams; one asked for that came without, before any of its
	// reply's had them, says it has none (one missing later is a stray, not a verdict).
	const had = !!(r.usual || r.readUsual);
	if (packWrites(r, ev)) live.streams = { model: r.model ?? "", L: (r.usual ?? r.readUsual)!.L, k: r.usual?.k ?? 0, rk: r.readUsual?.k ?? 0, shares: !!ev.layers };
	else if (r.askedWrites && !had) live.streams = { model: r.model ?? "", L: 0, k: 0, rk: 0, shares: false };
	// Kept without what every token repeats (a fresh object: V8 keeps one with deleted fields as a slower, larger dictionary).
	const { type: _type, rid: _rid, client: _client, ...t } = ev;
	toks.splice(at, 0, t as TokenEvent);
	if (r.done) keepMap(live, r);
	if (t.experts) {
		r.routed = true;
		let top = r.maxExpert ?? 0;
		for (const e of t.experts) if (e > top) top = e;
		r.maxExpert = top;
	}
	return true;
}

/** A token's top 1: the token written, unless a runner-up was likelier (sampled, not greedy). */
const topOf = (t: TokenEvent) => (t.alts?.[0] && (t.p === null || t.alts[0][1] > t.p) ? { text: t.alts[0][0] } : { id: t.id, text: t.text });

/** Reply `r` continues `base` from its token `at` (an edit's reply, "start"'s `edit`): base's tokens before it, its
 * own from there. The word edit (live.edit), once answered by this reply, becomes its Edited with
 * the top 1 there before (`was`); the reply after the edited token hands that on. */
function continues(live: Live, r: Reply, base: Reply, at: unknown) {
	if (typeof at !== "number") return;
	r.of = base.rid;
	r.from = at;
	r.thinkOpen = base.thinkOpen;   // its tokens start where base's do
	r.tokens = base.tokens.filter((t) => t.i < at);
	// The usuals its writes and reads are weighed against: the base's, copies (the raw lists are not kept, so not as they
	// stood at `at`), so the tokens after the edit strike and light as they would have, no warm-up again.
	const copy = (u?: Usual) => u && { ...u, mean: u.mean.slice(), m2: u.m2.slice() };
	r.usual = copy(base.usual);
	r.wholeUsual = copy(base.wholeUsual);
	r.readUsual = copy(base.readUsual);
	const own = base.from ?? 0;
	r.parts = [...(base.parts ?? []).filter((p) => p.from < at), ...(own < at ? [{ from: own, rid: base.rid }] : [])];
	const mine = live.edit;
	if (mine?.rid === base.rid && mine.at === at) {
		const was = base.tokens.find((t) => t.i === at);
		mine.answered = true;
		mine.base = base;
		const { base: _, ...told } = mine;
		r.edit = { ...told, ...(was ? { was: topOf(was) } : {}) };
	} else if (base.edit) r.edit = base.edit;
}

/** Whether edit `e` changed its token: `now`, the token written there, is not the top 1 there before (`was`). The key
 * line's outcome and the reply strip's mark (editMark) both ask this. */
export const editChanged = (e: Edited, now?: TokenEvent) => !!now && (e.was?.id !== undefined ? now.id !== e.was.id : now.text !== e.was?.text);

/** The reply strip's mark for reply `r`'s word edit (Reply.edit, the newest): its token's index in `r.tokens` less
 * `from` (where the strip's tokens start), and whether the edit changed it; none before `from` or before the token came. */
export function editMark(r: Reply, from = 0): { k: number; changed: boolean } | undefined {
	const e = r.edit, k = e ? r.tokens.findIndex((t) => t.i === e.at) : -1;
	return e && k >= from ? { k: k - from, changed: editChanged(e, r.tokens[k]) } : undefined;
}

/** Where an event came from: whether its stream asked for routing (follow passes it; tests and callers without it:
 * whatever Live.experts says now). */
export interface EventSource {
	experts?: boolean;
	writes?: boolean;
}

/** One event from the live stream; g's readings' progress (type "lookup"; top: its own, Live.asker) is kept as it comes, with when. While the
 * subscription changes (makeFollower.resubscribe) two streams can deliver the same events: a reply's tokens are taken
 * once each, in their place (by `i`), a start for the reply being followed is not a new reply, prefill counts are cumulative (`read`), and
 * events of a reply that already ended or was already left behind (Live.ended, live.prev) are not adopted again. */
export function onEvent(live: Live, ev: any, from: EventSource = { experts: live.experts, writes: live.writes }) {
	if (live.held) return void live.held.push([ev, from]);
	// The stream went away (follow's "cut", held as any event): the replies followed will not end here (their server
	// went away or restarted): done, cut off (a token of the reply on the next stream runs it on).
	if (ev.type === "cut") {
		for (const r of [live.reply, live.prev]) if (r && !r.done) r.done = r.unfinished = true;
		return;
	}
	if (ev.type === "lookup") {
		if (live.asker !== undefined && ev.client !== live.asker) return;   // another client's readings
		live.lookup = { ...ev, at: performance.now(), most: live.lookup && live.lookup.ask === ev.ask ? live.lookup.most : 0 };
		live.requestRender?.();
		return;
	}
	// A saved trace that stopped at the server's cap (sent after its end): `tokens` of its own tokens kept.
	if (ev.type === "capped") {
		const r = [live.reply, live.prev].find((x) => x?.rid === ev.rid);
		if (r && typeof ev.tokens === "number") {
			r.capped = (r.from ?? 0) + ev.tokens;
			live.requestRender?.();
		}
		return;
	}
	// A token of the last reply after the next one started (the old stream's, while the subscription changes): its own.
	if (ev.type === "token" && live.prev && ev.rid === live.prev.rid && ev.rid !== live.reply?.rid) {
		if (addToken(live, live.prev, ev, from)) live.requestRender?.();
		return;
	}
	if ((ev.type === "prompt" || ev.type === "prompt_attn") && live.prev && ev.rid === live.prev.rid && ev.rid !== live.reply?.rid)
		return void (ev.type === "prompt" ? takePrompt : takePromptAttn)(live.prev, ev);
	if (ev.type === "end" && typeof ev.rid === "string" && !live.ended?.includes(ev.rid))
		live.ended = [...(live.ended ?? []), ev.rid].slice(-ENDED_KEPT);
	if (ev.type === "end") live.aside?.delete(ev.rid);   // ended without a token while set aside
	else if (ev.type !== "end" && ev.rid !== live.reply?.rid && (live.ended?.includes(ev.rid) || ev.rid === live.prev?.rid)) return;
	// The last reply's end, arriving after the next one started (it is still the one shown): it is done, with its trace.
	if (ev.type === "end" && live.prev && ev.rid === live.prev.rid && ev.rid !== live.reply?.rid) {
		upTo(live.prev, ev.n_tokens);
		live.prev.done = true;
		live.prev.traceId = ev.trace_id;
		keepMap(live, live.prev);
		live.requestRender?.();
		return;
	}
	// Adopt a reply on its first event, so a late (re)connect still follows it.
	let adopted = false;   // a new reply: drawn at once, not as the stream's progress
	if (ev.type === "start" || ((!live.reply || ev.rid !== live.reply.rid) && ev.type !== "end")) {
		// The steer goes with "start" only: a reply adopted mid-stream (a reconnect) has no known steer.
		// The same start twice (two streams overlap for a moment while the subscription changes, makeFollower): kept.
		if (!(ev.type === "start" && live.reply?.rid === ev.rid)) {
			const base = ev.type === "start" && ev.edit ? [live.reply, live.prev, live.edit?.base].find((r) => r?.rid === ev.edit.of) : undefined;
			// The last reply, if it has tokens or its end says it had some (all still on the old stream: they go there);
			// each started with neither (reading its prompt, or queued behind others) set aside, taken back on its next event.
			const last = live.reply, back = live.aside?.get(ev.rid);
			live.aside?.delete(ev.rid);
			if (last?.tokens.length || (last?.end ?? 0) > (last?.from ?? 0)) live.prev = last;
			else if (last && !last.done) {
				const aside = (live.aside ??= new Map());
				aside.set(last.rid, last);
				if (aside.size > ENDED_KEPT) aside.delete(aside.keys().next().value!);   // an end that never came: the oldest let go
			}
			adopted = true;
			live.reply = back && ev.type !== "start" ? back : { rid: ev.rid, tokens: [], done: false, prefill: 0, ...(ev.type === "start" && from.experts ? { askedExperts: true } : {}),
				...(ev.type === "start" && from.writes ? { askedWrites: true } : {}),
				...(ev.type === "start" && typeof ev.steer === "string" && ev.steer ? { steer: steerShown(ev.steer, ev.model) }
					: ev.type === "start" && live.sentSteer !== undefined ? { steer: live.sentSteer } : {}),
				...(ev.type === "start" && typeof ev.model === "string" ? { model: ev.model } : {}),
				...(ev.type === "start" && typeof ev.conversation === "string" ? { conversation: ev.conversation } : {}),
				...(ev.type === "start" && Number.isInteger(ev.turn) ? { turn: ev.turn } : {}),
				...(typeof ev.client === "string" && ev.client ? { client: ev.client } : {}) };
			if (base) continues(live, live.reply, base, ev.edit.at);
		}
	}
	const reply = live.reply;
	if (!reply || ev.rid !== reply.rid || ev.type === "start") {
		live.requestRender?.();
		return;
	} else if (ev.type === "prompt") {
		takePrompt(reply, ev);
	} else if (ev.type === "prompt_attn") {
		takePromptAttn(reply, ev);
	} else if (ev.type === "prefill") {
		// `read`: the prompt tokens read so far (a copy from the other stream changes nothing).
		if (typeof ev.read === "number") reply.prefill = Math.max(reply.prefill, ev.read);
	} else if (ev.type === "token") {
		// The first token's `think`: the state the prompt left (an edit's prompt ends inside its base: base's kept).
		if ("think" in ev && reply.of === undefined) reply.thinkOpen = typeof ev.think === "boolean" ? ev.think : undefined;
		if (!addToken(live, reply, ev, from)) return;
		if (reply.unfinished) reply.done = reply.unfinished = false;   // its stream came back: it runs on
	} else if (ev.type === "end") {
		// A reply that streamed whole with routing asked for and none came, of 2 tokens of its own or more (its last is
		// never fed back, so has none; an edit's copied tokens are not its own): a model without experts.
		const own = reply.tokens.filter((t) => t.i >= (reply.from ?? 0)).length;
		if (reply.askedExperts && !reply.routed && own > 1) live.dense = reply.model ?? "";
		else if (reply.routed && live.dense === (reply.model ?? "")) live.dense = undefined;
		upTo(reply, ev.n_tokens);
		reply.done = true;
		reply.unfinished = undefined;
		reply.traceId = ev.trace_id;
		keepMap(live, reply);
	}
	live.requestRender?.(!adopted && (ev.type === "token" || ev.type === "prefill"));
}

/** How many of a server's saved replies catchUp asks for, and how many of the newest it asks whole (the reply shown and
 * the one before; the older ones only colour MAP). */
export const SAVED_ASKED = 8, SAVED_WHOLE = 2;

/** The Lives a catchUp is running for: one at a time each. */
const catching = new WeakSet<Live>();

/** Event `ev` into `live` (onEvent), one that throws dropped as follow drops a bad frame. */
function take(live: Live, ev: any, from: EventSource) {
	try {
		onEvent(live, ev, from);
	} catch {
		// one bad event must not end the catch-up, nor what was held
	}
}

/** A saved reply's events taken as the stream sent them into a Live of their own (`live`'s server): its reply, MAP's copy. */
function replayed(live: Live, events: any[], from: EventSource): Live {
	const tmp: Live = { base: live.base, clientId: "", level: live.level, connected: true };
	for (const ev of events) take(tmp, ev, from);
	return tmp;
}

/** A saved reply's events (one older than a reply `live` already has) into MAP alone, before the first reply there the
 * server saved after it (`after`: their rids), never the reply shown; its rid ended (a stream's copy dropped: `ended`).
 * Its token count (0: not taken). */
function mapOnly(live: Live, events: any[], after: Set<string>, ended = true): number {
	const m = replayed(live, events, {}).map?.[0];
	if (!m || live.map?.some((x) => x.rid === m.rid)) return 0;
	const map = [...(live.map ?? [])], at = map.findIndex((x) => after.has(x.rid));
	map.splice(at < 0 ? map.length : at, 0, m);
	setMap(live, map);
	if (ended && !live.ended?.includes(m.rid)) live.ended = [...(live.ended ?? []), m.rid].slice(-ENDED_KEPT);
	return m.p.length;
}

/** A saved reply from its events (asked whole: its routing taken as asked for), as the stream would have sent it; none
 * where they hold no ended reply. top's o: the session picked (Live.pinned). */
export function savedReply(live: Live, events: unknown): Reply | undefined {
	const r = Array.isArray(events) ? replayed(live, events, { experts: true, writes: true }).reply : undefined;
	return r?.done && r.tokens.length ? r : undefined;
}

/** Where context position `p` of a saved reply lies in an earlier one of its session (`placed`: GET
 * /scope/api/traces/ID/placed, lookup.placed: those whose fed token ids begin that context exactly, by where they
 * start; one its template rendered again, by its prompt, `exact: false`): that one's trace and its token i (its fed
 * token at its prompt's length + i; re-rendered, less the `shift` [q, d] at or before p); none outside every one. */
export function placedAt(placed: unknown, p: number): { trace: string; i: number } | undefined {
	const x = Array.isArray(placed) ? placed.find((y) => typeof y?.trace === "string" && y.start <= p && p < y.start + y.n) : undefined;
	const d = Array.isArray(x?.shift) ? (x.shift.filter((s: unknown) => Array.isArray(s) && s[0] <= p).at(-1)?.[1] ?? 0) : 0;
	return x && { trace: x.trace, i: Math.max(0, p - x.start - d) };
}

/** Earlier reply `s` of frame `r` (the reply shown, or the frame already kept) shown inside it (Live.pinned, Live.frame). */
export function openIn(live: Live, r: Reply, s: Reply) {
	live.frame = live.frame?.r === r ? live.frame : { r, streamed: !live.pinned };
	live.pinned = s;
}
/** The frame's own reply shown again: the stream's followed, or the one picked. */
export function backToFrame(live: Live) {
	const f = live.frame;
	if (f) (live.pinned = f.streamed ? undefined : f.r), (live.frame = undefined);
}

/** How many of a session's saved replies fillSession asks for (the server's most: web.py SESSION_REPLIES_MAX). */
export const SESSION_ASKED = 100;

/** Reply `r`'s session's saved replies (GET /scope/api/replies of its client and conversation) that MAP lacks, into it
 * alone (mapOnly), newest first, each asked for on its own without asks (MAP needs their probabilities), until they hold
 * MAP_KEPT tokens or `still()` says stop (another session asked for); one that fails leaves the rest. Never throws. */
export async function fillSession(live: Live, get: (path: string) => Promise<any>, r: Reply, still = () => true): Promise<void> {
	if (!r.conversation) return;
	let all: any[] = [];
	try {
		all = (await get(`/api/replies?last=${SESSION_ASKED}&conversation=${encodeURIComponent(r.conversation)}${r.client ? `&client=${encodeURIComponent(r.client)}` : ""}`))?.replies ?? [];
	} catch {
		return;   // the server went away, or it is one without the route
	}
	if (!Array.isArray(all)) return;
	let n = 0;
	for (let k = all.length - 1; k >= 0 && n < MAP_KEPT && still(); k--) {
		const x = all[k];
		if (typeof x?.id !== "string" || x.rid === r.rid || live.map?.some((m) => m.rid === x.rid || !!m.replaced?.includes(x.rid))) continue;
		try {
			const events = (await get(`/api/traces/${encodeURIComponent(x.id)}/events`))?.events;
			if (Array.isArray(events) && still()) n += mapOnly(live, events, new Set(all.slice(k + 1).map((y) => y?.rid)), false);
		} catch {
			continue;   // this one could not be rebuilt: the others still come
		}
		live.requestRender?.();
	}
}

/** The server's newest saved replies that `live` has not seen (GET /scope/api/replies, then each one's events as the
 * stream would have sent them), so a server shows what it answered before top followed it. Those newer than every
 * reply `live` has are taken as the stream would have sent them, oldest first (the newest shown); older ones go to MAP
 * alone (one shown is never replaced by an older one). Each asked for on its own, newest first: one that fails leaves
 * the rest. The SAVED_WHOLE newest with their routing, lens and writes (and attention with `attn`), the routing taken
 * as asked for each (a model is called dense only from a reply asked for its routing). The stream's own events wait
 * meanwhile (Live.held: set before the stream opens, or here) and are taken after. One at a time a Live: a second
 * call while one runs returns at once (the one running takes what is held). Never throws. `get`: a /scope route's JSON
 * at live.base. With `wait` (top): no GET while a reply is being written (writing): what is held is taken then (the
 * reply drawn as it streams, what was asked dropped), and once none is (looked at every `wait` ms) the catch-up runs
 * again, the stream not held, every saved reply it lacks older than what the stream brought (MAP alone). */
export async function catchUp(live: Live, get: (path: string) => Promise<any>, opts: { attn?: boolean; wait?: number } = {}): Promise<void> {
	if (catching.has(live)) return;
	catching.add(live);
	live.held ??= [];
	const busy = () => opts.wait !== undefined && writing(live);
	let had: Set<string> | undefined;   // MAP's replies when the stream was let through (a wait)
	try {
		for (;;) {
			let all: any[] = [], cut = busy();
			try {
				if (!cut) all = (await get(`/api/replies?last=${SAVED_ASKED}`))?.replies ?? [];
			} catch {
				// the server went away, or it is one without the route
			}
			if (!Array.isArray(all)) all = [];
			const seen = new Set([...(live.ended ?? []), ...(live.map ?? []).map((m) => m.rid), live.reply?.rid, live.prev?.rid]);
			let last = -1;   // the newest of the server's replies `live` has (after a wait: past every one)
			all.forEach((r, k) => seen.has(r?.rid) && (last = k));
			if (had) last = all.length;
			const list = all.flatMap((r, k) => (r && typeof r.id === "string" && !seen.has(r.rid) ? [{ r, k }] : []));
			const newer = list.filter((x) => x.k > last), saved: { k: number; events: any[]; whole: boolean }[] = [];
			for (let x = list.length - 1; x >= 0 && !(cut = busy()); x--) {
				const { r, k } = list[x], whole = k > last && newer.indexOf(list[x]) >= newer.length - SAVED_WHOLE;
				const asks = whole ? `?${BOARD_ASKS}${opts.attn ? "&attn=true" : ""}` : "";
				try {
					const events = (await get(`/api/traces/${encodeURIComponent(r.id)}/events${asks}`))?.events;
					if (Array.isArray(events)) saved.unshift({ k, events, whole });
				} catch {
					// this one could not be rebuilt in time: the others still come
				}
			}
			const held = live.held ?? [];
			live.held = undefined;
			// After a wait, the replies the stream brought (into MAP since) are newer than any saved one: those go before them
			// (the server may not list the newest yet).
			const streamed = had ? (live.map ?? []).flatMap((m) => (had!.has(m.rid) ? [] : [m.rid])) : [];
			if (!cut) for (const { k, events, whole } of saved) {
				if (k < last) mapOnly(live, events, new Set([...all.slice(k + 1).map((r) => r?.rid), ...streamed]));
				else for (const ev of events) take(live, ev, { experts: whole, writes: whole });
			}
			if (cut) had ??= new Set((live.map ?? []).map((m) => m.rid));
			for (const [ev, from] of held) take(live, ev, from);
			if (!cut) break;
			live.requestRender?.();
			while (writing(live)) await new Promise((r) => setTimeout(r, opts.wait));
		}
	} finally {
		live.held = undefined;
		catching.delete(live);
	}
	live.requestRender?.();
}

/** Whether a token of reply `r`'s own, within its saved trace, lacks attention. */
export const attnGap = (r: Reply) => r.tokens.some((t) => !t.attn && t.i >= (r.from ?? 0) && (r.capped === undefined || t.i < r.capped));

/** A saved reply's events (/api/traces/ID/events?attn=true) into reply `r` shown without its prompt or with tokens
 * without attention (attention asked for after it started): its prompt and its prompt rows, and each of its tokens without
 * attention the saved one (its tokens then a new array: the attention screen reads them again, attention.ts attnDoc).
 * Whether it has its prompt now. */
export function fillAttn(r: Reply, events: unknown): boolean {
	if (!Array.isArray(events)) return false;
	const at = new Map(r.tokens.map((t, k) => [t.i, k]));
	let got = false;
	for (const ev of events) {
		if (ev?.type === "prompt" && !r.prompt) takePrompt(r, ev);
		else if (ev?.type === "prompt_attn" && !r.promptAttn) takePromptAttn(r, ev);
		else if (ev?.type === "token" && ev.attn && typeof ev.i === "number") {
			const k = at.get(ev.i + (r.from ?? 0));
			if (k === undefined || r.tokens[k].attn) continue;
			const x: any = { attn: ev.attn };
			packAttn(r, x);
			if (x.attn) (r.tokens[k].attn = x.attn), (got = true);
		}
	}
	if (got) {
		// The tokens' head weights queued again in their order: the newest the last let go.
		r.tokens = r.tokens.slice();
		const q = r.tokens.flatMap((t) => (t.attn?.hw ? [t.attn] : []));
		r.hwQ = { q, at: 0, gone: 0 };
		r.hwBytes = q.reduce((a, st) => a + hwSize(st), r.hwPre ?? 0);
		r.hwVer = (r.hwVer ?? 0) + 1;
		if (q.length) (r.hwRow = hwSize(q[q.length - 1])), fitHw(r, false);
	}
	return !!r.prompt;
}

/** How makeFollower runs a stream: `onOpen` is called once the first connection answers; while `pending()` says so
 * the stream is not yet the one in use, so its failures do not mark the server down. */
export interface FollowOpts {
	onOpen?: () => void;
	pending?: () => boolean;
	seen?: (ev: any) => void;   // each event as it comes, before onEvent (makeFollower: when the old stream may close)
}

/** A live stream silent this long is taken for dead (a half-open socket after sleep or a network change) and opened
 * again: the server sends a ping every 15 s. */
export const STALL_MS = 45_000;

/** A stream's text cut into its frames (what comes before each blank line) as it comes, a chunk at a time: each chunk
 * searched once (a blank line split across two chunks found too), a frame's pieces joined once when it ends; not the
 * text so far searched again on every chunk, which a reply's megabytes of opening events made quadratic. */
export function sseFrames() {
	let held: string[] = [], nl = false;   // the unfinished frame's pieces; whether they end in "\n"
	return (chunk: string): string[] => {
		const out: string[] = [];
		let a = 0;
		if (nl && chunk.startsWith("\n")) {   // the blank line's first "\n" ended the last chunk
			out.push(held.join("").slice(0, -1));
			(held = []), (a = 1);
		}
		for (let cut; (cut = chunk.indexOf("\n\n", a)) >= 0; a = cut + 2) {
			held.push(chunk.slice(a, cut));
			out.push(held.join(""));
			held = [];
		}
		if (a < chunk.length) held.push(chunk.slice(a));
		nl = !!held.at(-1)?.endsWith("\n");
		return out;
	};
}

/** Follow the server's live stream until aborted, reconnecting with backoff (to live.base as it is then, liveUrl). */
export async function follow(live: Live, session: AbortSignal, opts: FollowOpts = {}) {
	let backoff = 1000;
	let onOpen = opts.onOpen;
	while (!session.aborted) {
		const stalled = new AbortController(), signal = AbortSignal.any([session, stalled.signal]);
		let quiet: ReturnType<typeof setTimeout> | undefined;
		const heard = () => {
			clearTimeout(quiet);
			quiet = setTimeout(() => stalled.abort(), STALL_MS);
		};
		try {
			heard();
			const from: EventSource = { experts: !!live.experts, writes: !!live.writes };   // what this connection asked for
			const res = await fetch(liveUrl(live), { headers: scopeAuth(live.base), signal });
			if (!res.ok || !res.body) throw new Error(`HTTP ${res.status}`);
			if (session.aborted) break;
			onOpen?.();
			onOpen = undefined;
			live.connected = true;
			backoff = 1000;
			live.requestRender?.();
			const reader = res.body.getReader();
			const decoder = new TextDecoder(), frames = sseFrames();
			for (;;) {
				const { value, done } = await reader.read();
				if (done) break;
				heard();
				for (const frame of frames(decoder.decode(value, { stream: true }))) {
					for (const line of frame.split("\n")) {
						if (!line.startsWith("data: ")) continue;
						try {
							const ev = JSON.parse(line.slice(6));
							opts.seen?.(ev);
							onEvent(live, ev, from);
						} catch {
							// one bad frame must not end the stream
						}
					}
				}
			}
		} catch {
			// server down or restarting, or silent too long
		} finally {
			clearTimeout(quiet);
		}
		if (session.aborted) break;          // replaced (another server) or the session ended: the new follower owns live
		if (!opts.pending?.()) {              // a stream not yet in use failing says nothing of the one in use
			live.connected = false;
			onEvent(live, { type: "cut" });   // the replies it was following cut off (after what is held: catchUp)
			live.requestRender?.();
		}
		await new Promise((r) => setTimeout(r, backoff));
		backoff = Math.min(backoff * 2, 15000);
	}
}

// The longest the replaced stream is kept beside the new one (makeFollower).
export const OVERLAP_MS = 3000;

/** One live-stream follower at a time: restart() aborts the running one and starts another on live.base; stop()
 * ends it. resubscribe() changes what is asked for (liveUrl: expert routing, lens top 10s, writes) without a gap: a new stream
 * is opened beside the one in use, which is kept once the new one answers until it delivered an event a newer stream
 * delivered too (a stream keeps its order, so it has then given every event queued for it before the newer one
 * existed), at most OVERLAP_MS; onEvent takes what several deliver once. At most one stream waits to replace the one
 * in use: a newer resubscribe replaces it. `run` is follow (a stand-in in tests). */
export function makeFollower(live: Live, run: (live: Live, signal: AbortSignal, opts?: FollowOpts) => Promise<void> = follow) {
	type Stream = { c: AbortController; n: number };   // `n`: the order the streams were opened in
	let current: Stream | undefined;   // the stream in use
	let waiting: Stream | undefined;   // the one replacing it, until it answers
	let opened = 0;
	// The streams replaced, each kept until it caught up (OVERLAP_MS at most); while any is: each event's streams by n.
	let old: (Stream & { timer: ReturnType<typeof setTimeout> })[] = [];
	const by = new Map<string, number[]>();
	const drop = (o: (typeof old)[number]) => {
		clearTimeout(o.timer);
		o.c.abort();
		old = old.filter((x) => x !== o);
		if (!old.length) by.clear();
	};
	const dropAll = () => old.forEach(drop);
	const start = (onOpen?: (s: Stream) => void): Stream => {
		const s = { c: new AbortController(), n: ++opened };
		void run(live, s.c.signal, {
			onOpen: onOpen && (() => onOpen(s)),
			pending: () => s !== current,   // waiting, or replaced: its failures say nothing of the server
			seen: (ev) => {
				if (!old.length || typeof ev?.rid !== "string") return;
				const k = `${ev.type}:${ev.rid}:${ev.i ?? ev.read ?? ""}`, ns = by.get(k) ?? [];
				if (!ns.includes(s.n)) by.set(k, [...ns, s.n]);
				const now = by.get(k)!;
				for (const o of [...old]) if (now.includes(o.n) && now.some((m) => m > o.n)) drop(o);
			},
		});
		return s;
	};
	return {
		restart() {
			dropAll();
			waiting?.c.abort();
			waiting = undefined;
			current?.c.abort();
			live.connected = false;
			current = start();
		},
		resubscribe() {
			if (!current) return;
			waiting?.c.abort();
			waiting = start((s) => {
				if (waiting !== s) return;
				if (current) {
					const o = { ...current, timer: setTimeout(() => drop(o), OVERLAP_MS) };
					old = [...old, o];
				}
				current = s;
				waiting = undefined;
			});
		},
		stop() {
			dropAll();
			waiting?.c.abort();
			current?.c.abort();
			waiting = current = undefined;
		},
		get running() {
			return !!current;
		},
	};
}
