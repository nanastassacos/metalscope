"""Per-token live events for traced requests, published to SSE subscribers.

Events (JSON, one per SSE message):

    start    {rid, client, model, level, conversation, turn[, edit]}
             edit (the ds4 proxy's answer from one token): {of, at, steer}, the reply is reply ``of``'s tokens
             before ``at``, then its own: its token 0 is the joined reply's token ``at``
    prompt   {rid, client, n, tokens}                  for subscribers that ask ``attn``, once the prompt is known
                                                       (before its first token): each prompt token's [text, kind]
                                                       (prompt_kinds)
    prefill  {rid, client, read}                       one per prefill chunk: the prompt tokens read so far
    token    {rid, client, i, id, text, p, entropy, alts, n_layers[, lens, lens10, experts, expert_w, expert_k, writes,
             write_k, reads, read_k, attn]}
    end      {rid, client, trace_id, n_tokens, text}   authoritative final text
    capped   {rid, client, tokens}                     once saved, after its end: the trace reached its cap and keeps
                                                       the reply's first ``tokens`` (live.TraceManager._save)

A token's fields:
- ``p``, ``alts``, ``entropy``: the emitted token's probability, the other top choices, the choice's uncertainty.
- ``lens``: the lens's top-1 at every read layer, shallow to deep, [[layer, id, text], ...] (Pi finds the settle
  layer in it). The J-lens where one is installed, else the logit lens (``lens_by``: "jlens" or "logit"); with a
  J-lens, ``lens_logit`` and ``lens10_logit`` are the logit lens's too.
- ``lens10`` (for subscribers that ask, ~2 KB a token): each read layer's top 10, as {l: layers, k, i: distinct
  token ids, w: their texts, c: per cell (layer-major, rank order) an index into i/w, p: per cell round(-log p * 20)
  (255: none)}.
- ``experts`` (MoE): the top-k experts of the forward the token was fed into (as /api/traces/ID/routing gives a saved reply's),
  every MoE layer in order, flattened [L * k]; ``expert_w`` each one's share of its layer's top-k router
  probability, 0-255; ``expert_k`` is k. Absent for the last token (never fed back) and without router records.
- ``writes`` (for subscribers that ask): how much each layer of the forward that chose the token (as ``lens``)
  changed each residual stream, the norm of its output less its input per stream (``resid_write_norm``), every layer
  in order, flattened [L * hc], 3 significant digits; ``write_k`` is hc (1 for a single residual; Inkling 2: its
  running sum, by visit).
- ``shares`` (beside ``writes``, where the residual's size is recorded and there are no ``reads``): each layer's whole
  write (the root of the sum of its streams' squares) over the whole residual it read, the layer before's output
  (``hc_stream_norm``, else ``resid_norm``), [L], 3 significant digits; layer 0's is 0 (it reads the embedding, whose
  size is not recorded).
- ``reads`` (beside ``writes``, Inkling 2): where each visit's inputs read from, each source's share
  (``resid_read_share``): the finished blocks in order (the first the embedding's; 0 while not finished), the running
  sum last, flattened [L * k] the same way; ``read_k`` is k (5 on the Mini).
- ``attn`` (for subscribers that ask, where the engine records attention: llama-server, ds4, oMLX): the attention of
  the row that chose the token (as ``lens``), {layers, L: per layer its heaviest [[source, weight]] (head mean), Lreads:
  per layer exp(its heads' mean entropy), top: the layers' mean row's heaviest 40, reads: exp(the layers' mean
  entropy), spread: exp(the mean row's entropy)}; a source is a position in the conversation (the prompt's 0 .. n - 1,
  then the reply's).

Under MTP decode the path (steps keyed by position, drafts that may be rejected) is mtp.py's (``MtpLive``); this
module is the one-token-per-step path and what both share.

Nothing here forces GPU work: a step's records are read on the *next* step, by which time the engine has
synchronised on them, so a token is announced about one step after it is sampled. Pipelined decoding runs a step or
two past the stop token; clients should trust ``end``.
"""

from __future__ import annotations

import asyncio
import math
import threading
from dataclasses import dataclass, field
from typing import Any, NamedTuple, Optional

import numpy as np

from .mtp import MtpLive

LIVE_KINDS = frozenset(("input_ids", "logit_ids", "logit_logp", "logit_entropy", "lens_ids", "lens_logp",
                        "jlens_ids", "jlens_logp", "router_ids", "router_probs", "resid_write_norm",
                        "resid_read_share", "hc_stream_norm", "resid_norm", "attn_src", "attn_w", "attn_ent",
                        "attn_all_src", "attn_all_w", "attn_all_ent"))
ATTN_KINDS = frozenset(("attn_src", "attn_w", "attn_ent", "attn_all_src", "attn_all_w", "attn_all_ent"))
# What the rows that choose a token read: the output's top k, both lenses' (the read-outs) and the attention. A trace
# keeps none of a prompt chunk's (live.TraceManager.close_step; a hosted engine's: hosted/backend.Run._records).
HEAD_KINDS = frozenset(("logit_ids", "logit_logp", "logit_entropy", "lens_ids", "lens_logp", "jlens_ids",
                        "jlens_logp")) | ATTN_KINDS
PER_LAYER = frozenset(("lens_ids", "lens_logp", "jlens_ids", "jlens_logp"))
ROUTING_FIELDS = ("experts", "expert_w", "expert_k")
LENS_FIELDS = ("lens10", "lens10_logit")   # sent only to subscribers that asked (``lens``)
WRITES_FIELDS = ("writes", "write_k", "shares", "reads", "read_k")   # sent only to subscribers that asked (``writes``)
ATTN_FIELDS = ("attn",)     # sent only to subscribers that asked (``attn``), as is the prompt event
LENS_P_SCALE = 20           # lens10 p as round(-log p * LENS_P_SCALE), the saved expert map payload's byte
STACKED_KINDS = frozenset(("router_ids", "router_probs", "resid_write_norm", "resid_read_share", "hc_stream_norm",
                           "resid_norm", "attn_src", "attn_w", "attn_ent"))
N_ALTS = 10  # runners-up per token in the live stream: the whole output top 10 the trace reads (both engines read 10),
             # less the token written when it is among them; ~0.1 KB a token over five (Pi's TOKENS)
QUEUE_MAX = 4096



def token_text(decode, window: list[int], token: int) -> str:
    """The text ``token`` adds after the recent ``window`` of tokens: the difference of the two decodes. A
    character split over several byte-level tokens (an emoji) decodes to U+FFFD until its last byte arrives, so
    trailing U+FFFDs are held back: the partial tokens add nothing and the last one carries the whole character."""
    before, after = decode(window).rstrip("\ufffd"), decode(window + [token]).rstrip("\ufffd")
    return after[len(before):] if after.startswith(before) else decode([token])

def token_texts(decode, ids: list[int]) -> list[str]:
    """Each token's text for a saved trace: its own decode, except where that is a partial character (U+FFFD),
    which ``token_text`` resolves in context: the partial tokens get "", the last the whole character."""
    out = [decode([t]) for t in ids]
    for k, t in enumerate(ids):
        if "\ufffd" in out[k]:
            out[k] = token_text(decode, ids[max(0, k - 8):k], t)
    return out

def add_ref(refs: dict, kind: str, layer: int, layers: Optional[list], value, j: int) -> None:
    """File one of a step's records (a ``LIVE_KINDS`` kind; ``j`` the request's batch row of ``value``) in the refs
    ``LiveStreamer.on_step`` takes: per-layer kinds as [(layer, value, j)], stacked ones as [(layers, value
    [L, B, T, ..], j)], the rest as (value, j). Both backends file through it (live.TraceManager)."""
    if kind in PER_LAYER:
        refs.setdefault(kind, []).append((layer, value, j))
    elif kind in STACKED_KINDS:
        refs.setdefault(kind, []).append((layers, value, j))
    else:
        refs[kind] = (value, j)


class _Sub(NamedTuple):
    """A subscriber: its loop and queue, the client it follows (None: all), and the opt-in fields it asked for."""
    loop: asyncio.AbstractEventLoop
    queue: asyncio.Queue
    client: Optional[str]
    experts: bool
    lens: bool
    writes: bool
    attn: bool
    serial: int = 0       # its order of joining (a prompt goes once to each attn subscriber: LiveStreamer._send_prompt)


class LiveHub:
    """Fan events out from the scheduler thread to asyncio subscribers."""

    def __init__(self):
        self._subs: list[_Sub] = []
        self._lock = threading.Lock()
        self.experts = False   # some subscriber asked for routing (``experts``: ~3 KB per token)
        self.lens = False      # some subscriber asked for each read layer's top 10 (``lens``: ~2 KB per token)
        self.writes = False    # some subscriber asked for the writes (``writes``: ~1.3 KB a token, Inkling 2 ~2)
        self.attn = False      # some subscriber asked for the attention and the prompt (``attn``)
        self.attn_serial = 0   # the newest such subscriber's serial
        self._serial = 0

    def active(self) -> bool:
        return bool(self._subs)

    def subscribe(self, loop: asyncio.AbstractEventLoop, client: Optional[str], experts: bool = False,
                  lens: bool = False, writes: bool = False, attn: bool = False) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue(maxsize=QUEUE_MAX)
        with self._lock:
            self._serial += 1
            self._subs.append(_Sub(loop, q, client, experts, lens, writes, attn, self._serial))
            self._wants()
        return q

    def unsubscribe(self, q: asyncio.Queue) -> None:
        with self._lock:
            self._subs = [s for s in self._subs if s.queue is not q]
            self._wants()

    def _wants(self) -> None:
        self.experts = any(s.experts for s in self._subs)
        self.lens = any(s.lens for s in self._subs)
        self.writes = any(s.writes for s in self._subs)
        self.attn = any(s.attn for s in self._subs)
        self.attn_serial = max((s.serial for s in self._subs if s.attn), default=0)

    def publish(self, event: dict, after: int = 0, upto: Optional[int] = None) -> None:
        """``event`` to each subscriber that follows its client (and joined after serial ``after``, up to ``upto``)."""
        with self._lock:
            subs = list(self._subs)
        views: dict = {}   # one copy per combination of opt-in fields left out
        for loop, q, client, experts, lens, writes, attn, serial in subs:
            if (after < serial and (upto is None or serial <= upto)
                    and (client is None or client == event.get("client")) and (attn or event.get("type") != "prompt")):
                drop = ((() if experts else ROUTING_FIELDS) + (() if lens else LENS_FIELDS)
                        + (() if writes else WRITES_FIELDS) + (() if attn else ATTN_FIELDS))
                if drop not in views:
                    views[drop] = ({k: v for k, v in event.items() if k not in drop}
                                   if any(k in event for k in drop) else event)
                loop.call_soon_threadsafe(_offer, q, views[drop])


def _offer(q: asyncio.Queue, event: dict) -> None:
    if q.full():  # a stalled client loses its oldest events, never blocks us
        q.get_nowait()
    q.put_nowait(event)


@dataclass
class LiveState:
    client: Optional[str]
    pending: Optional[dict] = None     # this step's refs; read on the next step
    prev_dist: Optional[dict] = None   # the distribution that chose the next fed token
    decode_steps: int = 0
    fed: int = 0                       # tokens fed so far (prefill and decode): the next one's position
    announced: list = field(default_factory=list)
    mtp: Optional[MtpLive] = None  # MTP decode only: created on its first position-keyed step
    prefilled: int = 0                 # prompt tokens read so far (prefill events' ``read``: a repeated event adds nothing)
    prompt: Optional[tuple] = None     # (ids, texts or None) for the prompt event (on_prompt)
    prompt_tokens: Optional[list] = None   # its tokens, [text, kind] each, once built (_send_prompt)
    prompt_to: int = 0                 # the attn subscribers that have it: those up to this serial


def _row(ref) -> np.ndarray:
    value, j = ref
    return np.asarray(value)[j]


def _stacked(refs: dict, kind: str, t: int) -> np.ndarray:
    """Row ``t`` of a stacked kind's records (``add_ref``) at every layer, shallow to deep: [L, ..]."""
    layers = [l for ls, _, _ in refs[kind] for l in ls]
    rows = np.concatenate([np.asarray(v)[:, j, t] for _, v, j in refs[kind]])
    return rows[np.argsort(layers, kind="stable")]


def _routing(refs: dict, t: int) -> dict:
    """Routing of the token fed at row ``t`` of a step, for its token event:
    ``experts`` top-k ids per MoE layer in layer order, flattened [L * k],
    ``expert_w`` each one's share of the routed mix (router_probs over their sum, 0-255)."""
    if not refs.get("router_ids") or not refs.get("router_probs"):
        return {}
    ids, pr = _stacked(refs, "router_ids", t), np.nan_to_num(_stacked(refs, "router_probs", t).astype(np.float32))
    w = np.rint(255 * pr / np.maximum(pr.sum(-1, keepdims=True), 1e-9))
    return dict(experts=ids.ravel().tolist(), expert_w=w.astype(np.uint8).ravel().tolist(), expert_k=int(ids.shape[-1]))


def _writes(refs: dict, t: int) -> dict:
    """What each layer of a step wrote into each stream at row ``t``, for the token that row chose: ``writes`` [L * hc]
    layer-major, 3 significant digits (they run from about 0.001 to 80), ``write_k`` hc; with read shares (Inkling 2)
    ``reads`` [L * k] the same way, ``read_k`` k; else, where every layer's output size is recorded, ``shares`` [L]."""
    out, rows = {}, {}
    sig = lambda a: [float(f"{x:.3g}") for x in a.ravel().tolist()]
    for kind, name in (("resid_write_norm", "write"), ("resid_read_share", "read")):
        if refs.get(kind):
            rows[kind] = w = np.nan_to_num(_stacked(refs, kind, t).astype(np.float32))         # [L, k]
            out[f"{name}s"], out[f"{name}_k"] = sig(w), int(w.shape[-1])
    size = "hc_stream_norm" if refs.get("hc_stream_norm") else "resid_norm"
    layers = lambda kind: sorted(l for ls, _, _ in refs.get(kind) or () for l in ls)
    L = len(rows.get("resid_write_norm", ()))
    if L and "reads" not in out and layers(size) == layers("resid_write_norm") == list(range(L)):
        w = np.linalg.norm(rows["resid_write_norm"], axis=-1)
        s = np.linalg.norm(np.nan_to_num(_stacked(refs, size, t).astype(np.float32)).reshape(L, -1), axis=-1)
        share = np.zeros_like(w)
        np.divide(w[1:], s[:-1], out=share[1:], where=s[:-1] > 0)        # layer l read layer l - 1's output
        out["shares"] = sig(np.nan_to_num(share))                         # an overflowed write: a finite share, valid JSON
    return out


class LiveStreamer:
    def __init__(self, hub: LiveHub):
        self.hub = hub

    # -- lifecycle -------------------------------------------------------
    def on_register(self, rt) -> None:
        rt.live = LiveState(client=rt.meta.get("client"))
        if self.hub.active():
            self._publish(rt, "start", model=rt.meta.get("model"), level=rt.level,
                          conversation=rt.meta.get("conversation"), turn=rt.meta.get("turn"),
                          **({"edit": rt.meta["edit"]} if rt.meta.get("edit") else {}))

    def on_prompt(self, rt, ids: list[int], tracer, texts: Optional[list[str]] = None) -> None:
        """The prompt of a request whose attention is captured, once known (TraceManager.note_prompt): kept, and sent
        as each token's text and kind to ``attn`` subscribers (its positions are the attention's sources), now and to
        those that join while it runs (before its next step). ``texts``: the tokens' texts where already known."""
        if rt.live is not None:
            rt.live.prompt, rt.live.prompt_tokens = ([int(i) for i in ids], texts), None
            self._send_prompt(rt, tracer)

    def _send_prompt(self, rt, tracer) -> None:
        """The prompt event to the ``attn`` subscribers that joined since it was last sent (serials up to the newest
        now: one joining meanwhile gets it on the next step, once). Its tokens are built once (a long prompt's texts
        and kinds take a while, on the scheduler's thread) and kept for those that join later."""
        live, hub = rt.live, self.hub
        if live.prompt is None or not hub.attn or hub.attn_serial <= live.prompt_to:
            return
        tok, to = getattr(tracer, "tokenizer", None), hub.attn_serial
        ids, texts = live.prompt
        if live.prompt_tokens is None:
            if texts is None and tok is None:
                return
            texts = texts if texts is not None else token_texts(tok.decode, ids)
            kinds = prompt_kinds(texts, ids, set(getattr(tok, "all_special_ids", []) or []))
            live.prompt_tokens = [[t, k] for t, k in zip(texts, kinds)]
        self.hub.publish(dict(type="prompt", rid=rt.request_id, client=rt.meta.get("client"), n=len(ids),
                              tokens=live.prompt_tokens), after=live.prompt_to, upto=to)
        live.prompt_to = to

    def on_step(self, rt, refs: dict, tracer) -> None:
        live = rt.live
        if live is None:
            return
        previous, live.pending = live.pending, refs
        if previous is not None:
            if live.prompt is not None:
                self._send_prompt(rt, tracer)
            self._process(rt, previous, tracer)

    def on_finish(self, rt, output_ids: list[int], tracer, trace_id: str) -> None:
        live = rt.live
        if live is None or not self.hub.active():
            return
        if live.pending is not None:
            self._process(rt, live.pending, tracer)
            live.pending = None
        if live.mtp is not None:
            live.mtp.finish(self, rt, output_ids, tracer)
        # The last sampled token is never fed back; announce it from the last dist.
        elif output_ids and len(live.announced) < len(output_ids) and live.prev_dist is not None:
            self._announce(rt, int(output_ids[len(live.announced)]), live.prev_dist, tracer)
        tok = getattr(tracer, "tokenizer", None)
        self._publish(rt, "end", trace_id=trace_id, n_tokens=len(output_ids),
                      text=tok.decode(output_ids) if tok is not None else None)

    def on_release(self, rt) -> None:
        """The request ended without finishing (TraceManager.release): its start gets an end, with no trace; the
        tokens already announced stand."""
        live = rt.live
        if live is None or not self.hub.active():
            return
        self._publish(rt, "end", trace_id=None, n_tokens=len(live.announced), text=None, unfinished=True)

    # -- per step --------------------------------------------------------
    def _process(self, rt, refs: dict, tracer) -> None:
        if "input_ids" not in refs:
            return
        live = rt.live
        if "start" in refs:  # MTP decode (mtp.py): steps carry their absolute start position
            if live.mtp is None:
                live.mtp = MtpLive()
            return live.mtp.step(self, rt, refs, tracer)
        ids = _row(refs["input_ids"])
        P = rt.prompt_len       # from the scheduler (note_prompt); 0 if it never said
        if "pos" in refs:       # ds4 files each step at its position: one that reused a prompt prefix starts past 0
            live.fed = int(refs["pos"])
        pos, live.fed = live.fed, live.fed + ids.shape[0]
        # A prefill chunk, or prompt tokens fed one at a time (DeepSeek V4 feeds its prompt's last few so).
        if ids.shape[0] > 1 or (P and pos < P - 1):
            return self._prefill(rt, ids.shape[0])
        # Decode step: its input was sampled from the previous step's dist. Not announced: the last prompt token
        # (without a prompt length: the first decode input) and the stop token, fed once more before the scheduler
        # ends the reply (GLM-4.5).
        first = (pos == P - 1) if P else live.decode_steps == 0
        if not first and int(ids[0]) not in rt.stop_ids and live.prev_dist is not None:
            self._announce(rt, int(ids[0]), live.prev_dist, tracer, _routing(refs, 0) if self.hub.experts else None)
        live.decode_steps += 1
        if "logit_ids" in refs:
            live.prev_dist = self._dist(refs, 0)

    def _prefill(self, rt, n: int) -> None:
        rt.live.prefilled += int(n)
        self._publish(rt, "prefill", read=rt.live.prefilled)

    def _dist(self, refs: dict, t: int) -> dict:
        """The next-token distribution (and lens readouts) at row ``t`` of a step."""
        dist = dict(ids=_row(refs["logit_ids"])[t], logp=_row(refs["logit_logp"])[t],
                    entropy=float(_row(refs["logit_entropy"])[t]))
        if "start" in refs and self.hub.experts:  # MTP: the routing of the token fed here (MtpLive._routing)
            dist["routing"] = _routing(refs, t)
        if self.hub.writes:
            dist.update(_writes(refs, t))
        if self.hub.attn and refs.get("attn_src"):
            attn = _attn(refs, t)
            if attn is not None:
                dist["attn"] = attn
        def read(kind: str) -> list:
            """[(layer, value, j)] of a lens record kind, shallow to deep, the layers that read row t: a row recorded
            empty (ids -1, before a prompt chunk's lens tail) is left out."""
            return [(layer, v, j) for layer, v, j in sorted(refs.get(kind) or [], key=lambda r: r[0])
                    if np.asarray(v)[j][t, 0] >= 0]
        # Top-1 per read layer: the J-lens where it read, else the logit lens; with both, the logit lens's beside it.
        top1 = lambda kind: [(layer, int(np.asarray(v)[j][t, 0])) for layer, v, j in read(kind)]
        main = "jlens_ids" if refs.get("jlens_ids") else "lens_ids" if refs.get("lens_ids") else None
        if main:
            dist["lens"] = top1(main)
            dist["lens_by"] = "jlens" if main == "jlens_ids" else "logit"      # which lens read it (/jlens off|on)
            if main == "jlens_ids" and refs.get("lens_ids"):
                dist["lens_logit"] = top1("lens_ids")
        def top10(prefix: str):
            logps = {layer: np.array(np.asarray(v)[j][t]) for layer, v, j in refs[f"{prefix}_logp"]}
            return [(layer, np.array(np.asarray(v)[j][t]), logps.get(layer)) for layer, v, j in read(f"{prefix}_ids")]
        if self.hub.lens and main:   # lens10 is the same lens as ``lens``; lens10_logit the logit lens beside it
            p = main[:-4]
            if refs.get(f"{p}_logp"):
                dist["lens10"] = top10(p)
            if "lens_logit" in dist and refs.get("lens_logp"):
                dist["lens10_logit"] = top10("lens")
        return dist

    def _announce(self, rt, token: int, dist: dict, tracer, extra: Optional[dict] = None) -> None:
        tok = getattr(tracer, "tokenizer", None)
        special = set(getattr(tok, "all_special_ids", []) or [])
        live = rt.live
        if token in special:
            live.announced.append(token)
            return
        ids, logp = dist["ids"], dist["logp"]
        hit = np.nonzero(ids == token)[0]
        p = float(math.exp(logp[hit[0]])) if hit.size else None
        decode = (lambda xs: tok.decode(xs)) if tok is not None else (lambda xs: "".join(f"<{x}>" for x in xs))
        alts = [[decode([int(i)]), round(float(math.exp(lp)), 4)]
                for i, lp in zip(ids, logp) if int(i) != token][:N_ALTS]
        lens = _top1_words(dist.get("lens"), decode)
        lens_logit = _top1_words(dist.get("lens_logit"), decode)
        text = token_text(decode, live.announced[-8:], token)
        i = len(live.announced)
        live.announced.append(token)
        top10 = {k: _lens10(dist[k], decode) for k in LENS_FIELDS if dist.get(k)}   # each read layer's top 10 (lens=1)
        self._publish(rt, "token", i=i, id=token, text=text, p=None if p is None else round(p, 4),
                      entropy=round(dist["entropy"], 4), alts=alts,
                      n_layers=getattr(tracer, "n_layers", None),
                      **({"lens": lens, "lens_by": dist["lens_by"]} if lens else {}), **top10,
                      **({"lens_logit": lens_logit} if lens_logit else {}),
                      **{k: dist[k] for k in WRITES_FIELDS + ATTN_FIELDS if k in dist}, **(extra or {}))

    def _publish(self, rt, kind: str, **payload: Any) -> None:
        self.hub.publish(dict(type=kind, rid=rt.request_id, client=rt.meta.get("client"), **payload))


class _Kept:
    """A hub that keeps what is published but prefill events, computing what one subscriber asked for (replay)."""

    def __init__(self, experts: bool, lens: bool, writes: bool, attn: bool = False):
        self.experts, self.lens, self.writes, self.attn, self.events = experts, lens, writes, attn, []
        self.attn_serial = int(attn)

    def active(self) -> bool:
        return True

    def publish(self, event: dict, after: int = 0, upto: Optional[int] = None) -> None:
        if event["type"] != "prefill":
            self.events.append(event)


# What a replay reads beyond the read-outs every token event carries (the output's top 10, the lenses' top 1), by ask.
REPLAY_ASKS = dict(experts=("router_ids", "router_probs"), lens=("lens_logp", "jlens_logp"),
                   writes=("resid_write_norm", "resid_read_share", "hc_stream_norm", "resid_norm"), attn=ATTN_KINDS)


def replay_kinds(experts: bool = False, lens: bool = False, writes: bool = False, attn: bool = False) -> frozenset:
    """The record kinds ``replay`` reads for these asks (a trace's others are never read: store.Trace.opened)."""
    asks = dict(experts=experts, lens=lens, writes=writes, attn=attn)
    return frozenset(("logit_ids", "logit_logp", "logit_entropy", "lens_ids", "jlens_ids")).union(
        *(REPLAY_ASKS[k] for k, on in asks.items() if on))


def replay(trace, tracer, trace_id: str, experts: bool = False, lens: bool = False, writes: bool = False,
           attn: bool = False) -> list[dict]:
    """A saved reply (store.Trace with its read-outs and meta ``last_token``; the index's ``replay``) as the live
    stream sent it to a subscriber asking for ``experts``, ``lens``, ``writes`` and ``attn``: its start (and with
    ``attn`` its prompt), its tokens, its end, and
    ``capped`` where the trace stopped at its cap (the tokens kept announced, the end the whole reply's). Its rows go
    through LiveStreamer as the reply's steps did: the prompt's last row, then one step a row (text ds4 inserted,
    meta ``inserted``, one step, not announced), then the finish with the reply's tokens. No prefill events (the prompt's
    chunks are not kept). An MTP reply replays as one step a row too: its rows hold the kept tokens' forwards (mtp.py),
    each read as MtpLive reads it. ``tracer``: a loaded copy of the model, for its tokenizer and depth. Only the kinds
    the asks read (replay_kinds), each array read once and only its rows from the prompt's last on kept. A trace
    missing its conversation's first tokens (meta ``tokens_cut``: a prompt prefix served from a cache) replays without
    its attention: its sources are the whole conversation's positions, the prompt it keeps starts later."""
    from types import SimpleNamespace
    meta, n, P = trace.meta, len(trace.tokens), trace.prompt_len
    q0 = max(P - 1, trace.read_from, 0)             # the first row a step reads
    wanted = replay_kinds(experts, lens, writes, attn and not meta.get("tokens_cut"))
    whole: dict = {"input_ids": (np.asarray(trace.tokens[q0:])[None], 0)}
    stacked: dict = {}
    for key in list(trace.arrays):
        kind, layer = key.rsplit("/", 1)
        if kind not in wanted:
            continue
        a = np.array(trace.arrays[key][q0:n])       # a copy: a lazily read array's whole is let go at once
        if kind in STACKED_KINDS:
            stacked.setdefault(kind, {})[int(layer)] = a
        else:
            add_ref(whole, kind, int(layer), None, a[None], 0)
    for kind, by in stacked.items():
        layers = sorted(by)
        add_ref(whole, kind, -1, layers, np.stack([by.pop(l) for l in layers])[:, None], 0)

    def rows(lo: int, hi: int) -> dict:
        """Rows lo..hi of the trace (of ``whole``, which starts at q0) as one step's refs, at its position."""
        out: dict = {"pos": lo}
        a, b = lo - q0, hi - q0
        for kind, ref in whole.items():
            if kind in PER_LAYER:
                out[kind] = [(l, v[:, a:b], j) for l, v, j in ref]
            elif kind in STACKED_KINDS:
                out[kind] = [(ls, v[:, :, a:b], j) for ls, v, j in ref]
            else:
                out[kind] = (ref[0][:, a:b], ref[1])
        return out

    hub = _Kept(experts, lens, writes, attn)
    streamer = LiveStreamer(hub)
    rt = SimpleNamespace(request_id=meta.get("request_id"), meta=meta, level=meta.get("level"), prompt_len=P,
                         stop_ids=frozenset(), live=None)
    streamer.on_register(rt)
    if "attn_src" in stacked:                # the prompt event: only with attention to place on it
        streamer.on_prompt(rt, trace.tokens[:P], tracer, list(trace.token_text[:P]))
    inserted = {int(p): int(k) for p, k in meta.get("inserted") or ()}
    q = q0
    while q < n:
        hi = min(n, q + max(1, inserted.get(q, 1)))
        streamer.on_step(rt, rows(q, hi), tracer)
        q = hi
    capped = meta.get("capped") is not None
    streamer.on_finish(rt, list(trace.tokens[P:]) + ([] if capped else [int(meta["last_token"])]), tracer, trace_id)
    if capped:      # the tokens past the cap were never kept: the end is the whole reply's, as it was sent
        hub.events[-1].update(n_tokens=meta.get("generated_tokens"), text=meta.get("completion"))
        streamer._publish(rt, "capped", tokens=max(0, n - P))
    return hub.events


def _attn(refs: dict, t: int) -> Optional[dict]:
    """The ``attn`` field: row ``t``'s attention (hosted/backend.py's attn_* records), None where the row holds none.
    Weights to 5 decimals, the reads to 1; sources -1 (past the row's cells) left out."""
    src = _stacked(refs, "attn_src", t)                                             # [na, A]
    if not (src >= 0).any() or "attn_all_src" not in refs:
        return None
    w, ent = _stacked(refs, "attn_w", t), _stacked(refs, "attn_ent", t).astype(np.float64)
    pairs = lambda s, x: [[int(a), round(float(b), 5)] for a, b in zip(s.tolist(), x.tolist()) if a >= 0]
    exp1 = lambda h: round(math.exp(h), 1) if math.isfinite(h) else None
    return dict(layers=sorted(l for ls, _, _ in refs["attn_src"] for l in ls),
                L=[pairs(s, x) for s, x in zip(src, w)], Lreads=[exp1(float(h)) for h in ent],
                top=pairs(_row(refs["attn_all_src"])[t], _row(refs["attn_all_w"])[t]),
                reads=exp1(float(np.mean(ent))), spread=exp1(float(_row(refs["attn_all_ent"])[t])))


ROLE_KINDS = {"system": 1, "user": 2, "tool": 3}
SPECIAL_TEXTS = ("<|im_start|>", "<|im_end|>", "<think>", "</think>")


def prompt_kinds(texts: list[str], ids: list[int], special: set) -> list[int]:
    """Each prompt token's region: 0 template or special, 1 system (tools included), 2 user, 3 tool (an assistant
    turn with a tool call, a tool result), 4 an earlier reply. Read from the Qwen chat template's headers
    (``<|im_start|>role``; a user turn opening with <tool_response> is a tool result); between turns, and an empty
    think block with its newlines, are template; another template's tokens are all 1 but the special ones."""
    n = len(texts)
    sp = lambda i: ids[i] in special or texts[i] in SPECIAL_TEXTS or texts[i].startswith("<|")
    if "<|im_start|>" not in texts:
        return [0 if sp(i) else 1 for i in range(n)]
    out, cur, i = [0] * n, 0, 0
    while i < n:
        if texts[i] == "<|im_start|>":
            role = texts[i + 1].strip() if i + 1 < n else ""
            turn = "".join(texts[i + 1:next((j for j in range(i + 1, n) if texts[j] == "<|im_start|>"), n)])
            cur = (3 if "<tool_call>" in turn else 4) if role == "assistant" else ROLE_KINDS.get(role, 0)
            if role == "user" and "<tool_response>" in "".join(texts[i + 1:i + 6]):
                cur = 3
            i += 2
            if i < n and texts[i] == "\n":        # the header's newline is template too
                i += 1
            continue
        if texts[i] == "<|im_end|>":
            cur = 0
        elif texts[i] == "<think>":
            j = next((j for j in range(i + 1, n) if texts[j] == "</think>"), n)
            if j < n and not "".join(texts[i + 1:j]).strip():
                i = j + 1
                while i < n and not texts[i].strip():
                    i += 1
                continue
        out[i] = 0 if sp(i) else cur
        i += 1
    return out


def _top1_words(top1s, decode):
    """[(layer, id)] shallow to deep -> [[layer, id, text]]: each read layer's top word."""
    if not top1s:
        return None
    words = {i: decode([i]) for i in {i for _, i in top1s}}
    return [[layer, i, words[i]] for layer, i in top1s]


def _lens10(rows, decode) -> dict:
    """The ``lens10`` field: [(layer, top-k ids, log-probs)] shallow to deep, each distinct
    word sent once per event."""
    ids: list[int] = []
    index: dict[int, int] = {}
    cells, ps = [], []
    for _, row, logp in rows:
        for r, tid in enumerate(row.tolist()):
            if tid not in index:
                index[tid] = len(ids)
                ids.append(int(tid))
            cells.append(index[tid])
            lp = float(logp[r]) if logp is not None and r < len(logp) else math.nan
            ps.append(int(min(254, max(0, round(-lp * LENS_P_SCALE)))) if math.isfinite(lp) else 255)
    texts = [decode([i]) if i >= 0 else "" for i in ids]
    return dict(l=[int(layer) for layer, _, _ in rows], k=int(len(rows[0][1])) if rows else 0, i=ids, w=texts,
                c=cells, p=ps)
