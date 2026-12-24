"""Per-token live events for traced requests, published to SSE subscribers.

The events, their fields and who gets which are in docs/capture-format.md, section 6. Each step's records become a
token event here (``LiveStreamer``), handed to the subscribers that ask for its fields (``LiveHub``); a saved reply's
events are rebuilt through the same code (``replay``), a saved trace's attention by rows (``attn_range``).

Under MTP decode the path (steps keyed by position, drafts that may be rejected) is mtp.py's (``MtpLive``); this
module is the one-token-per-step path and what both share.

Nothing here forces GPU work: a step's records are read on the *next* step, by which time the engine has
synchronised on them, so a token is announced about one step after it is sampled. Pipelined decoding runs a step or
two past the stop token; clients should trust ``end``.
"""

from __future__ import annotations

import asyncio
import base64
import bisect
import json
import logging
import math
import re
import threading
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any, NamedTuple, Optional, Sequence

import numpy as np

from . import config, store
from .mtp import MtpLive
from .think import THINK_TAIL, think_state

log = logging.getLogger("metalscope")

# attn_hw: with settings ``attn_heads``, each head's weight on its layer's attn_src [heads, A]. attn_mass: where
# the heads have sinks (ds4's V4.1), each layer row's weight on all its keys; attn_hmass each head's [heads] (with
# attn_hw).
ATTN_KINDS = frozenset(("attn_src", "attn_w", "attn_ent", "attn_all_src", "attn_all_w", "attn_all_ent", "attn_hw",
                        "attn_mass", "attn_hmass"))
LIVE_KINDS = frozenset(("input_ids", "logit_ids", "logit_logp", "logit_entropy", "lens_ids", "lens_logp",
                        "jlens_ids", "jlens_logp", "router_ids", "router_probs", "resid_write_norm",
                        "resid_read_share", "hc_stream_norm", "resid_norm")) | ATTN_KINDS
# Attention weights are recorded and saved as float16 (capture.py, live.assemble; readers cast): worst relative error
# 4.9e-4 on Qwen4's, half their bytes.
HALF_KINDS = frozenset(("attn_w", "attn_all_w", "attn_hw", "attn_hmass"))
# What the rows that choose a token read: the output's top k, both lenses' (the read-outs) and the attention. A trace
# keeps none of a prompt chunk's (live.TraceManager.close_step; a hosted engine's: hosted/backend.Run._records).
HEAD_KINDS = frozenset(("logit_ids", "logit_logp", "logit_entropy", "lens_ids", "lens_logp", "jlens_ids",
                        "jlens_logp")) | ATTN_KINDS
PER_LAYER = frozenset(("lens_ids", "lens_logp", "jlens_ids", "jlens_logp"))
ROUTING_FIELDS = ("experts", "expert_w", "expert_k", "expert_layers")
LENS_FIELDS = ("lens10", "lens10_logit")   # sent only to subscribers that asked (``lens``)
WRITES_FIELDS = ("writes", "write_k", "shares", "reads", "read_k")   # sent only to subscribers that asked (``writes``)
ATTN_FIELDS = ("attn",)     # sent only to subscribers that asked (``attn``), as are the prompt's events
PROMPT_EVENTS = ("prompt", "prompt_attn")
LENS_P_SCALE = 20           # lens10 p as round(-log p * LENS_P_SCALE), a byte
STACKED_KINDS = frozenset(("router_ids", "router_probs", "resid_write_norm", "resid_read_share", "hc_stream_norm",
                           "resid_norm", "attn_src", "attn_w", "attn_ent", "attn_hw", "attn_mass", "attn_hmass"))
# The prompt_attn event carries at most the prompt's last this many rows (~7 KB of JSON a row at 10 layers: 31k rows
# would be ~200 MB); top reads any other saved row by range (attn_range, at most ATTN_RANGE_MAX a call).
PROMPT_EVENT_ROWS = 1000
ATTN_RANGE_MAX = 1024
N_ALTS = 10  # runners-up per token in the live stream: the whole output top 10 the trace reads (every engine reads 10),
             # less the token written when it is among them; ~0.1 KB a token over five (top's TOKENS)
# A subscriber's queue holds at most this many events, and about this many bytes of them (event_bytes: a ds4 V4.1
# token with its heads is ~187 KB); past either a stalled client loses its oldest (_offer).
# A stalled one with the same asks as one that reads can hold about twice the bytes counted, no more: the events they
# share keep their encoded frames (View).
QUEUE_MAX, QUEUE_BYTES = 4096, 128 << 20
FLUSH_S = 0.05          # a loop's events are handed over this often at most (LiveHub._hold)
FLUSH_EVENTS = 32       # and sent this many a write at most (web.live): FLUSH_S of events is ~7 at 130 tokens/s, so
                        # only a client that stalled gets more, and its full queue in one write held the loop ~0.3 s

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
    ``LiveStreamer.on_step`` takes: per-layer kinds as [(layer, value, j)], or as the stacked ones where the record is
    stacked (oMLX's lens reads); stacked ones as [(layers, value [L, B, T, ..], j)], the rest as (value, j). Every
    backend files through it (live.TraceManager)."""
    if kind in PER_LAYER:
        refs.setdefault(kind, []).append((layer if layers is None else layers, value, j))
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


class View(dict):
    """An event as the subscribers with the same asks get it: its frame encoded once for them all, when first sent."""
    _frame: Optional[str] = None

    def frame(self) -> str:
        if self._frame is None:
            self._frame = f"data: {json.dumps(self, separators=(',', ':'))}\n\n"
        return self._frame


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
        self._held: dict = {}   # loop -> its [(queue, view)] since its last wake-up

    def active(self) -> bool:
        return bool(self._subs)

    def watchers(self) -> int:
        return len(self._subs)

    def subscribe(self, loop: asyncio.AbstractEventLoop, client: Optional[str], experts: bool = False,
                  lens: bool = False, writes: bool = False, attn: bool = False) -> asyncio.Queue:
        q: asyncio.Queue = _Queue(maxsize=QUEUE_MAX)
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
                    and (client is None or client == event.get("client"))
                    and (attn or event.get("type") not in PROMPT_EVENTS)):
                drop = ((() if experts else ROUTING_FIELDS) + (() if lens else LENS_FIELDS)
                        + (() if writes else WRITES_FIELDS) + (() if attn else ATTN_FIELDS))
                if drop not in views:
                    views[drop] = View((k, v) for k, v in event.items() if k not in drop)
                self._hold(loop, q, views[drop])

    def _hold(self, loop, q, view) -> None:
        """``view`` for ``q``, handed over with the loop's others FLUSH_S after the first: on oMLX the loop shares the
        interpreter with the thread that generates, so each wake-up in a step holds that thread up (ds4 and llama.cpp
        generate in another process: the same hold, one path for all engines, but the gain is oMLX's)."""
        with self._lock:
            held = self._held.get(loop)
            if held is not None:
                return held.append((q, view))
            self._held[loop] = [(q, view)]
        try:
            loop.call_soon_threadsafe(*((loop.call_later, FLUSH_S) if FLUSH_S else ()), self._flush, loop)
        except RuntimeError:            # the loop closed
            with self._lock:
                self._held.pop(loop, None)
            raise

    def _flush(self, loop) -> None:
        with self._lock:
            held = self._held.pop(loop, ())
        for q, view in held:
            _offer(q, view)


def event_bytes(event: dict) -> int:
    """About an event's size, cheaply: a kilobyte, and its attention's heads' strings (Hb), the bulk where present."""
    a = event.get("attn")
    return 1024 + (sum(map(len, a.get("Hb") or ())) if isinstance(a, dict) else 0)


class _Queue(asyncio.Queue):
    """A subscriber's queue, counting its events' bytes (event_bytes)."""
    def _init(self, maxsize):
        super()._init(maxsize)
        self.nbytes = 0

    def _put(self, item):
        super()._put(item)
        self.nbytes += event_bytes(item)

    def _get(self):
        item = super()._get()
        self.nbytes -= event_bytes(item)
        return item


def _offer(q: _Queue, event: dict) -> None:
    n = event_bytes(event)
    while q.full() or (q.nbytes + n > QUEUE_BYTES and not q.empty()):   # a stalled client loses its oldest events,
        q.get_nowait()                                                   # never blocks us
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
    prefilled: int = 0                 # prompt tokens read so far (prefill events' ``read``: a repeat adds nothing)
    prompt: Optional[tuple] = None     # (ids, texts or None) for the prompt event (on_prompt)
    prompt_tokens: Optional[list] = None   # its tokens, [text, kind] each, once built (_send_prompt)
    prompt_to: int = 0                 # the attn subscribers that have it: those up to this serial
    rows: list = field(default_factory=list)   # the prefill's rows' attention: (position, refs) (_prefill)
    rows_done: bool = False            # the prefill done: ``rows`` go out as prompt_attn (_send_rows)
    rows_to: int = 0                   # the attn subscribers that have them: those up to this serial
    think: Optional[bool] = None       # the thinking's state the prompt's last tokens leave (on_prompt; think_state)
    think_sent: bool = False           # it went with the reply's first token event
    moe: Sequence = ()                 # the model layers that route (the tracer's moe_layers)


def _row(ref) -> np.ndarray:
    value, j = ref
    return np.asarray(value)[j]


def _stacked(refs: dict, kind: str, t: int) -> np.ndarray:
    """Row ``t`` of a stacked kind's records (``add_ref``) at every layer, shallow to deep: [L, ..]."""
    layers = [l for ls, _, _ in refs[kind] for l in ls]
    rows = np.concatenate([np.asarray(v)[:, j, t] for _, v, j in refs[kind]])
    return rows[np.argsort(layers, kind="stable")]


def _routing(refs: dict, t: int, moe: Sequence = ()) -> dict:
    """Routing of the token fed at row ``t`` of a step, for its token event:
    ``experts`` top-k ids per MoE layer in layer order, flattened [L * k],
    ``expert_w`` each one's share of the routed mix (store.expert_shares: as the saved trace's, byte for byte),
    ``expert_layers`` the model layer of each (a model with dense layers routes at fewer than all).
    A layer of ``moe`` (the model's MoE layers) that recorded nothing on this step is there with ids and shares 0
    (store.routed: as the saved trace's row). None routed: {}."""
    if not refs.get("router_ids") or not refs.get("router_probs"):
        return {}
    ids, probs = _stacked(refs, "router_ids", t), _stacked(refs, "router_probs", t)
    layers = sorted(int(l) for ls, _, _ in refs["router_ids"] for l in ls)
    if blank := sorted(set(moe).difference(layers)):
        order, none = np.argsort(layers + blank), np.full((len(blank), ids.shape[-1]), -1)
        ids, probs = np.concatenate([ids, none])[order], np.concatenate([probs, none])[order]
        layers = sorted(layers + blank)
    ids, w = store.routed(ids, probs)
    if not w.any():
        return {}
    return dict(experts=ids.ravel().tolist(), expert_w=w.ravel().tolist(), expert_k=int(ids.shape[-1]),
                expert_layers=layers)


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
        out["shares"] = sig(np.nan_to_num(share))               # an overflowed write: a finite share, valid JSON
    return out


class LiveStreamer:
    def __init__(self, hub: LiveHub, pool=None):
        self.hub = hub
        self.pool = pool        # an executor to build the prompt_attn event on, off the scheduler's thread; None: here

    # -- lifecycle -------------------------------------------------------
    def on_register(self, rt) -> None:
        """The start event; ``steer`` the steer the reply runs under (its header's or its model's standing steer), as
        X-Scope-Steer-Accepted echoes it; a saved reply's (replay) the same from its meta, FAILED or PARTIAL when so."""
        rt.live = LiveState(client=rt.meta.get("client"))
        spec = getattr(rt, "steer_spec", None)         # a saved reply replayed (replay) has none
        saved = rt.meta.get("steer")
        steer = spec.accepted if spec is not None else saved and store.steer_text(saved, "accepted")
        if self.hub.active():
            self._publish(rt, "start", model=rt.meta.get("model"), level=rt.level,
                          conversation=rt.meta.get("conversation"), turn=rt.meta.get("turn"),
                          **({"edit": rt.meta["edit"]} if rt.meta.get("edit") else {}),
                          **({"steer": steer} if steer else {}))

    def on_prompt(self, rt, ids: list[int], tracer, texts: Optional[list[str]] = None, attn: bool = True) -> None:
        """A request's prompt, once known (TraceManager.note_prompt): the thinking's state its last THINK_TAIL tokens
        leave (think_state, sent with the reply's first token); with ``attn`` (its attention captured) kept, and sent
        as each token's text and kind to ``attn`` subscribers (its positions are the attention's sources), now and to
        those that join while it runs (before its next step). ``texts``: the tokens' texts where already known."""
        live = rt.live
        if live is None:
            return
        if attn:
            live.prompt, live.prompt_tokens = ([int(i) for i in ids], texts), None
            self._send_prompt(rt, tracer)
            if texts is None and live.prompt_tokens is not None:      # the prompt event's texts, built once
                texts = [t for t, _ in live.prompt_tokens[-THINK_TAIL:]]
        tok = tracer.tokenizer if tracer is not None else None
        tail = "".join(texts[-THINK_TAIL:]) if texts is not None else \
            tok.decode([int(i) for i in ids[-THINK_TAIL:]]) if tok is not None else ""
        live.think = think_state(tail)

    def _send_prompt(self, rt, tracer) -> None:
        """The prompt event to the ``attn`` subscribers that joined since it was last sent (serials up to the newest
        now: one joining meanwhile gets it on the next step, once). Its tokens are built once (a long prompt's texts
        and kinds take a while, on the scheduler's thread) and kept for those that join later."""
        live, hub = rt.live, self.hub
        if live.prompt is None or not hub.attn or hub.attn_serial <= live.prompt_to:
            return
        tok, to = tracer.tokenizer if tracer is not None else None, hub.attn_serial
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
            self._send_rows(rt)
            self._process(rt, previous, tracer)

    def on_finish(self, rt, output_ids: list[int], tracer, trace_id: str) -> None:
        live = rt.live
        if live is None or not self.hub.active():
            return
        if live.pending is not None:
            self._process(rt, live.pending, tracer)
            live.pending = None
        live.rows_done = True
        self._send_rows(rt)
        if live.mtp is not None:
            live.mtp.finish(self, rt, output_ids, tracer)
        # The last sampled token is never fed back; announce it from the last dist.
        elif output_ids and len(live.announced) < len(output_ids) and live.prev_dist is not None:
            self._announce(rt, int(output_ids[len(live.announced)]), live.prev_dist, tracer)
        tok = tracer.tokenizer if tracer is not None else None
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
        live.moe = getattr(tracer, "moe_layers", ())
        if "start" in refs:  # MTP decode (mtp.py): steps carry their absolute start position
            if live.mtp is None:
                live.mtp = MtpLive()
            return live.mtp.step(self, rt, refs, tracer)
        ids = _row(refs["input_ids"])
        P = rt.prompt_len       # from the scheduler (note_prompt); 0 if it never said
        if "pos" in refs:       # each step filed at its position: a reused prompt prefix starts past 0
            live.fed = int(refs["pos"])
        pos, live.fed = live.fed, live.fed + ids.shape[0]
        # A prefill chunk, or prompt tokens fed one at a time (DeepSeek V4 feeds its prompt's last few so).
        if ids.shape[0] > 1 or (P and pos < P - 1):
            return self._prefill(rt, ids.shape[0], refs, pos)
        # Decode step: its input was sampled from the previous step's dist. Not announced: the last prompt token
        # (without a prompt length: the first decode input) and the stop token, fed once more before the scheduler
        # ends the reply (GLM-4.5).
        first = (pos == P - 1) if P else live.decode_steps == 0
        if not first and int(ids[0]) not in rt.stop_ids and live.prev_dist is not None:
            self._announce(rt, int(ids[0]), live.prev_dist, tracer,
                           _routing(refs, 0, live.moe) if self.hub.experts else None)
        live.decode_steps += 1
        if "logit_ids" in refs:
            live.prev_dist = self._dist(rt, refs, 0)

    def _prefill(self, rt, n: int, refs: Optional[dict] = None, pos: int = 0) -> None:
        """A prefill chunk's first ``n`` rows read (the prefill event), at position ``pos`` on; those with attention
        (``refs``' attn records, oMLX's prompt rows) kept for prompt_attn while some subscriber asks ``attn``."""
        rt.live.prefilled += int(n)
        self._publish(rt, "prefill", read=rt.live.prefilled)
        if refs is not None and self.hub.attn and refs.get("attn_src") and "attn_all_src" in refs:
            first = max(0, rt.prompt_len - 1 - PROMPT_EVENT_ROWS - pos) if rt.prompt_len else 0     # the event's rows
            has = np.nonzero((_row(refs["attn_all_src"])[first:n] >= 0).any(-1))[0] + first
            if has.size:
                lo = int(has[0])
                rt.live.rows.append((pos + lo, _attn_rows(refs, lo, int(has[-1]) + 1)))

    def _send_rows(self, rt) -> None:
        """Once the prefill is done, the prompt rows' attention (_prefill) as one prompt_attn event to the ``attn``
        subscribers that joined since it was last sent (as _send_prompt). Built from the kept records at each send, on
        ``pool`` where there is one (up to PROMPT_EVENT_ROWS rows: ~0.1 s), so it may follow the reply's first
        tokens."""
        live, hub = rt.live, self.hub
        if not live.rows_done or not live.rows or not hub.attn or hub.attn_serial <= live.rows_to:
            return
        after, to, kept, head = live.rows_to, hub.attn_serial, list(live.rows), dict(rid=rt.request_id,
                                                                                   client=rt.meta.get("client"))
        live.rows_to = to

        def send():
            try:
                at = kept[0][0]
                rows: list = [None] * (max(p + _row(r["attn_all_src"]).shape[0] for p, r in kept) - at)
                for p, r in kept:
                    for t in range(_row(r["attn_all_src"]).shape[0]):
                        rows[p - at + t] = _attn(r, t, heads=False, reads=self._reads(rt, r))
                hub.publish(dict(type="prompt_attn", **head, at=at, rows=rows), after=after, upto=to)
            except Exception:
                log.exception("metalscope: the live feed could not send %s's prompt rows", str(head["rid"])[:8])
        if self.pool is None:
            send()
        else:
            self.pool.submit(send)

    @staticmethod
    def _reads(rt, refs: dict) -> bool:
        """Whether a step's attention entropies are known to be the keys' renormalised ones (store.old_entropy: the
        model has no sinks, or the step recorded each layer's mass)."""
        return not store.old_entropy(rt.meta, bool(refs.get("attn_mass")))

    def _dist(self, rt, refs: dict, t: int) -> dict:
        """The next-token distribution (and lens readouts) at row ``t`` of a step; its attention's reads null where its
        entropies are not known to be the keys' renormalised ones (_reads)."""
        dist = dict(ids=_row(refs["logit_ids"])[t], logp=_row(refs["logit_logp"])[t],
                    entropy=float(_row(refs["logit_entropy"])[t]))
        if "start" in refs and self.hub.experts:  # MTP: the routing of the token fed here (MtpLive._routing)
            dist["routing"] = _routing(refs, t, rt.live.moe)
        if self.hub.writes:
            dist.update(_writes(refs, t))
        if self.hub.attn and refs.get("attn_src"):
            attn = _attn(refs, t, reads=self._reads(rt, refs))
            if attn is not None:
                dist["attn"] = attn
        def by_layer(kind: str) -> list:       # [(layer, value, j)], a record over several layers taken apart
            return [x for ls, v, j in refs.get(kind) or [] for x in
                    ([(ls, v, j)] if isinstance(ls, int) else [(l, a, j) for l, a in zip(ls, np.asarray(v))])]
        def read(kind: str) -> list:
            """[(layer, value, j)] of a lens record kind, shallow to deep, the layers that read row t: a row recorded
            empty (ids -1, before a prompt chunk's lens tail) is left out."""
            return [(layer, v, j) for layer, v, j in sorted(by_layer(kind), key=lambda r: r[0])
                    if np.asarray(v)[j][t, 0] >= 0]
        # Top-1 per read layer: the J-lens where it read, else the logit lens; with both, the logit lens's beside it.
        top1 = lambda kind: [(layer, int(np.asarray(v)[j][t, 0])) for layer, v, j in read(kind)]
        main = "jlens_ids" if refs.get("jlens_ids") else "lens_ids" if refs.get("lens_ids") else None
        if main:
            dist["lens"] = top1(main)
            dist["lens_by"] = "jlens" if main == "jlens_ids" else "logit"      # which lens read it (jlens off|on)
            if main == "jlens_ids" and refs.get("lens_ids"):
                dist["lens_logit"] = top1("lens_ids")
        def top10(prefix: str):
            logps = {layer: np.array(np.asarray(v)[j][t]) for layer, v, j in by_layer(f"{prefix}_logp")}
            return [(layer, np.array(np.asarray(v)[j][t]), logps.get(layer)) for layer, v, j in read(f"{prefix}_ids")]
        if self.hub.lens and main:   # lens10 is the same lens as ``lens``; lens10_logit the logit lens beside it
            p = main[:-4]
            if refs.get(f"{p}_logp"):
                dist["lens10"] = top10(p)
            if "lens_logit" in dist and refs.get("lens_logp"):
                dist["lens10_logit"] = top10("lens")
        return dist

    def _announce(self, rt, token: int, dist: dict, tracer, extra: Optional[dict] = None) -> None:
        tok = tracer.tokenizer if tracer is not None else None
        special = set(getattr(tok, "all_special_ids", []) or [])
        live = rt.live
        if not live.rows_done:          # the reply's first token: the prefill is done
            live.rows_done = True
            self._send_rows(rt)
        if token in special:
            live.announced.append(token)
            return
        ids, logp = dist["ids"], dist["logp"]
        hit = np.nonzero(ids == token)[0]
        p = float(math.exp(logp[hit[0]])) if hit.size else None
        decode = (lambda xs: tok.decode(xs)) if tok is not None else (lambda xs: "".join(f"<{x}>" for x in xs))
        word = _words(tracer, decode)
        alts = [[word(int(i)), round(float(math.exp(lp)), 4)]
                for i, lp in zip(ids, logp) if int(i) != token][:N_ALTS]
        lens = _top1_words(dist.get("lens"), word)
        lens_logit = _top1_words(dist.get("lens_logit"), word)
        text = token_text(decode, live.announced[-8:], token)
        i = len(live.announced)
        live.announced.append(token)
        top10 = {k: _lens10(dist[k], word) for k in LENS_FIELDS if dist.get(k)}     # each read layer's top 10 (lens=1)
        first, live.think_sent = not live.think_sent, True
        self._publish(rt, "token", i=i, id=token, text=text, kind=0 if template_text(text) else 4,
                      **({"think": live.think} if first else {}),
                      p=None if p is None else round(p, 4),
                      entropy=round(dist["entropy"], 4), alts=alts,
                      n_layers=tracer.n_layers if tracer is not None else None,
                      **({"lens": lens, "lens_by": dist["lens_by"]} if lens else {}), **top10,
                      **({"lens_logit": lens_logit} if lens_logit else {}),
                      **{k: dist[k] for k in WRITES_FIELDS + ATTN_FIELDS if k in dist}, **(extra or {}))

    def _publish(self, rt, kind: str, /, **payload: Any) -> None:     # positional: a token event has a `kind` too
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


def _saved_refs(records) -> dict:
    """A saved trace's records (``(key, rows)`` pairs, key ``<kind>/<layer>``) as one step's refs (add_ref's), a
    stacked kind's layers stacked in layer order."""
    refs: dict = {}
    stacked: dict = {}
    for key, a in records:
        kind, layer = key.rsplit("/", 1)
        if kind in STACKED_KINDS:
            stacked.setdefault(kind, {})[int(layer)] = a
        else:
            add_ref(refs, kind, int(layer), None, a[None], 0)
    for kind, by in stacked.items():
        layers = sorted(by)
        add_ref(refs, kind, -1, layers, np.stack([by.pop(l) for l in layers])[:, None], 0)
    return refs


def replay(trace, tracer, trace_id: str, experts: bool = False, lens: bool = False, writes: bool = False,
           attn: bool = False) -> list[dict]:
    """A saved reply (store.Trace with its read-outs and meta ``last_token``; the index's ``replay``) as the live
    stream sent it to a subscriber asking for ``experts``, ``lens``, ``writes`` and ``attn``: its start (and with
    ``attn`` its prompt), its tokens, its end, and ``capped`` where the trace stopped at its cap (the tokens kept
    announced, the end the whole reply's). Its rows go through LiveStreamer as the reply's steps did: with ``attn``,
    the prompt rows that hold attention as one prefill step (prompt_attn), then the prompt's last row, then one step a
    row (text the engine inserted, meta ``inserted``, one step, not announced), then the finish with the reply's tokens.
    No prefill events. An MTP reply replays as one step a row too: its rows hold the kept tokens' forwards (mtp.py),
    each read as MtpLive reads it. ``tracer``: a loaded copy of the model, for its tokenizer and depth (or
    models.saved_reader's, the same). Only the kinds the asks read (replay_kinds), each array read once and only its
    rows from the first one read kept. A trace missing its conversation's first tokens (meta ``tokens_cut``: a prompt
    prefix served from a cache) replays without its attention: its sources are the whole conversation's positions, the
    prompt it keeps starts later. One whose entropies are not the keys' (store.old_entropy) replays without its
    reads."""
    meta, n, P = trace.meta, len(trace.tokens), trace.prompt_len
    q0 = max(P - 1, trace.read_from, 0)             # the first row a decode step reads
    wanted = replay_kinds(experts, lens, writes, attn and not meta.get("tokens_cut"))
    got, b0 = {}, q0            # the first row read: the first prompt row with attention where asked (prompt_attn)
    if "attn_all_ent" in wanted and "attn_all_ent/-1" in trace.arrays:
        got["attn_all_ent/-1"] = ent = np.array(trace.arrays["attn_all_ent/-1"][:n])
        lo = max(trace.read_from, q0 - PROMPT_EVENT_ROWS)          # the prompt_attn event's rows at most
        has = np.flatnonzero(np.isfinite(ent[lo:q0]))
        b0 = lo + int(has[0]) if has.size else q0
    records = ((key, got[key][b0:] if key in got else np.array(trace.rows(key, b0, n)))     # a copy: a lazy array
               for key in list(trace.arrays) if key.rsplit("/", 1)[0] in wanted)                 # let go at once
    whole: dict = {"input_ids": (np.asarray(trace.tokens[b0:])[None], 0), **_saved_refs(records)}

    def rows(lo: int, hi: int) -> dict:
        """Rows lo..hi of the trace (of ``whole``, which starts at b0) as one step's refs, at its position."""
        out: dict = {"pos": lo}
        a, b = lo - b0, hi - b0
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
    if P:                                    # the thinking state; the prompt event only with attention to place on it
        streamer.on_prompt(rt, trace.tokens[:P], tracer, list(trace.token_text[:P]), attn="attn_src" in whole)
    inserted = {int(p): int(k) for p, k in meta.get("inserted") or ()}
    if b0 < q0:
        streamer.on_step(rt, rows(b0, q0), tracer)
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
    if store.old_entropy(meta):     # entropies not the keys' renormalised: no reads
        for e in hub.events:
            unread(e.get("attn"))
            for a in e.get("rows") or () if e.get("type") == "prompt_attn" else ():
                unread(a)
    return hub.events


def attn_range(path, lo: int, hi: int, heads_from: int = 0, heads: bool = True, reads: bool = True) -> dict:
    """Rows lo..hi-1 of a saved trace's attention (at most ATTN_RANGE_MAX of them; none past its last), each as a
    token's ``attn`` (_attn) or None where the row holds none: ``{at: lo, rows}``. Row q is position q's: it chose the
    token at q + 1. Read off its arrays.npz, the records kept inflated for the next range (store.read_rows), the heads'
    block (kept from row ``heads_from``: store.heads_from) only with ``heads``; the reads null unless ``reads``
    (store.old_entropy)."""
    kinds = ATTN_KINDS if heads else ATTN_KINDS - {store.HEADS}
    got = store.read_rows(path, lambda key: key.rsplit("/", 1)[0] in kinds, lo, min(hi, lo + ATTN_RANGE_MAX),
                          {store.HEADS: heads_from})
    refs = _saved_refs(got.items())
    n = min((a.shape[0] for a in got.values()), default=0) if "attn_src" in refs and "attn_all_src" in refs else 0
    return dict(at=lo, rows=[_attn(refs, t, reads=reads) for t in range(n)])


def _attn_rows(refs: dict, lo: int, hi: int) -> dict:
    """Rows lo..hi-1 of a step's attention records (``refs``, add_ref's), copied out as refs of their own (_attn)."""
    out: dict = {}
    for kind in (ATTN_KINDS - {"attn_hw"}) & refs.keys():       # prompt_attn sends no heads
        if kind in STACKED_KINDS:
            out[kind] = [(ls, np.array(np.asarray(v)[:, j:j + 1, lo:hi]), 0) for ls, v, j in refs[kind]]
        else:
            v, j = refs[kind]
            out[kind] = (np.array(np.asarray(v)[j:j + 1, lo:hi]), 0)
    return out


def head_sink(hm: np.ndarray) -> np.ndarray:
    """Each head's weight on its sink from its weight on its keys (attn_hmass), within 0..1 (its float16 can pass 1)."""
    return np.clip(1 - np.asarray(hm, np.float32), 0, 1)


def unread(a: Optional[dict]) -> Optional[dict]:
    """An ``attn`` field (_attn) with its reads null, in place: a trace whose entropies are not the keys'
    renormalised ones (store.old_entropy)."""
    if a:
        a.update(Lreads=[None] * len(a["Lreads"]), reads=None, spread=None)
    return a


def _attn(refs: dict, t: int, heads: bool = True, reads: bool = True) -> Optional[dict]:
    """The ``attn`` field: row ``t``'s attention (hosted/backend.py's attn_* records), None where the row holds none;
    its reads null unless ``reads`` (unread).
    Weights to 5 decimals, the reads to 1; sources -1 (past the row's cells) left out. With ``heads`` and the heads'
    block (attn_hw) whole on the row's sources: ``Hn`` the heads a layer and ``Hb`` a layer's base64 of its float16
    little-endian [Hn, k] (head-major; k its sources in ``L``, in ``L``'s order)."""
    src = _stacked(refs, "attn_src", t)                                             # [na, A]
    if not (src >= 0).any() or "attn_all_src" not in refs:
        return None
    w, ent = _stacked(refs, "attn_w", t).astype(np.float32), _stacked(refs, "attn_ent", t).astype(np.float64)
    # np.rint(x * 1e5) / 1e5 is round(x, 5): a float32 times 1e5 is exact in float64.
    pairs = lambda s, x: [[a, b] for a, b in zip(s.tolist(), (np.rint(x.astype(np.float64) * 1e5) / 1e5).tolist())
                          if a >= 0]
    exp1 = lambda h: round(math.exp(h), 1) if math.isfinite(h) else None
    out = dict(layers=sorted(l for ls, _, _ in refs["attn_src"] for l in ls),
               L=[pairs(s, x) for s, x in zip(src, w)], Lreads=[exp1(float(h)) for h in ent],
               top=pairs(_row(refs["attn_all_src"])[t], _row(refs["attn_all_w"])[t].astype(np.float32)),
               reads=exp1(float(np.mean(ent))), spread=exp1(float(_row(refs["attn_all_ent"])[t])))
    if refs.get("attn_mass"):           # where the heads have sinks: theirs, 1 - each layer row's weight on its keys
        mass = _stacked(refs, "attn_mass", t).astype(np.float64)
        if np.isfinite(mass).all():
            out["Lsink"] = [round(max(0.0, 1.0 - float(m)), 5) for m in mass]
    hw = _stacked(refs, "attn_hw", t) if heads and refs.get("attn_hw") else None                  # [na, heads, A]
    if hw is not None:
        blocks = [np.ascontiguousarray(x[:, s >= 0], "<f2") for s, x in zip(src, hw)]
        if all(np.isfinite(b).all() for b in blocks):
            out["Hn"], out["Hb"] = int(hw.shape[1]), [base64.b64encode(b.tobytes()).decode("ascii") for b in blocks]
            hm = _stacked(refs, "attn_hmass", t) if refs.get("attn_hmass") else None              # [na, heads]
            if hm is not None and hm.shape == hw.shape[:2] and np.isfinite(hm).all():   # each head's sink: 1 - its mass
                sink = head_sink(hm).astype("<f2")
                out["Hs"] = base64.b64encode(np.ascontiguousarray(sink).tobytes()).decode("ascii")
    return out if reads else unread(out)


ROLE_KINDS = {"system": 1, "user": 2, "tool": 3}
THINK_TEXTS = tuple(m for pair in config.THINK_MARKS for m in pair)
SPECIAL_TEXTS = ("<|im_start|>", "<|im_end|>", *THINK_TEXTS)


def template_text(text: str) -> bool:
    """Whether a token's text alone makes it the template's (kind 0): a chat special by its text (Mistral 5 Nano's
    control tokens, MISTRAL, among them). prompt_kinds reads
    the turns around it as well; a reply token is the template's by this alone (its token event's ``kind``)."""
    return text in SPECIAL_TEXTS or text in MISTRAL or text.startswith(("<|", "<｜"))


def counted(j: int, q: int, kind: int, template: bool = False, win: int = 0) -> bool:
    """Whether a recorded source j of the row at q counts as top counts it (docs/attention.md, What top counts): a
    position 0 to q, a template token (kind 0) only with ``template`` (top's `a`), fewer than ``win`` tokens back where
    ``win`` is set (top's `w`). A source not counted keeps its weight in the base: a share is the counted weight over
    rows × layers, all of the attention."""
    return 0 <= j <= q and (template or kind != 0) and (not win or q - j < win)


DS_ROLES = {"<｜System｜>": 1, "<｜User｜>": 2, "<｜Assistant｜>": 4}       # DeepSeek's headers, each one token
DS_TOOL = re.compile(r"<tool_result>.*?</tool_result>|<｜DSML｜ ?(?:tool_)?calls>.*?</｜DSML｜ ?(?:tool_)?calls>", re.S)
# Mistral 5 Nano's control tokens: the region each one starts (None: the region goes on, the mark itself template).
# After [/INST] and after a tool result, an earlier reply (the assistant's turn has no header of its own).
MISTRAL = {"[SYSTEM_PROMPT]": 1, "[AVAILABLE_TOOLS]": 1, "[MODEL_SETTINGS]": 0, "[INST]": 2, "[/INST]": 4,
           "[TOOL_CALLS]": 3, "[TOOL_RESULTS]": 3, "[/TOOL_RESULTS]": 4, "[/SYSTEM_PROMPT]": 0,
           "[/AVAILABLE_TOOLS]": 0, "[/MODEL_SETTINGS]": 0, "</s>": 0, "<s>": 0,
           "[ARGS]": None, "[IMG]": None, **{m: None for m in THINK_TEXTS if m.startswith("[")}}


def _mistral_kinds(texts: list[str], sp) -> list[int]:
    """prompt_kinds for Mistral 5 Nano's template: each control token (MISTRAL) sets the region until the next."""
    out, cur = [0] * len(texts), 0
    for i, s in enumerate(texts):
        if s in MISTRAL:
            cur = cur if MISTRAL[s] is None else MISTRAL[s]
        elif not sp(i):
            out[i] = cur
    return out


def _deepseek_kinds(texts: list[str], sp) -> list[int]:
    """prompt_kinds for DeepSeek's template (as ds4 renders it): a header sets the region until the next or
    <｜end▁of▁sentence｜>; a user turn's <tool_result> block and an assistant turn's DSML calls are tool."""
    out, cur, at, pos = [0] * len(texts), 0, [], 0
    for i, s in enumerate(texts):
        at.append(pos)
        pos += len(s)
        if s in DS_ROLES or s == "<｜end▁of▁sentence｜>":
            cur = DS_ROLES.get(s, 0)
        elif not sp(i):
            out[i] = cur
    for m in DS_TOOL.finditer("".join(texts)):
        own = 2 if m.group().startswith("<tool_result>") else 4      # the system text's own examples stay system
        for i in range(bisect.bisect_right(at, m.start()) - 1, bisect.bisect_left(at, m.end())):
            if out[i] == own:
                out[i] = 3
    return out


def token_kinds(texts: list[str], ids: list[int], P: int, special: set) -> list[int]:
    """Every position's kind as top has it, from a trace's tokens (P of them the prompt's): the prompt's by
    prompt_kinds, a reply token's 0 where it is a special (``special``: the tokenizer's, which the feed never sends;
    top counts that gap as the template's) or template_text, else 4. The scripts pass no tokenizer (``set()``): every
    served model's specials read as the template's by their text alone (Qwen's <|...|>, DeepSeek's <｜...｜>)."""
    return prompt_kinds(texts[:P], ids[:P], special) + \
        [0 if i in special or template_text(t) else 4 for t, i in zip(texts[P:], ids[P:])]


def prompt_kinds(texts: list[str], ids: list[int], special: set) -> list[int]:
    """Each prompt token's region: 0 template or special, 1 system (tools included), 2 user, 3 tool (an assistant
    turn's <tool_call> block, a tool result), 4 an earlier reply (an assistant turn's text and thinking, a call or
    not). Read from the Qwen chat template's headers (``<|im_start|>role``; a user turn opening with <tool_response>
    is a tool result); between turns, and an empty think block with its newlines, are template. DeepSeek's template:
    _deepseek_kinds; Mistral 5 Nano's: _mistral_kinds. Another template's tokens are all 1 but the special ones."""
    n = len(texts)
    sp = lambda i: ids[i] in special or template_text(texts[i])
    if "<|im_start|>" not in texts and any(s in DS_ROLES for s in texts):
        return _deepseek_kinds(texts, sp)
    if "<|im_start|>" not in texts and "[INST]" in texts:
        return _mistral_kinds(texts, sp)
    if "<|im_start|>" not in texts:
        return [0 if sp(i) else 1 for i in range(n)]
    out, cur, i, call = [0] * n, 0, 0, False
    while i < n:
        if texts[i] == "<|im_start|>":
            role = texts[i + 1].strip() if i + 1 < n else ""
            cur, call = 4 if role == "assistant" else ROLE_KINDS.get(role, 0), False
            if role == "user" and "<tool_response>" in "".join(texts[i + 1:i + 6]):
                cur = 3
            i += 2
            if i < n and texts[i] == "\n":        # the header's newline is template too
                i += 1
            continue
        if texts[i] == "<|im_end|>":
            cur = 0
        elif texts[i] == "<tool_call>" and cur == 4:      # an assistant turn's call: tool until its </tool_call>
            cur, call = 3, True
        elif texts[i] == "<think>":
            j = next((j for j in range(i + 1, n) if texts[j] == "</think>"), n)
            if j < n and not "".join(texts[i + 1:j]).strip():
                i = j + 1
                while i < n and not texts[i].strip():
                    i += 1
                continue
        out[i] = 0 if sp(i) else cur
        if call and texts[i] == "</tool_call>":
            cur, call = 4, False
        i += 1
    return out


def _words(tracer, decode):
    """One token id's own text, decoded once a tracer (kept on it): a token's event names ~200 ids with the lens top
    10s, most of them seen before, and decoding them was half the event's time on the scheduler's thread."""
    try:
        kept = tracer.__dict__.setdefault("_words", {})
    except AttributeError:
        kept = {}

    def word(i: int) -> str:
        text = kept.get(i)
        if text is None:
            text = kept[i] = decode([i])
        return text
    return word


def _top1_words(top1s, word):
    """[(layer, id)] shallow to deep -> [[layer, id, text]]: each read layer's top word (``word``: _words)."""
    return [[layer, i, word(i)] for layer, i in top1s] if top1s else None


def _lens10(rows, word) -> dict:
    """The ``lens10`` field: [(layer, top-k ids, log-probs)] shallow to deep, each distinct
    word sent once per event, in the order first met (``word``: _words)."""
    if not rows:
        return dict(l=[], k=0, i=[], w=[], c=[], p=[])
    flat = np.concatenate([np.asarray(row).ravel() for _, row, _ in rows])
    lp, at = np.full(flat.shape, np.nan), 0
    for _, row, logp in rows:
        if logp is not None:
            n = min(len(row), len(logp))
            lp[at:at + n] = logp[:n]
        at += len(row)
    ids, first, cells = np.unique(flat, return_index=True, return_inverse=True)
    order = np.argsort(first)
    rank = np.empty_like(order)
    rank[order] = np.arange(len(order))
    ids = ids[order].tolist()
    ps = np.where(np.isfinite(lp), np.clip(np.rint(-lp * LENS_P_SCALE), 0, 254), 255).astype(int)
    return dict(l=[int(layer) for layer, _, _ in rows], k=int(len(rows[0][1])), i=ids,
                w=[word(i) if i >= 0 else "" for i in ids], c=rank[cells.ravel()].tolist(), p=ps.tolist())
