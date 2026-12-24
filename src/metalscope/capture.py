"""Capture sessions: what to record, and how records travel off the GPU.

Hooks compute small lazy reductions and append them to the session's pending
list. The caller evaluates them together with the step's own outputs
(``session.pending_arrays()`` goes into the same ``mx.async_eval`` as the next
token), so tracing adds GPU work but no extra CPU/GPU synchronisation. A
forward too long to defer (more than BATCH_MAX_TOKENS tokens: a prompt chunk,
a long verify window) evaluates each layer's records as it goes (``_settle``):
left lazy, they would hold each layer's tensors until the forward's end. Host transfer happens later:
in the server once the next step is submitted (live.TraceManager._host),
offline in ``drain()``.

Decode is bound by kernel launches, not FLOPs, so for short steps (decode)
hooks only stash each layer's tensor; ``pending_arrays()`` then runs every
reduction once over all layers stacked, a handful of kernels instead of a
dozen per layer. Long steps (prefill chunks) reduce per layer as they go,
since stacking them would cost a lot of memory for little gain.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Optional

import mlx.core as mx
import numpy as np

from .config import CaptureConfig
from .hooks import add_hook
from .livestream import HALF_KINDS


STACKED = -2  # Record.layer for a value stacked over ``Record.layers``
BATCH_MAX_TOKENS = 16
# Vocab-sized reductions run in token chunks: a 2k-token prefill over a 248k
# vocabulary would otherwise create several 2 GB float32 temporaries.
LOGIT_CHUNK_TOKENS = 256
# Lens reads (every read layer, both lenses) go through the LM head together, up to this many rows (layers x batch x
# tokens) at a time: decode reads the ~0.7 GB head once per token instead of once per layer (8 ms vs 51 ms per token for
# both lenses on Flash Next, M5 Max, in isolation). A step with this many rows or more reads one layer per call.
LENS_BATCH_ROWS = 64

# A vocabulary-wide top-k (argpartition over ~250k) dominated a lens read: ~0.13 ms per row on Flash Next, so a depth-4
# MTP verify window's 180 reads took 24 ms against 6 ms for a plain step's 36 (the head alone, in isolation).
# _topk_ids finds the same k from the TOPK_BLOCK-wide blocks with the largest maxima: 9 ms for those 180 rows.
# docs/measurements.md's bench table has what tracing costs a served model.
TOPK_BLOCK = 512
# The layers' mean attention row keeps its heaviest this many sources (``attn_all_*``; llama-server and ds4 keep 40).
ATTN_ALL = 100
# A traced request's prefill scores the attention of every prompt row it reads where the adapter has a scorer for prompt
# rows (adapters.qsa_rows on oMLX's QSA models: ~19-37 ms per 1,000 rows at 8k-100k keys, its own window). Elsewhere the
# general path scores only the last this many rows it reads (CaptureSession.attn_rows), PROMPT_WINDOW rows at a time,
# each window evaluated in turn: it costs ~0.6-1.25 s per 1,000 rows on Qwen4 35B A3B at 8k-100k keys (2-4x the
# prefill's own reading), so a whole long prompt would add minutes.
PROMPT_ATTN_MAX = 2000
PROMPT_WINDOW = 16
# A step's attention scores (layers x heads x rows x keys) up to this many go through one softmax together (decode is
# bound by kernel launches); more, each layer's is reduced to its head-mean row and entropy before they are stacked.
# A dense model at 100k keys (16 layers, 24 heads on 4 KV heads of 256, a 4-row window): the step's attention peaked
# at 3.4 GB with one softmax for all and float32 keys (MLX's matmul), 1.7 GB layer by layer from the keys as held
# (adapters.generic._key_scores); either change alone ~3.3-3.6 GB.
ATTN_STACK_MAX = 1 << 22
# Attention rows over n keys are laid out key_width(n) wide, the keys past n masked. MLX's pool reuses a freed buffer
# only for a request no larger (and at most two pages smaller), and oMLX never trims it: a decode step's keys grow by
# one to R a step, so buffers sized to the keys were never reused (Qwen3.8 27B at 132k keys grew 49 GB over a 315-token
# reply). Each change of width strands one step's buffers, so a wider step strands fewer, and a step reads the masked
# keys too: the width goes up in steps of an eighth to a quarter of the keys (at most 25% more to read: 4,096 under
# 1,000 keys made a traced read several times slower), 64 at least and KEY_BUCKET at most (16 layers at 32,769 keys,
# the worst case: 4,096 adds 2-4% to the step's time, 16,384 about 10%).
KEY_BUCKET = 4096


def key_width(n: int) -> int:
    """The width attention scores over n keys are laid out at: every scorer's, and the mean row's."""
    step = min(KEY_BUCKET, 1 << max(6, n.bit_length() - 3))
    return -(-n // step) * step


def _topk_ids(z: mx.array, k: int) -> mx.array:
    """The ids of the k largest entries of z's last axis (unordered; ties may pick a different equal entry than a
    plain argpartition). The k largest lie in the k blocks with the largest maxima, so only those are searched."""
    V = z.shape[-1]
    if V < 8 * TOPK_BLOCK or k * TOPK_BLOCK >= V:
        return mx.argpartition(-z, kth=k - 1, axis=-1)[..., :k]
    lead = z.shape[:-1]
    flat = z.reshape(-1, V)
    pad = (-V) % TOPK_BLOCK
    if pad:
        flat = mx.pad(flat, [(0, 0), (0, pad)], constant_values=-mx.inf)
    blocks = flat.reshape(flat.shape[0], -1, TOPK_BLOCK)
    best = mx.argpartition(-blocks.max(axis=-1), kth=k - 1, axis=-1)[..., :k]                     # [R, k] blocks
    cand = mx.take_along_axis(blocks, best[..., None], axis=1).reshape(flat.shape[0], k * TOPK_BLOCK)
    j = mx.argpartition(-cand, kth=k - 1, axis=-1)[..., :k]
    ids = mx.take_along_axis(best, j // TOPK_BLOCK, axis=-1) * TOPK_BLOCK + j % TOPK_BLOCK
    return ids.reshape(*lead, k)


def _largest(z: mx.array, k: int) -> tuple[mx.array, mx.array]:
    """The k largest entries of z's last axis, largest first: (their indices int32, their values)."""
    ids = _topk_ids(z, k)
    top = mx.take_along_axis(z, ids, axis=-1)
    order = mx.argsort(-top, axis=-1)
    return mx.take_along_axis(ids, order, axis=-1).astype(mx.int32), mx.take_along_axis(top, order, axis=-1)


def _heaviest(W: mx.array, k: int) -> tuple[mx.array, mx.array]:
    """The k heaviest entries of W's last axis, heaviest first: (their indices, -1 where the weight is 0 or there are
    fewer than k; their weights, 0 there)."""
    n = min(k, W.shape[-1])
    ids, w = _largest(W, n)
    if n < k:
        pad = [(0, 0)] * (W.ndim - 1) + [(0, k - n)]
        ids, w = mx.pad(ids, pad, constant_values=-1), mx.pad(w, pad)
    return mx.where(w > 0, ids, -1), w


def _softmax_stats(Z: mx.array, A: int, heads: bool = False, n: Optional[int] = None) -> tuple:
    """The softmax over Z's last axis (an attention layer's scores [.., heads, R, n]) averaged over its heads, the
    heads' mean entropy in nats, and the head mean's A heaviest entries (_heaviest): (W [.., R, n], ent [.., R], src
    [.., R, A] indices into n, w [.., R, A], hw); with ``heads`` hw [.., R, heads, A] is each head's weight on those A
    (0 past them), whose mean over the heads is w; else None. ``n``: Z's first n keys are real, the rest masked
    (key_width); the entropy sums those n alone, as a float32 sum over more zeros may round differently."""
    logp = Z - mx.logsumexp(Z, axis=-1, keepdims=True)
    P = mx.exp(logp)
    W = P.mean(-3)
    src, w = _heaviest(W, A)
    hw = None
    if heads:
        at = mx.broadcast_to(mx.expand_dims(mx.maximum(src, 0), -3), (*P.shape[:-1], A))
        hw = mx.moveaxis(mx.where(mx.expand_dims(src, -3) >= 0, mx.take_along_axis(P, at, axis=-1), 0), -3, -2)
    return W, -mx.where(P > 0, P * logp, 0)[..., :n].sum(-1).mean(-2), src, w, hw


def _entropy(M: mx.array, n: Optional[int] = None) -> mx.array:
    """The entropy (nats) of the rows M [.., width] over their first ``n`` entries (_softmax_stats' ``n``)."""
    return -mx.where(M > 0, M * mx.log(M), 0)[..., :n].sum(-1)


def _slots(pos: list, width: int) -> tuple:
    """Layers' key positions, each [R, n], as [g, 1, R, width], and n: a scorer's slots past its positions' n pad its
    scores (-inf there, weighing 0; Muse Glimmer's ring while it fills), position 0 here."""
    P = mx.stack(pos)[:, None]
    n = P.shape[-1]
    return (mx.pad(P, [(0, 0)] * 3 + [(0, width - n)]) if n < width else P), n


def _stacked(xs: list, missing: Optional[mx.array] = None) -> Optional[mx.array]:
    """``xs`` stacked, each None among them as zeros shaped like ``missing``; None when every one is None, or when one
    is and no ``missing`` is given."""
    if all(x is None for x in xs) or (missing is None and any(x is None for x in xs)):
        return None
    zero = mx.zeros_like(missing) if any(x is None for x in xs) else None
    return mx.stack([zero if x is None else x for x in xs])


def _befores(S: mx.array, xs: list, befores: list, missing: Optional[mx.array] = None) -> Optional[mx.array]:
    """``_stacked(befores, missing)``: what each layer read, for the layers' outputs ``xs`` stacked in S. Where each
    read the output before it (the same array: every layer recorded, nothing added between), S's own rows, copied once
    instead of a copy a layer."""
    if len(xs) > 1 and befores[0] is not None and all(b is x for b, x in zip(befores[1:], xs)):
        return mx.concatenate([befores[0][None], S[:-1]])
    return _stacked(befores, missing)


# The attention records (CaptureSession._attn_records) in their order, and the axis of each that holds the rows: the
# layers' [na, B, T, ..] three, the mean row's [B, T, ..] three, then with the config's ``attn_heads`` the heads' block
# [na, B, T, heads, A].
ATTN_RECS = ("attn_src", "attn_w", "attn_ent", "attn_all_src", "attn_all_w", "attn_all_ent", "attn_hw")
ROWS_AXIS = (2, 2, 2, 1, 1, 1, 2)


def pad_rows(recs: list, T: int) -> list:
    """The attention records (CaptureSession._attn_records) with rows before theirs, -1 / NaN, up to T rows."""
    out = []
    for n, x in enumerate(recs):
        axis = ROWS_AXIS[n]
        lead = T - x.shape[axis]
        if lead:        # rows not scored
            shape = list(x.shape)
            shape[axis] = lead
            x = mx.concatenate([mx.full(shape, -1 if x.dtype == mx.int32 else mx.nan, x.dtype), x], axis=axis)
        out.append(x)
    return out


@dataclass
class Record:
    kind: str          # "resid_norm", "router_ids", ...
    layer: int         # -1 for model-level records (logits), STACKED for [L, ...] values
    step: int
    value: Any         # mx.array until drained, np.ndarray after
    # Who each batch row of ``value`` belongs to (request ids); None = unowned.
    owners: Optional[list] = None
    layers: Optional[list[int]] = None

    def expand(self) -> list["Record"]:
        """Split a stacked record into one record per layer (host values)."""
        if self.layer != STACKED:
            return [self]
        return [Record(self.kind, layer, self.step, self.value[n], self.owners)
                for n, layer in enumerate(self.layers)]


class CaptureSession:
    """Owns installed hooks and the records they produce."""

    def __init__(self, config: CaptureConfig):
        self.config = config
        self.enabled = True
        self.step = 0
        self._pending: list[Record] = []
        self._settled = 0        # the pending records already evaluated (_settle)
        self.records: list[Record] = []
        self._removers: list[Callable[[], None]] = []
        # Set by the adapter: residual -> logits, as the model's head reads it.
        self.readout: Optional[Callable[[mx.array], mx.array]] = None
        # Batch-row selection. None records every row; a list records only
        # those rows (an empty list records nothing). ``owners`` labels them.
        self.n_layers: Optional[int] = None  # set by the adapter
        self.rows: Optional[list[int]] = None
        self.owners: Optional[list] = None
        self._row_index: Optional[mx.array] = None
        self._identity = False   # rows are 0..n-1 in order: a batch of n rows is kept whole (select)
        # Hyper-connection models: streams [.., hc*D] -> residual [.., D].
        self.streams_to_resid: Optional[Callable[[mx.array], mx.array]] = None
        self.hc_count: int = 1
        # Per-step stash for batched reductions: kind -> {layer: (tensor, its extra or None)} (_defer).
        self._stash: dict[str, dict[int, tuple[mx.array, Optional[mx.array]]]] = {}
        # An adapter's state from one hook to the next within a forward (qwen4_exp: the last layer's streams; inkling2:
        # what its read shares need), handed to the ``on_flush`` functions and emptied with the stash, so nothing of a
        # forward outlives its step even when the forward stops part way.
        self.carry: dict = {}
        self._flushers: list[Callable[[dict], None]] = []
        # MoE routing rule (routing.py), set by the adapter; None = no router to read.
        self.routing = None
        self._router_tokens: Optional[mx.array] = None
        # Told when one of this session's hooks raises (the tracer sets it: TraceManager.capture_failed).
        self.on_error: Optional[Callable[[BaseException], None]] = None
        # Attention (record_attention): the layers the adapter reads it at, how it hooks them and their removals while
        # hooked (attention_reader), and this step's scores by layer.
        self.attn_layers: list[int] = []
        self._attn_install: Optional[Callable[[list], None]] = None
        self._attn_hooks: list[Callable[[], None]] = []
        self._attn: dict[int, tuple[Callable[..., tuple], int, int]] = {}
        self.attn_heads: Optional[int] = None     # the attention layers' query heads (attention_reader); None: unknown
        self.attn_mean: Optional[list[int]] = None  # the layers the mean row averages (attention_reader); None: all
        # A prefill forward of one traced request (set_rows): its first position whose attention row is scored.
        self.prompt_from: Optional[int] = None
        # A decode forward of more than BATCH_MAX_TOKENS rows, an MTP verify window (tracer.before): its first row that
        # chooses a reply token, 0 when all do; None: any other forward, a prompt chunk if it is as long.
        self.reply_row: Optional[int] = None
        self.batch: Optional[int] = None    # the rows of the batch ``rows`` index (set_rows); None: not known
        # A forward whose rows are not the batch's (tracer.before): nothing of it is recorded.
        self.skip = False
        # A forward of more tokens than this reads no output logits and no lens (set_rows, reads_head; None: every
        # forward does): a prompt chunk's are not kept (TraceManager.close_step), and reading the logits runs the head
        # over every row of the chunk (Qwen4 35B, an 8,192-token chunk: ~10 GB and 0.5 s).
        self.head_max: Optional[int] = None

    @property
    def active(self) -> bool:
        """Hooks check this first; False makes them return immediately."""
        return self.enabled and not self.skip and (self.rows is None or len(self.rows) > 0)

    def reads_head(self, T: int) -> bool:
        """Whether a forward of T tokens reads its output logits and lenses (``head_max``)."""
        return self.head_max is None or T <= self.head_max

    def set_rows(self, rows: Optional[list[int]], owners: Optional[list] = None, prompt_len: int = 0,
                 head_max: Optional[int] = None, batch: Optional[int] = None) -> None:
        """Before a forward (or after one, with none): the rows it records, of ``batch``; ``prompt_len``, a prefill
        forward's of one request with a prompt that long: the attention of the prompt rows it reads is scored
        (``prompt_from``, attn_rows). What a forward that raised kept (for its attention: the queries, the engine's
        selections noted for them, the closures over the cache's keys, record_attention; what its adapter's hooks
        carried to the step's end) is let go here, not pinned until the next step's end, and the records its layers
        emitted or stashed, not filed with the next forward. A forward that ran whole ended its step, and emptied the
        carry, inside the model's call."""
        self._attn = {}
        self._pending, self._settled, self._stash = [], 0, {}
        self.carry = {}
        self.rows, self.owners = rows, owners
        self.head_max, self.batch = head_max, batch
        self.reply_row, self.skip = None, False
        self.prompt_from = max(0, prompt_len - PROMPT_ATTN_MAX) if prompt_len else None
        self._row_index = None if rows is None else mx.array(rows, dtype=mx.int32)
        self._identity = rows is not None and rows == list(range(len(rows)))

    def select(self, x: mx.array) -> mx.array:
        """Keep only the selected batch rows (axis 0) before any reduction."""
        if self._row_index is None or (self._identity and len(self.rows) == x.shape[0]):
            return x
        return mx.take(x, self._row_index, axis=0)

    # -- hook management -------------------------------------------------
    def hook(self, module, fn) -> None:
        self._removers.append(add_hook(module, fn, self._hook_failed))

    def on_close(self, fn: Callable[[], None]) -> None:
        """Run ``fn`` when the session closes, with the hook removals (an adapter's other change put back)."""
        self._removers.append(fn)

    def _hook_failed(self, exc: BaseException) -> None:
        if self.on_error is not None:
            self.on_error(exc)

    def close(self) -> None:
        for remove in self._removers:
            remove()
        self._removers.clear()
        self._attn_install = None
        self.sync_attn()

    def attention_reader(self, layers: list[int], install: Callable[[list], None], heads: set,
                         mean: Optional[list[int]] = None) -> None:
        """The adapter reads attention at ``layers``, ``heads`` their numbers of query heads (not one number, or one not
        known (None): no heads' block); ``install(removers)`` hooks them, appending each hook's removal. They are
        hooked only while the config records attention (sync_attn): with it off nothing runs. ``mean``: the layers
        the mean row (``attn_all_*``) averages, where not all (Muse Glimmer's full layers, as llama.cpp's)."""
        self.attn_layers, self._attn_install = list(layers), install
        self.attn_heads = next(iter(heads)) if len(heads) == 1 else None
        self.attn_mean = None if mean is None else list(mean)
        self.sync_attn()

    def sync_attn(self) -> None:
        """Hook the attention layers when the config records attention (``attn``), unhook them when it does not; after
        the config changed (ModelTracer.use_attn)."""
        if self.config.attn > 0 and self._attn_install is not None:
            if not self._attn_hooks:
                self._attn_install(self._attn_hooks)
        else:
            while self._attn_hooks:
                self._attn_hooks.pop()()

    def wants_layer(self, i: int) -> bool:
        return self.config.layers is None or i in self.config.layers

    # -- recording -------------------------------------------------------
    def emit(self, kind: str, layer: int, value: mx.array) -> None:
        self._pending.append(Record(kind, layer, self.step, value))

    def emit_stacked(self, kind: str, layers: list[int], value: mx.array) -> None:
        self._pending.append(Record(kind, STACKED, self.step, value, layers=list(layers)))

    def _defer(self, kind: str, layer: int, x: mx.array, extra: Optional[mx.array] = None) -> bool:
        """Keep ``x``, with ``extra`` (what its reduction reads beside it, or None), for the step's end, where the
        layers' records of a kind are stacked and reduced together (``_flush``); False when ``x`` has too many tokens
        to stack: the caller reduces it now."""
        if x.shape[1] > BATCH_MAX_TOKENS:
            return False
        self._stash.setdefault(kind, {})[layer] = (x, extra)
        return True

    def _settle(self) -> None:
        """Evaluate the records emitted since the last call, after a layer's reductions of a forward of many tokens (a
        prompt chunk, reduced layer by layer: _defer). Left lazy, they hold each layer's tensors until the forward's end
        (Qwen4 35B, 8,192-token chunks: ~9 GB)."""
        # Marked settled first: records whose evaluation raised are not evaluated again at every later layer.
        fresh, self._settled = self._pending[self._settled:], len(self._pending)
        mx.eval([r.value for r in fresh])

    def record_residual(self, layer: int, h: mx.array, state: Optional[mx.array] = None) -> None:
        """h: [batch, tokens, hidden] residual as the next block would read it. ``state`` [batch, tokens, W]: what a
        J-lens W wide reads at this layer instead (Inkling 2's state at a visit; its width differs by layer)."""
        if not self._defer("resid", layer, h, state):
            self._resid_reductions([layer], h[None], states=[state])
            self._settle()

    def record_steered(self, layer: int, x: mx.array) -> None:
        """x: [batch, tokens, W], what a steer adds to at this layer where that is not the residual recorded (Inkling
        2's running sum): its norm, ``steer_norm``, the dose unit (steer.norm_table)."""
        if self.config.residual_norm and not self._defer("steer", layer, x):
            self._steer_reductions([layer], x[None])
            self._settle()

    def _steer_reductions(self, layers: list[int], X: mx.array) -> None:
        self.emit_stacked("steer_norm", layers, mx.linalg.norm(X.astype(mx.float32), axis=-1))

    def record_streams(self, layer: int, streams: mx.array, before: Optional[mx.array] = None) -> None:
        """Hyper-connection residual streams [batch, tokens, hc * hidden]; ``before``, the streams the layer read (the
        same shape and rows): what the layer wrote into each stream is recorded too (``resid_write_norm``)."""
        if not self._defer("streams", layer, streams, before):
            self._stream_reductions([layer], streams[None], None if before is None else before[None])
            self._settle()

    def record_write(self, layer: int, out: mx.array, before: Optional[mx.array] = None) -> None:
        """A residual that is one stream [batch, tokens, hidden] (a conventional decoder's; Inkling 2's running sum):
        the layer's output less its input ``before`` (None: the layer starts the residual afresh, so its whole output
        is its write), ``resid_write_norm`` with one stream."""
        if not self._defer("wrote", layer, out, before):
            self._write_reductions([layer], out[None], None if before is None else before[None])
            self._settle()

    def on_flush(self, fn: Callable[[dict], None]) -> None:
        """Run ``fn(carry)`` as each step's records are gathered, with what the adapter's hooks kept in ``carry`` that
        step: an adapter's own reductions over the whole step (Inkling 2's read shares)."""
        self._flushers.append(fn)

    def record_router(self, layer: int, logits: mx.array, tokens: Optional[mx.array] = None) -> None:
        """Router logits [batch, tokens, n_experts]; ``tokens`` [batch, tokens]
        the step's token ids, for rules that route some layers by token id."""
        if not self._defer("router", layer, logits):
            self._router_reductions([layer], logits[None], tokens)
            self._settle()
        elif tokens is not None:
            self._router_tokens = tokens

    def record_route(self, layer: int, ids: mx.array, weights: mx.array) -> None:
        """The experts the model's own router picked [batch, tokens, k] and the weights it mixes them with, recorded as
        they are (an adapter that reads the engine's selection rather than recomputing it: Mistral 5)."""
        if not self._defer("route", layer, ids, weights):
            self._route_reductions([layer], ids[None], weights[None])
            self._settle()

    def _route_reductions(self, layers: list[int], ids: mx.array, w: mx.array) -> None:
        self.emit_stacked("router_ids", layers, ids.astype(mx.int32))
        self.emit_stacked("router_probs", layers, w.astype(mx.float32))

    def _stream_reductions(self, layers: list[int], S: mx.array, before: Optional[mx.array] = None) -> None:
        L, B, T, width = S.shape
        per_stream = S.reshape(L, B, T, self.hc_count, -1).astype(mx.float32)
        self.emit_stacked("hc_stream_norm", layers, mx.linalg.norm(per_stream, axis=-1))
        if before is not None:
            self._write_reductions(layers, S, before)
        H = self.streams_to_resid(S.reshape(L * B, T, width))
        # A lens fitted on the streams (J: hidden x hc*hidden) reads S, not H.
        self._resid_reductions(layers, H.reshape(L, B, T, -1), S)

    def _write_reductions(self, layers: list[int], S: mx.array, before: Optional[mx.array]) -> None:
        """Each layer's output streams [L, B, T, hc * hidden] less its input's (None: none), a norm per stream."""
        L, B, T, _ = S.shape
        wrote = (S if before is None else S - before).reshape(L, B, T, self.hc_count, -1).astype(mx.float32)
        self.emit_stacked("resid_write_norm", layers, mx.linalg.norm(wrote, axis=-1))

    def _resid_reductions(self, layers: list[int], H: mx.array, S: Optional[mx.array] = None,
                          states: Optional[list] = None) -> None:
        """H: residual the head reads [L, B, T, D]; S: hyper-connection streams if any; ``states``: each layer's
        state [B, T, W] or None (``record_residual``). J-lens matrices apply to whichever matches their input width, a
        layer's state before the residual (an Inkling 2 visit whose state is one sum is as wide as its residual)."""
        cfg = self.config

        def source(n: int, width: int) -> Optional[mx.array]:
            if states is not None and states[n] is not None and states[n].shape[-1] == width:
                return states[n]
            if H.shape[-1] == width:
                return H[n]
            if S is not None and S.shape[-1] == width:
                return S[n]
            return None
        H32 = H.astype(mx.float32)
        if cfg.residual_norm:
            self.emit_stacked("resid_norm", layers, mx.linalg.norm(H32, axis=-1))
        reads = []   # the lens reads of every layer here, read out together (_lens_reads)
        T = H.shape[-2]
        tail = cfg.lens_tail if cfg.lens_tail and T > cfg.lens_tail else 0
        if self.reply_row is not None:      # a long verify window: every row that chooses a reply token
            tail = T - self.reply_row if self.reply_row else 0
        lead = T - tail if tail else 0
        # Lens rules from this step's cfg, never self.config: jlens use swaps the config whole between forwards
        # (ModelTracer.refresh_lens), and a step under way finishes on the lens it started with. A prompt chunk's lens
        # rows are not kept (close_step): not read either (reads_head).
        read = self.readout is not None and self.reads_head(T)
        jlens = cfg.jlens if cfg.jlens and cfg.jlens_topk and read else None
        lens = cfg.logit_lens_topk and read
        for n, layer in enumerate(layers):
            J = jlens.get(layer) if jlens and (cfg.jlens_layers is None or layer in cfg.jlens_layers) else None
            if J is not None:
                X = source(n, J.shape[-1])
                if X is not None:
                    X = X[..., T - tail:, :] if tail else X
                    reads.append(("jlens", layer, cfg.jlens_topk, (X.astype(J.dtype) @ J.T).astype(H.dtype), lead))
            if lens and cfg.reads_lens(layer):
                reads.append(("lens", layer, cfg.logit_lens_topk, H[n][..., T - tail:, :] if tail else H[n], lead))
        self._lens_reads(reads)

    def _lens_reads(self, reads: list) -> None:
        """Each (prefix, layer, k, x [B, T, D], lead) through the readout and its top k emitted (no entropy), as
        ``_emit_topk`` does; up to ``LENS_BATCH_ROWS`` rows share one readout call (the LM head's weights read once for
        them all), and each lens's reads of a call are one record stacked over their layers. ``lead``: x is only the
        step's last rows, and that many rows before them are recorded empty (``_pad_lead``). The reads of one call
        share x's shape and lead (``_resid_reductions``)."""
        if not reads:
            return
        # Keep the readout's own LM-head call out of the "logits" records.
        self.enabled = False
        try:
            B, T = reads[0][3].shape[0], reads[0][3].shape[-2]
            per = max(1, LENS_BATCH_ROWS // max(1, B * T))
            for i in range(0, len(reads), per):
                chunk = reads[i:i + per]
                if len(chunk) == 1 and not chunk[0][4] and T > LOGIT_CHUNK_TOKENS:
                    prefix, layer, k, x, _ = chunk[0]
                    self._emit_topk(prefix, layer, self.readout(x), k, entropy=False)
                    continue
                x = chunk[0][3] if len(chunk) == 1 else mx.concatenate([r[3] for r in chunk], axis=0)
                ids, top, _ = self._topk_stats(self.readout(x), max(r[2] for r in chunk), entropy=False)
                ids, top = (v.reshape(len(chunk), B, *v.shape[1:]) for v in (ids, top))
                lenses: dict = {}       # each lens's reads of the call, by their place in it
                for j, (prefix, _, k, _, lead) in enumerate(chunk):
                    lenses.setdefault((prefix, k, lead), []).append(j)
                for (prefix, k, lead), at in lenses.items():
                    rows = mx.array(at)
                    for kind, v in self._pad_lead(ids[rows][..., :k], top[rows][..., :k], lead).items():
                        self.emit_stacked(f"{prefix}_{kind}", [chunk[j][1] for j in at], v)
        finally:
            self.enabled = True

    @staticmethod
    def _pad_lead(ids: mx.array, top: mx.array, lead: int) -> dict:
        """A read of a step's last rows, with the ``lead`` rows before them recorded empty (ids -1, log-p -inf, as a
        position with no record), so the record keeps one row per position."""
        if not lead:
            return dict(ids=ids, logp=top)
        lead_shape, k = ids.shape[:-2], ids.shape[-1]
        return dict(ids=mx.concatenate([mx.full((*lead_shape, lead, k), -1, ids.dtype), ids], axis=-2),
                    logp=mx.concatenate([mx.full((*lead_shape, lead, k), -mx.inf, top.dtype), top], axis=-2))

    def _router_reductions(self, layers: list[int], G: mx.array, tokens: Optional[mx.array] = None) -> None:
        """G: router logits [L, B, T, E] -> the experts the model picks and the
        weights it mixes them with (``router_probs``), by its own rule."""
        if tokens is None:
            tokens, self._router_tokens = self._router_tokens, None
        ids, w = self.routing.select(G, layers, tokens)
        self.emit_stacked("router_ids", layers, ids)
        self.emit_stacked("router_probs", layers, w)

    def attn_rows(self, S: int, T: int, every: bool = False) -> Optional[int]:
        """The first of an attention call's T rows (the last T of its S keys, positions S - T on) whose attention is
        kept for the step's end (record_attention), or None: a short step's every row (scored if it reads its logits);
        a prefill forward's (``prompt_from``, set_rows) every row it reads where the adapter scores prompt rows
        (``every``), else those from ``prompt_from`` on, its prompt's last PROMPT_ATTN_MAX; a long verify window's from
        ``reply_row`` on; no other prompt chunk's."""
        if self.prompt_from is None:
            return 0 if T <= BATCH_MAX_TOKENS else self.reply_row
        r0 = max(0, (0 if every else self.prompt_from) - (S - T))
        return r0 if r0 < T else None

    @property
    def reads_rows(self) -> bool:
        """Whether this forward's every row may go to an adapter's prompt-row scorer: a traced prefill's, or a long
        verify window's, which attends as a prompt chunk does."""
        return self.prompt_from is not None or self.reply_row == 0

    def record_attention(self, layer: int, scores: Callable[..., tuple], T: int, r0: int = 0) -> None:
        """An attention layer's scores for its call's T rows from row ``r0`` on (attn_rows; R = T - r0 of them), built
        at the step's end (_attn_reductions) by ``scores()``, or ``scores(a, b)`` for rows a..b-1 of the R alone: the
        logits their softmax reads (scaled; -inf at a key a row does not attend), with the key positions they are at
        and the key count: ([B, heads, R, key_width(N)], None, N), key s at position s, N every key of the call, the
        keys past it -inf (a prompt window's rows read the keys up to their own, the later ones -inf: one width for
        every window of a call); or ([B, heads, R, n], positions [R, n], S), the keys each row reads only. Or an
        adapter's own prompt-row scorer (adapters.qsa_rows.scorer: its ``records`` builds a window's records from every
        layer's, ``window`` its rows). Held until the step's end or the next set_rows (a forward that raised never
        reaches its end)."""
        self._attn[layer] = (scores, T, r0)

    def _attn_reductions(self, got: dict) -> None:
        """A step that read its logits (its rows choose tokens), or a prefill forward that kept rows (attn_rows), gets
        the attention records, as llama-server and ds4 write them: each attention layer's softmax averaged over its
        heads, its top ``attn`` sources (``attn_src``, ``attn_w``; -1 and 0 past the keys a row attends) and the heads'
        mean entropy (``attn_ent``, nats), and the layers' mean row's top ATTN_ALL and entropy (``attn_all_*``); with
        the config's ``attn_heads`` (and the heads known: attention_reader), each head's weight on its layer's top
        sources (``attn_hw``, [na, B, T, heads, A]: their mean over the heads is ``attn_w``), on a step outside a
        traced prefill (``attn_heads`` True), on every step ("prompt"). Rows
        without scores are -1 / NaN: a prompt row before the ones kept, a step's whose scores cannot be read or reduced
        (a batch of several requests; a layer that fails). Every such step has the records, so a trace's rows stay
        aligned (live.assemble). A short step's rows are one graph, evaluated with the step; a prefill's PROMPT_WINDOW
        rows at a time (an adapter's scorer: its ``window``), each window evaluated here (its scores freed before the
        next's are built). The weights are float16 (HALF_KINDS)."""
        A, layers = self.config.attn, self.attn_layers
        if not A or not layers or any(r.kind == "attn_all_ent" for r in self._pending):
            return
        # The heads' block on the rows that choose reply tokens (oMLX's prefill reads no logits: a traced prefill's
        # prompt rows are prompt_from's), on those too with attn_heads "prompt".
        heads = self.config.attn_heads == "prompt" or (self.config.attn_heads is True and self.prompt_from is None)
        # A prompt chunk none of whose rows are scored (before prompt_from) has no heads' block: all NaN, it would
        # count toward the trace's cap and go to the live feed for nothing (the block starts at its first row anyway).
        H = self.attn_heads if heads and (got or self.prompt_from is None) else None
        logits = next((r.value for r in self._pending if r.kind == "logit_ids"), None)
        if logits is not None:
            B, T = logits.shape[:2]
        elif self.prompt_from is not None and got:
            B, T = 1, next(iter(got.values()))[1]
        else:
            return
        r0 = min((g[2] for g in got.values()), default=0)
        w = next((getattr(g[0], "window", None) for g in got.values()), None)       # an adapter's prompt-row scorer's
        windows = bool(got) and (r0 > 0 or T > BATCH_MAX_TOKENS or w is not None)
        try:
            if not windows:
                recs = self._attn_records(got, A, layers, B, T, H=H)
            else:
                w = w or PROMPT_WINDOW
                parts = [self._attn_records(got, A, layers, B, min(T - r0, a + w) - a, a, H)
                         for a in range(0, T - r0, w)]
                recs = pad_rows([mx.concatenate(x, axis=ROWS_AXIS[n]) for n, x in enumerate(zip(*parts))], T)
        except Exception as exc:    # a reduction that cannot be built leaves the step's rows empty, as a failing hook
            self._hook_failed(exc)
            recs = self._attn_records({}, A, layers, B, T, H=H)
        for n, (kind, x) in enumerate(zip(ATTN_RECS, recs)):
            x = x.astype(mx.float16) if kind in HALF_KINDS else x
            if ROWS_AXIS[n] == 2:
                self.emit_stacked(kind, layers, x)
            else:
                self.emit(kind, -1, x)

    def _attn_records(self, got: dict, A: int, layers: list, B: int, T: int, a: Optional[int] = None,
                      H: Optional[int] = None) -> list:
        """The step's attention records (_attn_reductions, ATTN_RECS), each with a row for each of its T rows: the
        layers' [na, B, T, ..] three, then the mean row's [B, T, ..] three, then with ``H`` (heads) the heads' block
        [na, B, T, H, A]. ``a``: a window's, the T rows from the call's kept row ``a`` on (record_attention), evaluated
        here (each layer's softmax before the next's scores are built where they are large); an adapter's scorers'
        window by their own ``records``."""
        fast = [l for l in layers if getattr(got.get(l, (None,))[0], "records", None)]
        if fast and a is not None and len(fast) == len(layers):
            return got[layers[0]][0].records(got, A, layers, T, a, heads=H is not None)
        if fast:        # some layers' rows by a scorer, some not (no model mixes them): none
            got = {}
        built = {}
        for l in layers:
            try:            # a layer's scores that cannot be built leave the step's rows empty, as a failing hook would
                built[l] = (got[l][0]() if a is None else got[l][0](a, a + T)) if l in got else None
            except Exception as exc:
                self._hook_failed(exc)
        got = {l: z for l, z in built.items() if z is not None}
        del built           # a window's scores each held by `got` alone: let go once its layer is reduced
        if len(got) == len(layers) and len({(z.shape, p is None, S) for z, p, S in got.values()}) > 1:
            recs = self._mixed_records(got, A, layers, H is not None, a is not None)    # some read a few keys, some all
            if a is not None:
                mx.eval(recs)
        elif got and len(got) == len(layers):
            pos, S = got[layers[0]][1], got[layers[0]][2]
            # [na, 1, R, n] and the keys of the scores' that are real: all S, S of key_width(S); or the slots' named
            Pos, real = (None, S) if pos is None else _slots([got[l][1] for l in layers], got[layers[0]][0].shape[-1])
            n = len(layers) * got[layers[0]][0].size
            heads = H is not None
            if n <= ATTN_STACK_MAX:         # W [na, B, R, n], ent [na, B, R], src and w [na, B, R, A]
                W, ent, src, w, hw = _softmax_stats(mx.stack([got[l][0] for l in layers]), A, heads, real)
            else:       # a window's scores past 16 x that (a dense model's at long context): each layer's in turn
                stats = []
                for l in layers:
                    stats.append(_softmax_stats(got.pop(l)[0], A, heads, real))
                    # One layer's scores live at a time: a window's evaluated here, a step's queued (no sync; 16
                    # layers at 128k keys: peak 1.3 GB against 2.2, the step no slower).
                    if n > 16 * ATTN_STACK_MAX:
                        (mx.eval if a is not None else mx.async_eval)([x for x in stats[-1] if x is not None])
                W, ent, src, w, hw = (None if x[0] is None else mx.stack(x) for x in zip(*stats))
            if pos is None:
                M = W.mean(0)                                               # [B, R, key_width(S)]
            else:                   # positions: the keys' own, and the layers' mean row over all S (key_width wide)
                src = mx.where(src >= 0, mx.take_along_axis(Pos, mx.maximum(src, 0), axis=-1), -1)
                R, width = Pos.shape[2], key_width(S)
                flat = (mx.arange(R)[:, None] * width + Pos).reshape(-1)
                M = (mx.zeros((R * width,), mx.float32).at[flat].add(W.reshape(-1)) / len(layers)).reshape(1, R, width)
            recs = [src, w, ent, *_heaviest(M, ATTN_ALL), _entropy(M, S)]
            if heads:
                recs.append(hw)
            if a is not None:
                mx.eval(recs)
        else:
            na = len(layers)
            recs = [mx.full((na, B, 0, A), -1, mx.int32), mx.full((na, B, 0, A), mx.nan), mx.full((na, B, 0), mx.nan),
                    mx.full((B, 0, ATTN_ALL), -1, mx.int32), mx.full((B, 0, ATTN_ALL), mx.nan), mx.full((B, 0), mx.nan)]
            if H is not None:
                recs.append(mx.full((na, B, 0, H, A), mx.nan))
        return pad_rows(recs, T)

    def _mixed_records(self, got: dict, A: int, layers: list, heads: bool, window: bool) -> list:
        """_attn_records' for layers some of which read their keys by position (a window's slots) and some all S
        (Muse Glimmer's window and full layers): each layer's softmax over its own keys, its sources mapped to their
        positions; the mean row (``attn_mean``'s layers, else all) adds each layer's head mean in at its keys'
        positions.
        Layers of one shape go through one softmax together while their scores are at most ATTN_STACK_MAX, else one
        at a time (a window's, ``window``, each evaluated and its scores let go once reduced)."""
        S = got[layers[0]][2]
        width = key_width(S)        # the full layers' scores' (generic._scores): the mean row's
        avg, M, out, groups = set(layers if self.attn_mean is None else self.attn_mean), None, {}, {}
        for l in layers:
            groups.setdefault((got[l][0].shape, got[l][1] is None), []).append(l)
        for (shape, full), ls in groups.items():
            size = len(ls) * math.prod(shape)
            for part in [ls] if size <= ATTN_STACK_MAX else [[l] for l in ls]:
                z = got[part[0]][0][None] if len(part) == 1 else mx.stack([got[l][0] for l in part])   # one: no copy
                P, real = (None, got[part[0]][2]) if full else _slots([got[l][1] for l in part], shape[-1])
                W, ent, src, w, hw = _softmax_stats(z, A, heads, real)   # W [g, B, R, n]
                if not full:
                    P = mx.broadcast_to(P, W.shape)
                    src = mx.where(src >= 0, mx.take_along_axis(P, mx.maximum(src, 0), axis=-1), -1)
                pick = [k for k, l in enumerate(part) if l in avg]
                if pick:
                    Wp = W if len(pick) == len(part) else W[mx.array(pick)]
                    if not full:  # each row's slots at distinct positions; a slot it does not read weighs 0
                        BR = W.shape[1] * W.shape[2]
                        Pp = P if len(pick) == len(part) else P[mx.array(pick)]
                        at = mx.clip(Pp.reshape(len(pick), BR, -1), 0, S - 1)
                        flat = (mx.arange(BR)[:, None] * width + at).reshape(-1)
                        Wp = mx.zeros((BR * width,), mx.float32).at[flat].add(Wp.reshape(-1))
                        Wp = Wp.reshape(1, *W.shape[1:-1], width)
                    M = Wp.sum(0) if M is None else M + Wp.sum(0)
                for k, l in enumerate(part):
                    out[l] = (src[k], w[k], ent[k], None if hw is None else hw[k])
                    del got[l]
                if window and size > ATTN_STACK_MAX:
                    mx.eval([x for x in (M, src, w, ent, hw) if x is not None])
        M = M / len(avg)
        src, w, ent, hw = (None if x[0] is None else mx.stack(x) for x in zip(*(out[l] for l in layers)))
        recs = [src, w, ent, *_heaviest(M, ATTN_ALL), _entropy(M, S)]
        return recs + [hw] if heads else recs

    def _flush(self) -> None:
        attn, self._attn = self._attn, {}
        carry, self.carry = self.carry, {}
        for fn in self._flushers:       # first: one may record a layer more (qwen4_exp's last)
            fn(carry)
        stash, self._stash = self._stash, {}
        # Each kind's records stacked by layer, with each layer's extra (_defer): a state is passed as a list (widths
        # differ by layer); the streams a layer read go only when every layer has them (record_streams: no write
        # without); what a layer wrote from is zeros where it started afresh (record_write: its whole output).
        handlers = {"resid": lambda ls, H, _, states: self._resid_reductions(ls, H, states=states),
                    "streams": lambda ls, S, xs, befores: self._stream_reductions(ls, S, _befores(S, xs, befores)),
                    "wrote": lambda ls, S, xs, befores: self._write_reductions(ls, S, _befores(S, xs, befores, S[0])),
                    "router": lambda ls, G, *_: self._router_reductions(ls, G),
                    "route": lambda ls, ids, _, ws: self._route_reductions(ls, ids, mx.stack(ws)),
                    "steer": lambda ls, X, *_: self._steer_reductions(ls, X)}
        stacks: dict[tuple, mx.array] = {}
        for kind, by_layer in stash.items():
            layers = sorted(by_layer)
            xs = [by_layer[l][0] for l in layers]
            key = tuple(map(id, xs))    # a kind's tensors may be another's (a decoder's residual, and what it wrote)
            if key not in stacks:
                stacks[key] = mx.stack(xs)
            handlers[kind](layers, stacks[key], xs, [by_layer[l][1] for l in layers])
        self._attn_reductions(attn)

    def record_logits(self, logits: mx.array) -> None:
        if not self.reads_head(logits.shape[-2]):
            return
        self._emit_topk("logit", -1, logits, self.config.logits_topk)

    def _emit_topk(self, prefix: str, layer: int, logits: mx.array, k: int, entropy: bool = True) -> None:
        """The top k (``prefix``_ids, _logp) and, with ``entropy``, the entropy (the output's; a lens read has none)."""
        T = logits.shape[-2] if logits.ndim >= 2 else 1
        if T <= LOGIT_CHUNK_TOKENS:
            ids, top, ent = self._topk_stats(logits, k, entropy)
        else:
            parts = [self._topk_stats(logits[..., i:i + LOGIT_CHUNK_TOKENS, :], k, entropy)
                     for i in range(0, T, LOGIT_CHUNK_TOKENS)]
            ids, top = (mx.concatenate([p[n] for p in parts], axis=-2) for n in range(2))
            ent = mx.concatenate([p[2] for p in parts], axis=-1) if entropy else None
        self.emit(f"{prefix}_ids", layer, ids)
        self.emit(f"{prefix}_logp", layer, top)
        if entropy:
            self.emit(f"{prefix}_entropy", layer, ent)

    @staticmethod
    def _topk_stats(logits: mx.array, k: int, entropy: bool = True):
        """(top-k ids sorted by prob, their log-probs, entropy or None) over the last axis. A choice masked out with
        -inf (Inkling 2's padded vocabulary) adds nothing to the entropy (0 x -inf would make it NaN, which top's
        JSON parser refuses)."""
        z = logits.astype(mx.float32)
        lse = mx.logsumexp(z, axis=-1, keepdims=True)
        ids, top = _largest(z, k)               # index 0 the argmax
        return (ids, top - lse,
                lse[..., 0] - (mx.exp(z - lse) * mx.where(z > -mx.inf, z, 0)).sum(axis=-1) if entropy else None)

    # -- step boundary ---------------------------------------------------
    def pending_arrays(self) -> list[mx.array]:
        """Lazy arrays to fold into the caller's async_eval for this step."""
        self._flush()
        return [r.value for r in self._pending]

    def end_step(self) -> None:
        self._flush()
        if self.owners is not None:
            for r in self._pending:
                r.owners = self.owners
        self.records.extend(self._pending)
        self._pending = []
        self._settled = 0
        self.step += 1

    def drain(self) -> list[Record]:
        """Move finished records to host. Blocks only on already-scheduled work."""
        out = []
        for r in self.records:
            if isinstance(r.value, mx.array):
                r.value = np.array(r.value)
            out.extend(r.expand())
        self.records = []
        return out
