"""Adapter for Muse Glimmer 1.5 (``muse_glimmer``, text only) as oMLX serves it: mlx-vlm's model vendored in
omlx/patches/mlx_vlm_muse_glimmer_compat, through oMLX's VLMModelAdapter. A conventional decoder on one stream, so
generic records the residuals, writes, logits and routing (none: dense) and steers as on any model; two things
differ, read as metalscope's llama.cpp backend reads them (llama/metalscope.patch's ms-scope.cpp ``scaled``, its side
pass's window layers):

* The head scales its logits and soft-caps them: ``tanh(lm_head(norm(h)) x output_multiplier / cap) x cap`` (0.196,
  cap 20). The lenses read the same (``readout``), so the last layer's lens is the model's output.
* 39 of the 52 layers attend a sliding window of 2,048 keys (positions p - 2047 to p), held in a RotatingKVCache, a
  ring whose slots are not positions; the 13 full layers (NoPE) hold every key in a KVCache. No layer computes its
  queries in a method of its own (generic's ``_prepare_projected_qkv``): the queries and keys are read where the
  layer hands them to its attention, the language module's ``_attention_sdpa`` (0.8.9) or
  ``scaled_dot_product_attention`` (0.8.7) (oMLX's own prefill path for quantised projections calls the same), only
  while attention is recorded. A full layer's are scored by
  generic's path; a window layer's against its cache's slots, each slot's position from the ring's write index,
  over the keys its window lets a row read (``_window_scores``). The layers' mean row is the full layers' alone, as
  llama.cpp's (a window layer covers other positions past 2,048).
"""

from __future__ import annotations

import functools
import sys
import weakref
from typing import Callable

import mlx.core as mx
import mlx.nn as nn

from .. import routing
from ..capture import BATCH_MAX_TOKENS, CaptureSession, key_width
from ..hooks import add_hook
from . import generic

NAME = "muse_glimmer"
MODEL_TYPES = ("muse_glimmer",)


def matches(inner: nn.Module) -> bool:
    cls = routing._cls(inner)
    return cls.__name__ == "TextModel" and cls.__module__.endswith("muse_glimmer.language")


def readout(model: nn.Module) -> Callable[[mx.array], mx.array]:
    """residual -> logits as the model's ``LanguageModel.__call__`` computes them: the final norm, the head, its scale,
    its soft-cap (op for op)."""
    lm = generic.head_owner(model, lambda m: hasattr(m, "output_multiplier"))
    norm = generic.text_model(model)["norm"]

    def read(h: mx.array) -> mx.array:
        logits = lm.lm_head(norm(h)) * lm.output_multiplier
        cap = lm.final_logit_softcapping
        return mx.tanh(logits / cap) * cap
    return read


def _window_scores(q: mx.array, keys: mx.array, S: int, newest: int, W: int, scale: float, a: int = 0,
                   b: int | None = None) -> tuple:
    """A window layer's logits for rows a..b-1 of its call's R rows (q [1, H, R, D], positions S - R on) against its
    cache's slots (keys [1, Hk, L, D] as the call read them; the slot ``newest`` holds position S - 1, the ones before
    it, cyclically, the positions before), scaled, -inf at a slot a row does not attend (later than it, or W or more
    before): ([1, H, n, width], each slot's position [n, L], S) (CaptureSession.record_attention; the slots past L
    pad: while the ring fills, its L slots, one more a step, are scored at its window W, or key_width(L) if narrower,
    so MLX's pool reuses a step's buffers for the next). A prefill's window (rows a..b-1, as generic._scores's) is
    scored against every slot, the ones after its rows masked: one width for every window of a call, the same."""
    R, H, D = q.shape[2], q.shape[1], q.shape[3]
    q = q[0, :, a:R if b is None else b]
    n, (Hk, L) = q.shape[1], keys.shape[1:3]
    width = max(L, min(W, key_width(L)))
    z = generic._key_scores(q.reshape(Hk, (H // Hk) * n, D), keys, width, scale).reshape(H, n, width)
    pos = S - 1 - (newest - mx.arange(L) + L) % L                    # [L]
    row = S - R + a + mx.arange(n)[:, None]                         # [n, 1]
    ok = (pos[None] <= row) & (pos[None] > row - W)
    if width > L:
        ok = mx.pad(ok, [(0, 0), (0, width - L)], constant_values=False)
    return mx.where(ok, z, -mx.inf)[None], mx.broadcast_to(pos[None], (n, L)), S


def _score_window(session: CaptureSession, i: int, module: nn.Module, q: mx.array, keys, cache, W: int) -> None:
    """A window layer's call, recorded for the step's end (CaptureSession.record_attention) as generic's
    _score_attention records a full layer's: batch one, a short step's rows or a traced prefill's from attn_rows on.
    Keys this cannot read (a quantised or batched cache's, a ring with kept slots) give the call no attention."""
    T = q.shape[2]
    if q.shape[0] != 1 or not isinstance(keys, mx.array) or (
            T > BATCH_MAX_TOKENS and session.prompt_from is None and session.reply_row is None):
        return
    S, idx = getattr(cache, "offset", None), getattr(cache, "_idx", None)
    if not isinstance(S, int) or not isinstance(idx, int) or getattr(cache, "keep", 0) or not 0 < idx <= keys.shape[2]:
        return
    r0 = session.attn_rows(S, T)
    if r0 is None:
        return
    if r0:
        q = mx.contiguous(q[:, :, r0:])
    session.record_attention(i, functools.partial(_window_scores, q, keys, S, idx - 1, W, module.scale), T, r0)


def _sdpa(lang) -> str:
    """The name of the language module's function every attention call goes through, window layers' and full ones'."""
    return "_attention_sdpa" if hasattr(lang, "_attention_sdpa") else "scaled_dot_product_attention"


class _Keep:
    """The language module's attention function (``_sdpa``) while a session records attention: each call's queries,
    keys and cache kept in the session's carry, then ``inner`` (the function it replaced) called. The session is held
    weakly (a session's readout holds its whole model); ``close`` takes the wrapper out of the chain (_unlink)."""

    def __init__(self, session: CaptureSession, inner: Callable):
        self.ref, self.inner = weakref.ref(session), inner

    def live(self):
        return self.ref() if self.ref is not None else None

    def __call__(self, queries, keys, *a, **k):
        s = self.live()
        if s is not None and s.active and s.config.attn:
            try:                # before the call: a quantised cache's attention scales the queries in place
                cache = k.get("cache", a[1] if len(a) > 1 else None)
                s.carry[("attn_q", "sdpa")] = mx.stop_gradient(queries), keys, cache
            except Exception as exc:
                s._hook_failed(exc)
        return self.inner(queries, keys, *a, **k)


def _unlink(lang, wrapper: _Keep) -> None:
    """``wrapper`` closed and out of the module's chain of wrappers wherever it sits in it (sessions close in any
    order), with every other one whose session has closed or gone."""
    wrapper.ref, name = None, _sdpa(lang)
    head = getattr(lang, name)
    while isinstance(head, _Keep) and head.live() is None:
        head = head.inner
    setattr(lang, name, head)
    while isinstance(head, _Keep):
        while isinstance(head.inner, _Keep) and head.inner.live() is None:
            head.inner = head.inner.inner
        head = head.inner


def install_attention(session: CaptureSession, inner: nn.Module) -> None:
    """Attention records at every layer, hooked only while attention is recorded: the language module's
    attention function (_sdpa) keeps the queries, keys and cache each call hands it (_Keep), and each layer's
    attention module scores its own call when it returns (full layers by generic._score_attention, window layers by
    _score_window), only if what was kept is its own call's (the cache it was handed: another model of this module
    may run between on another thread). A call with nothing of its own kept (something replaced the module's function:
    oMLX's TurboQuant does) is a hook failure, so the trace says it."""
    attns = [(i, layer["self_attn"]) for i, layer in enumerate(inner.layers)]
    lang, W = sys.modules[routing._cls(attns[0][1]).__module__], int(inner.sliding_window)

    def install(removers: list) -> None:
        name = _sdpa(lang)
        keep = _Keep(session, getattr(lang, name))
        setattr(lang, name, keep)
        removers.append(lambda: _unlink(lang, keep))
        for i, attn in attns:
            removers.append(add_hook(attn, functools.partial(score, i), session._hook_failed))

    def score(i: int, module, a, k, out) -> None:
        if not session.active or not session.config.attn:
            return
        got = session.carry.pop(("attn_q", "sdpa"), None)
        cache = k.get("cache", a[2] if len(a) > 2 else None)
        if got is None or got[2] is not cache:
            session._hook_failed(RuntimeError("no queries kept from an attention call (the language "
                                           f"module's {_sdpa(lang)} is not metalscope's)"))
            return
        if module.is_sliding:
            _score_window(session, i, module, got[0], got[1], cache, W)
        else:
            session.carry[("attn_q", i)] = got[:2]
            generic._score_attention(session, i, None, module, a, k, out)
    full = [i for i, attn in attns if not attn.is_sliding]
    session.attention_reader([i for i, _ in attns], install, {int(attn.n_heads) for _, attn in attns}, mean=full)


def install(session: CaptureSession, model: nn.Module) -> None:
    generic.install(session, model)         # its attention reader finds no layer here: replaced below
    session.readout = readout(model)
    install_attention(session, generic.text_model(model))
