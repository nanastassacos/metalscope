"""Adapter for Mistral 5 Nano (``mistral_large5``, NemoChonk) as oMLX vendors it from 0.8.7 on
(omlx/patches/mistral_large5). It reads the model as metalscope's llama.cpp backend reads it there
(hosted/frames.py's nemochonk), definition for definition.

What differs from a conventional decoder:

* Three residual streams ``[B, T, 3, H]``, leaky: a block's mixer and its FFN each write ``streams x retention +
  update x write weight`` (``kernels.wide_write``), so each stream keeps 0.81-0.95 of itself a block. A layer returns
  ``(streams, topk)``. Recorded: every stream (``record_streams``, flattened stream-major as on llama.cpp), and as each
  layer's write what it added, its output less what its two writes keep of its input (``kept``: the product of their
  retentions, fixed per stream), as llama.cpp's write_norm (``ms_keep``).
* The head reads ``rms_norm(sum_s sigmoid(read_logit_s) x stream_s)`` in one fused kernel
  (``wide_read_rms_norm``). The recorded residual is that mix before the norm (``head_read``: the kernel's own CPU
  path, op for op), what llama.cpp's resid_norm reads too; the lenses read it through the norm as that kernel applies
  it (a one-stream readout of the engine's own class whose factor is exactly 1) and the model's own head
  (``_project_logits``). So the last layer's lens is the model's output to the bit on the same head kernel; served,
  a batch of lens layers takes the stock quantised matmul and a decode step oMLX's affine head kernel (top 10 equal,
  log-probs up to 8.3e-3 apart). A J-lens reads the streams (J: H x 3H) or the mix; none is fitted yet
  (``differentiable``).
* The router reads the layer's input before attention (the shortcut MoE: ``mlp(ffn_in, shortcut_in)``) and picks by
  sigmoid scores plus a selection bias, weighed by the unbiased scores renormalised x 3.16 (routing.py's
  ``nemochonk``). The experts and weights recorded are the ones ``MistralLatentMoE._route`` returns: the engine's own
  selection, nothing recomputed.
* oMLX runs a recurrent layer's whole block as one ``mx.compile``d call (``_verify_gdp``) on some forwards, inside
  which no hook sees a call: on 0.8.7 an MTP verify window's of 2-4 rows (NAX); on 0.8.9 one of up to 16, and a
  one-token step's with MTP on or off, unless the experts are offloaded. By default it runs as oMLX runs it, and the 20
  recurrent MoE layers have no routing on those rows (nor on the call that builds each block, which runs plain but
  inside the same quiet call): with MTP off, no reply row of theirs on 0.8.9, every one on 0.8.7. With
  PLAIN_VERIFY_WHILE_ROUTING (off: the user's pick) those layers run their plain ``_forward`` while a session records
  routing (``_verify_call``: what the layer runs on every other call, and on the window's first call itself); untraced
  forwards keep the compiled call either way.
* Attention at the 8 attention layers (MQA, 16 query heads on one key head, no RoPE) under the indexer's top-k
  selection (2048 keys; a layer without an indexer shares the one before it): scored by generic.install_attention's
  path from the model's own queries (the ``qkv_proj`` output), the cache's keys and the selection the layer itself
  returned. The 32 recurrent layers have no per-source weights: none recorded there.
"""

from __future__ import annotations

import weakref
from typing import Optional

import mlx.core as mx
import mlx.nn as nn

from .. import routing
from ..capture import CaptureSession
from ..hooks import add_hook
from . import generic

NAME = "mistral_large5"
MODEL_TYPES = ("mistral_large5",)
# False (the engine's own path): the recurrent blocks keep oMLX's compiled call, and those 20 MoE layers have no
# routing on its rows (the module's docstring). True: while routing is recorded they run plain (_verify_call), so their
# routing is recorded (served on 0.8.7, MTP on: 0 of 120 reply rows without it, traced 75-80 tok/s; False: 115 of 120,
# 78-80).
PLAIN_VERIFY_WHILE_ROUTING = False


def matches(inner: nn.Module) -> bool:
    return routing._cls(inner).__name__ == "MistralLarge5Model"


def head_read(inner: nn.Module):
    """Streams [.., S * H] -> the residual the head reads before its final norm: the readout's mix, as
    ``kernels.wide_read_rms_norm`` computes it on the CPU (its GPU kernel's arithmetic: each factor rounded to the
    streams' dtype, the sum in float32, rounded once)."""
    S, logit = int(inner.num_residual_streams), inner.wide_residual_readout.read_logit

    def mix(x: mx.array) -> mx.array:
        s = x.reshape(*x.shape[:-1], S, x.shape[-1] // S)
        f = mx.sigmoid(logit.astype(mx.float32)).astype(s.dtype).astype(mx.float32)
        return mx.sum(s.astype(mx.float32) * f[:, None], axis=-2).astype(s.dtype)
    return mix


def readout(model: nn.Module):
    """The head's mix (``head_read``) -> logits, as the model reads it: the final norm through the readout's own fused
    kernel (a one-stream readout of its class, read factor sigmoid(64) = 1 exactly, so the kernel's mix is the value
    itself), then the model's head (``_project_logits``: float32, its decode kernel where it applies)."""
    lm = generic.head_owner(model, lambda m: hasattr(m, "_project_logits"))
    inner = generic.text_model(model)
    unit = type(inner.wide_residual_readout)(1)
    unit.read_logit = mx.array([64.0], dtype=mx.float32)
    return lambda h: lm._project_logits(unit.read_normed(h[..., None, :], inner.norm))


def kept(inner: nn.Module) -> mx.array:
    """[L, S] float32: what each layer's two writes keep of each input stream, the product of their retentions
    (``wide_write``: 1 - max_forget x sigmoid(-retention_logit)); a block without an FFN has one write."""
    out = []
    for layer in inner.layers:
        k = mx.ones((int(inner.num_residual_streams),), dtype=mx.float32)
        for w in (layer.attention_wide_residual, layer.ffn_wide_residual):
            if w is not None:
                k = k * (1.0 - w.max_forget * mx.sigmoid(-w.retention_logit.astype(mx.float32)))
        out.append(k)
    return mx.stack(out)


def _recording_route(session: CaptureSession, i: int, block: nn.Module, quiet: list) -> None:
    """``block``'s ``_route`` records what it returns, the experts and weights the model mixes (``record_route``),
    while ``session`` records, but not while ``quiet`` (inside a compiled verify call: ``_verify_call``); put back
    when the session closes."""
    method, ref = routing._cls(block)._route, weakref.ref(block)

    def route(x):
        inds, weights = method(ref(), x)
        if session.active and not quiet:
            try:                                        # never in the forward's way, as a hook (hooks.run_hooks)
                session.record_route(i, session.select(inds), session.select(weights))
            except Exception as exc:
                session._hook_failed(exc)
        return inds, weights
    object.__setattr__(block, "_route", route)
    session.on_close(lambda: block.__dict__.pop("_route", None))


def _verify_call(session: CaptureSession, layer: nn.Module, quiet: list) -> None:
    """A recurrent layer's compiled call (``_verify_gdp``: a verify window's, on 0.8.9 a one-token step's too). With
    PLAIN_VERIFY_WHILE_ROUTING, while ``session`` records, it runs as the layer's plain ``_forward``, so ``_route`` is
    called and recorded: the same work on the same cache (the plain call advances the cache and fills the rollback
    sink itself, as on the compiled block's first call); left out, the compiled path's ``mx.async_eval`` of layer 8's
    output when the verify routing is armed (a scheduling hint). Otherwise oMLX's compiled call, ``_route`` kept quiet
    inside it (tracing the compiled block calls it on placeholders; the call that builds a block, plain, goes
    unrecorded with it). Put back when the session closes."""
    ref, compiled = weakref.ref(layer), routing._cls(layer)._verify_gdp

    def verify(streams, cache, sink):
        if session.active and PLAIN_VERIFY_WHILE_ROUTING:
            return ref()._forward(streams, None, cache, None, sink)[0]
        quiet.append(True)
        try:
            return compiled(ref(), streams, cache, sink)
        finally:
            quiet.pop()
    object.__setattr__(layer, "_verify_gdp", verify)
    session.on_close(lambda: layer.__dict__.pop("_verify_gdp", None))


def _selection(topk: Optional[mx.array]):
    """generic._score_attention's ``select`` for one attention call, from the selection the layer returned (the
    indexer's top k positions [B, T, k], or the earlier layer's it shares; None: every key, the context within the
    indexer's k): each of the last R rows' positions, rows a..b-1 of them for a prefill's window. Positions past a
    row are left out by the scorer (generic._scores), as the layer's own ``valid``."""
    if topk is None:
        return None

    def select(_m, _x, _c, _p, R: int, _S: int):
        rows = topk[0, topk.shape[1] - R:]
        return lambda a=0, b=R: (rows[a:b], None)
    return select


def install_attention(session: CaptureSession, inner: nn.Module) -> None:
    """Attention records at the attention layers (generic.install_attention's path, hooked only while attention is
    recorded): ``qkv_proj``'s output gives the call's queries (no RoPE: as attention reads them), the cache (a
    CacheList's first, beside the indexer's) the keys, and the layer's returned selection the keys each row reads."""
    attns = [(i, layer["self_attn"]) for i, layer in enumerate(inner.layers) if not layer.is_linear_attention]

    def keep_queries(i: int, attn: nn.Module):
        def on_qkv(_m, _a, _k, out):
            if session.active and session.config.attn:
                B, T, _ = out.shape
                q = out[..., :attn.q_size].reshape(B, T, attn.num_heads, attn.head_dim).transpose(0, 2, 1, 3)
                session.carry[("attn_q", i)] = mx.stop_gradient(q), None
        return on_qkv

    def score(i: int):
        def on_attn(module, a, k, out):
            cache = k.get("cache", a[2] if len(a) > 2 else None)
            kv = cache[0] if cache is not None and module.indexer is not None else cache
            generic._score_attention(session, i, _selection(out[1]), module, a, dict(k, cache=kv), out)
        return on_attn

    def install(removers: list) -> None:
        for i, attn in attns:
            removers.append(add_hook(attn["qkv_proj"], keep_queries(i, attn), session._hook_failed))
            removers.append(add_hook(attn, score(i), session._hook_failed))
    session.attention_reader([i for i, _ in attns], install, {int(attn.num_heads) for _, attn in attns})


def differentiable(model: nn.Module):
    """A J-lens fit: not built for this model yet (its fused kernels have no gradients, and its probes go on the
    streams [B, T, 3, H] of a layer that returns a tuple). Refused, rather than fitted wrong."""
    raise NotImplementedError("a J-lens fit on Mistral 5 Nano is not built yet")


def install(session: CaptureSession, model: nn.Module) -> None:
    cfg = session.config
    inner = generic.text_model(model)
    session.n_layers = len(inner.layers)
    session.hc_count = int(inner.num_residual_streams)
    session.streams_to_resid = head_read(inner)
    session.readout = readout(model)
    keep = kept(inner)
    mx.eval(keep)           # here: oMLX's forwards run on another thread's stream, which cannot wait on this one's

    for i, layer in enumerate(inner.layers):
        if session.wants_layer(i):
            def on_layer(_m, a, _k, out, i=i):
                if session.active:
                    s, x = session.select(out[0]), session.select(a[0])
                    kept_in = x.astype(mx.float32) * keep[i][:, None]
                    session.record_streams(i, s.reshape(*s.shape[:2], -1), kept_in.reshape(*s.shape[:2], -1))
            session.hook(layer, on_layer)

    if cfg.router:
        blocks = {i: l.mlp for i, l in enumerate(inner.layers) if hasattr(getattr(l, "mlp", None), "_route")}
        if blocks:
            session.routing = routing.rule_for(next(iter(blocks.values())))
            session.routing.blocks = blocks
            quiet: list = []
            for i, block in blocks.items():
                _recording_route(session, i, block, quiet)
            for layer in inner.layers:
                if layer.is_linear_attention:
                    _verify_call(session, layer, quiet)
    install_attention(session, inner)
    if cfg.logits_topk:
        session.hook(model, generic.output_hook(session, generic.vocab_size(model)))

