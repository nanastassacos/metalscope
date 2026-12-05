"""Adapter for conventional mlx-lm / mlx-vlm decoders.

Assumes ``layers[i](h, ...)`` returns the post-layer residual; a layer's MoE
block (``mlp``, ``block_sparse_moe``, ``ffn``, ...) and its routing rule are
found by routing.py.
"""

from __future__ import annotations

import functools
import weakref
from typing import Callable, NamedTuple, Optional

import mlx.core as mx
import mlx.nn as nn

from .. import routing
from ..capture import BATCH_MAX_TOKENS, CaptureSession
from ..hooks import add_hook

NAME = "generic"


def text_model(model: nn.Module) -> nn.Module:
    """The module that owns ``layers`` (and usually ``lm_head`` one level up)."""
    # "_vlm_model..." reaches through oMLX's VLMModelAdapter.
    for path in ("language_model.model", "_vlm_model.language_model.model", "model", ""):
        node = model
        for part in filter(None, path.split(".")):
            node = getattr(node, part, None)
            if node is None:
                break
        if node is not None and hasattr(node, "layers"):
            return node
    raise ValueError("could not locate decoder layers")


def d_model(inner: nn.Module) -> int:
    """One residual stream's width: the config's hidden size, else what the embedding returns."""
    d = getattr(getattr(inner, "args", None), "hidden_size", None)
    return int(d or inner["embed_tokens"](mx.array([[0]])).shape[-1])


def lm_head(model: nn.Module):
    vlm = getattr(model, "_vlm_model", None)
    for owner in (getattr(model, "language_model", None),
                  getattr(vlm, "language_model", None), model):
        if owner is not None and "lm_head" in owner:
            return owner["lm_head"]
    return None


def vocab_size(model: nn.Module) -> int:
    return text_model(model)["embed_tokens"].weight.shape[0]


def output_hook(session: CaptureSession, vocab: int):
    """Post-hook on the top-level model: record final logits.

    Hooking the model output (not lm_head) covers tied embeddings, and skips
    calls that return hidden states instead of logits (oMLX prefill runs with
    the LM head skipped).
    """
    def on_out(_m, args, kwargs, out):
        if not session.active:
            return
        ids = args[0] if args else kwargs.get("input_ids", kwargs.get("inputs"))
        if isinstance(ids, mx.array) and ids.ndim == 2:
            session.emit("input_ids", -1, session.select(ids).astype(mx.int32))
        logits = getattr(out, "logits", out)
        if isinstance(logits, mx.array) and logits.shape[-1] == vocab:
            session.record_logits(session.select(logits))
    return on_out


def router_hook(session: CaptureSession, layer_idx: int | Callable[[], Optional[int]]):
    """Post-hook for an MoE block: recompute router logits from its input, recorded at ``layer_idx`` (an index, or a
    call that gives the one under way: Inkling 2's layer visits, None for a call recorded at none).

    Fused router kernels may read ``gate.weight`` without calling the gate
    module, so we apply the gate to the block's real input ourselves, as the
    model's rule computes its logits (routing.py). Rules that route some
    layers by token id (DeepSeek V4's hash layers) also get the token ids the
    block was called with.
    """
    rule = session.routing
    tokens_too = rule.needs_tokens

    def on_moe(module, args, kwargs, _out):
        layer = (layer_idx() if callable(layer_idx) else layer_idx) if session.active else None
        if layer is not None:
            x = session.select(args[0] if args else kwargs["x"])
            tokens = None
            if tokens_too:
                t = args[1] if len(args) > 1 else kwargs.get("input_ids")
                tokens = session.select(t) if isinstance(t, mx.array) and t.ndim == 2 else None
            session.record_router(layer, rule.logits(module, x), tokens)
    return on_moe


def input_router_hook(session: CaptureSession, layer_idx: int, block: nn.Module):
    """Post-hook on the module whose output (or its first, for a tuple) is ``block``'s input: router logits from it."""
    rule = session.routing

    def on_input(_m, _a, _k, out):
        if session.active:
            x = out[0] if isinstance(out, tuple) else out
            session.record_router(layer_idx, rule.logits(block, session.select(x)))
    return on_input


def install_router(session: CaptureSession, inner: nn.Module, mtp_input: Optional[str] = None) -> None:
    """Find the model's MoE blocks and routing rule (``session.routing``) and
    hook every block; nothing for a dense model.

    With MTP decode on, Qwen3.5 / 3.6 MoE verify windows run through a
    speculative verifier (mlx-vlm's ``Qwen3_5BatchInvariantForward._feed_forward``,
    Flash Next's ``_VERIFIER._feed_forward``), which recomputes the routing
    without calling the block. ``mtp_input`` names the layer's module whose
    output is the MoE input on both paths (the post-attention norm; Flash
    Next's mlp_hyper_connection): for those models it is hooked instead of the block."""
    session.routing = rule = routing.model_rule(enumerate(inner.layers))
    if rule is None:
        return
    for i, block in rule.blocks.items():
        layer = inner.layers[i]
        if mtp_input is not None and rule.name == "qwen3_5_moe" and mtp_input in layer:
            session.hook(layer[mtp_input], input_router_hook(session, i, block))
        else:
            session.hook(block, router_hook(session, i))


def install_attention(session: CaptureSession, inner: nn.Module, select: Optional[Callable] = None) -> None:
    """Attention records (CaptureSession.record_attention) at the layers whose ``self_attn`` computes its queries in
    ``_prepare_projected_qkv`` (mlx-vlm's Qwen3.5 family; Flash Next's, whose fused path takes ``_fused_prologue``),
    hooked only while the session's config records attention (CaptureSession.sync_attn): those keep the queries and
    keys they return, and the module's post-hook scores the call's rows against those keys. The model's own q and K:
    nothing is projected again. ``select(module, x, cache, position_ids, R, S)``, at the call: None, or what builds at
    the step's end the keys the call's R rows attend beyond the causal ones (bool [R, S]; Flash Next's QSA), or
    each row's keys as positions [R, n] and which of them count ([R, n] bool, or None: all), or None. Batch-one calls
    whose keys are one per position (an array, or a quantized cache's packed triple), else none."""
    attns = [(i, layer["self_attn"]) for i, layer in enumerate(inner.layers)
             if "self_attn" in layer and hasattr(layer["self_attn"], "_prepare_projected_qkv")]

    def install(removers: list) -> None:
        for i, attn in attns:
            for name, at in (("_prepare_projected_qkv", (0, 1)), ("_fused_prologue", (3, None))):
                if hasattr(type(attn), name):
                    object.__setattr__(attn, name, _keeping_queries(session, i, attn, name, *at))
                    removers.append(lambda attn=attn, name=name: attn.__dict__.pop(name, None))
            score = functools.partial(_score_attention, session, i, select)
            removers.append(add_hook(attn, score, session._hook_failed))
    session.attention_reader([i for i, _ in attns], install)


def _keeping_queries(session: CaptureSession, i: int, attn: nn.Module, name: str, q_at: int,
                     k_at: Optional[int]) -> Callable:
    """``attn``'s method ``name``, keeping the queries it returns (its output's ``q_at``) and the keys attention reads
    (``k_at``; None: the method returns only the call's new ones) while the session records."""
    method, ref = getattr(type(attn), name), weakref.ref(attn)      # the module's own attribute: no cycle through it

    def keep(*a, **k):
        out = method(ref(), *a, **k)
        if session.active and session.config.attn:
            try:                    # never in the forward's way, as a hook (hooks.run_hooks)
                # A node of our own over the queries (no copy): a quantized cache's SDPA scales them in place
                # (mlx-vlm's ``queries *= scale``), which an alias of the array would see.
                q = mx.stop_gradient(out[q_at])
                session.carry[("attn_q", i)] = q, (None if k_at is None else out[k_at])
            except Exception as exc:
                session._hook_failed(exc)
        return out
    return keep


def _score_attention(session: CaptureSession, i: int, select, module, a, k, _out) -> None:
    """The call's queries and keys kept for the step's end (CaptureSession.record_attention), where they are scored
    only when the step reads its logits; a prompt chunk's (longer than BATCH_MAX_TOKENS: its rows -1 / NaN) are not
    kept. Keys this cannot read (TurboQuant's states; a batch's; a rotating window's, whose slots are not positions)
    give the call no attention, quietly."""
    q, keys = session.carry.pop(("attn_q", i), (None, None))     # q [B, H, T, D], as the call computed them
    if q is None or not session.active or not session.config.attn or q.shape[0] != 1 or q.shape[2] > BATCH_MAX_TOKENS:
        return
    cache = k.get("cache", a[2] if len(a) > 2 else None)
    offset = getattr(cache, "offset", None)
    if keys is None and isinstance(offset, int):    # _fused_prologue's: the cache (a QSAKVCache) holds them all now
        keys = getattr(cache, "keys", None)
        keys = keys[..., :offset, :] if isinstance(keys, mx.array) else None
    read = _key_reader(keys, cache)
    if read is None or not isinstance(offset, int) or read[0] < offset:
        return
    S, K = read
    T = q.shape[2]
    x, pos = (a[0] if a else k.get("x")), k.get("position_ids", a[3] if len(a) > 3 else None)
    keep = (select(module, x, cache, pos, T, S) if select is not None else None) or (lambda: None)
    session.record_attention(i, functools.partial(_scores, q, K, S, keep, module.scale), T)


class Packed(NamedTuple):
    """A quantized cache's keys as it holds them (mx.quantize's affine packing), read by _key_scores without a
    dequantized copy."""
    packed: mx.array      # [1, Hk, S, D * bits / 32] uint32
    scales: mx.array      # [1, Hk, S, D / group_size]
    biases: mx.array
    bits: int
    group_size: int

    @property
    def shape(self) -> tuple:
        return (*self.packed.shape[:-1], self.packed.shape[-1] * 32 // self.bits)


def _key_reader(keys, cache) -> Optional[tuple]:
    """(S, read(rows=None)) for the keys an attention call read: ``read`` gives those at the positions ``rows`` (int32
    [m]) as an array [1, Hk, m, D], or all S [1, Hk, S, D] (a quantized cache's at 2, 4 or 8 bits as Packed); None
    when they are not one row per position that this reads: an array is; a quantized cache's (packed, scales, biases)
    is, a row's gathered before it is dequantized; a named tuple (TurboQuant's state, as mlx-vlm's kv_sequence_length
    tells them apart; mlx-vlm's _QuantizedStateProxy gives one a shape, so an array is told by its type) is not."""
    if isinstance(keys, mx.array):
        return keys.shape[-2], lambda rows=None: keys if rows is None else mx.take(keys, rows, axis=2)
    if type(keys) not in (tuple, list):
        return None

    def read(rows=None):
        if rows is None and 32 % cache.bits == 0:       # 2, 4 or 8 bits a value: none spans two words
            return Packed(*keys, cache.bits, cache.group_size)
        parts = [mx.contiguous(x) if rows is None else mx.take(x, rows, axis=2) for x in keys]
        return mx.dequantize(*parts, group_size=cache.group_size, bits=cache.bits)
    return keys[0].shape[-2], read


# A simdgroup per key: each lane reads its dims of the key's row (a float key's; a Packed key's dequantized as
# mx.dequantize does, ``scale * q + bias`` in the scales' type), then every query row of its KV head.
_KEY_LOAD = {
    False: """
        const device T* k = K + h * K_strides[1] + s * K_strides[2];
        #define KEY(d) float(k[(d) * K_strides[3]])
    """,
    True: """
        const device uint32_t* k = K + h * K_strides[1] + s * K_strides[2];
        const device T* sc = scales + h * scales_strides[1] + s * scales_strides[2];
        const device T* bi = biases + h * biases_strides[1] + s * biases_strides[2];
        #define KEY(d) key_at<T, BITS, GS>(k, sc, bi, d, K_strides[3], scales_strides[3], biases_strides[3])
    """}
_KEY_HEADER = """
    template <typename T, int BITS, int GS>
    inline float key_at(const device uint32_t* k, const device T* sc, const device T* bi, int d, int64_t ks,
                        int64_t ss, int64_t bs) {
        constexpr int per = 32 / BITS;
        uint8_t q = (k[(d / per) * ks] >> ((d % per) * BITS)) & ((1u << BITS) - 1);
        T scale = sc[(d / GS) * ss];
        T bias = bi[(d / GS) * bs];
        T w = scale * q + bias;
        return float(w);
    }
"""


@functools.cache
def _scores_kernel(packed: bool = False):
    """q [Hk, GR, D] float32 against keys K [1, Hk, S, D] (any float dtype, any strides; ``packed``: a Packed key's
    words, scales and biases): z [Hk, GR, S] float32, each a float32 sum of float32 products. MLX's float32 matmul
    would need a float32 copy of K (410 MB a layer at 100k keys on four 256-wide KV heads), a quantized cache's a
    dequantized copy (205 MB), and its sums are not exact for general float32 inputs; a simdgroup per key reads its row
    once, for every query row of its KV head."""
    source = """
        uint lane = thread_index_in_simdgroup;
        int s = int(thread_position_in_grid.x / 32), h = int(thread_position_in_grid.y);
        int S = K_shape[2], GR = q_shape[1];
        if (s >= S) return;
    """ + _KEY_LOAD[packed] + """
        float kv[(DK + 31) / 32];
        for (int i = 0; i < (DK + 31) / 32; i++) {
            int d = int(lane) + 32 * i;
            kv[i] = d < DK ? KEY(d) : 0.0f;
        }
        for (int j = 0; j < GR; j++) {
            const device float* x = q + (h * GR + j) * DK;
            float acc = 0.0f;
            for (int i = 0; i < (DK + 31) / 32; i++) {
                int d = int(lane) + 32 * i;
                if (d < DK) acc += x[d] * kv[i];
            }
            acc = simd_sum(acc);
            if (lane == 0) z[(h * GR + j) * S + s] = acc;
        }
    """
    return mx.fast.metal_kernel(name=f"metalscope_attn_scores{'_packed' if packed else ''}",
                                input_names=["q", "K", "scales", "biases"] if packed else ["q", "K"],
                                output_names=["z"], source=source, header=_KEY_HEADER if packed else "",
                                ensure_row_contiguous=False)


def _key_scores(q: mx.array, K) -> mx.array:
    """q [Hk, GR, D] (any dtype) against every key of K [1, Hk, S, D], an array or Packed: [Hk, GR, S] float32
    (_scores_kernel)."""
    Hk, GR, D = q.shape
    S = K.shape[2]
    q = mx.contiguous(q.astype(mx.float32))
    if isinstance(K, Packed):
        inputs, template = [q, K.packed, K.scales, K.biases], [("T", K.scales.dtype), ("DK", D), ("BITS", K.bits),
                                                                ("GS", K.group_size)]
    else:
        inputs, template = [q, K], [("T", K.dtype), ("DK", D)]
    return _scores_kernel(isinstance(K, Packed))(inputs=inputs, template=template, grid=(32 * S, Hk, 1),
                                                 threadgroup=(256, 1, 1), output_shapes=[(Hk, GR, S)],
                                                 output_dtypes=[mx.float32])[0]


def _scores(q: mx.array, K: Callable, S: int, keep: Callable, scale: float) -> tuple:
    """The logits the softmax of the queries q [1, H, R, D] (the call's R rows) reads against the S keys K(rows)
    (_key_reader), scaled, -inf at a key a row does not attend (later in the call; one ``keep()`` leaves out):
    (scores [1, H, R, S], None, S); or, when ``keep()`` names each row's keys (positions [R, n], and which of them
    count, or None for all), only those are read: (scores [1, H, R, n], positions, S)."""
    H, R, D = q.shape[1:]
    keys_in = keep()
    # Each KV head's keys read once for its query heads (GQA), in float32, scaled after (q and K as the model holds
    # them, bf16 or fp16, are exact in float32 products; q times a scale would not be). Head h = kv * G + g.
    if isinstance(keys_in, tuple):          # QSA's ~2k keys of a long context: a row's own read, gathered
        pos, valid = keys_in
        n = pos.shape[-1]
        Kg = K(pos.reshape(-1))[0]          # [Hk, R * n, D]
        Hk = Kg.shape[0]
        Kg = Kg.reshape(Hk, R, n, D).astype(mx.float32)
        qg = q[0].astype(mx.float32).reshape(Hk, H // Hk, R, D).transpose(0, 2, 1, 3)    # [Hk, R, G, D]
        z = (qg @ Kg.swapaxes(-1, -2)).transpose(0, 2, 1, 3).reshape(H, R, n) * scale
        ok = pos <= (S - R + mx.arange(R))[:, None]
        if valid is not None:
            ok = ok & valid
        return mx.where(ok, z, -mx.inf)[None], pos, S
    K = K()
    Hk = K.shape[1]
    z = _key_scores(q[0].reshape(Hk, (H // Hk) * R, D), K).reshape(H, R, S) * scale
    if R > 1:
        causal = mx.arange(S)[None] <= (S - R + mx.arange(R))[:, None]
        keys_in = causal if keys_in is None else keys_in & causal
    if keys_in is not None:
        z = mx.where(keys_in, z, -mx.inf)
    return z[None], None, S


def matches(model: nn.Module) -> bool:
    try:
        text_model(model)
        return True
    except ValueError:
        return False


def readout(model: nn.Module):
    """residual -> logits via the model's final norm and LM head."""
    inner = text_model(model)
    norm = next((inner[n] for n in ("norm", "final_layernorm", "ln_f") if n in inner), None)
    head = lm_head(model)
    if head is None:
        head = inner["embed_tokens"].as_linear
    return lambda h: head(norm(h) if norm is not None else h)


def hyper_streams(inner: nn.Module):
    """DeepSeek V4-style hyper-connections: every layer carries ``hc`` parallel residual
    streams [B, T, hc, D], which the model's ``hc_head`` mixes down to the residual its
    final norm and LM head read. Returns (hc, streams [.., hc*D] -> residual [.., D]), or
    None for a conventional residual."""
    if "hc_head" not in inner:
        return None
    head, hc = inner["hc_head"], int(inner["hc_head"].hc_mult)
    return hc, lambda S: head(S.reshape(*S.shape[:-1], hc, S.shape[-1] // hc))


def install(session: CaptureSession, model: nn.Module) -> None:
    cfg = session.config
    inner = text_model(model)
    session.readout = readout(model)
    session.n_layers = len(inner.layers)
    hyper = hyper_streams(inner)
    if hyper is not None:
        # The recorded residual is hc_head(streams): what norm + head would read had the
        # model stopped after that layer (a logit lens with no approximation).
        session.hc_count, session.streams_to_resid = hyper
    for i, layer in enumerate(inner.layers):
        if session.wants_layer(i):
            def on_layer(_m, a, _k, out, i=i):
                if session.active:
                    o = out[0] if isinstance(out, tuple) else out
                    h = session.select(o)
                    if hyper is not None:
                        session.record_streams(i, h.reshape(*h.shape[:2], -1))
                    else:
                        session.record_residual(i, h)
                        # What the layer changed: its output less the residual it read (resid_write_norm, one stream).
                        x = a[0] if a else None
                        if cfg.residual_norm and isinstance(x, mx.array) and x.shape == o.shape:
                            session.record_write(i, h, session.select(x))
            session.hook(layer, on_layer)

    if cfg.router:
        from ..mtp import mtp_decode
        install_router(session, inner, "post_attention_layernorm" if mtp_decode(model) else None)
    install_attention(session, inner)
    if cfg.logits_topk:
        session.hook(model, output_hook(session, vocab_size(model)))
