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
from ..capture import BATCH_MAX_TOKENS, CaptureSession, key_width
from ..hooks import add_hook
from ..mtp import mtp_decode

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


def head_owner(model: nn.Module, owns: Callable[[nn.Module], bool]):
    """The module that owns the output head (``owns`` tells it): the language model, a VLM's or under oMLX's
    VLMModelAdapter, or the model served. ValueError without one."""
    vlm = getattr(model, "_vlm_model", None)
    for m in (getattr(model, "language_model", None), getattr(vlm, "language_model", None),
              getattr(model, "_language_model", None), vlm, model):
        if m is not None and owns(m):
            return m
    raise ValueError(f"{type(model).__name__}'s output head was not found")


def lm_head(model: nn.Module):
    """The model's LM head, or None: tied to the embedding."""
    try:
        return head_owner(model, lambda m: "lm_head" in m)["lm_head"]
    except ValueError:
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
    nothing is projected again. ``select(module, x, cache, position_ids, R, S)``, at the call (x and the positions the
    rows kept, the last R of its S keys): None, or what builds at the step's end the keys the R rows attend beyond the
    causal ones (bool [R, S]; Flash Next's QSA), or each row's keys as positions [R, n] and which of them count ([R, n]
    bool, or None: all), or None; called ``(a, b)`` for rows a..b-1 alone (a prefill's window, its keys ending at
    S - R + b). ``select.rows``, where the adapter has one: a scorer of a traced prefill's every row (qsa_rows: its
    ``usable(module, q, keys)`` and ``scorer(module, x, cache, position_ids, q, keys, S, R, taken)``; ``taken``, what
    its ``taking(session, layer, module)`` noted of the engine's own work on the call into the carry list opened for
    it, or None), else the last capture.PROMPT_ATTN_MAX rows are scored here. Batch-one calls whose keys are one per
    position (an array, or a quantized cache's packed triple), else none."""
    attns = [(i, layer["self_attn"]) for i, layer in enumerate(inner.layers)
             if "self_attn" in layer and hasattr(layer["self_attn"], "_prepare_projected_qkv")]
    taking = getattr(getattr(select, "rows", None), "taking", None)

    def install(removers: list) -> None:
        for i, attn in attns:
            for name, at in (("_prepare_projected_qkv", (0, 1)), ("_fused_prologue", (3, None))):
                if hasattr(type(attn), name):
                    object.__setattr__(attn, name, _keeping_queries(session, i, attn, name, *at, taking))
                    removers.append(lambda attn=attn, name=name: attn.__dict__.pop(name, None))
            score = functools.partial(_score_attention, session, i, select)
            removers.append(add_hook(attn, score, session._hook_failed))
    session.attention_reader([i for i, _ in attns], install,
                             {getattr(attn, "num_attention_heads", None) for _, attn in attns})    # Qwen3_5Attention's


def _keeping_queries(session: CaptureSession, i: int, attn: nn.Module, name: str, q_at: int,
                     k_at: Optional[int], taking: Optional[Callable] = None) -> Callable:
    """``attn``'s method ``name``, keeping the queries it returns (its output's ``q_at``) and the keys attention reads
    (``k_at``; None: the method returns only the call's new ones) while the session records; where every row may be
    scored (CaptureSession.reads_rows), with the adapter's ``taking`` (install_attention), a carry list ``("taken", i)``
    opened for what it notes of the call's attention to come (_score_attention pops it)."""
    method, ref = getattr(type(attn), name), weakref.ref(attn)      # the module's own attribute: no cycle through it

    def keep(*a, **k):
        out = method(ref(), *a, **k)
        if session.active and session.config.attn:
            try:                    # never in the forward's way, as a hook (hooks.run_hooks)
                # A node of our own over the queries (no copy): a quantized cache's SDPA scales them in place
                # (mlx-vlm's ``queries *= scale``), which an alias of the array would see.
                q = mx.stop_gradient(out[q_at])
                session.carry[("attn_q", i)] = q, (None if k_at is None else out[k_at])
                if taking is not None and session.reads_rows:
                    session.carry[("taken", i)] = []
                    taking(session, i, ref())
            except Exception as exc:
                session._hook_failed(exc)
        return out
    return keep


def _score_attention(session: CaptureSession, i: int, select, module, a, k, _out) -> None:
    """The call's queries and keys kept for the step's end (CaptureSession.record_attention), where they are scored
    when the step reads its logits, or for a traced prefill its rows from CaptureSession.attn_rows on (the rows before,
    and another prompt chunk's: -1 / NaN): every row where the adapter's prompt-row scorer serves the call
    (``select.rows``), else only those rows' queries are kept (a copy: the chunk's are let go). Keys this cannot read
    (TurboQuant's states; a batch's; a rotating window's, whose slots are not positions) give the call no attention,
    quietly."""
    q, keys = session.carry.pop(("attn_q", i), (None, None))     # q [B, H, T, D], as the call computed them
    taken = session.carry.pop(("taken", i), None)                 # what select.rows.taking noted of the call
    if q is None or not session.active or not session.config.attn or q.shape[0] != 1:
        return
    T = q.shape[2]
    if T > BATCH_MAX_TOKENS and session.prompt_from is None and session.reply_row is None:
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
    rows = getattr(select, "rows", None) if session.reads_rows else None
    every = rows is not None and rows.usable(module, q, keys)
    r0 = session.attn_rows(S, T, every)
    if r0 is None:
        return
    x, pos = (a[0] if a else k.get("x")), k.get("position_ids", a[3] if len(a) > 3 else None)
    if every:
        session.record_attention(i, rows.scorer(module, x, cache, pos, q, keys, S, T, taken), T)
        return
    if r0:
        q, x, pos = mx.contiguous(q[:, :, r0:]), x[:, r0:], (None if pos is None else pos[..., r0:])
    keep = select(module, x, cache, pos, T - r0, S) if select is not None else None
    session.record_attention(i, functools.partial(_window, q, K, S, keep, module.scale), T, r0)


def _window(q: mx.array, K: Callable, S: int, keep: Optional[Callable], scale: float, a: int = 0,
            b: Optional[int] = None) -> tuple:
    """_scores of rows a..b-1 of a call's R rows (q [1, H, R, D], the last R of its S keys; all R by default): a
    window's own keys end at S - R + b (its last row's), ``keep(a, b)`` its selection (``keep()``: the call's)."""
    R = q.shape[2]
    b = R if b is None else b
    whole = (a, b) == (0, R)
    sel = (keep if whole else functools.partial(keep, a, b)) if keep is not None else (lambda: None)
    return _scores(q if whole else q[:, :, a:b], K, S - R + b, sel, scale)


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
    """(S, read()) for the keys an attention call read: ``read`` gives all S as an array [1, Hk, S, D] (a quantized
    cache's at 2, 4 or 8 bits as Packed, else dequantized); None when they are not one row per position that this
    reads: an array is; a quantized cache's (packed, scales, biases) is; a named tuple (TurboQuant's state, as mlx-vlm's
    kv_sequence_length tells them apart; mlx-vlm's _QuantizedStateProxy gives one a shape, so an array is told by its
    type) is not."""
    if isinstance(keys, mx.array):
        return keys.shape[-2], lambda: keys
    if type(keys) not in (tuple, list):
        return None

    def read():
        if 32 % cache.bits == 0:       # 2, 4 or 8 bits a value: none spans two words
            return Packed(*keys, cache.bits, cache.group_size)
        return mx.dequantize(*map(mx.contiguous, keys), group_size=cache.group_size, bits=cache.bits)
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
def _scores_kernel(packed: bool = False, named: bool = False):
    """q [Hk, GR, D] (any float dtype) against keys K [1, Hk, S, D] (any float dtype, any strides; ``packed``: a Packed
    key's words, scales and biases): z [Hk, GR, NZ] float32 (NZ >= S, the grid's keys), each a float32 sum of float32
    products times ``scale``; -inf at a key later than its row (``rows`` = (R, the first of the R rows' position):
    query row j is row j % R), so at every key past S. Masked here, not by an op a layer after it: decode is bound by
    kernel launches. ``named``: each of the R rows reads the NZ keys at its own positions ``pos`` [R, NZ], a grid
    layer a row, in place (gathering them first cost a copy of ~2k keys a row and layer, and more kernels).
    MLX's float32 matmul would need a float32 copy of K (410 MB a layer at 100k keys on four 256-wide KV heads), a
    quantized cache's a dequantized copy (205 MB), and its sums are not exact for general float32 inputs; a simdgroup
    per key reads its row once, for every query row of its KV head."""
    source = """
        uint lane = thread_index_in_simdgroup;
        int at = int(thread_position_in_grid.x / 32), h = int(thread_position_in_grid.y);
        int S = K_shape[2], GR = q_shape[1], NZ = int(threads_per_grid.x / 32);
    """ + ("""
        int first = int(thread_position_in_grid.z), step = rows[0], s = pos[first * NZ + at];
    """ if named else """
        int first = 0, step = 1, s = at;
    """) + """
        if (s >= S) {
            if (lane == 0) for (int j = first; j < GR; j += step) z[(h * GR + j) * NZ + at] = -INFINITY;
            return;
        }
    """ + _KEY_LOAD[packed] + """
        float kv[(DK + 31) / 32];
        for (int i = 0; i < (DK + 31) / 32; i++) {
            int d = int(lane) + 32 * i;
            kv[i] = d < DK ? KEY(d) : 0.0f;
        }
        for (int j = first; j < GR; j += step) {
            const device TQ* x = q + (h * GR + j) * DK;
            float acc = 0.0f;
            for (int i = 0; i < (DK + 31) / 32; i++) {
                int d = int(lane) + 32 * i;
                if (d < DK) acc += float(x[d]) * kv[i];
            }
            acc = simd_sum(acc);
            if (lane == 0) z[(h * GR + j) * NZ + at] = s <= rows[1] + j % rows[0] ? acc * scale[0] : -INFINITY;
        }
    """
    return mx.fast.metal_kernel(name=f"metalscope_attn_scores{'_packed' if packed else ''}{'_named' if named else ''}",
                                input_names=["q", "rows", "scale", "K", *(["scales", "biases"] if packed else []),
                                             *(["pos"] if named else [])],
                                output_names=["z"], source=source, header=_KEY_HEADER if packed else "",
                                ensure_row_contiguous=False)


def _key_scores(q: mx.array, K, width: Optional[int] = None, scale: float = 1.0,
                rows: Optional[tuple] = None, pos: Optional[mx.array] = None) -> mx.array:
    """q [Hk, GR, D] (any dtype) against every key of K [1, Hk, S, D], an array or Packed: [Hk, GR, width] float32
    times ``scale`` (_scores_kernel; ``width`` S by default, -inf past S). ``rows``: (R, first), q's rows R to a head,
    at the positions from ``first`` on: -inf at the keys after each; by default every row reads all S. ``pos`` [R, n]
    int32: each of the R rows reads the keys at its own positions only, [Hk, GR, n]."""
    Hk, GR, D = q.shape
    S = K.shape[2]
    width = pos.shape[1] if pos is not None else S if width is None else width
    inputs = [mx.contiguous(q), mx.array((1, S - 1) if rows is None else rows, mx.int32), mx.array([scale], mx.float32)]
    template = [("TQ", q.dtype), ("DK", D)]
    if isinstance(K, Packed) and K.scales.size < 8:     # MLX hands a kernel so small an input in another address space
        K = mx.dequantize(*map(mx.contiguous, K[:3]), group_size=K.group_size, bits=K.bits)
    if isinstance(K, Packed):
        inputs += [K.packed, K.scales, K.biases]
        template += [("T", K.scales.dtype), ("BITS", K.bits), ("GS", K.group_size)]
    else:
        inputs, template = [*inputs, K], [*template, ("T", K.dtype)]
    if pos is not None:
        inputs.append(mx.contiguous(pos))
    kernel = _scores_kernel(isinstance(K, Packed), pos is not None)
    return kernel(inputs=inputs, template=template, grid=(32 * width, Hk, 1 if pos is None else pos.shape[0]),
                  threadgroup=(256, 1, 1), output_shapes=[(Hk, GR, width)], output_dtypes=[mx.float32])[0]


def _scores(q: mx.array, K: Callable, S: int, keep: Callable, scale: float) -> tuple:
    """The logits the softmax of the queries q [1, H, R, D] (rows whose keys end at S: the last R of the first S)
    reads against the keys K() (_key_reader), scaled, -inf at a key a row does not attend (later than it; one
    ``keep()`` leaves out): (scores [1, H, R, key_width(N)], None, N), N every key K() holds (a prompt window's past S
    masked, every row's past N); or, when ``keep()`` names each row's keys (positions [R, n], and which of them count,
    or None for all), only those are read: (scores [1, H, R, n], positions, S)."""
    H, R, D = q.shape[1:]
    keys_in = keep()
    K = K()
    Hk, N = K.shape[1], K.shape[2]
    qg = q[0].reshape(Hk, (H // Hk) * R, D)
    # Each KV head's keys read once for its query heads (GQA), in float32, scaled after (q and K as the model holds
    # them, bf16 or fp16, are exact in float32 products; q times a scale would not be). Head h = kv * G + g.
    if isinstance(keys_in, tuple):          # QSA's ~2k keys of a long context: a row's own read, in place
        pos, valid = keys_in
        n = pos.shape[-1]
        z = _key_scores(qg, K, None, scale, (R, S - R), pos).reshape(H, R, n)
        return (z if valid is None else mx.where(valid, z, -mx.inf))[None], pos, S
    # A prompt window's rows (keys up to S) are scored against all the call's N keys, the later ones masked: every
    # window of a call allocates buffers of one size, which MLX's pool reuses. Windows of growing widths could not
    # reuse the last one's, and oMLX keeps freed buffers pooled: over a 30k-key chunk's 83 windows on Qwen3.5 2B the
    # pool grew 14.5 GB, 0.4 GB at one width. A decode step's N grows each step: scored key_width(N) wide, the same.
    width = key_width(N)
    z = _key_scores(qg, K, width, scale, (R, S - R)).reshape(H, R, width)
    if keys_in is not None:         # the keys after a row are -inf already
        if keys_in.shape[-1] < width:
            keys_in = mx.pad(keys_in, [(0, 0), (0, width - keys_in.shape[-1])], constant_values=False)
        z = mx.where(keys_in, z, -mx.inf)
    return z[None], None, N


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
        install_router(session, inner, "post_attention_layernorm" if mtp_decode(model) else None)
    install_attention(session, inner)
    if cfg.logits_topk:
        session.hook(model, output_hook(session, vocab_size(model)))
