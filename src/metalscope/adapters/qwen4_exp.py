"""Adapter for Qwen3.8 Flash Next (``qwen4_exp``) as vendored by oMLX, and Qwen4 35B A3B (``qwen4_moe``), which
oMLX runs on the same vendored code.

Two things differ from a conventional decoder:

* Hyper-connections: the residual is ``hc_count`` parallel streams
  (``[B, T, hc_count * hidden]``), mixed down to ``hidden`` before each block
  and before the LM head by a ``Qwen4ExpGatedResidual``.
* Deferred writes: with fused writes enabled a decoder layer returns
  ``(residual, branch, gate)`` and its output is applied inside the next
  layer's norm kernel. On a short step (decode, an MTP verify window) we
  record the streams that layer's hyper-connection returns with the write
  applied; we apply it ourselves (one cheap elementwise op) for the last
  layer, a write going into a layer with a PLE block, and prompt chunks.

The residual we record at layer i is ``hyper_connection_mixer(stream_i)``:
exactly what the LM head would read if the model stopped after layer i, so a
logit lens is ``lm_head(recorded)`` with no approximation.
"""

from __future__ import annotations

import logging
import sys

import mlx.core as mx
import mlx.nn as nn

from ..capture import BATCH_MAX_TOKENS, CaptureSession
from . import generic, qsa_rows
from ..mtp import mtp_decode

log = logging.getLogger("metalscope")

NAME = "qwen4_exp"
MODEL_TYPES = ("qwen4_exp", "qwen4_moe")   # config.json model_types it serves (oMLX runs Qwen4 on this code)


def fit_setup() -> list[str]:
    """oMLX's fused kernels off in this process, after the model is loaded and before a fit pass; the names switched.

    Each fused path (the hyper-connection, short-conv, attention and expert-lookup kernels, which have no gradient) is
    behind a module flag that oMLX itself sets when a kernel fails, so setting them takes the same plain MLX paths."""
    done = []
    for name, mod in list(sys.modules.items()):
        if "qwen4_exp" not in (getattr(mod, "__file__", None) or ""):
            continue
        for attr, val in list(vars(mod).items()):
            if attr.endswith("_DISABLED") and val is False:                 # hc_fused, attn_fused, qsa_fast, language
                setattr(mod, attr, True)
                done.append(f"{name}.{attr}")
            elif attr == "_DEPTHWISE_CONV_STATE" and isinstance(val, dict) and val.get("enabled"):
                val["enabled"] = False
                done.append(f"{name}.{attr}")
    gqmm = sys.modules.get("omlx.patches.m5_gather_qmm")                    # the quantised expert lookup's own kernel
    if gqmm is not None and hasattr(gqmm, "_nax_host"):
        gqmm._nax_host = False
        done.append("omlx.patches.m5_gather_qmm._nax_host")
    return done


def matches(inner: nn.Module) -> bool:
    return "hyper_connection_mixer" in inner and type(inner).__name__.startswith("Qwen4Exp")


def apply_write(out) -> mx.array:
    if not isinstance(out, tuple) or len(out) == 1:
        return out[0] if isinstance(out, tuple) else out
    hyper, branch, weights = out
    injection = branch[..., None, :] * weights[..., None]
    return hyper + injection.reshape(*hyper.shape)


def _qsa_keys(attn: nn.Module, x: mx.array, cache, position_ids, R: int, S: int):
    """At the call (generic.install_attention's ``select``): None while every block fits Qwen Sparse Attention's
    budget (dense), else ``keep(a=0, b=R)``, what builds at the step's end the keys QSA lets the call's last R rows
    (rows a..b-1 of them: a prefill's window, its keys ending at S - R + b; None for one within the budget) attend
    (_qsa_select). How oMLX selected them is read here: an MTP verify window under its row-exact mode (armed for the
    forward only) runs each row as a decode step, on a QSAKVCache. The indexer's projection of the rows is made here,
    as the call made it (a verify window's row by row: ``_target_verify_linear``), so the call's x is not kept."""
    ix = attn.indexer
    ratio, topk = ix.compress_ratio, ix.block_topk
    if S // ratio <= topk:
        return None
    lang = sys.modules.get(type(ix).__module__)
    armed = lang._row_exact_verify_armed()
    row_exact = R == 1 or (armed and type(cache) is lang.QSAKVCache)
    x = x[:, -R:]
    qk = lang._target_verify_linear(ix.index_qk_proj, x) if armed else ix.index_qk_proj(x)
    pos = None if position_ids is None else position_ids[..., -R:]

    def keep(a: int = 0, b: int = R):
        end = S - R + b
        if end // ratio <= topk:
            return None
        whole = (a, b) == (0, R)
        return _qsa_select(ix, lang, qk[:, a:b], cache, None if pos is None else pos[..., a:b], b - a, end,
                           row_exact and whole, whole)
    return keep


# A traced prefill's every row, where its kernels serve the layer (generic.install_attention's ``select.rows``): QSA's
# selection as oMLX's prefill ran it (qsa_rows.taking; recomputed by its native kernels where none was noted), the
# scores on the cache's bf16 keys.
_qsa_keys.rows = qsa_rows


def _qsa_missing(inner: nn.Module) -> list:
    """What _qsa_keys, _qsa_select and qsa_rows read of the vendored Flash Next's own pieces (private: an oMLX update
    may rename them) that this one lacks, by name: install then records no attention on the model, rather than fail
    every long step of every trace (a hook failure marks it partial). Nothing with no QSA indexer."""
    ix = next((l["self_attn"].indexer for l in inner.layers if "self_attn" in l and "indexer" in l["self_attn"]), None)
    if ix is None:
        return []
    lang, qsa = sys.modules.get(type(ix).__module__), qsa_rows.sibling(ix, "qsa_fast")
    need = ((ix, "_apply_rope"), (ix, "_pooled_selection_mask"), (lang, "_row_exact_verify_armed"),
            (lang, "_target_verify_linear"), (getattr(lang, "QSAKVCache", None), "pooled_indexer_keys"),
            (qsa, "decode_block_selection_tokens"), (qsa, "_portable_indexer_head_scores"),
            (qsa, "batched_causal_block_selection"))
    return [name for owner, name in need if not hasattr(owner, name)]


def _qsa_select(ix: nn.Module, lang, qk: mx.array, cache, position_ids, R: int, S: int, row_exact: bool,
                whole: bool = True):
    """The keys QSA lets R rows (the last R of the first S keys; ``qk`` their indexer projection, as the call made it)
    attend, picked by the layer's own indexer from its own block bank (the cache's, already pooled by the call), as
    its attention picked them: each row's positions [R, n] and which of them it attends (None: all), so only those keys
    are read. A decode row, or a row-exact window's rows each, as oMLX's decode steps select: the row's head scores
    against its own completed blocks (the gathered arms' product on a QSAKVCache with text positions, else the masked
    arms' one-row product per head), the top blocks by qsa_fast's decode kernel, the unfinished block's tail; a row
    within the budget every key up to it. A prefill's window (not ``whole``: rows of a longer call) as oMLX's gathered
    prompt path picks them, each row's top blocks and tail (qsa_fast's ``batched_causal_block_selection``). Other rows
    (a short prompt's; a window on another cache) by the indexer's mask over all of them, ``_pooled_selection_mask``."""
    ratio, topk, hd = ix.compress_ratio, ix.block_topk, ix.head_dim
    q = qsa_rows.index_queries(ix, qk, S, position_ids)                                  # [1, heads, R, hd]
    pooled = cache.pooled_indexer_keys(ratio, ix.k_layernorm, ix._apply_rope, cache_tag=ix)
    qsa = qsa_rows.sibling(ix, "qsa_fast")
    if row_exact:
        gathered = type(cache) is lang.QSAKVCache and (position_ids is None or position_ids.ndim == 2)
        rows = []
        for r in range(R):
            keys = S - R + r + 1
            blocks = keys // ratio
            if blocks <= topk:
                rows.append(mx.arange(keys, dtype=mx.int32))
                continue
            qr = q[:, :, r:r + 1]
            head = qsa._portable_indexer_head_scores(qr.transpose(0, 2, 1, 3), pooled[:, :blocks], hd) if gathered \
                else qr.astype(mx.float32) @ pooled[:, None, :blocks].astype(mx.float32).swapaxes(-1, -2)
            tokens = qsa.decode_block_selection_tokens(head, head_dim=hd, key_tokens=keys, compress_ratio=ratio,
                                                       block_topk=topk)
            if tokens is None:
                break
            rows.append(tokens.reshape(-1).astype(mx.int32))
        else:
            if R == 1:
                return rows[0][None], None
            n = (topk + 1) * ratio          # a row attends at most its block_topk blocks and an unfinished one's tail
            return (mx.stack([mx.pad(t, (0, n - t.shape[0])) for t in rows]),
                    mx.stack([mx.arange(n) < t.shape[0] for t in rows]))
    if not whole:
        return qsa_rows.batched_selection(ix, q, pooled, S)
    mask = ix._pooled_selection_mask(q, pooled[:, :S // ratio], S - R, S).reshape(R, S)
    # The keys a row attends first, then others (not attended) to fill the width.
    n = min(S, (topk + 1) * ratio)
    keys = mx.argpartition(-mask.astype(mx.int32), kth=n - 1, axis=-1)[:, :n].astype(mx.int32)
    return keys, mx.take_along_axis(mask, keys, axis=-1)


def install(session: CaptureSession, model: nn.Module) -> None:
    cfg = session.config
    inner = generic.text_model(model)
    session.n_layers = len(inner.layers)
    mixer = inner["hyper_connection_mixer"]
    hc_count = inner.args.hc_count
    # The recorded residual is the mixer output, which the head reads directly.
    session.readout = generic.lm_head(model)
    session.streams_to_resid = mixer
    session.hc_count = hc_count

    # A layer reads its residual (``a[0]``, the embedding's streams at layer 0) with the previous layer's write still
    # pending (the ``write`` keyword, None once applied); its output streams less the streams it read are what it wrote
    # (``resid_write_norm``). When the forward hands a layer the previous one's output as it was (the same arrays), the
    # streams recorded for that output are its input, so a decode step builds each layer's streams once: they are the
    # ones the layer's first hyper-connection made applying that write (its second output; its kernel rounds as
    # apply_write does), so a short step's layer is recorded when the next one has run, the last at the step's end. The
    # previous recorded layer's output parts and streams are kept in ``session.carry``, which the step's end empties.
    def record_last(carry: dict, written=None) -> None:
        if "parts" in carry and carry.get("streams") is None:
            carry["streams"] = session.select(apply_write(carry["parts"]) if written is None else written)
            session.record_streams(carry["layer"], carry["streams"], carry.pop("before"))
    session.on_flush(record_last)

    def on_mix(_m, _a, k, out):
        # A prompt chunk's is not kept (~134 MB at 8,192 tokens): its layers are recorded as they run (on_layer).
        if session.active and k.get("write") is not None and out[1].shape[1] <= BATCH_MAX_TOKENS:
            session.carry["written"] = out[1]

    for i, layer in enumerate(inner.layers):
        if session.wants_layer(i):
            if "attn_hyper_connection" in layer:
                session.hook(layer["attn_hyper_connection"], on_mix)

            def on_layer(_m, a, k, out, i=i):
                if not session.active:
                    return
                carry = session.carry
                read = (a[0], *(k.get("write") or ()))
                done = carry.get("parts", ())
                same = len(read) == len(done) and all(x is y for x, y in zip(read, done))
                written = carry.pop("written", None)
                record_last(carry, written if same else None)
                before = carry["streams"] if same else session.select(apply_write(read))
                carry.update(layer=i, before=before, parts=out if isinstance(out, tuple) else (out,), streams=None)
                if a[0].shape[1] > BATCH_MAX_TOKENS:        # a prompt chunk's: reduced layer by layer
                    record_last(carry)
            session.hook(layer, on_layer)

    if cfg.router:
        # oMLX's fused decode router reads gate.weight directly, so a hook on mlp.gate misses decode steps: the
        # logits are recomputed from the MoE block's actual input (its rule: routing.py). MTP verify windows call
        # the MoE through _VERIFIER._feed_forward, bypassing mlp.__call__; its input is mlp_hyper_connection's output.
        generic.install_router(session, inner, "mlp_hyper_connection" if mtp_decode(model) else None)
    missing = _qsa_missing(inner)
    if missing:
        log.warning("metalscope: no attention recorded on %s: its QSA lacks %s (an oMLX update renamed them?)",
                    type(model).__name__, ", ".join(missing))
    else:
        generic.install_attention(session, inner, _qsa_keys)

    if cfg.logits_topk:
        session.hook(model, generic.output_hook(session, generic.vocab_size(model)))
