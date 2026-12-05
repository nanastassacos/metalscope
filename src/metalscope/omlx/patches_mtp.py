"""oMLX patches for MTP (multi-token prediction) decode.

With MTP on, oMLX runs its verify forwards outside the scheduler's normal decode
step and keeps primed prompt snapshots of its own. These patches keep those
forwards traced and steered, and keep steered KV out of shared caches.
patches._patch_engine applies them when an MTP-decoding model attaches
(mtp.mtp_decode), after oMLX's own MTP patches are in place.
patch_mtp_verify is for the Qwen3.5 family only; the rest serve every MTP
model (Qwen3.5 family, Flash Next).
"""

from __future__ import annotations

import functools
import logging

from ..hooks import run_hooks
from ..live import MANAGER
from .patches import _apply, _batch_rows, _current, _patched, _safe

log = logging.getLogger("metalscope")


def patch_mtp_next() -> None:
    """GenerationBatch.next: select the traced rows once for the whole call.

    oMLX's Lightning MTP replaces next() and runs its verify forwards itself,
    never through _step, so the _step wrapper alone would record nothing.
    Applied after oMLX's MTP patch has wrapped next(), so this wraps the MTP
    version. Models without MTP never get it.
    """
    from mlx_lm.generate import GenerationBatch as batch_cls
    if _patched(batch_cls, "patch_mtp_next"):
        return
    orig_next = batch_cls.next

    @functools.wraps(orig_next)
    def next(self, *a, **k):
        found = _batch_rows(self)
        if found is None or not found[0].mtp:
            return orig_next(self, *a, **k)
        tracer, rids, sched = found

        def prompts():      # the prompt tail can be prefilled inside next(), with logits
            for rid in rids:
                req = sched.requests.get(rid) if MANAGER.is_traced(rid) else None
                if req is not None:
                    ids = req.prompt_token_ids or ()
                    MANAGER.note_prompt(rid, len(ids), prompt=ids if getattr(tracer, "records_attn", bool)() else None, tracer=tracer)
        _safe(prompts)
        # Verify windows count as decode for steer.py's positions. A window can
        # carry a prefilled prompt tail, which is then steered as decode too.
        _safe(MANAGER.rows_for, tracer, rids, "decode")
        _current.outer_rows = True
        try:
            return orig_next(self, *a, **k)
        finally:
            _current.outer_rows = False
            _safe(MANAGER.clear_rows, tracer)

    _apply("patch_mtp_next", (batch_cls, dict(next=next)))
    log.info("metalscope: MTP decode tracing enabled")


def patch_mtp_verify(cls=None) -> None:
    """Qwen3_5BatchInvariantForward._layer and ``_attention`` (mlx-vlm), for the Qwen3.5 family (``qwen3_5``,
    ``qwen3_5_moe``; e.g. Qwen3.8 27B, dense). Its MTP verify windows compute each decoder layer's output in
    ``_layer``, and its attention's in ``_attention``, without calling either module, so their hooks (capture,
    steering; the attention capture's) never run. This runs them on what those return, as the modules' own calls
    would. oMLX wraps ``_layer`` before the model loads and this wraps it at attach, so oMLX's fused path (which
    calls ``_attention`` too) is covered. Flash Next's verify windows call their layers and do not need it; its
    attention calls ``_attention`` from inside its own call, whose hooks then find nothing left to do."""
    if cls is None:
        from mlx_vlm.models.qwen3_5.speculative_verifier import Qwen3_5BatchInvariantForward as cls
    if _patched(cls, "patch_mtp_verify"):
        return
    orig, orig_attention = cls._layer, cls._attention

    @functools.wraps(orig)
    def _layer(self, layer, hidden, *a, **k):
        return run_hooks(layer, (hidden, *a), k, orig(self, layer, hidden, *a, **k))

    @functools.wraps(orig_attention)
    def _attention(self, attention, x, *a, **k):         # (x, mask, cache, position_ids, position_embeddings)
        return run_hooks(attention, (x, *a), k, orig_attention(self, attention, x, *a, **k))

    _apply("patch_mtp_verify", (cls, dict(_layer=_layer, _attention=_attention)))


def patch_mtp_readout(qmm=None) -> None:
    """CaptureSession._lens_reads runs with oMLX's verify routing off. A verify forward arms it for its own
    ``nn.QuantizedLinear`` calls (qwen35_verify_qmm.set_verify_qmm_armed), and the lens reads run inside that forward
    (the step closer hooks the model's call). Armed row-exact (Qwen4) turns a call of more than 16 rows into one call
    per row, so a read batched over the LM head (capture.LENS_BATCH_ROWS) read the whole head once per row: 20 layers
    read took a parked MTP step from ~11 to ~48 ms on Qwen4 35B, and oMLX then kept that as its loop tax, holding MTP
    back after tracing stopped (experiments/reports/mtp-tracing.md)."""
    from ..capture import CaptureSession
    if qmm is None:
        from omlx.patches import qwen35_verify_qmm as qmm
    if _patched(CaptureSession, "patch_mtp_readout"):
        return
    orig, _ = CaptureSession._lens_reads, qmm._ROUTE_ARMED     # read now: a name oMLX dropped fails the attach

    @functools.wraps(orig)
    def _lens_reads(self, reads):
        state = qmm._ROUTE_ARMED
        armed = getattr(state, "value", False), getattr(state, "row_exact", False)
        state.value = state.row_exact = False
        try:
            return orig(self, reads)
        finally:
            state.value, state.row_exact = armed

    _apply("patch_mtp_readout", (CaptureSession, dict(_lens_reads=_lens_reads)))


def patch_mtp_tax(bg=None) -> None:
    """batch_generator._arm_std_tax_probe (oMLX's MTP patch). When MTP parks, oMLX times the standard steps that follow
    against the parked MTP step and keeps the ratio on the model as its loop tax (10 min to fade), the margin every
    later request's MTP must beat. A tracked request's steps carry the hooks' cost, more so in the MTP loop, which
    does not overlap host work with the GPU, so its ratio held MTP back for the untraced requests after it (parked
    after ~125 of 300 tokens on Qwen4 oQ4e, against none parked before). A tracked request's park measures nothing;
    it still parks, by the tax measured without it (experiments/reports/mtp-tracing.md)."""
    if bg is None:
        from omlx.patches.mlx_lm_mtp import batch_generator as bg
    if _patched(bg, "patch_mtp_tax"):
        return
    orig = bg._arm_std_tax_probe

    def tracked(gen_batch, uid):
        sched = getattr(_current, "scheduler", None)
        uids = getattr(gen_batch, "uids", None) or () if uid is None else (uid,)
        return sched is not None and any(MANAGER.is_traced(sched.uid_to_request_id.get(u)) for u in uids)

    @functools.wraps(orig)
    def _arm_std_tax_probe(gen_batch, t0_ms, uid=None, *a, **k):
        if MANAGER.requests and _safe(tracked, gen_batch, uid):
            return None
        return orig(gen_batch, t0_ms, uid, *a, **k)

    _apply("patch_mtp_tax", (bg, dict(_arm_std_tax_probe=_arm_std_tax_probe)))


def patch_mtp_priming(pp=None) -> None:
    """prompt_priming._publish_boundary_candidate (oMLX's MTP patch). MTP prompt priming publishes a prefix snapshot
    that a later request with the same prompt can restore. The store itself (``store_mtp_prefix_snapshot``) has no
    request id, but this function's context does, so steered requests' snapshots are skipped here."""
    if pp is None:
        from omlx.patches.mlx_lm_mtp import prompt_priming as pp
    if _patched(pp, "patch_mtp_priming"):
        return
    orig = pp._publish_boundary_candidate

    @functools.wraps(orig)
    def _publish_boundary_candidate(ctx, *a, **k):
        if _safe(MANAGER.kv_isolated, getattr(ctx, "request_id", None)):
            return None
        return orig(ctx, *a, **k)

    _apply("patch_mtp_priming", (pp, dict(_publish_boundary_candidate=_publish_boundary_candidate)))


def patch_mtp_reconcile(bg=None) -> None:
    """batch_generator._reconcile_mtp_to_standard (oMLX's MTP patch), which re-prefills a request's history into a
    fresh cache. Those tokens are not served the way the steer asked: outside a row-set forward they are not steered
    at all, and inside MTP next() they run as decode forwards and get the decode-time add. So each steered request
    among them is marked partial (steer.py)."""
    if bg is None:
        from omlx.patches.mlx_lm_mtp import batch_generator as bg
    if _patched(bg, "patch_mtp_reconcile"):
        return
    orig = bg._reconcile_mtp_to_standard

    def partial(gen_batch):
        sched = getattr(_current, "scheduler", None)
        if sched is not None:
            for uid in gen_batch.uids:
                MANAGER.steer_partial(sched.uid_to_request_id.get(uid))

    @functools.wraps(orig)
    def _reconcile_mtp_to_standard(gen_batch, state, *a, **k):
        if MANAGER.requests:
            _safe(partial, gen_batch)
        return orig(gen_batch, state, *a, **k)

    _apply("patch_mtp_reconcile", (bg, dict(_reconcile_mtp_to_standard=_reconcile_mtp_to_standard)))
