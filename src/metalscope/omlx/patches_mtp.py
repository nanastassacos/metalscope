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
from .patches import _apply, _batch_rows, _current, _note, _patched, _safe, _select

log = logging.getLogger("metalscope")


def patch_mtp_next() -> None:
    """GenerationBatch.next and ``extend``: select the traced rows once for the whole call.

    oMLX's Lightning MTP replaces next() and runs its verify forwards itself,
    never through _step, so the _step wrapper alone would record nothing. It
    replaces extend() too, which a request joining the batch goes through: each
    reply's last token, still outside its cache, is fed there before the rows
    are joined (after a rejected draft, the token in its place). Applied after
    oMLX's MTP patch has wrapped both, so this wraps the MTP versions. Models
    without MTP never get it.
    """
    from mlx_lm.generate import GenerationBatch as batch_cls
    if _patched(batch_cls, "patch_mtp_next"):
        return

    def selected(orig):
        @functools.wraps(orig)
        def run(self, *a, **k):
            found = _batch_rows(self)
            if found is None or not found[0].mtp:
                return orig(self, *a, **k)
            tracer, rids, sched = found

            def prompts():      # the prompt tail can be prefilled inside next(), with logits
                for rid in rids:
                    req = sched.requests.get(rid) if MANAGER.is_traced(rid) else None
                    if req is not None:
                        _note(req, tracer)
            _safe(prompts)
            # Verify windows count as decode for steer.py's positions. A window can
            # carry a prefilled prompt tail, which is then steered as decode too.
            _safe(MANAGER.rows_for, tracer, rids, "decode")
            _current.outer_rows = list(self.uids)
            try:
                return orig(self, *a, **k)
            finally:
                _current.outer_rows = None
                _safe(MANAGER.clear_rows, tracer)
        return run

    _apply("patch_mtp_next", (batch_cls, dict(next=selected(batch_cls.next), extend=selected(batch_cls.extend))))
    log.info("metalscope: MTP decode tracing enabled")


def patch_mtp_rows(bg=None) -> None:
    """batch_generator's ``_set_singleton_mrope_delta`` and ``_set_batched_mrope_deltas`` (oMLX's MTP patch), which it
    calls ahead of every forward inside next() and extend() with the requests about to run. With two requests at once
    next() also runs some alone (a window of another width, the one token at a cache block's boundary): the rows
    patch_mtp_next selected for the whole batch would then be another request's, so they are selected again for those
    named here."""
    if bg is None:
        from omlx.patches.mlx_lm_mtp import batch_generator as bg
    if _patched(bg, "patch_mtp_rows"):
        return
    orig_one, orig_batch = bg._set_singleton_mrope_delta, bg._set_batched_mrope_deltas

    @functools.wraps(orig_one)
    def _set_singleton_mrope_delta(gen_batch):
        _select(gen_batch, gen_batch.uids)
        return orig_one(gen_batch)

    @functools.wraps(orig_batch)
    def _set_batched_mrope_deltas(gen_batch, uids):
        _select(gen_batch, uids)
        return orig_batch(gen_batch, uids)

    _apply("patch_mtp_rows", (bg, dict(_set_singleton_mrope_delta=_set_singleton_mrope_delta,
                                       _set_batched_mrope_deltas=_set_batched_mrope_deltas)))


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
    """CaptureSession._lens_reads and ``_stream_reductions`` run with oMLX's verify routing off. A verify forward arms
    it for its own ``nn.QuantizedLinear`` calls (qwen35_verify_qmm.set_verify_qmm_armed), and the lens reads run inside
    that forward (the step closer hooks the model's call). Armed row-exact (Qwen4) turns a call of more than
    16 rows into one call per row, so a read batched over the LM head (capture.LENS_BATCH_ROWS) read the whole head once
    per row: 20 layers read took a parked MTP step from ~11 to ~48 ms on Qwen4 35B, and oMLX then kept that as its loop
    tax, holding MTP back after tracing stopped. The same for the mixer that turns every layer's streams into its
    residual (``streams_to_resid``, 40 layers x the window's rows): a call per row of both its projections."""
    from ..capture import CaptureSession
    if qmm is None:
        from omlx.patches import qwen35_verify_qmm as qmm
    if _patched(CaptureSession, "patch_mtp_readout"):
        return
    _ = qmm._ROUTE_ARMED     # read now: a name oMLX dropped fails the attach

    def unrouted(orig):
        @functools.wraps(orig)
        def run(self, *a, **k):
            state = qmm._ROUTE_ARMED
            armed = getattr(state, "value", False), getattr(state, "row_exact", False)
            state.value = state.row_exact = False
            try:
                return orig(self, *a, **k)
            finally:
                state.value, state.row_exact = armed
        return run

    _apply("patch_mtp_readout", (CaptureSession, dict(
        _lens_reads=unrouted(CaptureSession._lens_reads),
        _stream_reductions=unrouted(CaptureSession._stream_reductions))))


def patch_mtp_tax(bg=None) -> None:
    """batch_generator._arm_std_tax_probe (oMLX's MTP patch). When MTP parks, oMLX times the standard steps that follow
    against the parked MTP step and keeps the ratio on the model as its loop tax (10 min to fade), the margin every
    later request's MTP must beat. A tracked request's steps carry the hooks' cost, more so in the MTP loop, which
    does not overlap host work with the GPU, so its ratio held MTP back for the untraced requests after it (parked
    after ~125 of 300 tokens on Qwen4 oQ4e, against none parked before). A tracked request's park measures nothing;
    it still parks, by the tax measured without it."""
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


def patch_mtp_reconcile(bg=None) -> None:
    """batch_generator._reconcile_mtp_to_standard (oMLX's MTP patch), which re-prefills a request's history into a
    fresh cache. Those tokens are not served the way the steer asked: outside a row-set forward they are not steered
    at all, and inside MTP next() or extend() they run as decode forwards and get the decode-time add. So each steered
    request among them is marked partial (steer.py). So is a traced one's trace: its records there are a long prompt
    chunk's (no attention, the lenses on the last rows), in place of what its prompt's and reply's rows held, or, with
    no rows selected, none (TraceManager.lose_forward: a rejected draft's are cut)."""
    if bg is None:
        from omlx.patches.mlx_lm_mtp import batch_generator as bg
    if _patched(bg, "patch_mtp_reconcile"):
        return
    orig = bg._reconcile_mtp_to_standard

    def partial(gen_batch):
        sched = getattr(_current, "scheduler", None)
        if sched is not None:
            for uid in gen_batch.uids:
                rid = sched.uid_to_request_id.get(uid)
                MANAGER.steer_partial(rid)
                if getattr(_current, "outer_rows", None) is not None:
                    MANAGER.mark_partial(rid, "MTP read the prompt and the reply so far again: those rows' attention, "
                                         "and all but the last rows' lenses, are not kept")
                else:
                    MANAGER.lose_forward([rid], "MTP read the prompt and the reply so far again, unrecorded")

    @functools.wraps(orig)
    def _reconcile_mtp_to_standard(gen_batch, state, *a, **k):
        if MANAGER.requests:
            _safe(partial, gen_batch)
        return orig(gen_batch, state, *a, **k)

    _apply("patch_mtp_reconcile", (bg, dict(_reconcile_mtp_to_standard=_reconcile_mtp_to_standard)))
