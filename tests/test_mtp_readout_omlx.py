"""patch_mtp_readout against oMLX's own verify routing (qwen35_verify_qmm, row_exact_qmv): a small QuantizedLinear,
row-exact armed as in a Qwen4 MTP verify forward. Skipped unless omlx is importable (run it under the app's Python):

    PYTHONPATH=.venv/lib/python3.11/site-packages scripts/omlx-python -m pytest -q tests/test_mtp_readout_omlx.py
"""

import mlx.core as mx
import mlx.nn as nn
import pytest

pytest.importorskip("omlx.patches")

from omlx.patches import qwen35_verify_qmm as qmm  # noqa: E402
from metalscope.capture import CaptureSession  # noqa: E402
from metalscope.config import CaptureConfig  # noqa: E402
from metalscope.omlx import patches, patches_mtp  # noqa: E402


def test_lens_reads_take_one_head_call_under_row_exact(monkeypatch):
    """40 lens reads (more than row-exact's 16 rows) are one batched head call with the patch, not one call per row;
    the forward's flags are as they were after."""
    qmm.apply_verify_qmm_patch()
    for name in ("_lens_reads", "_stream_reductions"):
        monkeypatch.setattr(CaptureSession, name, getattr(CaptureSession, name))        # put back after the test
    monkeypatch.setattr(CaptureSession, "_metalscope_patched_patch_mtp_readout", False, raising=False)
    monkeypatch.setattr(patches, "APPLIED", set())
    calls, real = [], nn.QuantizedLinear.__call__
    monkeypatch.setattr(nn.QuantizedLinear, "__call__", lambda self, x: calls.append(x.shape) or real(self, x))
    head = nn.QuantizedLinear.from_linear(nn.Linear(512, 4096, bias=False), group_size=64, bits=8)
    session = CaptureSession(CaptureConfig())
    session.readout = head
    reads = [("lens", i, 5, mx.random.normal((1, 1, 512)), 0) for i in range(40)]

    def read() -> int:
        calls.clear()
        session._pending = []
        qmm.set_verify_qmm_armed(True, row_exact=True)
        try:
            session._lens_reads(reads)
            mx.eval([r.value for r in session._pending])
            assert qmm.is_row_exact_armed() and not qmm._is_armed()
        finally:
            qmm.set_verify_qmm_armed(False)
        return len(calls)

    assert read() == 41                 # unpatched: the batched call, then one per row
    patches_mtp.patch_mtp_readout(qmm)
    assert read() == 1 and [(r.kind, len(r.layers)) for r in session._pending] == [("lens_ids", 40), ("lens_logp", 40)]


def test_the_streams_mixer_takes_one_call_a_projection_under_row_exact(monkeypatch):
    """The layers' streams (40 layers x a verify window's 3 rows) are mixed to their residuals in one batched call of
    each of the mixer's projections with the patch, not a call per row."""
    qmm.apply_verify_qmm_patch()
    for name in ("_lens_reads", "_stream_reductions"):
        monkeypatch.setattr(CaptureSession, name, getattr(CaptureSession, name))        # put back after the test
    monkeypatch.setattr(CaptureSession, "_metalscope_patched_patch_mtp_readout", False, raising=False)
    monkeypatch.setattr(patches, "APPLIED", set())
    calls, real = [], nn.QuantizedLinear.__call__
    monkeypatch.setattr(nn.QuantizedLinear, "__call__", lambda self, x: calls.append(x.shape) or real(self, x))
    session = CaptureSession(CaptureConfig())
    session.hc_count = 4
    session.streams_to_resid = nn.QuantizedLinear.from_linear(nn.Linear(2048, 512, bias=False), group_size=64, bits=8)
    S = mx.random.normal((40, 1, 3, 2048))

    def mix() -> int:
        calls.clear()
        session._pending = []
        qmm.set_verify_qmm_armed(True, row_exact=True)
        try:
            session._stream_reductions(list(range(40)), S)
            mx.eval([r.value for r in session._pending])
            assert qmm.is_row_exact_armed()
        finally:
            qmm.set_verify_qmm_armed(False)
        return len(calls)

    assert mix() == 121                 # unpatched: the batched call, then one per row
    patches_mtp.patch_mtp_readout(qmm)
    assert mix() == 1
