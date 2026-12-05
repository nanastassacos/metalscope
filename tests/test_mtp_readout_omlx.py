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
    monkeypatch.setattr(CaptureSession, "_lens_reads", CaptureSession._lens_reads)        # put back after the test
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
    assert read() == 1 and len(session._pending) == 80        # ids and log-p for each of the 40 reads
