"""Helpers that import no MLX (the hosted tests use them, and test_mlx_free runs those tests with MLX refused):
draining a live-stream queue, waiting for saved traces, a served model's strength table."""

import json
import time

from metalscope import models


def drain(loop, q):
    import asyncio
    loop.run_until_complete(asyncio.sleep(0))
    out = []
    while not q.empty():
        out.append(q.get_nowait())
    return out


def wait_saved(mgr, n, timeout=5):
    end = time.time() + timeout
    while mgr.saved < n and time.time() < end:
        time.sleep(0.02)
    assert mgr.saved >= n


def write_norms(model, layers, value=10.0, streams=None):
    p = models.norms_path(model)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(dict(
        model=model, traces=["t"], layers={str(l): value for l in layers},
        streams={str(l): streams for l in layers} if streams else {}, hc_count=len(streams) if streams else 1)))
