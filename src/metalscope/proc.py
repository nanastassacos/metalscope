"""A system tool's output without waiting on it past a deadline. lsof, footprint, vmmap and sample have hung
machine-wide (2026-12-18), stuck in the kernel: subprocess.run's timeout kills such a child and then waits for it,
so it hangs too. run_out kills it and leaves it."""

from __future__ import annotations

import subprocess
from typing import Optional

TOOL_TIMEOUT = 5.0     # seconds a quick tool (lsof, pgrep, ps, sysctl, vm_stat) gets


def run_out(cmd: list[str], timeout: float) -> Optional[str]:
    """``cmd``'s stdout as text; None when it cannot start or has not finished within ``timeout`` (killed, not
    waited for)."""
    try:
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL,
                             text=True)
    except OSError:
        return None
    try:
        return p.communicate(timeout=timeout)[0]
    except subprocess.TimeoutExpired:
        p.kill()
        return None
