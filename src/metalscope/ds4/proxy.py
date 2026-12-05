"""``metalscope ds4 serve``: ds4-server (the metalscope build, which takes a request's "scope" options) on a private
port and metalscope's proxy (hosted/proxy.py) on the public one."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Optional

from ..hosted import proxy as hosted
from ..hosted.proxy import launch
from . import build
from .host import HOST


def start_ds4(ds4_dir: Path, gguf: Path, port: int, extra: list[str], log_path: Path) -> subprocess.Popen:
    """ds4-server from its checkout (it reads metal/*.metal relative to the working directory), opening a request's
    scope files only in metalscope's scope directory (--scope-dir)."""
    exe = build.exe(ds4_dir)
    if not exe.exists():
        raise SystemExit(f"{exe} not found: build the metalscope ds4 branch there first (make)")
    # Last, so it is the one ds4-server keeps whatever the options passed on hold.
    cmd = [str(exe), "-m", str(gguf), "--host", "127.0.0.1", "--port", str(port), *extra,
           "--scope-dir", str(HOST.scope_dir().resolve())]
    return launch(cmd, ds4_dir, log_path)


def serve(gguf: Path, name: Optional[str], port: int, ds4_dir: Path, ds4_port: int, extra: list[str]) -> None:
    d = ds4_dir.expanduser().resolve()
    hosted.serve(HOST, gguf, name, port, ds4_port, extra, lambda g, p, x, log: start_ds4(d, g, p, x, log))
