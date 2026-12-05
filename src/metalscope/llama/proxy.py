"""``metalscope llama serve``: llama-server (the metalscope build) on a private port, one slot and no prompt cache,
METALSCOPE_SCOPE_DIR in its environment, and metalscope's proxy (hosted/proxy.py) on the public one."""

from __future__ import annotations

import logging
import os
import subprocess
from pathlib import Path
from typing import Optional

from ..hosted import proxy as hosted
from ..hosted.proxy import launch
from . import build
from .host import HOST, LAST, first

log = logging.getLogger("metalscope")


def start_llama(llama_dir: Path, gguf: Path, port: int, extra: list[str], log_path: Path) -> subprocess.Popen:
    """llama-server from its build: metalscope's defaults (first()), the options passed on, then metalscope's own
    (LAST), so they win (llama.cpp keeps an option's last value). Its environment holds no option (HOST.env) and opens
    a request's scope files only in metalscope's scope directory."""
    exe = build.exe(llama_dir)
    if not exe.exists():
        raise SystemExit(f"{exe} not found: run `metalscope llama install`, or build llama-server there")
    HOST.check_options(extra, gguf)
    HOST.gguf = gguf
    env = HOST.env(dict(os.environ))
    for k in sorted(set(os.environ) - set(env)):
        log.warning("metalscope: %s left out of llama-server's environment (options go after --)", k)
    cmd = [str(exe), *first(extra, gguf), *extra, "-m", str(gguf), "--port", str(port), *LAST]
    return launch(cmd, llama_dir, log_path, env=env)


def serve(gguf: Path, name: Optional[str], port: int, llama_dir: Path, llama_port: int, extra: list[str]) -> None:
    d = llama_dir.expanduser().resolve()
    hosted.serve(HOST, gguf, name, port, llama_port, extra, lambda g, p, x, lp: start_llama(d, g, p, x, lp))
