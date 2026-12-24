"""`metalscope top`: the front end, full-screen in a terminal of its own (frontends/top), watching every client's traced
replies on one server. It runs under node as one bundled file, frontends/top/dist/top.mjs: the wheel carries it
(`python -m metalscope.top` builds it before `uv build`); in a checkout it is built here with esbuild when the folder
has its dev packages (`npm install` there) and the sources, package.json or the installed pi-tui are newer.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path

TOP = Path(__file__).parent / "frontends" / "top"
BUNDLE = TOP / "dist" / "top.mjs"
# The bundle is an ES module; what it bundles still calls require.
BANNER = 'import { createRequire as __cr } from "node:module"; const require = __cr(import.meta.url);'
# The Node top needs (pi-tui's; top.ts says so too, for a bundle run by hand).
NODE_MIN = (22, 19)


def stale(bundle: Path = BUNDLE, src: Path = TOP) -> bool:
    """Whether `bundle` is missing or older than what goes into it: a TypeScript file beside it, its package.json, the
    pi-tui installed (its package.json: an `npm install` that changed it) or the lockfile where there is one."""
    if not bundle.exists():
        return True
    built = bundle.stat().st_mtime
    inputs = [*src.glob("*.ts"), src / "package.json", src / "package-lock.json",
              src / "node_modules" / "@earendil-works" / "pi-tui" / "package.json"]
    return any(p.exists() and p.stat().st_mtime > built for p in inputs)


def build(bundle: Path = BUNDLE, src: Path = TOP) -> None:
    """Bundle top.ts and all it imports into `bundle` (written beside it, then moved over it: a failed or interrupted
    build leaves the last one whole); SystemExit with esbuild's words when it fails."""
    esbuild = src / "node_modules" / ".bin" / "esbuild"
    bundle.parent.mkdir(exist_ok=True)
    tmp = bundle.with_name(f".{bundle.stem}.{os.getpid()}.mjs")
    try:
        done = subprocess.run([str(esbuild), str(src / "top.ts"), "--bundle", "--platform=node", "--format=esm",
                               "--log-level=warning", f"--outfile={tmp}", f"--banner:js={BANNER}"],
                              capture_output=True, text=True)
        if done.returncode:
            raise SystemExit(f"building {bundle} failed:\n{done.stderr.strip()}")
        os.replace(tmp, bundle)
    finally:
        tmp.unlink(missing_ok=True)


def node_version(node: str) -> tuple[int, int] | None:
    """`node`'s major and minor version, None when it does not say."""
    try:
        out = subprocess.run([node, "--version"], capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    m = re.match(r"v(\d+)\.(\d+)", out.strip())
    return (int(m[1]), int(m[2])) if m else None


def run(url: str | None) -> None:
    need = ".".join(map(str, NODE_MIN))
    node = shutil.which("node")
    if not node:
        raise SystemExit(f"node is not on PATH: metalscope top needs Node {need} or later")
    have = node_version(node)
    if have is not None and have < NODE_MIN:
        raise SystemExit(f"metalscope top needs Node {need} or later; {node} is {'.'.join(map(str, have))}")
    if (TOP / "node_modules" / ".bin" / "esbuild").exists() and stale():
        build()
    if not BUNDLE.exists():
        raise SystemExit(f"no {BUNDLE}: in {TOP}, run `npm install`, then this again")
    os.execv(node, [node, str(BUNDLE), *([url] if url else [])])


if __name__ == "__main__":   # the release's step: the bundle the wheel carries
    build()
    print(BUNDLE)
