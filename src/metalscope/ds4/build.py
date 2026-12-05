"""``metalscope ds4 install``: antirez's ds4 at the commit the patch is made for, with metalscope's patch, built.

The patch (``metalscope.patch`` beside this file, ``git format-patch`` of the metalscope commits on that ds4 commit)
adds the capture and steering ds4 records for metalscope. It carries ds4's code as context, so ds4's MIT licence is
shipped beside it (``LICENSE.ds4``). The build lives outside the data home, under
``~/.local/share/metalscope/ds4`` (``METALSCOPE_DS4_DIR`` overrides it), and is redone only when the patch changed.
It needs git, make and Xcode's command-line tools (clang and the Metal framework); ds4 compiles its Metal kernels at
start, from ``metal/*.metal`` in the build directory.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path
from typing import Optional

from .. import config
from ..hosted import build as shared
from ..hosted.build import STAMP

DS4_REPO = "https://github.com/antirez/ds4"
DS4_COMMIT = "b3f50180ec2c7324892be1f50bc83555ccb8d5e7"   # what metalscope.patch applies to
PATCH = Path(__file__).resolve().parent / "metalscope.patch"


def build_dir() -> Path:
    """Where ``ds4 install`` builds: METALSCOPE_DS4_DIR, else ~/.local/share/metalscope/ds4."""
    return Path(config.env("DS4_DIR") or "~/.local/share/metalscope/ds4").expanduser()


def patch_id() -> str:
    return shared.patch_id(PATCH)


def exe(d: Path) -> Path:
    """The server a build in ``d`` runs."""
    return d / "ds4-server"


def built(d: Path) -> bool:
    return exe(d).exists() and (d / "metal").is_dir()


def current(d: Path) -> bool:
    """Built from this metalscope's patch (its stamp names the patch's hash)."""
    return built(d) and shared.stamped(d, DS4_COMMIT, PATCH)


def pin() -> str:
    """The build this metalscope runs, as doctor names it."""
    return f"ds4 {DS4_COMMIT[:7]} + {PATCH.name} {patch_id()}"


def drift(d: Path) -> Optional[str]:
    return shared.drift(d, DS4_COMMIT, PATCH)


def refuse_stale() -> None:
    """SystemExit when the build ``ds4 serve`` would run is one ``ds4 install`` made (its stamp) from another patch or
    commit than this metalscope's: its ds4-server may lack an option serve passes (--scope-dir) and would only exit
    while loading. A hand-made build (no stamp: METALSCOPE_DS4_DIR at one's own checkout) is the user's to keep
    current, as one --ds4-dir names."""
    d = build_dir()
    if built(d) and (d / STAMP).exists() and not current(d):
        raise SystemExit(f"metalscope's ds4 build is older than this metalscope: run metalscope ds4 install, then "
                         f"start again ({d} is not {pin()})")


def find_dir(explicit: Optional[Path] = None) -> Path:
    """The ds4 build ``ds4 serve`` runs: ``explicit`` (--ds4-dir), else the ``ds4 install`` build (a hand-made one:
    METALSCOPE_DS4_DIR). SystemExit naming ``metalscope ds4 install`` when there is none, or when install's build is
    older than this metalscope (refuse_stale)."""
    if explicit is not None:
        d = explicit.expanduser().resolve()
        if not built(d):
            raise SystemExit(f"{d} has no ds4-server: build it there (make), or run `metalscope ds4 install`")
        return d
    if built(build_dir()):
        refuse_stale()
        return build_dir()
    raise SystemExit("no ds4 build: `metalscope ds4 install` fetches ds4 and builds it with metalscope's patch")


def _check_tools() -> None:
    missing = [t for t in ("git", "make") if shutil.which(t) is None]
    if missing:
        raise SystemExit(f"{', '.join(missing)} not found: install Xcode's command-line tools (xcode-select --install)")
    if subprocess.run(["xcrun", "--find", "clang"], capture_output=True).returncode != 0:
        raise SystemExit("no clang: install Xcode's command-line tools (xcode-select --install)")


def install(d: Optional[Path] = None, source: str = DS4_REPO, force: bool = False, jobs: Optional[int] = None,
            log=print) -> Path:
    """Fetch ds4 (``source``: its repository, or a local clone) at DS4_COMMIT into ``d``, apply the patch and build
    ds4-server. Nothing is done when ``d`` already holds this patch's build (``force`` redoes it). An existing checkout
    is reset only when ``ds4 install`` made it and nothing in it is uncommitted (``force``: whatever it holds)."""
    d = (d or build_dir()).expanduser()
    if not force and current(d):
        log(f"ds4 is built with this metalscope's patch at {d}")
        return d
    from ..backends import servers_from
    running = servers_from("ds4", d)
    if running:                 # the rebuild resets the checkout and replaces its ds4-server and Metal kernels
        raise SystemExit(f"ds4-server runs from {d} (pid {running[0]}): stop it first (metalscope ds4 stop), then "
                         "install again")
    _check_tools()
    shared.checkout(d, source, DS4_COMMIT, PATCH, name="ds4", what="ds4", force=force, keep=("*.o",), log=log,
                    by_hand=f"git am {PATCH}, then make ds4-server")
    log("building ds4-server (a few minutes)")
    shared.run(["make", f"-j{jobs or os.cpu_count() or 8}", "ds4-server"], cwd=d, log=log)
    if not built(d):
        raise SystemExit(f"make finished but {exe(d)} is missing")
    shared.stamp(d, DS4_COMMIT, PATCH)
    log(f"ds4 built at {d}: `metalscope ds4 serve MODEL.gguf` runs it "
        f"(models: {d / 'download_model.sh'}, e.g. ./download_model.sh qwen38-q4k)")
    return d
