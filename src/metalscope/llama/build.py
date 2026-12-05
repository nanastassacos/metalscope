"""``metalscope llama install``: llama.cpp at the commit the patch is made for, with metalscope's patch, built.

The patch (``metalscope.patch`` beside this file, ``git format-patch`` of the metalscope commit on that llama.cpp
commit) adds the capture and steering llama-server records for metalscope (docs/capture-format.md). The build lives
under ``~/.local/share/metalscope/llama`` (``METALSCOPE_LLAMA_DIR`` names another, an existing build of one's own
included) and is redone only when the patch changed. It needs git and cmake, and a C++ compiler: Xcode's command-line
tools on a Mac (Metal), and on Linux with ``--cuda`` the CUDA toolkit.
"""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path
from typing import Optional

from .. import config
from ..hosted import build as shared
from ..hosted.build import STAMP

LLAMA_REPO = "https://github.com/ggml-org/llama.cpp"
LLAMA_COMMIT = "59b716523f1ba73be12a9f0f51eb4c072b7fa523"   # b12973: what metalscope.patch applies to
PATCH = Path(__file__).resolve().parent / "metalscope.patch"
CMAKE_FLAGS = ["-DCMAKE_BUILD_TYPE=Release", "-DLLAMA_BUILD_TESTS=OFF", "-DLLAMA_BUILD_EXAMPLES=OFF",
               "-DLLAMA_BUILD_SERVER=ON"]


def build_dir() -> Path:
    """Where ``llama install`` builds: METALSCOPE_LLAMA_DIR, else ~/.local/share/metalscope/llama."""
    return Path(config.env("LLAMA_DIR") or "~/.local/share/metalscope/llama").expanduser()


def patch_id() -> str:
    return shared.patch_id(PATCH)


def exe(d: Path) -> Path:
    """The server a build in ``d`` runs (cmake's build/bin)."""
    return d / "build" / "bin" / "llama-server"


def built(d: Path) -> bool:
    return exe(d).exists()


def current(d: Path) -> bool:
    """Built from this metalscope's patch (its stamp names the patch's hash)."""
    return built(d) and shared.stamped(d, LLAMA_COMMIT, PATCH)


def pin() -> str:
    return f"llama.cpp {LLAMA_COMMIT[:7]} + {PATCH.name} {patch_id()}"


def drift(d: Path) -> Optional[str]:
    return shared.drift(d, LLAMA_COMMIT, PATCH)


def refuse_stale() -> None:
    """SystemExit when the build ``llama serve`` would run is one ``llama install`` made (its stamp) from another patch
    or commit than this metalscope's. A hand-made build (no stamp: METALSCOPE_LLAMA_DIR at one's own checkout) is the
    user's to keep current (doctor says how it differs)."""
    d = build_dir()
    if built(d) and (d / STAMP).exists() and not current(d):
        raise SystemExit(f"metalscope's llama.cpp build is older than this metalscope: run metalscope llama install, "
                         f"then start again ({d} is not {pin()})")


def find_dir(explicit: Optional[Path] = None) -> Path:
    """The build ``llama serve`` runs: ``explicit`` (--llama-dir), else ``llama install``'s (or METALSCOPE_LLAMA_DIR's).
    SystemExit naming ``metalscope llama install`` when there is none, or when install's is older than this
    metalscope."""
    if explicit is not None:
        d = explicit.expanduser().resolve()
        if not built(d):
            raise SystemExit(f"{d} has no build/bin/llama-server: build it there, or run `metalscope llama install`")
        return d
    if built(build_dir()):
        refuse_stale()
        return build_dir()
    raise SystemExit("no llama.cpp build: `metalscope llama install` fetches llama.cpp and builds it with "
                     "metalscope's patch")


def cmake() -> str:
    found = shutil.which("cmake")
    if found is None:
        raise SystemExit("cmake not found: brew install cmake (or uv tool install cmake)")
    return found


def configure_args(d: Path, cuda: bool) -> list[str]:
    """cmake's configure step: Metal on a Mac (llama.cpp's default there), CUDA on Linux when asked."""
    if cuda and sys.platform == "darwin":
        raise SystemExit("--cuda is for Linux with an NVIDIA card; a Mac builds with Metal")
    return ["-S", str(d), "-B", str(d / "build"), *CMAKE_FLAGS, *(["-DGGML_CUDA=ON"] if cuda else [])]


def install(d: Optional[Path] = None, source: str = LLAMA_REPO, force: bool = False, jobs: Optional[int] = None,
            cuda: bool = False, log=print) -> Path:
    """Fetch llama.cpp (``source``: its repository, or a local clone) at LLAMA_COMMIT into ``d``, apply the patch and
    build llama-server. Nothing is done when ``d`` already holds this patch's build (``force`` redoes it). An existing
    checkout is reset only when ``llama install`` made it and nothing in it is uncommitted (``force``: whatever it
    holds)."""
    d = (d or build_dir()).expanduser()
    if not force and current(d):
        log(f"llama.cpp is built with this metalscope's patch at {d}")
        return d
    from ..backends import servers_from
    running = servers_from("llama", d)
    if running:
        raise SystemExit(f"llama-server runs from {d} (pid {running[0]}): stop it first (metalscope llama stop), then "
                         "install again")
    if shutil.which("git") is None:
        raise SystemExit("git not found: install it (on a Mac: xcode-select --install)")
    tool = cmake()
    args = configure_args(d, cuda)
    shared.checkout(d, source, LLAMA_COMMIT, PATCH, name="llama", what="llama.cpp", force=force, log=log,
                    by_hand=f"git am {PATCH}, then cmake --build build --target llama-server")
    log("building llama-server (a few minutes)")
    shared.run([tool, *args], log=log)
    shared.run([tool, "--build", str(d / "build"), "--config", "Release", "-j", str(jobs or os.cpu_count() or 8),
                "--target", "llama-server"], log=log)
    if not built(d):
        raise SystemExit(f"cmake finished but {exe(d)} is missing")
    shared.stamp(d, LLAMA_COMMIT, PATCH)
    log(f"llama.cpp built at {d}: `metalscope llama MODEL.gguf` serves a model with it")
    return d
