"""``metalscope ds4 install``: antirez's ds4 at the commit the patch is made for, with metalscope's patch, built.

The patch (``metalscope.patch`` beside this file, ``git format-patch`` of the metalscope commits on that ds4 commit)
adds the capture and steering ds4 records for metalscope. It carries ds4's code as context, so ds4's MIT licence is
shipped beside it (``LICENSE.ds4``). The build lives outside the data home, under
``~/.local/share/metalscope/ds4`` (``METALSCOPE_DS4_DIR`` overrides it), and is redone only when the patch changed.
It needs git, make and Xcode's command-line tools (clang and the Metal framework); ds4 compiles its Metal kernels at
start, from ``metal/*.metal`` in the build directory. What install does is hosted/build.py's; here are ds4's facts.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

from ..hosted.build import Build

DS4_REPO = "https://github.com/antirez/ds4"
DS4_COMMIT = "99548747f7f05032182c660a87fd469537d78625"   # what metalscope.patch applies to
PATCH = Path(__file__).resolve().parent / "metalscope.patch"


def _check_tools() -> None:
    missing = [t for t in ("git", "make") if shutil.which(t) is None]
    if missing:
        raise SystemExit(f"{', '.join(missing)} not found: install Xcode's command-line tools (xcode-select --install)")
    if subprocess.run(["xcrun", "--find", "clang"], capture_output=True).returncode != 0:
        raise SystemExit("no clang: install Xcode's command-line tools (xcode-select --install)")


def _steps(d: Path, jobs: int, cuda: bool) -> list:
    """make in the checkout (no --cuda: install offers it only where the build takes it)."""
    _check_tools()
    return [(["make", f"-j{jobs}", "ds4-server"], d)]


BUILD = Build(name="ds4", what="ds4", repo=DS4_REPO, commit=DS4_COMMIT, patch=PATCH, server_path="ds4-server",
              needs=("metal",), keep=("*.o",), tools="git, make and Xcode's command-line tools", steps=_steps,
              by_hand="make ds4-server", hint=" (make)",
              use="`metalscope ds4 serve MODEL.gguf` runs it (models: {d}/download_model.sh, e.g. "
                  "./download_model.sh qwen38-q4k)")
