"""``metalscope llama install``: llama.cpp at the commit the patch is made for, with metalscope's patch, built.

The patch (``metalscope.patch`` beside this file, ``git format-patch`` of the metalscope commit on that llama.cpp
commit) adds the capture and steering llama-server records for metalscope (docs/capture-format.md). The build lives
under ``~/.local/share/metalscope/llama`` (``METALSCOPE_LLAMA_DIR`` names another, an existing build of one's own
included) and is redone only when the patch changed. It needs git and cmake, and a C++ compiler: Xcode's command-line
tools on a Mac (Metal), and on Linux with ``--cuda`` the CUDA toolkit. What install does is hosted/build.py's; here
are llama.cpp's facts.
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

from ..hosted.build import Build

LLAMA_REPO = "https://github.com/ggml-org/llama.cpp"
LLAMA_COMMIT = "3ea58b123c87a5a9f414fd9cd7476092655e6b8f"   # b13448: what metalscope.patch applies to
PATCH = Path(__file__).resolve().parent / "metalscope.patch"
CMAKE_FLAGS = ["-DCMAKE_BUILD_TYPE=Release", "-DLLAMA_BUILD_TESTS=OFF", "-DLLAMA_BUILD_EXAMPLES=OFF",
               "-DLLAMA_BUILD_SERVER=ON"]


def cmake() -> str:
    found = shutil.which("cmake")
    if found is None:
        raise SystemExit("cmake not found: brew install cmake (or uv tool install cmake)")
    return found


def configure_args(d: Path, cuda: bool) -> list[str]:
    """cmake's configure step: Metal on a Mac (llama.cpp's default there), CUDA on Linux when asked (off said
    explicitly: a CMake cache in ``d`` keeps an earlier build's choice)."""
    if cuda and sys.platform == "darwin":
        raise SystemExit("--cuda is for Linux with an NVIDIA card; a Mac builds with Metal")
    return ["-S", str(d), "-B", str(d / "build"), *CMAKE_FLAGS, "-DGGML_CUDA=ON" if cuda else "-DGGML_CUDA=OFF"]


def _steps(d: Path, jobs: int, cuda: bool) -> list:
    """cmake's configure step, then its build of llama-server."""
    if shutil.which("git") is None:
        raise SystemExit("git not found: install it (on a Mac: xcode-select --install)")
    tool = cmake()
    return [([tool, *configure_args(d, cuda)], None),
            ([tool, "--build", str(d / "build"), "--config", "Release", "-j", str(jobs), "--target", "llama-server"],
             None)]


BUILD = Build(name="llama", what="llama.cpp", repo=LLAMA_REPO, commit=LLAMA_COMMIT, patch=PATCH,
              server_path="build/bin/llama-server", tools="git, cmake and a C++ compiler", steps=_steps,
              by_hand="cmake --build build --target llama-server", cuda=True,
              use="`metalscope llama MODEL.gguf` serves a model with it")
