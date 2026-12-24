"""No file of the public tree mentions a path the public tree leaves out (.publish-exclude): a link, a backticked path
or a comment's pointer there would be dead for every public reader."""

import os
import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
EXCLUDE = ROOT / ".publish-exclude"

# Mentions a public file needs, by (file, text on the line): each with why.
ALLOWED = {
    (".gitignore", "!experiments/reports/"): "a rule keeping the private repository's reports tracked, not a link",
    ("pyproject.toml", "tests/test_make_public_tree.py"): "the sdist leaves the private repository's tests out",
}
SKIP_PARTS = {"node_modules", "dist", ".git", ".venv", "__pycache__", ".pytest_cache", ".claude", "build"}
SKIP_NAMES = {"uv.lock", "package-lock.json"}
FIXTURE_DATA = {".json", ".jsonl", ".bin", ".npz", ".safetensors"}


def _excluded() -> list[str]:
    lines = (line.strip() for line in EXCLUDE.read_text().splitlines())
    return [line.strip("/") for line in lines if line and not line.startswith("#")]


def _tracked() -> list[str] | None:
    """The checkout's tracked files, or None outside a git checkout."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    try:
        out = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, env=env, capture_output=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return None
    return [p for p in out.decode().split("\0") if p]


def _walked() -> list[str]:
    files = []
    for top, dirs, names in os.walk(ROOT):
        dirs[:] = [d for d in dirs if d not in SKIP_PARTS]
        files += [Path(top, n).relative_to(ROOT).as_posix() for n in names]
    return files


def _pattern(entry: str, is_dir: bool) -> re.Pattern:
    """A directory as `entry/` (so the word "experiments" in prose passes), a file by its name, either after
    a path's start (`../`, a backtick, a space), never inside a longer name."""
    token = entry + "/" if is_dir else entry.rsplit("/", 1)[-1]
    return re.compile(r"(?<![\w-])" + re.escape(token) + (r"" if is_dir else r"(?![\w-])"))


def _public(files: list[str], excluded: list[str]) -> list[str]:
    own = Path(__file__).resolve().relative_to(ROOT).as_posix()   # its ALLOWED quotes the lines it allows
    out = []
    for f in files:
        parts = f.split("/")
        if f == own or any(f == e or f.startswith(e + "/") for e in excluded):
            continue
        if SKIP_PARTS.intersection(parts) or parts[-1] in SKIP_NAMES:
            continue
        if "fixtures" in parts and Path(f).suffix in FIXTURE_DATA:
            continue
        out.append(f)
    return out


@pytest.mark.skipif(not EXCLUDE.exists(), reason="no .publish-exclude: not the private repository (an sdist)")
def test_no_public_file_mentions_an_excluded_path():
    excluded = _excluded()
    files = _tracked()
    if files is None:
        files = _walked()
    dirs = {e for e in excluded if (ROOT / e).is_dir() or any(f.startswith(e + "/") for f in files)}
    patterns = [(e, _pattern(e, e in dirs)) for e in excluded]
    found, used = [], set()
    for f in _public(files, excluded):
        try:
            data = (ROOT / f).read_bytes()
        except OSError:
            continue
        if b"\0" in data:
            continue
        try:
            text = data.decode()
        except UnicodeDecodeError:
            continue
        for n, line in enumerate(text.splitlines(), 1):
            for entry, pattern in patterns:
                if not pattern.search(line):
                    continue
                allowed = [key for key in ALLOWED if key[0] == f and key[1] in line]
                if allowed:
                    used.update(allowed)
                else:
                    found.append(f"{f}:{n}: mentions {entry}: {line.strip()[:120]}")
    assert not found, "public files mention paths the public tree leaves out:\n" + "\n".join(found)
    assert used == set(ALLOWED), f"allowed mentions no longer there: {sorted(set(ALLOWED) - used)}"
