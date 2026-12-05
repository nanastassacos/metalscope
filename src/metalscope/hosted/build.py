"""What `ds4 install` and `llama install` share: the engine's repository at the commit metalscope's patch is made for,
with the patch applied (``git am``), in a checkout install made itself; a stamp in it naming the commit and the patch's
hash once it is built, so the build is redone only when either changed. Each engine's build.py adds its tools and
its build step."""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path
from typing import Optional

from .. import config

STAMP = ".metalscope-build.json"
GIT = ["git", "-c", "user.name=metalscope", "-c", "user.email=metalscope@localhost", "-c", "advice.detachedHead=false"]


def patch_id(patch: Path) -> str:
    return hashlib.sha256(patch.read_bytes()).hexdigest()[:16]


def stamped(d: Path, commit: str, patch: Path) -> bool:
    """Its stamp names ``commit`` and this ``patch``."""
    stamp = config.read_json(d / STAMP, {})
    return stamp.get("patch") == patch_id(patch) and stamp.get("commit") == commit


def stamp(d: Path, commit: str, patch: Path) -> None:
    config.atomic_write(d / STAMP, json.dumps(dict(commit=commit, patch=patch_id(patch))))


def run(cmd: list[str], cwd: Optional[Path] = None, log=print) -> None:
    log("  $ " + " ".join(cmd))
    r = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    if r.returncode != 0:
        tail = "\n".join((r.stdout + r.stderr).strip().splitlines()[-15:])
        raise SystemExit(f"failed: {' '.join(cmd)}\n{tail}")


def _own_checkout(d: Path, name: str, what: str, commit: str, by_hand: str) -> None:
    """Refused (SystemExit saying what to do) unless ``d`` is a checkout install made (its stamp, written as it clones)
    with nothing uncommitted: installing resets it to ``commit`` and removes its untracked files (ignored ones, the
    GGUFs, stay). An earlier install that stopped mid-patch is undone first (its changes are the patch's)."""
    if not (d / STAMP).exists():
        raise SystemExit(f"{d} is a {what} checkout `metalscope {name} install` did not make (no {STAMP}): installing "
                         f"would reset it to {commit[:7]} and remove its untracked files. Build it there yourself "
                         f"({by_hand}), pass another --dir, or --force to reset it")
    if (d / ".git" / "rebase-apply").exists():
        run(GIT + ["-C", str(d), "am", "--abort"], log=lambda *_: None)
    # Tracked files only: what is untracked in a checkout install made is its build's (the server, objects, the stamp).
    r = subprocess.run(["git", "-C", str(d), "status", "--porcelain", "--untracked-files=no"],
                       capture_output=True, text=True)
    changed = r.stdout.splitlines()
    if r.returncode != 0 or changed:
        what_changed = "\n".join("  " + ln for ln in changed[:10]) or (r.stderr.strip() or "git status failed")
        raise SystemExit(f"{d} has changes git has not committed, which installing would discard:\n{what_changed}\n"
                         f"commit or move them, or pass --force to discard them")


def _has_commit(d: Path, commit: str) -> bool:
    return subprocess.run(["git", "-C", str(d), "cat-file", "-e", f"{commit}^{{commit}}"],
                          capture_output=True).returncode == 0


def checkout(d: Path, source: str, commit: str, patch: Path, *, name: str, what: str, by_hand: str, force: bool,
             keep: tuple = (), log=print) -> None:
    """``d`` at ``commit`` of ``source`` (its repository, or a local clone) with ``patch`` applied. A new directory is
    cloned; an existing checkout is reset only when install made it and nothing in it is uncommitted (``force``:
    whatever it holds). ``keep``: untracked files the reset leaves (a build's objects); ignored ones always stay."""
    if not (d / ".git").is_dir():
        if d.exists() and any(d.iterdir()):
            raise SystemExit(f"{d} exists and is not a {what} checkout: remove it, or pass another directory")
        d.parent.mkdir(parents=True, exist_ok=True)
        log(f"fetching {what} from {source}")
        run(GIT + ["clone", "--quiet", source, str(d)], log=log)
        config.atomic_write(d / STAMP, json.dumps({}))          # made here: a later install may reset it (not built yet)
    else:
        if not force:
            _own_checkout(d, name, what, commit, by_hand)
        run(GIT + ["-C", str(d), "fetch", "--quiet", source], log=log)
    if (d / ".git" / "rebase-apply").exists():          # an earlier install stopped mid-patch
        run(GIT + ["-C", str(d), "am", "--abort"], log=lambda *_: None)
    if not _has_commit(d, commit):
        # Not on a branch the clone or fetch brought (rewritten or moved): asked for by its id.
        subprocess.run(GIT + ["-C", str(d), "fetch", "--quiet", source, commit], capture_output=True)
        if not _has_commit(d, commit):
            raise SystemExit(f"{what} commit {commit[:7]}, which this metalscope's patch is made for, is not in "
                             f"{source}: pass --source with a {what} clone that has it, or update metalscope")
    run(GIT + ["-C", str(d), "checkout", "--quiet", "--force", commit], log=log)
    run(GIT + ["-C", str(d), "clean", "-fdq", *(x for k in keep for x in ("-e", k)), "-e", STAMP], log=log)
    log(f"applying {patch.name} ({patch_id(patch)})")
    run(GIT + ["-C", str(d), "am", "--quiet", str(patch)], log=log)


def drift(d: Path, commit: str, patch: Path) -> Optional[str]:
    """How a hand-made checkout (no stamp: an engine's own clone named by its METALSCOPE_<ENGINE>_DIR) differs from
    ``commit`` with ``patch``; None when its HEAD is that commit with that patch's changes (git patch-id) and nothing
    git tracks is uncommitted, or when it is not a git checkout (nothing to compare)."""
    def git(*args: str, stdin: Optional[str] = None) -> str:
        r = subprocess.run(["git", "-C", str(d), *args], capture_output=True, text=True, input=stdin)
        return r.stdout if r.returncode == 0 else ""
    if not (d / ".git").exists():
        return None
    if subprocess.run(["git", "-C", str(d), "merge-base", "--is-ancestor", commit, "HEAD"],
                      capture_output=True).returncode != 0:
        return f"its HEAD is not on {commit[:7]}"
    ours = git("patch-id", "--stable", stdin=patch.read_text()).split()[:1]
    theirs = git("patch-id", "--stable", stdin=git("diff", commit, "HEAD")).split()[:1]
    if not ours or ours != theirs:
        return f"its HEAD is not {commit[:7]} + {patch.name}"
    changed = git("status", "--porcelain", "--untracked-files=no").splitlines()
    if changed:
        return f"{len(changed)} file{'s' * (len(changed) > 1)} changed since its last commit"
    return None
