"""What `ds4 install` and `llama install` are, for every hosted engine: the engine's repository at the commit
metalscope's patch is made for, with the patch applied (``git am``), in a checkout install made itself; a stamp in it
naming the commit, the patch's hash and --cuda once it is built, so the build is redone only when one changed. Each
engine's build.py gives its facts as a ``Build``: its pin, its server's path, its tools and its build commands."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

from .. import config

STAMP = ".metalscope-build.json"
GIT = ["git", "-c", "user.name=metalscope", "-c", "user.email=metalscope@localhost", "-c", "advice.detachedHead=false"]
# (the build directory, the jobs to build with, --cuda) -> the build's commands, each (command, its working directory
# or None), once the tools they need are checked (SystemExit saying how to get them)
Steps = Callable[[Path, int, bool], list]


def run(cmd: list[str], cwd: Optional[Path] = None, log=print) -> None:
    log("  $ " + " ".join(cmd))
    r = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    if r.returncode != 0:
        tail = "\n".join((r.stdout + r.stderr).strip().splitlines()[-15:])
        raise SystemExit(f"failed: {' '.join(cmd)}\n{tail}")


def _has_commit(d: Path, commit: str) -> bool:
    return subprocess.run(["git", "-C", str(d), "cat-file", "-e", f"{commit}^{{commit}}"],
                          capture_output=True).returncode == 0


@dataclass
class Build:
    """A hosted engine's build: what ``<name> install`` makes, ``<name> serve`` runs and doctor checks. One per engine
    (its build.py's ``BUILD``, its Host's ``build``)."""

    name: str              # the engine: its command, METALSCOPE_<NAME>_DIR, ~/.local/share/metalscope/<name>
    what: str              # the engine as messages name it
    repo: str              # its repository (install's --source)
    commit: str            # the commit the patch applies to
    patch: Path            # metalscope's patch (git format-patch of its commits on ``commit``)
    server_path: str       # the server, in the build directory
    tools: str             # what install needs, as its help says
    steps: Steps           # the tools checked, then the build's commands
    by_hand: str           # building the server in one's own checkout, once the patch is applied
    use: str               # what install says once built: serving with it ({d}: the build directory)
    needs: tuple = ()      # directories a build holds besides its server
    keep: tuple = ()       # untracked files a rebuild leaves (its objects); ignored ones always stay
    hint: str = ""         # find_dir's refusal of a directory without the server: how to build it there
    cuda: bool = False     # install takes --cuda

    @property
    def server(self) -> str:
        return Path(self.server_path).name

    def build_dir(self) -> Path:
        """Where install builds: METALSCOPE_<NAME>_DIR, else ~/.local/share/metalscope/<name>."""
        return Path(config.env(f"{self.name.upper()}_DIR") or f"~/.local/share/metalscope/{self.name}").expanduser()

    def patch_id(self) -> str:
        return hashlib.sha256(self.patch.read_bytes()).hexdigest()[:16]

    def exe(self, d: Path) -> Path:
        """The server a build in ``d`` runs."""
        return d / self.server_path

    def built(self, d: Path) -> bool:
        return self.exe(d).exists() and all((d / n).is_dir() for n in self.needs)

    def current(self, d: Path, cuda: Optional[bool] = None) -> bool:
        """Built from this metalscope's patch (its stamp names the commit and the patch's hash); ``cuda`` given
        (install): and with CUDA or without as asked (an older stamp, without it: without)."""
        if not self.built(d):
            return False
        stamp = config.read_json(d / STAMP, {})
        return stamp.get("patch") == self.patch_id() and stamp.get("commit") == self.commit \
            and (cuda is None or bool(stamp.get("cuda", False)) == cuda)

    def pin(self) -> str:
        """The build this metalscope runs, as doctor names it."""
        return f"{self.what} {self.commit[:7]} + {self.patch.name} {self.patch_id()}"

    def refuse_stale(self) -> None:
        """SystemExit when the build ``serve`` would run is one install made (its stamp) from another patch or commit
        than this metalscope's: its server may lack an option serve passes and would only exit while loading. A
        hand-made build (no stamp: METALSCOPE_<NAME>_DIR at one's own checkout) is the user's to keep current (doctor
        says how it differs), as one --<name>-dir names."""
        d = self.build_dir()
        if self.built(d) and (d / STAMP).exists() and not self.current(d):
            raise SystemExit(f"metalscope's {self.what} build is older than this metalscope: run metalscope "
                             f"{self.name} install, then start again ({d} is not {self.pin()})")

    def find_dir(self, explicit: Optional[Path] = None) -> Path:
        """The build ``serve`` runs: ``explicit`` (--<name>-dir), else install's (a hand-made one:
        METALSCOPE_<NAME>_DIR). SystemExit naming ``metalscope <name> install`` when there is none, or when install's
        is older than this metalscope (refuse_stale)."""
        if explicit is not None:
            d = explicit.expanduser().resolve()
            if not self.built(d):
                raise SystemExit(f"{d} has no {self.server_path}: build it there{self.hint}, or run "
                                 f"`metalscope {self.name} install`")
            return d
        if self.built(self.build_dir()):
            self.refuse_stale()
            return self.build_dir()
        raise SystemExit(f"no {self.what} build: `metalscope {self.name} install` fetches {self.what} and builds it "
                         "with metalscope's patch")

    def drift(self, d: Path) -> Optional[str]:
        """How a hand-made checkout (no stamp: an engine's own clone named by its METALSCOPE_<NAME>_DIR) differs from
        the commit with the patch; None when its HEAD is that commit with that patch's changes (git patch-id) and
        nothing git tracks is uncommitted, or when it is not a git checkout (nothing to compare)."""
        def git(*args: str, stdin: Optional[str] = None) -> str:
            r = subprocess.run(["git", "-C", str(d), *args], capture_output=True, text=True, input=stdin)
            return r.stdout if r.returncode == 0 else ""
        if not (d / ".git").exists():
            return None
        if subprocess.run(["git", "-C", str(d), "merge-base", "--is-ancestor", self.commit, "HEAD"],
                          capture_output=True).returncode != 0:
            return f"its HEAD is not on {self.commit[:7]}"
        ours = git("patch-id", "--stable", stdin=self.patch.read_text()).split()[:1]
        theirs = git("patch-id", "--stable", stdin=git("diff", self.commit, "HEAD")).split()[:1]
        if not ours or ours != theirs:
            return f"its HEAD is not {self.commit[:7]} + {self.patch.name}"
        changed = git("status", "--porcelain", "--untracked-files=no").splitlines()
        if changed:
            return f"{len(changed)} file{'s' * (len(changed) > 1)} changed since its last commit"
        return None

    def install(self, d: Optional[Path] = None, source: Optional[str] = None, force: bool = False,
                jobs: Optional[int] = None, cuda: bool = False, log=print) -> Path:
        """Fetch the engine (``source``: its repository, or a local clone) at the commit into ``d``, apply the patch and
        build its server. Nothing is done when ``d`` already holds this patch's build with ``cuda`` as asked (``force``
        redoes it), once the build's tools and platform are checked (``steps``). An
        existing checkout is reset only when install made it and nothing in it is uncommitted (``force``: whatever it
        holds)."""
        d = (d or self.build_dir()).expanduser()
        steps = self.steps(d, jobs or os.cpu_count() or 8, cuda)
        if not force and self.current(d, cuda):
            log(f"{self.what} is built with this metalscope's patch at {d}")
            return d
        from ..backends import servers_from
        running = servers_from(self.name, d)
        if running:                 # the rebuild resets the checkout and replaces its server
            raise SystemExit(f"{self.server} runs from {d} (pid {running[0]}): stop it first (metalscope {self.name} "
                             "stop), then install again")
        self._checkout(d, source or self.repo, force, log)
        log(f"building {self.server} (a few minutes)")
        for cmd, cwd in steps:
            run(cmd, cwd=cwd, log=log)
        if not self.built(d):
            raise SystemExit(f"{Path(steps[-1][0][0]).name} finished but {self.exe(d)} is missing")
        config.atomic_write(d / STAMP, json.dumps(dict(commit=self.commit, patch=self.patch_id(), cuda=cuda)))
        log(f"{self.what} built at {d}: " + self.use.format(d=d))
        return d

    def _checkout(self, d: Path, source: str, force: bool, log=print) -> None:
        """``d`` at the commit of ``source`` with the patch applied. A new directory is cloned; an existing checkout is
        reset only when install made it and nothing in it is uncommitted (``force``: whatever it holds)."""
        commit, what = self.commit, self.what
        if not (d / ".git").is_dir():
            if d.exists() and any(d.iterdir()):
                raise SystemExit(f"{d} exists and is not a {what} checkout: remove it, or pass another directory")
            d.parent.mkdir(parents=True, exist_ok=True)
            log(f"fetching {what} from {source}")
            run(GIT + ["clone", "--quiet", source, str(d)], log=log)
            config.atomic_write(d / STAMP, json.dumps({}))          # made here: a later install may reset it (not built yet)
        else:
            if not force:
                self._own_checkout(d)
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
        run(GIT + ["-C", str(d), "clean", "-fdq", *(x for k in self.keep for x in ("-e", k)), "-e", STAMP], log=log)
        log(f"applying {self.patch.name} ({self.patch_id()})")
        run(GIT + ["-C", str(d), "am", "--quiet", str(self.patch)], log=log)

    def _own_checkout(self, d: Path) -> None:
        """Refused (SystemExit saying what to do) unless ``d`` is a checkout install made (its stamp, written as it
        clones) with nothing uncommitted: installing resets it to the commit and removes its untracked files (ignored
        ones, the GGUFs, stay). An earlier install that stopped mid-patch is undone first (its changes are the
        patch's)."""
        if not (d / STAMP).exists():
            raise SystemExit(f"{d} is a {self.what} checkout `metalscope {self.name} install` did not make (no {STAMP}): "
                             f"installing would reset it to {self.commit[:7]} and remove its untracked files. Build it "
                             f"there yourself (git am {self.patch}, then {self.by_hand}), pass another --dir, or "
                             "--force to reset it")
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
