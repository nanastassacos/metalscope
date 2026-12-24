"""``metalscope omlx install | uninstall``: the hook that makes oMLX's own Python import metalscope.

``hook_dir()``, a directory holding a link named metalscope to this package (from a git checkout or a pip install alike,
so none of the environment metalscope is installed in comes with it) and a ``sitecustomize.py`` (``site_text``), which
Python imports at start when the directory is on PYTHONPATH (``hook_env``: the app keeps it for its server, and only an
oMLX that metalscope opened has it), as long as the bundle has no sitecustomize of its own before it
(tests/test_omlx_contract.py checks). oMLX.app itself is never modified, so its signature stays intact and the hook
survives app updates. The file does nothing unless the interpreter runs from inside an oMLX.app bundle; there it imports
omlx/boot.py. It never raises: with metalscope gone, Python starts as if the file were not there.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Optional

from .. import config, gpulock

DEFAULT_APP = Path("/Applications/oMLX.app")
OMLX_URL = "https://github.com/jundot/omlx"
# The oMLX versions patches.py is verified against (others skipped).
TESTED_OMLX = {"0.8.7", "0.8.9"}
# oMLX's tensor-unit QSA kernel source (``_ATTN_SOURCE``), which adapters/qsa_rows.py's scores kernel copies: its
# sha256 (first 16 hex) as copied, the same in 0.8.7 and 0.8.9. A change means the copy's parity is unverified (doctor
# says so).
QSA_NAX = "Contents/Resources/omlx/patches/mlx_vlm_qwen4_exp_compat/vendor/mlx_vlm/models/qwen4_exp/qsa_nax.py"
QSA_NAX_SHA = "2e172faeedea55f5"
QSA_PARITY = ("PYTHONPATH=.venv/lib/python3.11/site-packages scripts/omlx-python -m pytest -q "
              "tests/test_qsa_rows_omlx.py")
PTH_NAME = "metalscope.pth"     # an earlier metalscope's hook, in the user site: install and uninstall remove it
BOOT_MODULE = "metalscope.omlx.boot"
BOOT_IMPORT = f"import {BOOT_MODULE}"
HOOK_HEADER = ("# metalscope oMLX hook, layout 2: it loads only in oMLX.app's Python "
              "(metalscope omlx uninstall removes it)")
APP_MARK = "/oMLX.app/Contents/"
SITE_NAME = "sitecustomize.py"  # in hook_dir(): what oMLX's Python imports at start (hook_env)
MANIFEST = "installed.json"     # in hook_dir(): the Python install ran in, and what an earlier install left elsewhere
PACKAGE = Path(__file__).resolve().parents[1]       # the metalscope package the link points at


def hook_dir() -> Path:
    """What oMLX's Python adds to its path: a directory holding the metalscope link."""
    return Path("~/.local/share/metalscope/omlx").expanduser()


def hook_env() -> dict:
    """What oMLX must be started with to load the hook."""
    return {"PYTHONPATH": str(hook_dir())}


def python_home(app: Path) -> Path:
    """The app's bundled CPython (``cpython-3.11`` today; the name when there is no app to look in)."""
    return next(iter(sorted((app / "Contents/Resources/Python").glob("cpython-*"))),
                app / "Contents/Resources/Python/cpython-3.11")


def bundled_python(app: Path) -> Path:
    return python_home(app) / "bin/python3"


def bundled_env(app: Path) -> dict:
    res, home = app / "Contents/Resources", python_home(app)
    # HOME as ours: the user site (an earlier metalscope's hook) is under it, as for the app, run with the user's HOME.
    # Without it Python takes the account's home from the password database, whatever HOME says.
    return dict(PYTHONHOME=str(home),
                PYTHONPATH=f"{res}:{res}/Python/framework-mlx-base/lib/python{home.name.split('-')[1]}/site-packages",
                PATH="/usr/bin:/bin", HOME=str(Path.home()))


def run_app() -> Path:
    """The oMLX.app whose Python runs GPU jobs (OMLX_APP, else /Applications/oMLX.app)."""
    return Path(os.environ.get("OMLX_APP") or DEFAULT_APP)


def run_dir() -> Path:
    """Where ``package_link()`` keeps its links (uninstall removes it)."""
    return Path("~/.local/share/metalscope/run").expanduser()


def package_link() -> Path:
    """A directory holding only a link named metalscope to this package (as ``hook_dir()``, but always this one):
    another environment's Python imports it from there and nothing else of ours. One per package (checkouts and
    installs alike), so a run from one never repoints the link a job of another is importing through."""
    d = run_dir() / hashlib.sha1(str(PACKAGE).encode()).hexdigest()[:12]
    _link_package(d)
    return d


def _link_package(d: Path) -> None:
    """``d``/metalscope a link to this package, put in place whole: a Python importing through it never finds none."""
    d.mkdir(parents=True, exist_ok=True)
    link = d / "metalscope"
    if not (link.is_symlink() and link.resolve() == PACKAGE):
        tmp = d / f".metalscope.{os.getpid()}"
        tmp.unlink(missing_ok=True)
        tmp.symlink_to(PACKAGE, target_is_directory=True)
        tmp.replace(link)


def bundled_command(app: Optional[Path] = None, env: Optional[dict] = None) -> tuple[list[str], dict]:
    """The interpreter and environment that run this metalscope under oMLX's bundled Python, whose packages load a
    model as oMLX does (in a checkout, scripts/omlx-python does the same by hand). ``env`` the base (os.environ)."""
    app = app or run_app()
    base = bundled_env(app)
    out = dict(os.environ if env is None else env, PYTHONHOME=base["PYTHONHOME"], PYTHONDONTWRITEBYTECODE="1",
               PYTHONPATH=f"{base['PYTHONPATH']}:{package_link()}")
    return [str(bundled_python(app))], out


def bundled_run(app: Path, code: str) -> subprocess.CompletedProcess:
    """``code`` run by oMLX's Python (OSError when the app is not there)."""
    return subprocess.run([str(bundled_python(app)), "-c", code], env=bundled_env(app), capture_output=True, text=True)


def user_site(app: Path) -> Path:
    out = bundled_run(app, "import site; print(site.getusersitepackages())")
    out.check_returncode()
    return Path(out.stdout.strip())


def omlx_version(app: Path) -> Optional[str]:
    try:
        r = bundled_run(app, "import omlx._version as v; print(v.__version__)")
    except OSError:
        return None
    return r.stdout.strip() if r.returncode == 0 else None


def require_app(app: Path) -> None:
    """One line instead of a traceback when there is no oMLX.app to hook into."""
    if not bundled_python(app).exists():
        raise SystemExit(f"no oMLX.app at {app}: install oMLX ({OMLX_URL}) into /Applications, or pass --app PATH")


def site_text(app: Path) -> str:
    """``sitecustomize.py``: a comment saying what it is, then the import of boot.py, only when sys.executable or
    sys.prefix is inside an oMLX.app bundle (one not named oMLX.app, ``--app``, is recognised by its own path as well).
    It never raises, so a missing metalscope leaves every Python starting as before."""
    markers = (APP_MARK,) if app.name == "oMLX.app" else (APP_MARK, f"{os.path.abspath(app)}/Contents/")
    cond = " or ".join(f"{m!r} in _where" for m in markers)
    return "\n".join([HOOK_HEADER, "try:", "    import sys",
                      "    _where = (sys.executable or '') + '\\n' + (sys.prefix or '')",
                      f"    if {cond}:", f"        {BOOT_IMPORT}", "except Exception:", "    pass", ""])


def _current(text: str) -> bool:
    """Whether a hook file's text is this metalscope's: its header and boot's import (an earlier one's, inside an
    ``exec`` line, does the same)."""
    return text.startswith(HOOK_HEADER + "\n") and BOOT_IMPORT in text


def untested(version: Optional[str]) -> list[str]:
    """What install, ``omlx status`` and doctor say when oMLX ``version`` is not one patches.py is verified against:
    oMLX then runs untraced (boot.py skips every patch, the /scope routes among them), and installing again changes
    nothing. Empty for a tested version, or when the version is not known."""
    if not version or version in TESTED_OMLX:
        return []
    # No "try anyway" advice: METALSCOPE_FORCE (boot.py) reaches a server run by hand, or one whose app was started
    # with it (the server has the app's environment), not one from the Dock.
    return [f"oMLX {version} is not a version metalscope is tested with ({', '.join(sorted(TESTED_OMLX))})",
            "oMLX will run untraced (no traces or steering)",
            f"install a tested oMLX version, or update metalscope once it supports oMLX {version}"]


def qsa_nax_drift(app: Path) -> Optional[str]:
    """Why adapters/qsa_rows.py's copy of oMLX's QSA kernel may no longer match the app's (read, not imported), or
    None when it matches or the app has no such kernel (qsa_rows is then not used)."""
    import ast
    try:
        tree = ast.parse((app / QSA_NAX).read_text())
    except (OSError, SyntaxError):
        return None
    node = next((n.value for n in tree.body if isinstance(n, ast.Assign)
                 and any(getattr(t, "id", None) == "_ATTN_SOURCE" for t in n.targets)), None)
    try:
        src = None if node is None else ast.literal_eval(node)
    except ValueError:          # built from parts (a header + a literal, an f-string): not the source copied
        return "oMLX's QSA kernel source is no longer one literal: the copied kernel's parity is unverified"
    if not isinstance(src, str):
        return "oMLX's qsa_nax.py has no _ATTN_SOURCE: the copied kernel's parity is unverified"
    if hashlib.sha256(src.encode()).hexdigest()[:16] != QSA_NAX_SHA:
        return (f"oMLX's QSA kernel changed since adapters/qsa_rows.py copied it: run {QSA_PARITY}, then update "
                "QSA_NAX_SHA")
    return None


def hook_state() -> dict:
    """What the installed hook does: ``path`` its sitecustomize.py, ``exists``, ``loads`` the package its link resolves
    to (None when missing), ``current`` whether it is this metalscope's."""
    path, target = hook_dir() / SITE_NAME, hook_dir() / "metalscope"
    exists = path.exists()
    return dict(path=path, exists=exists, loads=target.resolve() if exists and target.exists() else None,
                current=exists and _current(path.read_text()))


def _read_manifest() -> dict:
    try:
        return json.loads((hook_dir() / MANIFEST).read_text())
    except (OSError, ValueError):
        return {}


def install(app: Path, log=print) -> None:
    require_app(app)
    hook, manifest = hook_dir(), _read_manifest()
    _link_package(hook)
    config.atomic_write(hook / SITE_NAME, site_text(app))       # oMLX's Python reads it at start: never half written
    log(f"wrote {hook / SITE_NAME}: oMLX imports metalscope from {PACKAGE}")
    log("other Pythons skip it: it loads only inside oMLX.app")
    _remove_pth(app, manifest, log)
    # python: what jobs the server starts run in (learn/spawn.py): this install's, whose package the link loads. made:
    # the user-site directories an earlier install created, for uninstall.
    manifest = dict(made=manifest.get("made", []), python=sys.executable)
    config.atomic_write(hook / MANIFEST, json.dumps(manifest, indent=1) + "\n")


def _remove_pth(app: Path, manifest: dict, log) -> bool:
    """Remove the .pth an earlier metalscope put in the user site of oMLX's Python (every Python 3.11's on the Mac), for
    an oMLX before 0.8.6; with oMLX.app gone, its manifest says where. True when there was one."""
    if bundled_python(app).exists():
        pth = user_site(app) / PTH_NAME
    elif manifest.get("pth"):
        pth = Path(manifest["pth"])
    else:
        return False
    if not pth.exists():
        return False
    pth.unlink()
    log(f"removed {pth}")
    return True


def install_python() -> Optional[Path]:
    """The Python that ran `omlx install` for the hook oMLX loads (its manifest), while it is there; else None."""
    py = _read_manifest().get("python")
    return Path(py) if py and Path(py).exists() else None


def uninstall(app: Path, log=print) -> bool:
    """Remove the hook file, the link, the links GPU jobs ran through (``run_dir()``) and an earlier install's .pth and
    the user-site directories it created (those left empty); True when there was a hook to remove."""
    manifest = _read_manifest()
    if not (hook_dir() / MANIFEST).exists():
        require_app(app)
    removed = _remove_pth(app, manifest, log)
    hook = hook_dir()
    link = hook / "metalscope"
    if link.is_symlink():
        link.unlink()
        removed = True
    for name in (MANIFEST, SITE_NAME):
        if (hook / name).exists():
            (hook / name).unlink()
            log(f"removed {hook / name}")
            removed = True
    shutil.rmtree(hook / "__pycache__", ignore_errors=True)     # sitecustomize's, from a Python that writes bytecode
    if gpulock.held() is None:                      # a GPU job imports metalscope through its link while it runs
        shutil.rmtree(run_dir(), ignore_errors=True)
    for d in (hook, hook.parent, *sorted(map(Path, manifest.get("made", [])), reverse=True)):     # deepest first
        try:
            d.rmdir()
        except OSError:
            pass                                    # not empty (something else lives there) or already gone
    return removed
