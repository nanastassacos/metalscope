"""The oMLX startup hook: its sitecustomize.py loads metalscope only inside oMLX.app and never raises; boot stands down
on an untested oMLX; install and uninstall write nothing in the shared user site and clean up after themselves, an
earlier metalscope's .pth there too. All in temp dirs: nothing here touches ~/.local or /Applications."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from metalscope import cli
from metalscope.omlx import install

INSIDE = "/Applications/oMLX.app/Contents/Resources/Python/cpython-3.11/bin/python3"


def run_hook(tmp_path, executable, text, prefix="/x"):
    """Python's own start (PYTHONNOUSERSITE, as oMLX's) with the hook's directory on PYTHONPATH, the interpreter saying
    it is ``executable``, under ``prefix``: whether boot was imported."""
    hook = tmp_path / "hook"
    (hook / install.SITE_NAME).write_text(
        f"import sys\nsys.executable, sys.prefix = {executable!r}, {prefix!r}\n{text}")
    return subprocess.run([sys.executable, "-c", "import sys; print('metalscope.omlx.boot' in sys.modules, "
                           "sys.modules['sitecustomize'].__file__)"], capture_output=True, text=True, cwd=tmp_path,
                          env=dict(PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1", PYTHONPATH=str(hook)))


@pytest.mark.parametrize("boot", ["", "raise RuntimeError('boom')\n", None], ids=["works", "raises", "metalscope-gone"])
def test_the_hook_loads_only_inside_omlx_app_and_never_raises(tmp_path, monkeypatch, boot):
    monkeypatch.setenv("HOME", str(tmp_path))
    pkg = tmp_path / "hook/metalscope/omlx"
    pkg.mkdir(parents=True)
    for f, text in (("../__init__.py", ""), ("__init__.py", ""), ("boot.py", boot or "")):
        (pkg / f).write_text(text)
    app = tmp_path / "o'home/oMLX beta.app"                      # one not named oMLX.app: its own path too
    for text, inside in ((install.site_text(install.DEFAULT_APP), INSIDE), (install.site_text(app), INSIDE),
                         (install.site_text(app), f"{app}/Contents/Resources/Python/cpython-3.11/bin/python3")):
        if boot is None:                                         # the package gone: the name the hook imports is nowhere
            text = text.replace(install.BOOT_MODULE, "metalscope_gone.boot")
        r = run_hook(tmp_path, inside, text)
        assert (r.stdout.split()[0], r.stderr) == (str(boot == ""), "")
        assert r.stdout.split()[1].endswith(install.SITE_NAME)
        r = run_hook(tmp_path, "/usr/local/bin/python3.11", text)
        assert (r.stdout.split()[0], r.stderr) == ("False", "")
        # An interpreter run by another path is oMLX's by its prefix; one under another prefix is not.
        for prefix, there in ((inside.split("/cpython-3.11")[0], True), ("/usr/local", False)):
            r = run_hook(tmp_path, "/usr/local/bin/python3.11", text, prefix)
            assert (r.stdout.split()[0], r.stderr) == (str(there and boot == ""), "")
    assert str(app) not in install.site_text(install.DEFAULT_APP)


# install and uninstall in a temp home


@pytest.fixture
def machine(tmp_path, monkeypatch):
    """A temp HOME with an oMLX.app (just its interpreter path) and a user site; nothing is run."""
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    app = tmp_path / "Applications" / "oMLX.app"
    py = install.bundled_python(app)
    py.parent.mkdir(parents=True)
    py.write_text("")
    site = tmp_path / "home/.local/lib/python3.11/site-packages"
    monkeypatch.setattr(install, "user_site", lambda a: site)
    monkeypatch.setattr(install.subprocess, "run", lambda cmd, *a, **k: pytest.fail(f"install ran {cmd}"))
    return dict(app=app, site=site)


def an_earlier_install(site, made=()):
    """What a metalscope for oMLX before 0.8.6 left: its .pth in the user site, and its manifest naming it."""
    site.mkdir(parents=True, exist_ok=True)
    (site / install.PTH_NAME).write_text(f"{install.HOOK_HEADER}\nimport sys; exec('...{install.BOOT_IMPORT}...')\n")
    install._link_package(install.hook_dir())
    (install.hook_dir() / install.MANIFEST).write_text(json.dumps(
        dict(pth=str(site / install.PTH_NAME), made=[str(d) for d in made], python=sys.executable)))


def test_install_writes_only_its_own_folder_and_uninstall_takes_only_ours(machine):
    app, site = machine["app"], machine["site"]
    assert install.hook_state() | dict(path=None) == dict(path=None, exists=False, loads=None, current=False)
    lines = []
    for _ in range(2):                                                               # again: the same result
        install.install(app, log=lines.append)
        assert install.hook_state() == dict(path=install.hook_dir() / install.SITE_NAME, exists=True,
                                            loads=install.PACKAGE, current=True)
    assert not site.exists() and install.hook_env() == {"PYTHONPATH": str(install.hook_dir())}
    assert json.loads((install.hook_dir() / install.MANIFEST).read_text()) == dict(made=[], python=sys.executable)
    assert sorted(p.name for p in install.hook_dir().iterdir()) == [install.MANIFEST, "metalscope", install.SITE_NAME]
    (install.hook_dir() / install.SITE_NAME).write_text("import something\n")        # not metalscope's
    assert install.hook_state()["exists"] and not install.hook_state()["current"]
    (install.hook_dir() / "__pycache__").mkdir()                                     # a Python that wrote bytecode there
    assert (install.package_link() / "metalscope").is_symlink()                      # a GPU job ran through its link
    assert install.uninstall(app, log=lines.append)
    assert not install.hook_dir().parent.exists()                                    # the hook and the links: gone
    with pytest.raises(SystemExit):                                                  # nothing left, no oMLX.app: said
        install.uninstall(app.with_name("gone.app"), log=lines.append)
    assert not install.uninstall(app, log=lines.append)                              # nothing left to remove


@pytest.mark.parametrize("app_there", [True, False])
@pytest.mark.parametrize("again", [True, False], ids=["installed-again", "not-installed-again"])
def test_an_earlier_installs_pth_and_the_directories_it_made_are_removed(machine, app_there, again):
    app, site = machine["app"], machine["site"]
    local = site.parents[2]
    an_earlier_install(site, made=(local, *(local / d for d in ("lib", "lib/python3.11", "lib/python3.11/site-packages"))))
    if again:
        install.install(app, log=lambda s: None)
        assert not (site / install.PTH_NAME).exists() and site.exists()
    (site.parent / "mine.txt").write_text("")                    # the user's, beside site-packages: stays
    if not app_there:
        install.bundled_python(app).unlink()
    assert install.uninstall(app, log=lambda s: None)
    assert not site.exists() and sorted(p.name for p in site.parent.iterdir()) == ["mine.txt"]
    assert not (local / "share/metalscope").exists()


def test_the_bundled_python_is_whichever_the_app_ships(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    app = tmp_path / "oMLX.app"
    (app / "Contents/Resources/Python/cpython-3.12/bin").mkdir(parents=True)
    (app / "Contents/Resources/Python/framework-mlx-base").mkdir()
    assert install.bundled_python(app) == app / "Contents/Resources/Python/cpython-3.12/bin/python3"
    env = install.bundled_env(app)
    assert env["PYTHONHOME"].endswith("cpython-3.12") and env["PYTHONPATH"].endswith("/lib/python3.12/site-packages")


@pytest.mark.parametrize("action", ["install", "uninstall"])
def test_no_omlx_app_is_one_line_saying_what_to_do(tmp_path, monkeypatch, action):
    monkeypatch.setenv("HOME", str(tmp_path))
    missing = tmp_path / "none.app"
    with pytest.raises(SystemExit) as exc:
        cli.main(["omlx", action, "--app", str(missing)])
    msg = str(exc.value)
    assert msg == f"no oMLX.app at {missing}: install oMLX ({install.OMLX_URL}) into /Applications, or pass --app PATH"
    assert not (tmp_path / ".local").exists()


# boot, in a Python of its own beside a stand-in omlx package

BOOT = """
import sys
import metalscope.omlx.boot
import omlx.scheduler
loader = omlx.scheduler.__spec__.loader
print(*(m for m in ("mlx", "numpy", "fastapi", "metalscope.live", "metalscope.web", "metalscope.omlx.patches")
        if m in sys.modules), "|", type(loader).__name__, loader.get_source("omlx.scheduler"))
"""


def boot_process(tmp_path, version, **env):
    pkg = tmp_path / "omlx"
    pkg.mkdir()
    for name, text in (("__init__", ""), ("_version", f"__version__ = {version!r}"), ("scheduler", "MARK = 1")):
        (pkg / f"{name}.py").write_text(text + "\n")
    src = Path(install.__file__).resolve().parents[2]
    return subprocess.run([sys.executable, "-c", BOOT], capture_output=True, text=True, cwd=tmp_path,
                          env={"PYTHONPATH": f"{src}:{tmp_path}", "HOME": str(tmp_path), "PATH": "/usr/bin:/bin", **env})


def test_boot_stands_down_on_an_untested_omlx_and_imports_nothing_of_the_stack(tmp_path):
    """It imported patches (and so mlx, numpy, fastapi, live.MANAGER with its thread pools) before it checked."""
    r = boot_process(tmp_path, "9.9.9")
    assert r.stdout.split() == ["|", "SourceFileLoader", "MARK", "=", "1"]      # nothing heavy; the loader is oMLX's own
    assert r.stderr.count("oMLX 9.9.9 is untested") == 1 and "Traceback" not in r.stderr


@pytest.mark.parametrize("version,env", [(max(install.TESTED_OMLX), {}), ("9.9.9", {"METALSCOPE_FORCE": "1"})])
def test_boot_patches_a_tested_omlx_and_a_failed_patch_leaves_the_module_imported(tmp_path, version, env):
    r = boot_process(tmp_path, version, **env)
    assert "metalscope.omlx.patches" in r.stdout.split("|")[0] and r.stdout.split()[-3:] == ["MARK", "=", "1"]
    assert "patching omlx.scheduler failed" in r.stderr and "untested" not in r.stderr   # the stand-in has no Scheduler


def test_doctor_says_when_omlxs_qsa_kernel_is_not_the_one_qsa_rows_copied(tmp_path):
    """install.qsa_nax_drift: the pinned kernel source matches (None), a changed one is said, no kernel file is
    nothing to say (qsa_rows is then not used)."""
    kernel = tmp_path / install.QSA_NAX
    assert install.qsa_nax_drift(tmp_path) is None
    kernel.parent.mkdir(parents=True)
    kernel.write_text('_ATTN_SOURCE = r"""kernel void f() {}"""\n')
    assert "changed since" in install.qsa_nax_drift(tmp_path)
    kernel.write_text("X = 1\n")
    assert "no _ATTN_SOURCE" in install.qsa_nax_drift(tmp_path)
    kernel.write_text('_HEADER = "x"\n_ATTN_SOURCE = _HEADER + r"""kernel void f() {}"""\n')
    assert "no longer one literal" in install.qsa_nax_drift(tmp_path)
    if (install.DEFAULT_APP / install.QSA_NAX).exists() and install.omlx_version(install.DEFAULT_APP) in install.TESTED_OMLX:
        assert install.qsa_nax_drift(install.DEFAULT_APP) is None        # the copy's source oMLX
