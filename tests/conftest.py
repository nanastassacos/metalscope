import pytest

# The process-wide data home is set in tests/__init__.py, before this file is imported (as tests.conftest).

pytest.register_assert_rewrite("tests.hosted_helpers")     # its asserts say their values, as a test's do


@pytest.fixture(autouse=True)
def _no_leaked_methods():
    """monkeypatch.setattr on an instance (MANAGER, a process-wide object) puts back the class's method as an attribute
    of the instance, a bound method, which then hides a later test's patch of the class. Each test starts without them,
    whatever ran before."""
    from metalscope.live import MANAGER
    for obj in (MANAGER, MANAGER.hub, MANAGER.streamer):
        for name, value in list(vars(obj).items()):
            if getattr(value, "__self__", None) is obj and hasattr(type(obj), name):
                delattr(obj, name)


@pytest.fixture(autouse=True)
def _no_standing_steers():
    """The standing steers live on MANAGER, a process-wide object: each test starts without any."""
    from metalscope.live import MANAGER
    MANAGER.standing.clear()


@pytest.fixture(autouse=True)
def _manager_restored():
    """What a test puts on MANAGER (tracers, strength tables, requests) goes with it, and the shutdown flag is down
    again: a table put there by hand has no stamp, so it would be read in place of a later test's norms.json."""
    from metalscope import web
    from metalscope.live import MANAGER
    held = [(d, dict(d)) for d in (MANAGER.tracers, MANAGER.norm_tables, MANAGER._norm_stamps, MANAGER.requests)]
    yield
    for d, before in held:
        d.clear()
        d.update(before)
    web.SHUTTING_DOWN.clear()


@pytest.fixture(autouse=True)
def _events_at_once(monkeypatch):
    """The live hub hands events to a loop at its next turn, not FLUSH_S later: a test runs its loop a turn and reads."""
    from metalscope import livestream
    monkeypatch.setattr(livestream, "FLUSH_S", 0)


@pytest.fixture(autouse=True)
def _private_home(tmp_path_factory, monkeypatch):
    """Every test gets a data home of its own unless it sets one, and no ds4 or llama.cpp build (not the machine's:
    whether it is current would decide what `start` does)."""
    monkeypatch.setenv("METALSCOPE_HOME", str(tmp_path_factory.mktemp("home")))
    monkeypatch.setenv("METALSCOPE_DS4_DIR", str(tmp_path_factory.mktemp("ds4-build")))
    monkeypatch.setenv("METALSCOPE_LLAMA_DIR", str(tmp_path_factory.mktemp("llama-build")))
    for name in ("METALSCOPE_LLAMA_GGUF", "METALSCOPE_DS4_GGUF", "METALSCOPE_URL"):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture(autouse=True)
def _no_omlx_settings(tmp_path_factory, monkeypatch):
    """oMLX's settings (its port and API key) are a file of the test's own, absent unless the test writes it: no test
    reads the machine's ~/.omlx/settings.json, and a request a test makes carries no real key."""
    from metalscope.omlx import admin
    monkeypatch.setattr(admin, "SETTINGS", tmp_path_factory.mktemp("omlx") / "settings.json")


@pytest.fixture(autouse=True)
def _sigterm_kept():
    """`ds4 serve` turns SIGTERM into KeyboardInterrupt for its process; a test that runs it here gets pytest's back."""
    import signal
    before = signal.getsignal(signal.SIGTERM)
    yield
    signal.signal(signal.SIGTERM, before)


@pytest.fixture(autouse=True)
def _no_port_checks(request, monkeypatch):
    """`ds4 start` and `ds4 serve` check their ports are free before loading; in tests every port reads free (8009 and
    8010 may be the machine's live servers), unless a test asks for ``real_ports`` and checks only ports it bound."""
    if "real_ports" not in request.fixturenames:
        from metalscope import backends
        monkeypatch.setattr(backends, "port_taken", lambda port: False)


@pytest.fixture(autouse=True)
def _no_machine_processes(monkeypatch):
    """No test finds the machine's own processes by name (backends._pgrep): a live `ds4 serve` or `llama serve` and
    their servers are never listed, stopped or signalled. A test that needs some sets its own _pgrep."""
    from metalscope import backends
    monkeypatch.setattr(backends, "_pgrep", lambda *a: [])


@pytest.fixture(autouse=True)
def _no_omlx_listing(request, monkeypatch):
    """doctor lists oMLX's models (backends.model_lines); in tests oMLX is not running and lists none (8008 may be the
    machine's live server), unless a test asks for ``real_omlx_listing`` and stubs the admin API itself."""
    if "real_omlx_listing" not in request.fixturenames:
        from metalscope import backends
        monkeypatch.setattr(backends, "omlx_models", lambda: dict(up=False, url="http://127.0.0.1:8008", models=[], tracing=None))


@pytest.fixture
def real_omlx_listing():
    """The real backends.omlx_models, for a test that stubs oMLX's admin API."""


@pytest.fixture
def real_ports():
    """The real port check (backends.port_taken), for a test that checks only ports it bound itself."""


@pytest.fixture
def home(tmp_path, monkeypatch):
    """A data home at tmp_path (for tests that write into it by path)."""
    monkeypatch.setenv("METALSCOPE_HOME", str(tmp_path))
    return tmp_path


@pytest.fixture
def window(tmp_path, monkeypatch):
    """A GPU job's oMLX window faked (test_lens, test_gpu_release): a home at tmp_path, memory always enough, no real
    process signalled. ``(home, the memory waits asked for, the process groups signalled)``."""
    from metalscope import gpulock
    from metalscope.learn import job as J
    from metalscope.omlx import admin as omlx_admin
    monkeypatch.setenv("METALSCOPE_HOME", str(tmp_path))
    waits = []
    monkeypatch.setattr(omlx_admin, "wait_no_loading", lambda admin, **k: True)
    monkeypatch.setattr(gpulock, "wait_available", lambda need, **k: waits.append(need) or True)
    monkeypatch.setattr(gpulock, "available", lambda: 100 * gpulock.GB)
    killed = []
    monkeypatch.setattr(J.os, "killpg", lambda pid, sig: killed.append((pid, sig)))
    return tmp_path, waits, killed


@pytest.fixture
def all_served(monkeypatch):
    """Every model these tests name counts as served, and no real server is asked (test_cli has the refusal). The
    learn tests' (their pytestmark)."""
    from metalscope import backends
    monkeypatch.setattr(backends, "require_served", lambda name: None)


@pytest.fixture
def dose_units(monkeypatch):
    """Every model these tests name has dose units (a strength table), but in the test of the check itself. The learn
    tests' (their pytestmark)."""
    from metalscope.learn import plan as P
    monkeypatch.setattr(P, "no_dose_units", lambda model_name: None)


@pytest.fixture(autouse=True)
def omlx_app_left_alone(monkeypatch):
    """No test opens the real oMLX.app: `omlx start`'s helper (omlx/admin.cli_start) finds no app to open, restart none to quit."""
    from metalscope.omlx import admin
    monkeypatch.setattr(admin, "_app_to_open", lambda: None)
    monkeypatch.setattr(admin, "_reopen", lambda admin_, cli: None)     # nor quits it (omlx/admin.restart)
