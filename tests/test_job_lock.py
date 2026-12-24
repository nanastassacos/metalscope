"""A job's own process and live lock: a job from the command line or spawn reads as running from its first
state, cancel and kill, which locks a child inherits."""
import json
import subprocess
import sys
import types

import pytest

from metalscope import gpulock, models
from metalscope.learn import spawn, state
from tests.helpers import fds_on as _fds_on, learn_job


pytestmark = pytest.mark.usefixtures("all_served", "dose_units")


# The real command in its own process, its work replaced by a wait (nothing is asked of a server).
JOB_DRIVER = """
import sys, time
from metalscope.learn import calibrate as K, job as J, plan as P
from metalscope.omlx import admin
P.no_dose_units = lambda model_name: None
K.calibrate = lambda *a, **k: time.sleep(60)
J.GpuJob.run = lambda self: self._run(lambda: time.sleep(60))
admin.Admin = lambda *a, **k: object()
from metalscope import cli
cli.main(sys.argv[1:])
"""
NOWHERE = "http://127.0.0.1:1"


def _until(check, timeout=60):
    import time
    deadline = time.monotonic() + timeout
    while not check():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.05)


def _cli_job_runs(tmp_path, args, doing, env=None):
    """The command in its own process (JOB_DRIVER) reads as running from its first state: busy() names it and cancel
    stops it."""
    import os
    driver = tmp_path / "driver.py"
    driver.write_text(JOB_DRIVER)
    proc = subprocess.Popen([sys.executable, str(driver), *args], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                            env=dict(os.environ, **(env or {})))
    try:
        _until(lambda: state.list_jobs() or proc.poll() is not None)
        (st,) = state.list_jobs()
        assert st["outcome"] is None, (st, proc.poll())
        assert state.busy() == f"a job is running: {doing} (metalscope jobs)"
        assert state.cancel(st["job"])
        assert proc.wait(timeout=30) != 0
    finally:
        proc.kill()
        proc.wait()
    st = state.read_state(st["job"])
    assert (st["outcome"], st["error"]) == ("failed", "stopped") and not state.cancel(st["job"]) and state.busy() is None


@pytest.mark.parametrize("args, doing", [
    (["concept", "learn", "--engine", "ds4", "--url", NOWHERE, "--description", "d", "joyful", "m"], "learning joyful"),
    (["concept", "learn", "joyful", "m", "--engine", "ds4", "--url", NOWHERE, "--description", "d"], "learning joyful"),
    (["concept", "calibrate", "--url", NOWHERE, "joyful", "m"], "calibrating joyful"),
    (["concept", "calibrate", "--url", NOWHERE, "joyful", "m", "--job", "joyful-cal-1"], "calibrating joyful"),
    (["jlens", "learn", "--windows", "3", "--model", "/nonexistent", "--need-gb", "1", "m"], "learning a lens for m"),
])
def test_a_command_line_job_reads_as_running_however_it_was_typed(tmp_path, args, doing):
    _cli_job_runs(tmp_path, args, doing)


@pytest.mark.parametrize("number", ["1", "987"])
def test_a_command_line_job_takes_its_own_lock_whatever_number_its_environment_names(tmp_path, number):
    """A lock number left in the environment (another open file, or none) is not the job's lock: it takes its own."""
    _cli_job_runs(tmp_path, ["concept", "calibrate", "--url", NOWHERE, "joyful", "m"], "calibrating joyful",
                  env={state.INHERITED: number})


def test_an_adopted_lock_must_be_the_jobs_own_file_and_is_never_passed_on(tmp_path, monkeypatch):
    """The descriptor spawn passed is adopted only when it is the job's live.lock, and is then closed to whatever the job
    starts (a grandchild holding it would keep a finished job running); another file's number is left alone."""
    import fcntl
    import os
    d = state.job_dir("x-adopt")
    d.mkdir(parents=True)
    fd = os.open(d / state.LIVE, os.O_RDWR | os.O_CREAT)
    fcntl.flock(fd, fcntl.LOCK_EX)
    os.set_inheritable(fd, True)
    monkeypatch.setenv(state.INHERITED, str(fd))
    lock = state.hold("x-adopt")
    assert lock.fd == fd and not os.get_inheritable(fd) and state.INHERITED not in os.environ
    other = os.open(tmp_path / "other", os.O_RDWR | os.O_CREAT)
    monkeypatch.setenv(state.INHERITED, str(other))
    own = state.hold("x-own")
    assert own.fd != other and _fds_on(state.job_dir("x-own") / state.LIVE) == [own.fd] and os.fstat(other)
    for f in (lock, own):
        f.release()
    os.close(other)


def test_a_job_the_server_starts_runs_from_its_first_state_and_a_kill_reads_as_interrupted(tmp_path, monkeypatch):
    """spawn's detached process holds the job's live lock from before its first state; killed -9, it reads interrupted."""
    import os
    import signal
    driver = tmp_path / "driver.py"
    driver.write_text(JOB_DRIVER)
    real = spawn.subprocess.Popen
    monkeypatch.setattr(spawn.subprocess, "Popen", lambda cmd, **kw: real([cmd[0], str(driver), *cmd[3:]], **kw))
    prof = models.profile_path("m", "joyful")
    prof.parent.mkdir(parents=True)
    prof.write_text("{}")
    out = spawn.calibrate("joyful", "m", url=NOWHERE)
    try:
        assert state.read_state(out["job"])["outcome"] is None and _fds_on(state.job_dir(out["job"]) / state.LIVE) == []
        with pytest.raises(ValueError, match="a job is running: calibrating joyful"):
            spawn.calibrate("joyful", "m", url=NOWHERE)
        _until(lambda: "steps" in state.read_state(out["job"]))           # its own state
        assert state.read_state(out["job"])["outcome"] is None and state.read_state(out["job"])["pid"] == out["pid"]
        os.kill(out["pid"], signal.SIGKILL)
        _until(lambda: state.read_state(out["job"])["outcome"] == "interrupted")
    finally:
        try:
            os.kill(out["pid"], signal.SIGKILL)
        except ProcessLookupError:
            pass
    assert state.busy() is None and not state.cancel(out["job"])


def test_the_launcher_never_adopts_a_lock_number_from_its_own_environment(tmp_path, monkeypatch):
    """The server's own environment naming a descriptor changes nothing: spawn takes the job's lock itself, passes it
    on and keeps no descriptor on it; the server's file stays open."""
    import os
    driver = tmp_path / "driver.py"
    driver.write_text(JOB_DRIVER)
    real = spawn.subprocess.Popen
    monkeypatch.setattr(spawn.subprocess, "Popen", lambda cmd, **kw: real([cmd[0], str(driver), *cmd[3:]], **kw))
    prof = models.profile_path("m", "joyful")
    prof.parent.mkdir(parents=True)
    prof.write_text("{}")
    servers = os.open(tmp_path / "servers-own", os.O_RDWR | os.O_CREAT)
    monkeypatch.setenv(state.INHERITED, str(servers))
    out = spawn.calibrate("joyful", "m", url=NOWHERE)
    try:
        assert os.fstat(servers) and _fds_on(state.job_dir(out["job"]) / state.LIVE) == []
        assert state.read_state(out["job"])["outcome"] is None
        _until(lambda: "steps" in state.read_state(out["job"]))
        assert state.read_state(out["job"])["outcome"] is None and state.cancel(out["job"])
        _until(lambda: state.read_state(out["job"])["outcome"] == "failed")
    finally:
        os.close(servers)
        try:
            os.kill(out["pid"], 9)
        except ProcessLookupError:
            pass


def _profiles(*names):
    for name in names:
        prof = models.profile_path("m", name)
        prof.parent.mkdir(parents=True, exist_ok=True)
        prof.write_text("{}")


def test_a_relaunch_of_an_old_id_never_signals_the_old_pid(monkeypatch):
    """A folder whose earlier run died without an outcome, its pid since taken by another process: once the new run
    holds the lock its folder reads as running, so its first state (no pid yet) must already be there, and cancel then
    signals nothing."""
    sleeper = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        _profiles("joyful")
        monkeypatch.setattr(spawn.time, "strftime", lambda fmt, *a: "20261120-000000")
        job = "joyful-calibrate-20261120-000000"
        state.job_dir(job).mkdir(parents=True)
        (state.job_dir(job) / "state.json").write_text(json.dumps(dict(job=job, kind="calibrate", name="joyful",
                                                                       pid=sleeper.pid, outcome=None)))
        during = []

        class Proc:
            pid = 4242

            def wait(self):
                return 0

        def popen(cmd, **kw):
            during.append((state.read_state(job)["pid"], state.cancel(job)))
            return Proc()
        monkeypatch.setattr(spawn.subprocess, "Popen", popen)
        spawn.calibrate("joyful", "m", url=NOWHERE)
        assert during == [(None, False)] and sleeper.poll() is None and state.read_state(job)["pid"] == 4242
    finally:
        sleeper.kill()
        sleeper.wait()


def test_two_starters_at_once_start_one_job(tmp_path, monkeypatch):
    """Two launches overlapping (each one's check slowed): the check and the first state are one step, so one starts and
    the other is refused."""
    import os
    import threading
    import time
    driver = tmp_path / "driver.py"
    driver.write_text(JOB_DRIVER)
    real = spawn.subprocess.Popen
    monkeypatch.setattr(spawn.subprocess, "Popen", lambda cmd, **kw: real([cmd[0], str(driver), *cmd[3:]], **kw))
    check = spawn.busy
    monkeypatch.setattr(spawn, "busy", lambda: (check(), time.sleep(0.3))[0])
    _profiles("joyful", "fluffy")
    started, refused = [], []

    def start(name):
        try:
            started.append(spawn.calibrate(name, "m", url=NOWHERE))
        except ValueError as exc:
            refused.append(str(exc))
    threads = [threading.Thread(target=start, args=(n,)) for n in ("joyful", "fluffy")]
    try:
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert len(started) == 1 and len(refused) == 1 and refused[0].startswith("a job is running: calibrating"), (started, refused)
    finally:
        for out in started:
            try:
                os.kill(out["pid"], 9)
            except ProcessLookupError:
                pass


def test_a_calibration_checks_again_once_its_state_is_written(monkeypatch):
    """A command-line calibration checked before it wrote its state; a job that started in between refuses it."""
    from metalscope.learn import calibrate as K, command as Cmd
    monkeypatch.setattr(K, "calibrate", lambda *a, **k: pytest.fail("calibrated beside another job"))
    other = state.take("other-1")
    try:
        (state.job_dir("other-1") / "state.json").write_text(json.dumps(dict(job="other-1", kind="learn", name="other",
                                                                             pid=1, outcome=None, started=1)))
        st = Cmd.run_calibrate_job("fluffy", "m", "fluffy-late")
    finally:
        other.release()
    assert (st["outcome"], st["error"]) == ("failed", "a job is running: learning other (metalscope jobs)")


CHILD_FDS = """
import os, sys
def on(path):
    want = os.stat(path)
    for name in os.listdir("/dev/fd"):
        try:
            if os.path.samestat(os.fstat(int(name)), want):
                return True
        except OSError:
            pass
    return False
print(f"job lock {on(sys.argv[1])}, gpu lock {on(sys.argv[2])}")
"""


def test_the_gpu_child_inherits_the_gpu_lock_but_not_the_jobs(tmp_path, monkeypatch):
    """run_gpu's child, started as it starts it, from a job whose lock spawn passed: the GPU lock goes to the child,
    the job's own does not (a child outliving the job would keep it reading as running)."""
    import fcntl
    import os
    d = state.job_dir("x-child")
    d.mkdir(parents=True)
    fd = os.open(d / state.LIVE, os.O_RDWR | os.O_CREAT)
    fcntl.flock(fd, fcntl.LOCK_EX)
    os.set_inheritable(fd, True)                     # as spawn's pass_fds leaves it in the job's process
    monkeypatch.setenv(state.INHERITED, str(fd))
    j = learn_job("x", "d", None, "m", engine="ds4", url=NOWHERE, job="x-child")
    assert j.live.fd == fd
    gpu = gpulock.GpuLock(gpulock.Holder("learning x"), tmp_path / "gpu.lock").acquire()
    j.window = types.SimpleNamespace(lock=gpu, guard=lambda job, child: None,
                                     command=lambda job: ([sys.executable, "-c", CHILD_FDS, str(d / state.LIVE),
                                                           str(gpu.path)], dict(os.environ)))
    try:
        j.run_gpu()
    finally:
        gpu.release()
        j.live.release()
    assert j.state["log"][-1] == "job lock False, gpu lock True"


def test_a_launch_whose_process_cannot_start_holds_nothing(monkeypatch):
    """Popen raising: the launcher keeps no descriptor on the job's lock, nothing reads as running, and the job says why."""
    _profiles("joyful")

    def popen(cmd, **kw):
        raise OSError("no such interpreter")
    monkeypatch.setattr(spawn.subprocess, "Popen", popen)
    with pytest.raises(OSError, match="no such interpreter"):
        spawn.calibrate("joyful", "m", url=NOWHERE)
    (st,) = state.list_jobs()
    assert _fds_on(state.job_dir(st["job"]) / state.LIVE) == [] and state.busy() is None
    assert (st["outcome"], st["error"]) == ("failed", "no such interpreter")


def test_a_live_pid_without_the_jobs_lock_is_not_the_job():
    """A pid reused by another process, or a job folder from before the live lock: no lock held, so interrupted, and
    cancel signals nothing. A finished one reads as it was saved."""
    import os
    d = state.job_dir("x-old")
    d.mkdir(parents=True)
    (d / "state.json").write_text(json.dumps(dict(job="x-old", kind="learn", name="x", pid=os.getpid(), outcome=None)))
    assert state.read_state("x-old")["outcome"] == "interrupted" and state.busy() is None
    assert not state.cancel("x-old")
    (d / "state.json").write_text(json.dumps(dict(job="x-old", kind="learn", name="x", pid=os.getpid(), outcome="done")))
    assert state.read_state("x-old")["outcome"] == "done"
