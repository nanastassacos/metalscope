"""The GPU lock (gpulock): holding and releasing it, an unclean release, the holder's message, the memory wait
and the watchdog."""
import json
import subprocess
import sys

import pytest

from metalscope import gpulock
from tests.helpers import fds_on as _fds_on


def test_a_lock_whose_holder_cannot_be_written_is_not_left_held(tmp_path, monkeypatch):
    path = tmp_path / "gpu.lock"

    def full(self, **changes):
        raise OSError(28, "No space left on device")
    monkeypatch.setattr(gpulock.GpuLock, "update", full)
    lock = gpulock.GpuLock(gpulock.Holder("learning toasty"), path)
    with pytest.raises(OSError):
        lock.acquire()
    assert lock.fd is None and gpulock.held(path) is None and _fds_on(path) == []


def test_lock_is_held_until_released(tmp_path):
    path = tmp_path / "gpu.lock"
    assert gpulock.held(path) is None
    lock = gpulock.GpuLock(gpulock.Holder("learning toasty", stage="presence"), path).acquire()
    h = gpulock.held(path)
    assert h is not None and h.what == "learning toasty" and h.stage == "presence"
    with pytest.raises(gpulock.LockBusy, match="learning toasty"):
        gpulock.GpuLock(gpulock.Holder("other"), path).acquire(wait=0.2)
    lock.update(stage="selection sweep")
    assert gpulock.held(path).stage == "selection sweep"
    lock.release()
    assert gpulock.held(path) is None


def test_a_look_at_a_free_lock_never_makes_another_look_see_it_held(tmp_path, monkeypatch):
    """Two processes look at once (oMLX's load guard, the ds4 proxy, top's job poll): a look must not make a free lock
    seem held to the other, while a real holder is still seen. While this process is inside ``held`` or ``unclean``
    (its flock taken), a second process calls both."""
    import fcntl
    path = tmp_path / "gpu.lock"
    gpulock.GpuLock(gpulock.Holder("learning old"), path).acquire().release()
    other = [sys.executable, "-c", "import sys; from pathlib import Path; from metalscope import gpulock; "
             "p = Path(sys.argv[1]); print(gpulock.held(p), gpulock.unclean(p))", str(path)]
    seen = []

    class MidLook:
        """fcntl with the other process's look run right after each lock this process takes."""
        def __getattr__(self, name):
            return getattr(fcntl, name)

        def flock(self, fd, op):
            fcntl.flock(fd, op)
            if not op & fcntl.LOCK_UN:
                seen.append(subprocess.run(other, capture_output=True, text=True, check=True).stdout.split())

    monkeypatch.setattr(gpulock, "fcntl", MidLook())
    assert gpulock.held(path) is None and gpulock.unclean(path) is None
    assert seen == [["None", "None"]] * 2
    monkeypatch.undo()
    lock = gpulock.GpuLock(gpulock.Holder("learning toasty"), path).acquire()
    try:
        assert "learning toasty" in subprocess.run(other, capture_output=True, text=True, check=True).stdout
    finally:
        lock.release()


def test_lock_survives_the_parent_closing_while_a_child_holds_it(tmp_path):
    """The child inherits the descriptor (pass_fds): the lock stays held while
    either process has it open, and the kernel frees it when both are gone."""
    path = tmp_path / "gpu.lock"
    lock = gpulock.GpuLock(gpulock.Holder("job"), path).acquire()
    child = subprocess.Popen([sys.executable, "-c", "import sys,time; sys.stdin.read()"], stdin=subprocess.PIPE,
                             pass_fds=(lock.fd,))
    import os
    os.close(lock.fd)          # the parent lets go without unlocking (as if it died)
    lock.fd = None
    assert gpulock.held(path) is not None
    child.stdin.close()
    child.wait()
    assert gpulock.held(path) is None


def test_release_while_the_child_runs_keeps_the_lock(tmp_path):
    """release() must never LOCK_UN: the flock is on the description the child
    shares, so unlocking would free oMLX's loads while the child holds memory."""
    path = tmp_path / "gpu.lock"
    lock = gpulock.GpuLock(gpulock.Holder("job"), path).acquire()
    child = subprocess.Popen([sys.executable, "-c", "import sys; sys.stdin.read()"], stdin=subprocess.PIPE,
                             pass_fds=(lock.fd,))
    lock.release()                      # e.g. a cancel landing before the job knew its child
    assert lock.fd is None
    assert gpulock.held(path) is not None
    child.stdin.close()
    child.wait()
    assert gpulock.held(path) is None


def test_unclean_release_is_remembered(tmp_path):
    path = tmp_path / "gpu.lock"
    gpulock.GpuLock(gpulock.Holder("learning a"), path).acquire().release(clean=False)
    assert gpulock.unclean(path).what == "learning a"
    gpulock.GpuLock(gpulock.Holder("learning b"), path).acquire().release()
    assert gpulock.unclean(path) is None


def test_an_unclean_release_stops_counting_after_a_while_or_a_reboot(tmp_path, monkeypatch):
    """A killed run's memory is soon back: the load guard's wait for it must end, or a model larger than free memory
    less the margin could never load again."""
    path = tmp_path / "gpu.lock"
    gpulock.GpuLock(gpulock.Holder("learning a"), path).acquire().release(clean=False)
    monkeypatch.setattr(gpulock, "boot_time", lambda: path.stat().st_mtime - 3600)       # booted before the run
    t0 = 1e10
    assert gpulock.unclean(path, now=t0).what == "learning a"                            # first seen dead now
    assert gpulock.unclean(path, now=t0 + gpulock.UNCLEAN_WINDOW_S - 1) is not None
    assert gpulock.unclean(path, now=t0 + gpulock.UNCLEAN_WINDOW_S + 1) is None
    gpulock.GpuLock(gpulock.Holder("learning b"), path).acquire().release(clean=False)    # another killed run: a new wait
    assert gpulock.unclean(path, now=t0 + 2 * gpulock.UNCLEAN_WINDOW_S).what == "learning b"
    monkeypatch.setattr(gpulock, "boot_time", lambda: path.stat().st_mtime + 1)           # rebooted since
    assert gpulock.unclean(path) is None


def test_an_unclean_release_counts_once_across_server_restarts(tmp_path, monkeypatch):
    """A lock left at "releasing" long ago opens the wait once, not after every oMLX restart: when it was first
    found dead lives in the file, not in each process."""
    import os
    import time
    path = tmp_path / "gpu.lock"
    path.write_text(json.dumps(dict(what="baselining the lens for m", pid=99405, since=1.0, stage="releasing")))
    long_ago = time.time() - 2 * 86400
    os.utime(path, (long_ago, long_ago))           # a run's last write can be long before it died: still counts
    monkeypatch.setattr(gpulock, "boot_time", lambda: long_ago - 3600)
    t0 = time.time() - 2 * gpulock.UNCLEAN_WINDOW_S
    assert gpulock.unclean(path, now=t0).stage == "releasing"
    assert json.loads(path.read_text())["dead_since"] == t0
    assert gpulock.unclean(path, now=t0 + 1) is not None
    restarted = subprocess.run([sys.executable, "-c", "import sys; from pathlib import Path; from metalscope import gpulock; "
                                "print(gpulock.unclean(Path(sys.argv[1])))", str(path)],
                               capture_output=True, text=True, check=True)
    assert restarted.stdout.strip() == "None"       # another process counts from the same moment: over
    assert gpulock.read_holder(path).what == "baselining the lens for m"


def test_holder_message():
    import time
    h = gpulock.Holder("learning toasty", stage="profiling", eta=time.time() + 11 * 60)
    assert h.message() == "learning toasty: profiling, about 11 min left; models load again when it is done"
    assert gpulock.Holder("concept split angry").message() == "concept split angry; models load again when it is done"


def test_wait_available_and_watchdog():
    vals = iter([10 * gpulock.GB, 50 * gpulock.GB])
    assert gpulock.wait_available(40, timeout=5, log=lambda s: None, reader=lambda: next(vals), sleep=0)
    assert not gpulock.wait_available(40, timeout=0, log=lambda s: None, reader=lambda: 1 * gpulock.GB, sleep=0)
    # settle: back once steady below the need (83 then 95 GB, need 96), not while still rising
    clock = lambda: next(ticks)
    ticks, vals = iter(range(0, 1000, 10)), iter([83 * gpulock.GB] + [95 * gpulock.GB] * 99)
    assert not gpulock.wait_available(96, timeout=300, log=lambda s: None, reader=lambda: next(vals), sleep=0, clock=clock)
    ticks, vals = iter(range(0, 1000, 10)), iter([83 * gpulock.GB] + [95 * gpulock.GB] * 99)
    assert gpulock.wait_available(96, timeout=300, log=lambda s: None, reader=lambda: next(vals), sleep=0, settle=60,
                                  clock=clock)
    ticks, vals = iter(range(0, 1000, 10)), iter(g * gpulock.GB for g in range(10, 100))    # a GB more every 10 s
    assert not gpulock.wait_available(96, timeout=300, log=lambda s: None, reader=lambda: next(vals), sleep=0, settle=60,
                                      clock=clock)
    exits = []
    dog = gpulock.Watchdog(log=lambda s: None, exit_fn=exits.append, pressure=lambda: 4, swap=lambda: 0)
    assert dog.check() == "memory pressure critical"
    dog = gpulock.Watchdog(log=lambda s: None, exit_fn=exits.append, pressure=lambda: 1,
                           swap=iter([0, 5 * gpulock.GB]).__next__)
    assert dog.check() == "swap grew by 5.0 GB"


def test_a_watchdog_that_has_ended_can_be_joined_and_asked_whether_it_runs():
    """A Thread's join() and is_alive() call its own _stop() once it has ended: the watchdog's stop signal must not
    take that name."""
    dog = gpulock.Watchdog(log=lambda s: None, interval=0.01, pressure=lambda: 1, swap=lambda: 0)
    dog.start()
    dog.stop()
    dog.join(timeout=5)
    assert not dog.is_alive()
