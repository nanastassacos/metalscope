"""A learn job's bookkeeping: spawn's refusals and job ids, the step list, a slow phase's warning, a dead job's
state; spawn handing a corpus on."""
import json
import subprocess
import sys

import pytest

from metalscope import gpulock, models
from metalscope.learn import spawn, state
from tests.helpers import (CHILD_LINES, PROXY, child_event as _ev, ds4_child as _ds4_child, ds4_setup as _ds4_setup,
                           learn_job, supplied_corpus as _corpus)


pytestmark = pytest.mark.usefixtures("all_served", "dose_units")


# ---------------------------------------------------------------- the job's bookkeeping

def test_spawn_refuses_bad_or_taken_names_and_a_busy_gpu():
    with pytest.raises(ValueError):
        spawn.learn("../x", "something", "m")
    with pytest.raises(ValueError, match="description"):
        spawn.learn("fresh", "  ", "m")
    # A model's own texts need no description, but they must hold together; one with a profile here is taken.
    d = models.concept_dir("m", "taken")
    d.mkdir(parents=True)
    (d / "concept.json").write_text("{}")
    for f in ("pos.txt", "neg.txt", "task.json"):
        (d / f).write_text("")
    with pytest.raises(ValueError, match="only 0 pairs"):
        spawn.learn("taken", "", "m")
    prof = models.profile_path("m", "taken")
    prof.write_text("{}")
    with pytest.raises(ValueError, match="a profile for 'taken' already exists for m"):
        spawn.learn("taken", "something", "m")
    lock = gpulock.GpuLock(gpulock.Holder("learning other", stage="presence")).acquire()
    try:
        with pytest.raises(ValueError, match="the GPU is in use: learning other"):
            spawn.learn("fresh", "something", "m")
    finally:
        lock.release()


def test_every_job_id_a_concept_name_makes_is_a_job_id_up_to_the_longest_name(monkeypatch):
    """Job ids are names (state.job_dir); every one built from a concept's name (state.new_job_id: learn, top's
    calibrate, the command line's calibrate) fits for a name of NAME_MAX characters, and a longer name is refused."""
    from metalscope import vectors
    from metalscope.learn import state
    name = "a" * vectors.NAME_MAX
    for kind, unique in (("", False), ("calibrate", False), ("calibrate", True)):
        job = state.new_job_id(name, kind, unique)
        assert state.job_dir(job).name == job and job.startswith(name + "-")
    jobs = []
    monkeypatch.setattr(spawn, "_launch", lambda job, *a, **k: jobs.append(job) or dict(job=job))
    for n in (vectors.NAME_MAX, vectors.NAME_MAX + 1):
        models.concept_dir("m", "a" * n).mkdir(parents=True)
        models.profile_path("m", "a" * n).write_text("{}")
    spawn.calibrate(name, "m")
    assert jobs[0].startswith(name + "-calibrate-")
    with pytest.raises(ValueError, match=r"letters, digits, _ \. - only, not starting with a dot, at most 96 characters"):
        spawn.calibrate("a" * (vectors.NAME_MAX + 1), "m")


def test_no_job_starts_while_a_backend_switch_is_under_way(monkeypatch):
    """A switch checks for a running job and then takes minutes to stop or start a backend: a job starting meanwhile
    is refused, and one starting first holds a switch off until its state is written (the switch then sees it)."""
    from types import SimpleNamespace

    from metalscope import backends
    prof = models.profile_path("m", "joyful")
    prof.parent.mkdir(parents=True)
    prof.write_text("{}")
    switched, started = [], []

    def popen(cmd, **kw):                                       # nothing is run: the job is never started for real
        started.append(1)
        with pytest.raises(ValueError, match="under way"):      # the launch holds the switch lock meanwhile
            with backends.switching(wait=False):
                switched.append(1)
        return SimpleNamespace(pid=999999, wait=lambda: 0)
    monkeypatch.setattr(spawn.subprocess, "Popen", popen)
    with backends.switching():
        with pytest.raises(ValueError, match="^a backend switch is under way: try again in a moment$"):
            spawn.calibrate("joyful", "m")
    assert state.list_jobs() == [] and started == []
    assert spawn.calibrate("joyful", "m")["pid"] == 999999 and started == [1] and switched == []
    with backends.switching(wait=False):
        switched.append(1)
    assert switched == [1]


def test_calibrate_jobs_need_a_profile_and_no_other_job(monkeypatch):
    from metalscope import config
    with pytest.raises(ValueError, match="no profile for m: metalscope concept list"):
        spawn.calibrate("fluffy", "m")
    prof = models.profile_path("m", "fluffy")
    prof.parent.mkdir(parents=True)
    prof.write_text("{}")
    # Another job running (a learn job unloads the model a calibration talks to): refused, naming it.
    d = state.job_dir("other-1")
    d.mkdir(parents=True)
    (d / "state.json").write_text(json.dumps(dict(job="other-1", kind="learn", name="other", outcome=None, pid=1, started=1)))
    monkeypatch.setattr(state, "_alive", lambda *a, **k: True)
    with pytest.raises(ValueError, match="a job is running: learning other"):
        spawn.calibrate("fluffy", "m")
    with pytest.raises(ValueError, match="a job is running: learning other"):
        spawn.learn("fresh", "something", "m")
    # A started job: its command and first state.
    (d / "state.json").write_text(json.dumps(dict(job="other-1", kind="learn", name="other", outcome="done", pid=1, started=1)))
    started = []

    class Proc:
        pid = 4242

        def wait(self):
            return 0
    monkeypatch.setattr(spawn.subprocess, "Popen", lambda cmd, **k: started.append(cmd) or Proc())
    out = spawn.calibrate("fluffy", "m", url="http://127.0.0.1:8009")
    assert out["pid"] == 4242 and out["job"].startswith("fluffy-calibrate-")
    assert started[0][-9:] == ["calibrate", "fluffy", "m", "--url", "http://127.0.0.1:8009", "--job", out["job"], "--origin", "server"]
    st = json.loads((state.job_dir(out["job"]) / "state.json").read_text())
    assert st["kind"] == "calibrate" and "dose" not in st and st["outcome"] is None and st["origin"] == "server"
    assert config.home() in state.job_dir(out["job"]).parents


def test_pick_loader_uses_omlx_when_mlx_lm_lacks_the_architecture(tmp_path):
    """Flash Next's qwen4_exp is not in mlx_lm: its first /learn failed there (2026-10-07)."""
    from metalscope.engines.mlx import pick_loader
    known, unknown = tmp_path / "known", tmp_path / "unknown"
    known.mkdir(), unknown.mkdir()
    (known / "config.json").write_text(json.dumps({"model_type": "llama"}))
    (unknown / "config.json").write_text(json.dumps({"model_type": "qwen4_exp"}))
    assert pick_loader(str(known)) == "mlx_lm"
    assert pick_loader(str(unknown)) == "omlx"
    assert pick_loader(str(tmp_path / "missing")) == "omlx"


def test_the_step_list_follows_the_phases():
    j = learn_job("x", "d", "/nonexistent", "m", admin=object(), job="x-steps")
    status = lambda: {s["key"]: s["status"] for s in j.state["steps"]}
    j.phase("writing")
    j._corpus_stage("writing the pairs")
    assert status()["corpus"] == "running" and j.step("corpus")["detail"] == "writing the pairs"
    j.summarize("corpus", "16 pairs")
    j.phase("waiting for memory")
    assert status()["corpus"] == "done" and status()["unload"] == "running"
    j.phase("selection sweep", 10, 100)
    sel = j.step("selection")
    assert status()["unload"] == "done" and sel["status"] == "running" and (sel["n"], sel["total"]) == (10, 100)
    j._close_steps(failed=True)
    assert status()["selection"] == "failed" and status()["ladder"] == "pending"
    saved = json.loads((state.job_dir("x-steps") / "state.json").read_text())
    assert saved["steps"][0]["summary"] == "16 pairs"


def test_a_phase_far_past_its_usual_time_warns_once_and_never_stops_the_job(monkeypatch):
    """The usual time: the phase's weight at the run's pace so far; the estimate: its time scaled to its count, from 5%
    of it. Over 4x, once the phase has run its usual time: one warning line, in the log and the state until the next
    phase."""
    from metalscope.learn import job as J
    clock = [1000.0]
    monkeypatch.setattr(J.time, "time", lambda: clock[0])
    j = learn_job("x", "d", None, "m", engine="ds4", job="x-slow")
    at = lambda t, *a: (clock.__setitem__(0, 1000.0 + t), j.phase(*a))
    at(0, "writing")
    at(600, "presence")
    at(660, "measuring the items")
    at(960, "selection sweep", 0, 7200)            # usual: 0.53 / 0.11 of 960 s, 77 min; warns past 4x, 5.1 h
    for t, n in ((600, 100), (1500, 1000)):        # 100 is under 5% (its time so far, 10 min); 1000: 3 h
        at(960 + t, "selection sweep", n, 7200)
        assert j.state["warning"] is None
    at(960 + 3600, "selection sweep", 1100, 7200)  # 6.5 h, but an hour in: under its usual time, no warning yet
    assert j.state["warning"] is None
    at(960 + 4800, "selection sweep", 1300, 7200)  # 7.4 h, 80 min in
    msg = "selection sweep: estimated 7.4 h, expected about 77 min; something is off, consider stopping it"
    assert j.state["warning"] == msg and j.state["log"][-1] == msg and j.state["outcome"] is None
    at(960 + 7200, "selection sweep", 1500, 7200)
    assert j.state["log"].count(msg) == 1 and j.state["warning"] == msg
    at(960 + 7300, "fluency ladder", 0, 20)        # the next phase: the warning goes, the log keeps it
    assert j.state["warning"] is None
    assert (state.job_dir("x-slow") / "log.txt").read_text().count(msg) == 1


def test_slow_early_items_raise_no_warning_before_the_usual_time(monkeypatch):
    """blunt's test sweep: expected about 11 min, its first items slow (scaled from 5% of them, 45 min), done in 20.
    No warning: the estimate counts only once the phase has run its usual time."""
    from metalscope.learn import job as J

    class Two(J.Job):
        KIND = "two"
        WEIGHTS = {"before": 1.0, "test sweep": 1.0}
        STEPS = (("before", "before", ("before",)), ("test", "test", ("test sweep",)))
    clock = [1000.0]
    monkeypatch.setattr(J.time, "time", lambda: clock[0])
    j = Two("x-blunt", "m")
    at = lambda t, *a: (clock.__setitem__(0, 1000.0 + t), j.phase(*a))
    at(0, "before")
    at(660, "test sweep", 0, 60)                     # usual: 660 s, 11 min; 4x is 44 min
    for t, n in ((135, 3), (300, 10), (600, 24), (900, 38), (1200, 60)):     # 3 of 60 in 2.25 min: 45 min scaled
        at(660 + t, "test sweep", n, 60)
        assert j.state["warning"] is None, t
    assert not any("estimated" in line for line in j.state["log"])


def test_a_learn_job_stopped_at_the_items_cant_be_steered_and_releases_the_gpu(monkeypatch):
    """The child stops after the items (nothing to push on): no sweep, ladder, grades or test, the lock released, can't
    be steered, no calibration."""
    from metalscope.learn import job as J
    asked, killed = _ds4_setup(monkeypatch)
    why = "can't be steered: m already picks the toasty option on 59 of 60 items unsteered; rephrase ..."
    monkeypatch.setattr(J.LearnJob, "measured", lambda self: dict(steerable=False, reason=why))
    _ds4_child(monkeypatch, CHILD_LINES[:4] + [_ev(step="measuring the items", summary="0 usable of 60 · push not testable"),
                                               f"[toasty] {why}; no sweep, ladder or test\n",
                                               _ev(stage="done", profile="/p/profile.json")])
    st = learn_job("toasty", "d", None, "m", engine="ds4", url=PROXY, job="toasty-none").run()
    assert st["outcome"] == "done" and st["result"]["steerable"] is False and st["result"]["reason"] == why
    steps = {s["key"]: s["status"] for s in st["steps"]}
    assert [steps[k] for k in ("selection", "ladder", "test", "calibrate")] == ["skipped"] * 4
    assert steps["items"] == steps["release"] == "done" and "label" not in steps
    assert state.outcome_text(st) == "can't be steered"
    assert gpulock.held() is None and not killed and (PROXY, "calibrate") not in asked


def test_a_dead_job_without_an_outcome_reads_as_interrupted():
    d = state.job_dir("x-1")
    d.mkdir(parents=True)
    dead = subprocess.Popen([sys.executable, "-c", "pass"])
    dead.wait()
    (d / "state.json").write_text(json.dumps(dict(job="x-1", kind="learn", name="x", phase="selection sweep", pid=dead.pid, outcome=None)))
    st = state.read_state("x-1")
    assert st["outcome"] == "interrupted" and "stopped without finishing" in st["error"]
    assert state.list_jobs()[-1]["job"] == "x-1"
    with pytest.raises(ValueError):
        state.job_dir("..")


def test_a_job_that_died_before_its_state_says_why_from_its_output():
    """A job the server started that failed before it wrote its own state (the server's first one has no steps):
    the last line it printed is why."""
    d = state.job_dir("x-2")
    d.mkdir(parents=True)
    dead = subprocess.Popen([sys.executable, "-c", "pass"])
    dead.wait()
    (d / "state.json").write_text(json.dumps(dict(job="x-2", kind="learn", name="x", phase="starting", pid=dead.pid,
                                                  outcome=None, log=[])))
    (d / "stdout.txt").write_text("Traceback (most recent call last):\n  ...\nerror: oMLX does not serve m; pass --model PATH\n\n")
    assert state.read_state("x-2")["error"] == "oMLX does not serve m; pass --model PATH"
    (d / "stdout.txt").write_text("ValueError: bad \x1b]52;c;aGk=\x07 " + "x" * 400 + "\n")   # it reaches the dock
    why = state.read_state("x-2")["error"]
    assert why.startswith("ValueError: bad ·]52;c;aGk=· xxx") and len(why) <= 200 and why.endswith("…")
    (d / "stdout.txt").write_text("")
    assert "stopped without finishing" in state.read_state("x-2")["error"]


# ---------------------------------------------------------------- a stored calibration, read

def _stored_calibration(served="m", concept="toy"):
    """A calibration of ``concept`` on ``served``: best 12 of 18 at 0.4."""
    prof = models.profile_path(served, concept)
    prof.parent.mkdir(parents=True, exist_ok=True)
    prof.write_text(json.dumps(dict(reader=dict(layer=5, best=dict(strength=0.4)))))
    table = [dict(dose=0.2, good=9, turns=18), dict(dose=0.3, good=11, turns=18), dict(dose=0.4, good=12, turns=18),
             dict(dose=0.6, good=4, turns=18)]
    cal = dict(version=4, layer=5, turns=18, default_dose=0.4, good=12, strengths=table, reason="12/18 good @0.4", norms=None,
               profile_mtime=prof.stat().st_mtime)
    p = models.calibration_path(served, concept)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(cal))
    return p


def test_spawn_hands_the_corpus_on(monkeypatch, tmp_path):
    started = []

    class Proc:
        pid = 4242

        def wait(self):
            return 0
    monkeypatch.setattr(spawn.subprocess, "Popen", lambda cmd, **k: started.append(cmd) or Proc())
    _corpus(tmp_path / "kept")
    monkeypatch.setattr(spawn, "busy", lambda: None)                                 # one start after another
    out = spawn.learn("kept", "", "m", corpus=str(tmp_path / "kept"))
    assert started[0][3:9] == ["concept", "learn", "kept", "m", "--corpus", str(tmp_path / "kept")]
    assert "--pass" not in started[0] and out["pid"] == 4242
    _stored_calibration("m", "toy")
    spawn.calibrate("toy", "m")
    assert started[-1][3:7] == ["concept", "calibrate", "toy", "m"] and "--pass" not in started[-1]
