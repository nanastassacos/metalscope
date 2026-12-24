"""concept learn on a hosted engine (ds4, llama: the ServedWindow): the lock, the GPU child, failures, a supplied
corpus, the engine picked, spawn's arguments."""
import json

import pytest

from metalscope import gpulock, models
from metalscope.learn import command as Cmd, job as J, plan as P, spawn, state, window as Win, writer as W
from tests.helpers import (CHILD_LINES, PROXY, ds4_child as _ds4_child, ds4_setup as _ds4_setup,
                           learn_job, supplied_corpus as _corpus)


pytestmark = pytest.mark.usefixtures("all_served", "dose_units")


def test_a_job_on_an_engine_its_phases_were_never_timed_on_shows_no_time_left():
    """llama's learn job (Host.timed_jobs False): progress, but no ETA in its state (the widget) or on the GPU lock
    (the 409 text): SERVED_WEIGHTS were measured on ds4."""
    from metalscope.hosted import host

    class Probe(J.GpuJob):
        KIND, SERVED_STEPS, SERVED_WEIGHTS = "learn", J.LearnJob.SERVED_STEPS, J.LearnJob.SERVED_WEIGHTS
    for engine, timed in (("ds4", True), ("llama", False)):
        job = Probe(f"probe-{engine}", "m", Win.ServedWindow(host(engine)))
        job.state["started"] -= 600
        job.phase("fluency ladder", 1, 2)
        assert job.state["progress"] > J.Job.ETA_FROM and (job.state["eta"] is not None) == timed, engine
        job.live.release()


def test_a_learn_job_on_ds4_holds_the_lock_and_measures_the_served_model(monkeypatch):
    import sys
    from metalscope.learn import job as J
    asked, killed = _ds4_setup(monkeypatch)
    seen = _ds4_child(monkeypatch, CHILD_LINES)
    st = learn_job("toasty", "Toasty things.", None, "m", engine="ds4", url=PROXY, job="toasty-1").run()
    assert st["outcome"] == "done", st["error"]
    assert st["window"] == "ds4" and "need_gb" not in st and st["profile"] == "/p/profile.json"
    assert seen["holder"].what == "learning toasty" and seen["pass_fds"]                 # the child ran under the lock
    assert seen["cmd"] == [sys.executable, "-m", "metalscope.learn.gpu", "m", "--engine", "ds4", "--url", PROXY,
                           "toasty", "--seed", "0"]                                          # no --model, no memory limit
    assert seen["env"]["PYTHONUNBUFFERED"] == "1" and gpulock.held() is None and not killed
    assert [s["key"] for s in st["steps"]] == ["corpus", "hold", "presence", "items", "selection", "ladder",
                                               "test", "release", "calibrate"]
    assert [s["status"] for s in st["steps"]] == ["done"] * 9
    steps = {s["key"]: s["summary"] for s in st["steps"]}
    assert steps["ladder"] == "replies break from dose 1.6 · test dose 0.4"
    assert steps["hold"] == "ds4 keeps serving m · chat refused while it is measured" and steps["release"] == "chat works again"
    # The writer, the proxy check and the calibration all asked the ds4 proxy.
    assert asked == [(PROXY, "/scope/api/ds4"), (PROXY, "writer", "m"), (PROXY, "/scope/api/ds4"), (PROXY, "calibrate")]
    assert st["result"]["calibration"]["good"] == 15 and models.concept_dir("m", "toasty").is_dir()
    assert steps["calibrate"] == "15/18 good @0.4"
    # The writer's instructions are kept beside the texts, and the corpus says who wrote them.
    writing = json.loads((models.concept_dir("m", "toasty") / "writing.json").read_text())
    assert writing["prompts"] == ["spec?", "pairs?", "items?"] and writing["writer"] == "m"
    assert st["corpus"]["texts"] == 'texts: written by m from "Toasty things." (2026-10-28)' and not st["corpus"]["stored"]
    assert st["corpus"]["source"] == "write"
    assert st["result"]["steer"] is None                          # the faked profile path holds no profile
    # Its stages are the ds4 weights' (the child's own included), and they add up.
    assert {json.loads(l[2:])["stage"] for l in CHILD_LINES if '"stage"' in l} - {"done"} <= set(J.LearnJob.SERVED_WEIGHTS)
    assert sum(J.LearnJob.SERVED_WEIGHTS.values()) == pytest.approx(1.0)


def test_a_learn_job_on_llama_runs_as_on_ds4_its_steps_naming_llama(monkeypatch):
    """The same served window on llama.cpp: its proxy's info route asked, the child on --engine llama, the hold step
    named for it."""
    import sys
    asked, killed = _ds4_setup(monkeypatch, route="/scope/api/llama")
    seen = _ds4_child(monkeypatch, CHILD_LINES)
    url = "http://127.0.0.1:8011"
    st = learn_job("toasty", "Toasty things.", None, "m", engine="llama", url=url, job="toasty-llama").run()
    assert st["outcome"] == "done", st["error"]
    assert st["window"] == "llama" and seen["holder"].what == "learning toasty" and not killed
    assert seen["cmd"] == [sys.executable, "-m", "metalscope.learn.gpu", "m", "--engine", "llama", "--url", url,
                           "toasty", "--seed", "0"]
    steps = {s["key"]: s for s in st["steps"]}
    assert steps["hold"]["label"] == "hold llama" and steps["release"]["label"] == "release"
    assert steps["hold"]["summary"] == "llama keeps serving m · chat refused while it is measured"
    assert asked == [(url, "/scope/api/llama"), (url, "writer", "m"), (url, "/scope/api/llama"), (url, "calibrate")]


def test_a_learn_job_on_ds4_that_fails_releases_the_lock_and_reloads_nothing(monkeypatch):
    # The proxy serves another model: refused before any corpus is written.
    asked, killed = _ds4_setup(monkeypatch, proxy_name="other")
    seen = _ds4_child(monkeypatch, CHILD_LINES)
    st = learn_job("toasty", "d", None, "m", engine="ds4", url=PROXY, job="toasty-other").run()
    assert st["outcome"] == "failed" and st["error"] == f"the ds4 proxy at {PROXY} serves other, not m"
    assert asked == [(PROXY, "/scope/api/ds4")] and seen == {} and gpulock.held() is None
    assert not models.concept_dir("m", "toasty").exists() and not (state.job_dir("toasty-other") / "concept").exists()
    # It switched after the corpus was written: refused under the lock, before any child; the lock released, the
    # corpus moved out.
    asked, killed = _ds4_setup(monkeypatch, proxy_name=["m", "other"])
    seen = _ds4_child(monkeypatch, CHILD_LINES)
    st = learn_job("toasty", "d", None, "m", engine="ds4", url=PROXY, job="toasty-switched").run()
    assert st["outcome"] == "failed" and st["error"] == f"the ds4 proxy at {PROXY} serves other, not m"
    assert seen == {} and gpulock.held() is None and not models.concept_dir("m", "toasty").exists()
    assert (state.job_dir("toasty-switched") / "concept" / "pos.txt").exists()
    # The child dies: its error, the lock released, nothing to reload.
    asked, killed = _ds4_setup(monkeypatch)
    _ds4_child(monkeypatch, CHILD_LINES[:2] + ["Traceback (most recent call last):\n",
                                               "RuntimeError: ds4-server /v1/completions: HTTP 500: busy\n"], rc=1)
    st = learn_job("toasty", "d", None, "m", engine="ds4", url=PROXY, job="toasty-died").run()
    assert st["outcome"] == "failed" and st["error"] == ("the GPU run exited with code 1: RuntimeError: ds4-server "
                                                         "/v1/completions: HTTP 500: busy")
    steps = {s["key"]: s["status"] for s in st["steps"]}
    assert steps["presence"] == "failed" and steps["release"] == "done" and steps["calibrate"] == "pending"
    assert gpulock.held() is None and not killed and not models.concept_dir("m", "toasty").exists()
    # A cancel: the child is stopped first.
    _ds4_setup(monkeypatch)
    _ds4_child(monkeypatch, CHILD_LINES[:3], interrupt=True)
    st = learn_job("toasty", "d", None, "m", engine="ds4", url=PROXY, job="toasty-cancel").run()
    assert st["outcome"] == "failed" and st["error"] == "stopped" and gpulock.held() is None
    # Another job holds the GPU: refused before anything is written.
    asked, _ = _ds4_setup(monkeypatch)
    seen = _ds4_child(monkeypatch, CHILD_LINES)
    lock = gpulock.GpuLock(gpulock.Holder("learning other")).acquire()
    try:
        st = learn_job("toasty", "d", None, "m", engine="ds4", url=PROXY, job="toasty-busy").run()
    finally:
        lock.release()
    assert st["outcome"] == "failed" and st["error"].startswith("the GPU is in use: learning other")
    assert asked == [] and seen == {}


def test_the_cancelled_ds4_child_was_sent_sigterm(monkeypatch):
    import signal
    _, killed = _ds4_setup(monkeypatch)
    _ds4_child(monkeypatch, CHILD_LINES[:3], interrupt=True)
    learn_job("toasty", "d", None, "m", engine="ds4", url=PROXY, job="toasty-sig").run()
    assert killed == [(987654321, signal.SIGTERM)]


def test_on_ds4_the_writer_is_the_served_model():
    plan = P.learn_plan("toasty", "m", "d", writer="other", engine="ds4")
    assert plan["taken"].startswith("on ds4 the corpus writer is the served model (m), not other")
    assert P.learn_plan("toasty", "m", "d", writer="other", engine="mlx")["taken"] is None     # oMLX serves many


def test_a_supplied_corpus_skips_the_writer_and_records_where_it_came_from(monkeypatch, tmp_path):
    from metalscope import client
    asked, _ = _ds4_setup(monkeypatch)
    monkeypatch.setattr(client.Client, "post", lambda *a, **k: pytest.fail("a supplied corpus sent a chat request"))
    _ds4_child(monkeypatch, CHILD_LINES)
    src = _corpus(tmp_path / "blunt", learned=dict(writer="claude-opus-5-5", request="crisp textures"))
    writing = dict(writer="claude-opus-5-5", date="2026-10-27", request="crisp textures", prompts=["Write 10 pairs."])
    (src / "writing.json").write_text(json.dumps(writing))
    # The writer is not the served model, which on ds4 only a supplied corpus may be.
    st = learn_job("toasty", None, None, "m", engine="ds4", url=PROXY, job="toasty-supplied", corpus=str(src)).run()
    assert st["outcome"] == "done", st["error"]
    assert not [a for a in asked if "writer" in a] and st["description"] == "crisp textures"
    assert st["supplied"] == str(src.resolve()) and st["writer"] == "claude-opus-5-5"
    d = models.concept_dir("m", "toasty")
    meta = json.loads((d / "concept.json").read_text())
    assert meta["learned"]["writer"] == "claude-opus-5-5" and meta["learned"]["corpus"] == str(src.resolve())
    assert (d / "pos.txt").read_text() == (src / "pos.txt").read_text() and st["corpus"]["pairs"] == 10
    assert {s["key"]: s["summary"] for s in st["steps"]}["corpus"].endswith("· supplied")
    assert json.loads((d / "writing.json").read_text()) == writing          # the supplied DIR's writing.json, copied
    # Where the texts came from and who wrote them: the supplied texts' own record, never the served model.
    date = meta["learned"]["date"]
    assert (st["corpus"]["source"], st["corpus"]["stored"]) == ("corpus", False)
    assert st["corpus"]["texts"] == f'texts: written by claude-opus-5-5 from "crisp textures" ({date})'
    assert {s["key"]: s["detail"] for s in st["steps"]}["corpus"] == f"supplied from {src.resolve()}, written by claude-opus-5-5 ({date})"
    # No writer in the file: no record, none made up; every pair used, as for stored texts; no writing.json.
    plain = _corpus(tmp_path / "plain", pairs=20)
    out = W.read_corpus(plain, "toasty")
    assert "writer" not in out["concept"]["learned"] and len(out["pos"]) == 20 == len(out["neg"])
    assert out["writing"] is None
    st = learn_job("plain", None, None, "m", engine="ds4", url=PROXY, job="plain-supplied", corpus=str(plain)).run()
    assert st["outcome"] == "done", st["error"]
    assert (st["writer"], st["corpus"]["source"], st["corpus"]["texts"]) == ("unknown", "corpus", "texts: no record of who wrote them")
    assert {s["key"]: s["detail"] for s in st["steps"]}["corpus"] == f"supplied from {plain.resolve()}, no record of who wrote them"


def test_supplied_texts_follow_the_one_rule_for_existing_texts(monkeypatch, tmp_path):
    # Like stored texts: the structure must hold (else nothing runs), the writer's pair rules are only reported.
    from metalscope import cli
    _ds4_setup(monkeypatch)
    seen = _ds4_child(monkeypatch, CHILD_LINES)
    short = lambda pos: pos.__setitem__(2, "He bit the crisp apple.")
    out = W.read_corpus(_corpus(tmp_path / "short", pos_edit=short), "toasty")
    assert out["log"]["warnings"] == ["pair 3: lengths more than 15% apart in words (5 / 17 words)"]
    out = W.read_corpus(_corpus(tmp_path / "name", pos_edit=lambda p: p.__setitem__(0, p[0].replace("crisp", "toasty"))),
                        "toasty")
    assert out["log"]["warnings"][0].startswith("pair 1: uses the concept's own name")
    with pytest.raises(SystemExit, match="only 7 pairs"):
        cli.main(["concept", "learn", "toasty", "m", "--corpus", str(_corpus(tmp_path / "few", pairs=7))])
    assert seen == {} and not models.concept_dir("m", "toasty").exists()             # nothing ran, nothing written
    with pytest.raises(ValueError, match="pos.txt has 9 sentences and neg.txt 10"):   # a # line is a comment
        W.read_corpus(_corpus(tmp_path / "hash", pos_edit=lambda p: p.__setitem__(3, "# " + p[3])), "toasty")
    with pytest.raises(ValueError, match="pos.txt has 11 sentences and neg.txt 10"):
        W.read_corpus(_corpus(tmp_path / "odd", pos_edit=lambda p: p.append(p[0])), "toasty")
    d = _corpus(tmp_path / "items")
    (d / "task.json").write_text(json.dumps(dict(items=[dict(prompt="Which?", options=["a", "b"], target="a")])))
    with pytest.raises(ValueError, match="only 1 task items are usable"):
        W.read_corpus(d, "toasty")
    d = _corpus(tmp_path / "nodesc")
    (d / "concept.json").write_text(json.dumps(dict(kind="style")))
    with pytest.raises(ValueError, match="a description is needed"):
        W.read_corpus(d, "toasty")


def test_corpus_makes_the_description_optional_and_refuses_a_writer(monkeypatch, tmp_path):
    from metalscope import cli
    from metalscope.learn import command as Cmd, plan as P
    made = []
    monkeypatch.setattr(Cmd, "_main", lambda args, make, report, copy=True, words=None: made.append(make))
    monkeypatch.setattr(P, "pick_engine", lambda name, url=None: "ds4")
    src = _corpus(tmp_path / "c")
    cli.main(["concept", "learn", "toasty", "m", "--corpus", str(src)])
    job = made[-1](None)
    assert job.description == "Crisp textures. Contrast: soft." and job.writer_model == "unknown"
    with pytest.raises(SystemExit, match=r"toasty needs a description \(--description\)"):
        cli.main(["concept", "learn", "toasty", "m"])
    with pytest.raises(SystemExit, match="--writer and --corpus"):
        cli.main(["concept", "learn", "toasty", "m", "--corpus", str(src), "--writer", "other"])
    assert len(made) == 1


def test_the_engine_is_picked_by_what_the_ds4_proxy_serves(monkeypatch):
    from metalscope import client, cli
    from metalscope.learn import command as Cmd, plan as P
    _ds4_setup(monkeypatch)
    assert P.pick_engine("m") == "ds4" and P.pick_engine("other") == "mlx"
    _ds4_setup(monkeypatch, route="/scope/api/llama")                 # llama's proxy serves it
    assert P.pick_engine("m") == "llama" and P.pick_engine("other") == "mlx"
    _ds4_setup(monkeypatch)

    def down(self, path, timeout=60):
        raise client.ServerError("no metalscope server")
    monkeypatch.setattr(client.Client, "get", down)
    assert P.pick_engine("m") == "mlx"
    # The command line: auto by default, ds4 needs no checkpoint path, --strengths reach the child.
    made = []
    monkeypatch.setattr(Cmd, "_main", lambda args, make, report, copy=True, words=None: made.append((copy, make)))
    monkeypatch.setattr(P, "pick_engine", lambda name, url=None: "ds4")
    cli.main(["concept", "learn", "toasty", "m", "--description", "d", "--strengths", "0.05,0.1"])
    copy, make = made[-1]
    job = make(None)
    assert copy is False and job.window.name == "ds4" and job.window.url == "http://127.0.0.1:8009"
    assert job.extra_args() == ["toasty", "--seed", "0", "--strengths", "0.05,0.1"]
    cli.main(["concept", "learn", "crunchy2", "m", "--description", "d", "--engine", "mlx"])
    assert made[-1][0] is True
    cli.main(["concept", "learn", "crunchy3", "m", "--description", "d", "--model", "/ckpt"])    # auto, a path: a copy
    assert made[-1][0] is True


def test_spawn_hands_the_engine_url_and_strengths_on(monkeypatch):
    started = []

    class Proc:
        pid = 4242

        def wait(self):
            return 0
    monkeypatch.setattr(spawn.subprocess, "Popen", lambda cmd, **k: started.append(cmd) or Proc())
    out = spawn.learn("toasty", "Toasty things.", "m", None, "ds4", PROXY, [0.05, 0.1])
    assert started[0][3:] == ["concept", "learn", "toasty", "m", "--description=Toasty things.", "--engine", "ds4",
                              "--url", PROXY, "--strengths", "0.05,0.1", "--job", out["job"], "--origin", "server"]
    assert json.loads((state.job_dir(out["job"]) / "state.json").read_text())["window"] == "ds4"


def test_a_job_pi_starts_takes_free_text_that_begins_with_a_dash(monkeypatch):
    """A description (or writer) starting with "-" reaches the job as it was given, not as an option its command line
    refuses before the job exists."""
    from metalscope import cli
    started, made = [], []

    class Proc:
        pid = 4242

        def wait(self):
            return 0
    monkeypatch.setattr(spawn.subprocess, "Popen", lambda cmd, **k: started.append(cmd) or Proc())
    monkeypatch.setattr(spawn, "busy", lambda: None)                                 # one start after another
    monkeypatch.setattr(Cmd, "_main", lambda args, make, report, copy=True, words=None: made.append(make("/nonexistent")))
    spawn.learn("toasty", "-crisp", "m", None, "ds4", PROXY)            # one word: a space would let it through
    spawn.learn("toasted", "Toasted things.", "m", "-w", "mlx")
    for cmd in started:
        assert cmd[1:3] == ["-m", "metalscope.cli"]
        cli.main(cmd[3:])                                # the job's own command line, as it parses it
    assert [(j.name, j.description, j.writer_model) for j in made] == [
        ("toasty", "-crisp", "m"), ("toasted", "Toasted things.", "-w")]


def test_a_dsml_tool_call_counts_as_a_tool_call():
    from metalscope.learn import calibrate as K
    assert K.is_tool("hm</think>\n\n<｜DSML｜function_calls>\n<｜DSML｜invoke name=\"bash\">")
    assert not K.is_tool("<｜DSML｜function_calls> while thinking") and not K.is_tool("hm</think>plain answer")


def test_a_cancel_waits_for_the_final_files():
    import os
    import signal
    from metalscope.learn import calibrate as K
    seen = []
    old = signal.signal(signal.SIGTERM, lambda n, f: seen.append("cancel"))
    try:
        with K._held():
            os.kill(os.getpid(), signal.SIGTERM)
            seen.append("swapped")
    finally:
        signal.signal(signal.SIGTERM, old)
    assert seen == ["swapped", "cancel"]
