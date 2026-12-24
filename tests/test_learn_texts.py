"""A concept's texts, kept in each model's own folder: own, shipped, supplied or written; written whole; taken
back when a run fails; the plan's checks."""
import json
import shutil
from pathlib import Path

import pytest

from metalscope import gpulock, models
from metalscope.learn import command as Cmd, job as J, plan as P, spawn, state, window as Win, writer as W
from tests.helpers import (CHILD_LINES, PROXY, ds4_child as _ds4_child, ds4_setup as _ds4_setup,
                           learn_job, supplied_corpus as _corpus)


pytestmark = pytest.mark.usefixtures("all_served", "dose_units")


NO_DOSE_UNITS = P.no_dose_units        # the real check, for the test of it


def _stored(name="humorous", pairs=10, writing=True, model="m"):
    """A concept's texts in ``model``'s own folder, written by another model, with two pairs that break the writer's
    rules (its own name, lengths far apart): a model's own texts are used as they are."""
    def edit(pos):
        pos[0] = pos[0].replace("crisp", "humorous")
        pos[2] = "He bit the crisp apple."
    d = _corpus(models.concept_dir(model, name), pairs=pairs, pos_edit=edit,
                learned=dict(writer="DeepSeek-V4.1", request="dry humour", date="2026-10-20"))
    if writing:
        (d / "writing.json").write_text(json.dumps(dict(writer="DeepSeek-V4.1", date="2026-10-20", request="dry humour",
                                                        prompts=["Write the spec.", "Write the pairs."])))
    return d


def _snapshot(d):
    """Every file under ``d``: its bytes and mtime."""
    return {str(p.relative_to(d)): (p.read_bytes(), p.stat().st_mtime_ns) for p in sorted(d.rglob("*")) if p.is_file()}


TEXT_FILES = ["concept.json", "neg.txt", "pos.txt", "task.json", "writing.json"]


def test_a_models_own_texts_win_and_take_no_corpus_or_writer(tmp_path):
    d = _stored()
    p = P.learn_plan("humorous", "m")
    assert (p["source"], p["texts"], p["description"], p["taken"]) == (
        "own", "texts: written by DeepSeek-V4.1 (2026-10-20)", "dry humour", None)
    assert "stored" not in p and p["read"]["path"] == str(d)
    other = str(_corpus(tmp_path / "c"))
    assert P.learn_plan("humorous", "m", corpus=other)["taken"] == "humorous has its own texts on m: learn it without --corpus"
    assert P.learn_plan("humorous", "m", writer="x")["taken"] == "humorous's texts exist, so nothing is written: no --writer to pick"
    assert P.learn_plan("humorous", "m", "else")["notes"] == ["the description given is ignored: humorous's texts have their own"]
    # Another model has none of them: it takes --corpus, or writes its own.
    assert P.learn_plan("humorous", "n", corpus=other)["source"] == "corpus"


def test_a_shipped_concept_is_copied_into_each_models_own_folder(monkeypatch):
    from metalscope import config
    from metalscope.concepts import corpus as C
    shipped = _snapshot(C.DATA_DIR / "fluffy")
    _ds4_setup(monkeypatch)
    _ds4_child(monkeypatch, CHILD_LINES)
    p = P.learn_plan("fluffy", "m")
    assert (p["source"], p["texts"]) == ("shipped", "texts: hand-written by Claude Fable 5.1 (2026-10-05)")
    st = learn_job("fluffy", "", None, "m", engine="ds4", url=PROXY, job="fluffy-1").run()
    assert st["outcome"] == "done", st["error"]
    a = models.concept_dir("m", "fluffy")
    assert {f: b for f, (b, _) in _snapshot(a).items()} == {f: b for f, (b, _) in shipped.items()}
    assert st["corpus"]["path"] == str(a) and st["corpus"]["stored"] and st["corpus"]["source"] == "shipped"
    assert any(line.endswith(f"shipped texts copied into {a}") for line in st["log"])
    assert next(s for s in st["steps"] if s["key"] == "corpus")["detail"] == (
        "shipped texts, written by Claude Fable 5.1 (by hand) (2026-10-05)")
    # Another model gets its own copy; the shipped folder and the definitions are untouched.
    _ds4_setup(monkeypatch, proxy_name="n")
    st = learn_job("fluffy", "", None, "n", engine="ds4", url=PROXY, job="fluffy-2").run()
    assert st["outcome"] == "done", st["error"]
    assert C.texts_dir("n", "fluffy") == models.concept_dir("n", "fluffy") != a
    assert _snapshot(C.DATA_DIR / "fluffy") == shipped and not (config.home() / "concepts").exists()
    # A re-run on the first model reads its own copy now.
    assert P.learn_plan("fluffy", "m")["source"] == "own"


def test_supplied_texts_go_into_the_models_folder_and_define_a_new_name_once(monkeypatch, tmp_path):
    from metalscope.concepts import corpus as C
    _ds4_setup(monkeypatch)
    _ds4_child(monkeypatch, CHILD_LINES)
    src = _corpus(tmp_path / "src", learned=dict(writer="claude-opus-5-5", request="crisp textures"))
    p = P.learn_plan("toasty", "m", None, str(src))
    assert (p["source"], p["texts"]) == ("corpus", None)
    st = learn_job("toasty", "", None, "m", engine="ds4", url=PROXY, job="toasty-1", corpus=str(src)).run()
    assert st["outcome"] == "done", st["error"]
    assert (models.concept_dir("m", "toasty") / "pos.txt").read_text() == (src / "pos.txt").read_text()
    assert json.loads(models.definition_path("toasty").read_text()) == dict(name="toasty", description="crisp textures")
    assert C.definition("toasty") == "crisp textures"
    # A defined name or a shipped one takes --corpus too; neither writes a definition.
    _ds4_setup(monkeypatch, proxy_name="n")
    before = models.definition_path("toasty").read_bytes()
    st = learn_job("toasty", "something new", None, "n", engine="ds4", url=PROXY, job="toasty-2", corpus=str(src)).run()
    assert st["outcome"] == "done", st["error"]
    assert models.definition_path("toasty").read_bytes() == before
    assert P.learn_plan("fluffy", "n", None, str(src))["source"] == "corpus"
    st = learn_job("fluffy", "", None, "n", engine="ds4", url=PROXY, job="fluffy-1", corpus=str(src)).run()
    assert st["outcome"] == "done", st["error"]
    assert not models.definition_path("fluffy").exists() and C.define("fluffy", "x") is None
    assert (models.concept_dir("n", "fluffy") / "pos.txt").read_text() == (src / "pos.txt").read_text()


def test_another_model_writes_its_own_texts_from_the_stored_definition(monkeypatch):
    _ds4_setup(monkeypatch)
    _ds4_child(monkeypatch, CHILD_LINES)
    st = learn_job("toasty", "Toasty things.", None, "m", engine="ds4", url=PROXY, job="toasty-1").run()
    assert st["outcome"] == "done", st["error"]
    a = models.concept_dir("m", "toasty")
    assert sorted(_snapshot(a)) == TEXT_FILES
    defined = models.definition_path("toasty").read_bytes()
    assert json.loads(defined) == dict(name="toasty", description="Toasty things.")
    before = _snapshot(a)
    # Model n: no description given, so the stored one; m's folder untouched, n writes its own.
    p = P.learn_plan("toasty", "n")
    assert (p["source"], p["description"], p["taken"]) == ("write", "Toasty things.", None)
    asked, _ = _ds4_setup(monkeypatch, proxy_name="n")
    st = learn_job("toasty", "", None, "n", engine="ds4", url=PROXY, job="toasty-2").run()
    assert st["outcome"] == "done", st["error"]
    assert (PROXY, "writer", "n") in asked and st["description"] == "Toasty things."
    b = models.concept_dir("n", "toasty")
    assert json.loads((b / "concept.json").read_text())["learned"]["request"] == "Toasty things."
    assert _snapshot(a) == before and models.definition_path("toasty").read_bytes() == defined
    # A description typed now is this run's; the definition stays as it was.
    _ds4_setup(monkeypatch, proxy_name="o")
    st = learn_job("toasty", "Warm bread.", None, "o", engine="ds4", url=PROXY, job="toasty-3").run()
    assert st["outcome"] == "done", st["error"]
    assert json.loads((models.concept_dir("o", "toasty") / "concept.json").read_text())["learned"]["request"] == "Warm bread."
    assert models.definition_path("toasty").read_bytes() == defined


def test_a_new_name_with_no_description_anywhere_is_refused():
    need = "toasty needs a description (--description): one line saying what it means"
    assert P.learn_plan("toasty", "m", "")["taken"] == need
    p = P.learn_plan("toasty", "m")                        # top's confirm: not asked yet
    assert (p["source"], p["description"], p["taken"]) == ("write", "", None)


def test_every_source_leaves_the_texts_in_the_models_folder_and_the_gpu_child_reads_only_them(monkeypatch, tmp_path):
    from types import SimpleNamespace
    from metalscope import concepts as C
    from metalscope.learn import gpu
    _ds4_setup(monkeypatch)
    _ds4_child(monkeypatch, CHILD_LINES)
    _stored("own")
    src = _corpus(tmp_path / "src", learned=dict(writer="claude-opus-5-5", request="crisp textures"))
    for name, desc, corpus in (("own", "", None), ("fluffy", "", None), ("supplied", "", str(src)), ("toasty", "Toasty.", None)):
        st = learn_job(name, desc, None, "m", engine="ds4", url=PROXY, job=f"{name}-1", corpus=corpus).run()
        assert st["outcome"] == "done", st["error"]
        d = models.concept_dir("m", name)
        assert {"concept.json", "pos.txt", "neg.txt", "task.json"} <= {p.name for p in d.iterdir()}, name
        assert C.texts_dir("m", name) == d, name
        if name != "toasty":                               # the faked writer's texts are too few to load
            c = C.load_concept("m", name)
            assert c.path == d and len(c.pos) == len((d / "pos.txt").read_text().splitlines()), name
    # The GPU child reads the texts of its engine's checkpoint, nothing else.
    read = []
    monkeypatch.setattr(C, "load_concept", lambda model, name: read.append((model, name)) or pytest.fail("stop"))
    with pytest.raises(pytest.fail.Exception):
        gpu.run(SimpleNamespace(checkpoint="m", tok=None, served="m"), "own")
    assert read == [("m", "own")]
    with pytest.raises(ValueError, match=r"no texts of own on n \("):
        C.corpus.load_concept("n", "own")


def test_texts_are_written_whole_or_not_at_all(monkeypatch):
    """A run killed while it writes the texts (SIGKILL: no cleanup) leaves no texts or all of them: each file is
    written under a dot-temp name and renamed in, concept.json last. The next run clears what a killed one left."""
    import os
    from metalscope.concepts import corpus as C
    files = {n: (C.DATA_DIR / "fluffy" / n).read_text() for n in TEXT_FILES if (C.DATA_DIR / "fluffy" / n).is_file()}
    d = models.concept_dir("m", "fluffy")
    real_rename, real_write = os.rename, Path.write_text
    steps = 2 * len(files)                                    # a temp written, then renamed, for each file
    for k in range(steps):
        n = [0]

        def count():
            n[0] += 1
            if n[0] > k:
                raise KeyboardInterrupt("killed")
        monkeypatch.setattr(J.os, "rename", lambda a, b: count() or real_rename(a, b))
        monkeypatch.setattr(Path, "write_text", lambda self, t, *a, **kw: count() or real_write(self, t, *a, **kw))
        job = learn_job("fluffy", "", None, "m", engine="ds4", url=PROXY, job=f"fluffy-k{k}")
        with pytest.raises(KeyboardInterrupt):
            job._put_texts(files)
        monkeypatch.setattr(J.os, "rename", real_rename)
        monkeypatch.setattr(Path, "write_text", real_write)
        assert C.texts_dir("m", "fluffy") is None and not (d / "concept.json").exists(), k     # no texts
        p = P.learn_plan("fluffy", "m")
        assert (p["source"], p["taken"]) == ("shipped", None), k
        # The next run writes them all, nothing left of the killed one.
        learn_job("fluffy", "", None, "m", engine="ds4", url=PROXY, job=f"fluffy-n{k}")._put_texts(files)
        assert sorted(f.name for f in d.iterdir()) == sorted(files), k
        assert all((d / f).read_text() == t for f, t in files.items())
        shutil.rmtree(d)
    # Texts there already (another run's, or the user's): never written over.
    learn_job("fluffy", "", None, "m", engine="ds4", url=PROXY, job="fluffy-a")._put_texts(files)
    with pytest.raises(FileExistsError):
        learn_job("fluffy", "", None, "m", engine="ds4", url=PROXY, job="fluffy-b")._put_texts(files)


def test_a_folder_with_part_of_the_texts_is_refused_until_deleted(monkeypatch, tmp_path):
    from metalscope import cli
    src = str(_corpus(tmp_path / "src"))
    d = models.concept_dir("m", "fluffy")
    d.mkdir(parents=True)
    (d / "concept.json").write_text("{}")                          # texts from an older run, cut short
    said = f"fluffy's texts on m are incomplete ({d}): metalscope concept delete fluffy m, then learn again"
    assert P.learn_plan("fluffy", "m")["taken"] == said                           # shipped
    assert P.learn_plan("fluffy", "m", corpus=src)["taken"] == said               # corpus
    (d / "pos.txt").write_text("a\n")
    assert P.learn_plan("fluffy", "m")["taken"] == said                           # reads as its own, but is not whole
    t = models.concept_dir("m", "toasty")
    t.mkdir(parents=True)
    (t / "concept.json").write_text("{}")
    said_t = f"toasty's texts on m are incomplete ({t}): metalscope concept delete toasty m, then learn again"
    assert P.learn_plan("toasty", "m", "Toasty.")["taken"] == said_t              # written
    # Deleted, it learns again.
    cli.main(["concept", "delete", "fluffy", "m", "--yes"])
    _ds4_setup(monkeypatch)
    _ds4_child(monkeypatch, CHILD_LINES)
    st = learn_job("fluffy", "", None, "m", engine="ds4", url=PROXY, job="fluffy-1").run()
    assert st["outcome"] == "done", st["error"]
    assert C_texts_whole(d)


def C_texts_whole(d):
    return all((d / f).is_file() for f in ("concept.json", "pos.txt", "neg.txt", "task.json"))


def test_a_taken_name_is_said_before_what_else_is_wrong_with_the_request(tmp_path):
    _stored("done")
    models.profile_path("m", "done").write_text("{}")
    taken = "a profile for 'done' already exists for m"
    assert P.learn_plan("done", "m", corpus=str(_corpus(tmp_path / "c")))["taken"] == taken
    assert P.learn_plan("done", "m", writer="x")["taken"] == taken
    assert P.learn_plan("done", "m")["taken"] == taken


def test_another_models_texts_of_an_undefined_name_are_never_read():
    _stored("pulled", model="n")                     # on n only (a pull, or texts written before definitions)
    assert P.learn_plan("pulled", "m", "")["taken"] == "pulled needs a description (--description): one line saying what it means"
    p = P.learn_plan("pulled", "m")                  # top's confirm
    assert (p["source"], p["description"], p["texts"], p["read"]) == ("write", "", None, None)


def test_the_library_shows_the_models_own_copy_of_a_shipped_concept():
    from metalscope.concepts import corpus as C
    d = models.concept_dir("m", "fluffy")
    shutil.copytree(C.DATA_DIR / "fluffy", d)
    meta = json.loads((d / "concept.json").read_text())
    (d / "concept.json").write_text(json.dumps(dict(meta, learned=dict(meta["learned"], writer="Someone else (by hand)"))))
    row = next(c for c in C.list_concepts("m") if c["name"] == "fluffy")
    assert row["path"] == str(d) and row["texts"].startswith("texts: hand-written by Someone else")
    row = next(c for c in C.list_concepts("n") if c["name"] == "fluffy")
    assert row["path"] == str(C.DATA_DIR / "fluffy")


def test_the_library_says_a_concept_learned_without_texts_here_has_none_whatever_else_has_some():
    from metalscope.concepts import corpus as C
    models.definition_path("half").parent.mkdir(parents=True)
    models.definition_path("half").write_text(json.dumps(dict(name="half", description="Half a thing.")))
    for name in ("half", "fluffy", "plain"):                      # a definition, shipped texts, nothing else
        models.concept_dir("m", name).mkdir(parents=True)
        models.profile_path("m", name).write_text("{}")           # a profile on m, no texts there (a pull without them)
    rows = {c["name"]: c for c in C.list_concepts("m")}
    assert {n: rows[n]["texts"] for n in ("half", "fluffy", "plain")} == dict.fromkeys(("half", "fluffy", "plain"),
                                                                                       "texts: none on this model")
    assert rows["half"]["description"] == "Half a thing." and rows["fluffy"]["title"] == "Fluffy"
    assert {c["name"]: c["texts"] for c in C.list_concepts("n")}["half"] == "texts: each model writes its own"


def test_a_failed_run_takes_back_what_it_made_and_only_that(monkeypatch, tmp_path):
    from metalscope import config
    _ds4_setup(monkeypatch)
    _ds4_child(monkeypatch, CHILD_LINES[:2] + ["RuntimeError: boom\n"], rc=1)
    # Written texts: moved into the job folder; the folder and the definition this run made go.
    st = learn_job("toasty", "Toasty things.", None, "m", engine="ds4", url=PROXY, job="toasty-died").run()
    assert st["outcome"] == "failed"
    assert not models.concept_dir("m", "toasty").exists() and not models.definition_path("toasty").parent.exists()
    assert not (config.home() / "models" / "m").exists()               # no empty folder left to read as data
    assert sorted(p.name for p in (state.job_dir("toasty-died") / "concept").iterdir()) == TEXT_FILES
    # A definition there before stays, and so do another model's texts.
    models.definition_path("toasty").parent.mkdir(parents=True)
    models.definition_path("toasty").write_text(json.dumps(dict(name="toasty", description="Toasty things.")))
    theirs = _stored("toasty", model="n")
    before, defined = _snapshot(theirs), models.definition_path("toasty").read_bytes()
    st = learn_job("toasty", "", None, "m", engine="ds4", url=PROXY, job="toasty-died-2").run()
    assert st["outcome"] == "failed" and not models.concept_dir("m", "toasty").exists()
    assert models.definition_path("toasty").read_bytes() == defined and _snapshot(theirs) == before
    # Shipped texts copied: removed with the folder; the shipped ones as they were.
    st = learn_job("fluffy", "", None, "m", engine="ds4", url=PROXY, job="fluffy-died").run()
    assert st["outcome"] == "failed" and not models.concept_dir("m", "fluffy").exists()
    assert not (state.job_dir("fluffy-died") / "concept").exists()
    # A folder there before (a calibration): the texts this run put there go, the folder and calibration stay.
    cal = models.calibration_path("m", "fluffy")
    cal.parent.mkdir(parents=True)
    cal.write_text("{}")
    st = learn_job("fluffy", "", None, "m", engine="ds4", url=PROXY, job="fluffy-died-2").run()
    assert st["outcome"] == "failed" and cal.exists() and sorted(p.name for p in cal.parent.parent.iterdir()) == ["m"]
    # Own texts: never touched.
    own = _stored("humorous")
    before = _snapshot(own)
    st = learn_job("humorous", "", None, "m", engine="ds4", url=PROXY, job="humorous-died").run()
    assert st["outcome"] == "failed" and _snapshot(own) == before


def test_a_models_own_texts_are_learned_again_with_nothing_written(monkeypatch):
    from metalscope import client
    asked, _ = _ds4_setup(monkeypatch)
    monkeypatch.setattr(client.Client, "post", lambda *a, **k: pytest.fail("own texts sent a chat request"))
    seen = _ds4_child(monkeypatch, CHILD_LINES)
    d = _stored()
    before = _snapshot(d)
    # On ds4 the writer need not be the served model: nothing is written. The description given is ignored.
    st = learn_job("humorous", "something else", None, "m", engine="ds4", url=PROXY, job="humorous-1").run()
    assert st["outcome"] == "done", st["error"]
    assert not [a for a in asked if "writer" in a] and seen["cmd"][-3:] == ["humorous", "--seed", "0"]
    assert (st["description"], st["writer"]) == ("dry humour", "DeepSeek-V4.1") and "stored" not in st
    assert _snapshot(d) == before and not models.definition_path("humorous").exists()   # as they were, nothing defined
    corpus = next(s for s in st["steps"] if s["key"] == "corpus")
    assert corpus["summary"] == ("10 pairs, 10 items · content · contrast: soft textures · own · "
                                 "2 pairs break the writer's rules (kept)")
    assert corpus["detail"] == "its own texts, written by DeepSeek-V4.1 (2026-10-20)"
    assert st["corpus"]["stored"] and st["corpus"]["path"] == str(d) and st["corpus"]["source"] == "own"
    assert st["corpus"]["texts"] == 'texts: written by DeepSeek-V4.1 from "dry humour" (2026-10-20)'
    assert any("the description given is ignored" in line for line in st["log"])


def test_existing_texts_are_checked_for_their_structure_only_and_never_moved(monkeypatch, tmp_path):
    from metalscope import cli
    from metalscope.concepts import corpus as C
    from metalscope.learn import job as J
    # The shipped hand-written sets break the pair rules (fluffy uses its own name) and are learnable as they are.
    shipped = W.read_texts(C.DATA_DIR / "fluffy", "fluffy")
    assert len(shipped["pos"]) == 16 and len(shipped["task"]["items"]) == 20 and shipped["writing"] is None
    assert P.name_taken("fluffy", "m") is None
    job = learn_job("fluffy", None, None, "m", engine="ds4", url=PROXY, job="fluffy-1")
    assert job.description.startswith("Soft, fluffy, furry textures") and job.writer_model == "Claude Fable 5.1 (by hand)"
    assert len(W.read_texts(C.DATA_DIR / "stoic", "stoic")["pos"]) == 48     # every pair the GPU run reads, not 16
    with pytest.raises(ValueError, match="only 7 pairs"):
        W.read_texts(_stored("few", pairs=7, model="other"), "few")
    # A child that dies leaves the model's own texts where they are, and removes the vector it made.
    _ds4_setup(monkeypatch)
    _ds4_child(monkeypatch, CHILD_LINES[:2] + ["RuntimeError: boom\n"], rc=1)
    d = _stored()
    vec = models.vector_path("m", "humorous")

    def made_a_vector(self, *a, **k):
        vec.write_text("v")
        return real_run_gpu(self, *a, **k)
    real_run_gpu = J.GpuJob.run_gpu
    monkeypatch.setattr(J.GpuJob, "run_gpu", made_a_vector)
    st = learn_job("humorous", None, None, "m", engine="ds4", url=PROXY, job="humorous-died").run()
    assert st["outcome"] == "failed" and (d / "pos.txt").exists() and not (state.job_dir("humorous-died") / "concept").exists()
    assert not vec.exists()
    # A vector or profile of it on this checkpoint already: refused, as before.
    vec.write_text("v")
    assert "a steering vector named 'humorous' already exists for m" in P.learn_plan("humorous", "m")["taken"]
    # The command line: no description needed, no --writer, texts that do not hold together refused before a job.
    _stored(model="other")
    made = []
    monkeypatch.setattr(Cmd, "_main", lambda args, make, report, copy=True, words=None: made.append(make))
    monkeypatch.setattr(P, "pick_engine", lambda name, url=None: "ds4")
    cli.main(["concept", "learn", "humorous", "other"])
    assert made[-1](None).source == "own"
    with pytest.raises(SystemExit, match="texts exist, so nothing is written"):
        cli.main(["concept", "learn", "humorous", "other", "--writer", "x"])
    with pytest.raises(SystemExit, match="only 7 pairs"):
        cli.main(["concept", "learn", "few", "other"])
    assert len(made) == 1


def test_a_vector_a_killed_learn_left_without_a_profile_does_not_block_learning_again(monkeypatch):
    import os
    from metalscope.learn import job as J
    _ds4_setup(monkeypatch)
    _ds4_child(monkeypatch, CHILD_LINES[:2] + ["RuntimeError: boom\n"], rc=1)
    _stored()
    vec = models.vector_path("m", "humorous")
    vec.write_text("v")
    meta = vec.with_suffix(".json")
    meta.write_text(json.dumps(dict(source="concept humorous: diff-of-means, 10 vs 10 texts, mean position")))
    os.utime(vec, (2000, 2000))
    # Measured by learn's presence but no learn job behind it (made before learn jobs): the user's, taken.
    assert not P.unfinished_vector("humorous", "m") and "already exists" in P.name_taken("humorous", "m")
    # A learn job for it that started before the vector and was killed: the vector is its leftover, overwritable.
    d = state.job_dir("humorous-killed")
    d.mkdir(parents=True)
    (d / "state.json").write_text(json.dumps(dict(kind="learn", job="humorous-killed", name="humorous", model="m",
                                                  started=1000, pid=None, outcome=None)))
    assert P.unfinished_vector("humorous", "m") and P.name_taken("humorous", "m") is None
    # A vector made otherwise (from the J-lens), or one with its profile beside it, is taken all the same.
    meta.write_text(json.dumps(dict(source="J-lens concept direction for wit")))
    assert "a steering vector named 'humorous' already exists" in P.name_taken("humorous", "m")
    meta.write_text(json.dumps(dict(source="concept humorous: diff-of-means")))
    models.profile_path("m", "humorous").write_text("{}")
    assert "already exists" in P.name_taken("humorous", "m")
    models.profile_path("m", "humorous").unlink()
    # A run whose child dies without rewriting it leaves it as it was (it did not write it).
    st = learn_job("humorous", None, None, "m", engine="ds4", url=PROXY, job="humorous-died").run()
    assert st["outcome"] == "failed" and vec.read_text() == "v" and meta.exists()
    # The next run's child rewrites the vector and fails: the vector it wrote goes.
    def rewrites(self, *a, **k):
        vec.write_text("new")
        return real_run_gpu(self, *a, **k)
    real_run_gpu = J.GpuJob.run_gpu
    monkeypatch.setattr(J.GpuJob, "run_gpu", rewrites)
    st = learn_job("humorous", None, None, "m", engine="ds4", url=PROXY, job="humorous-again").run()
    assert st["outcome"] == "failed" and "already exists" not in st["error"] and not vec.exists()


def test_a_failed_learn_removes_only_what_its_gpu_run_wrote(monkeypatch):
    """The checkpoint's folder for the concept goes only when this run made it; a job that fails before its GPU child
    removes nothing, whatever another process put there meanwhile."""
    _ds4_setup(monkeypatch)
    _ds4_child(monkeypatch, CHILD_LINES[:2] + ["RuntimeError: boom\n"], rc=1)
    _stored()
    folder, vec = models.concept_dir("m", "humorous"), models.vector_path("m", "humorous")
    cal = models.calibration_path("m", "humorous")
    # The folder there already, holding only a calibration: the child's vector goes, the calibration and folder stay.
    cal.parent.mkdir(parents=True)
    cal.write_text("{}")
    real_run_gpu = J.GpuJob.run_gpu

    def writes_a_vector(self, *a, **k):
        vec.write_text("v")
        vec.with_suffix(".json").write_text("{}")
        return real_run_gpu(self, *a, **k)
    monkeypatch.setattr(J.GpuJob, "run_gpu", writes_a_vector)
    st = learn_job("humorous", None, None, "m", engine="ds4", url=PROXY, job="humorous-died").run()
    assert st["outcome"] == "failed" and cal.exists() and not vec.exists() and not vec.with_suffix(".json").exists()
    monkeypatch.setattr(J.GpuJob, "run_gpu", real_run_gpu)
    shutil.rmtree(folder)

    # Refused as busy, while another process makes the folder and writes into it: nothing of it goes.
    def busy_meanwhile(exclude=None):
        cal.parent.mkdir(parents=True)
        cal.write_text("{}")
        vec.write_text("theirs")
        return "a job is running: calibrating toy (metalscope jobs)"
    monkeypatch.setattr(J, "busy", busy_meanwhile)
    st = learn_job("humorous", None, None, "m", engine="ds4", url=PROXY, job="humorous-busy").run()
    assert st["outcome"] == "failed" and "a job is running" in st["error"]
    assert cal.exists() and vec.read_text() == "theirs"
    monkeypatch.setattr(J, "busy", lambda exclude=None: None)
    vec.unlink()
    # The window refuses (the proxy switched model), while another process writes a vector there: it stays.
    def switched(self, job):
        vec.write_text("theirs")
        raise RuntimeError(f"the ds4 proxy at {PROXY} serves other, not m")
    monkeypatch.setattr(Win.ServedWindow, "check", switched)
    st = learn_job("humorous", None, None, "m", engine="ds4", url=PROXY, job="humorous-switched").run()
    assert st["outcome"] == "failed" and "serves other" in st["error"]
    assert cal.exists() and vec.read_text() == "theirs"


def test_learning_without_traced_chats_is_refused_before_anything_is_unloaded(monkeypatch):
    from metalscope import cli, steer
    from .hosted_helpers import write_norms
    monkeypatch.setattr(P, "no_dose_units", NO_DOSE_UNITS)
    why = NO_DOSE_UNITS("m")
    assert why == (f"m has no traced replies yet, and a concept's doses are sized from them (about {steer.NORM_MIN_TOKENS} "
                   "tokens of unsteered replies; 0 so far): chat a few unsteered messages with m first (metalscope on), "
                   "then learn again")
    assert P.learn_plan("humorous", "m")["taken"] == why
    _ds4_setup(monkeypatch)
    _stored()
    seen = _ds4_child(monkeypatch, CHILD_LINES)
    with pytest.raises(SystemExit, match="m has no traced replies yet"):     # the job the server starts: refused before it is one
        cli.main(["concept", "learn", "humorous", "m", "--engine", "ds4", "--url", PROXY, "--job", "humorous-untraced"])
    assert "cmd" not in seen and gpulock.held() is None and state.list_jobs() == []
    write_norms("m", [0, 1])                             # traced: the plan goes ahead
    assert NO_DOSE_UNITS("m") is None and P.learn_plan("humorous", "m")["taken"] is None
    # Traced, but on one short reply: the plan and the job warn, and go ahead.
    p = models.norms_path("m")
    p.write_text(json.dumps(dict(json.loads(p.read_text()), tokens=300)))
    short = "norms on m measured on 1 short trace (300 tokens): `metalscope vector norms m --refresh` after a real chat"
    assert P.learn_plan("humorous", "m")["notes"][-1] == short
    st = learn_job("humorous", None, None, "m", engine="ds4", url=PROXY, job="humorous-short").run()
    assert st["outcome"] == "done", st["error"]
    assert f"warning: {short}" in (state.job_dir("humorous-short") / "log.txt").read_text()


def test_a_stored_task_item_the_gpu_child_would_fail_on_is_refused_up_front(monkeypatch):
    from metalscope import cli
    from metalscope.learn import command as Cmd, plan as P
    d = _stored("oddtask")
    task = json.loads((d / "task.json").read_text())
    task["items"][3]["target"] = "not an option"
    (d / "task.json").write_text(json.dumps(task))
    # The structure check alone keeps 9 good items; the child uses every item as it stands, so the check fails too.
    assert len(W.valid_items(task["items"], "")) >= 8
    with pytest.raises(ValueError, match="item 4's target 'not an option' is not among its options"):
        W.read_texts(d, "oddtask")
    assert "item 4's target" in P.learn_plan("oddtask", "m")["taken"]
    monkeypatch.setattr(Cmd, "_main", lambda *a, **k: pytest.fail("a job started"))
    with pytest.raises(SystemExit, match="item 4's target"):
        cli.main(["concept", "learn", "oddtask", "m"])


def test_a_shipped_concept_learned_copies_its_texts_into_its_folder(monkeypatch):
    from metalscope import config
    from metalscope.concepts import corpus as C
    from metalscope.learn import job as J
    shipped = {p.name: p.read_text() for p in (C.DATA_DIR / "fluffy").iterdir()}
    home = models.concept_dir("m", "fluffy")
    # A child that dies takes back the copy (the shipped texts are still shipped) and the checkpoint's folder it made.
    _ds4_setup(monkeypatch)
    _ds4_child(monkeypatch, CHILD_LINES[:2] + ["RuntimeError: boom\n"], rc=1)
    vec = models.vector_path("m", "fluffy")

    def made_a_vector(self, *a, **k):
        vec.write_text("v")
        return real_run_gpu(self, *a, **k)
    real_run_gpu = J.GpuJob.run_gpu
    monkeypatch.setattr(J.GpuJob, "run_gpu", made_a_vector)
    st = learn_job("fluffy", None, None, "m", engine="ds4", url=PROXY, job="fluffy-died").run()
    assert st["outcome"] == "failed" and not home.exists() and not (state.job_dir("fluffy-died") / "concept").exists()
    assert {p.name: p.read_text() for p in (C.DATA_DIR / "fluffy").iterdir()} == shipped
    # A run that works leaves the texts in the model's folder, beside what it learned from them.
    monkeypatch.setattr(J.GpuJob, "run_gpu", real_run_gpu)
    _ds4_child(monkeypatch, CHILD_LINES)
    st = learn_job("fluffy", None, None, "m", engine="ds4", url=PROXY, job="fluffy-1").run()
    assert st["outcome"] == "done", st["error"]
    assert {p.name: p.read_text() for p in home.iterdir() if p.is_file()} == shipped
    assert st["corpus"]["path"] == str(home) and C.texts_dir("m", "fluffy") == home
    assert config.read_json(home / "concept.json")["learned"]["writer"] == "Claude Fable 5.1 (by hand)"


def test_new_texts_go_in_the_models_folder_and_a_failure_leaves_another_checkpoints_vector(monkeypatch):
    other = models.vector_path("elsewhere", "toasty")           # a vector made outside learn: a folder with no texts
    other.parent.mkdir(parents=True)
    other.write_text("v")
    _ds4_setup(monkeypatch)
    _ds4_child(monkeypatch, CHILD_LINES[:2] + ["RuntimeError: boom\n"], rc=1)
    st = learn_job("toasty", "Toasty things.", None, "m", engine="ds4", url=PROXY, job="toasty-died").run()
    assert st["outcome"] == "failed"
    assert not models.concept_dir("m", "toasty").exists() and other.exists()
    assert sorted(p.name for p in (state.job_dir("toasty-died") / "concept").iterdir()) == TEXT_FILES
    _ds4_child(monkeypatch, CHILD_LINES)
    st = learn_job("toasty", "Toasty things.", None, "m", engine="ds4", url=PROXY, job="toasty-1").run()
    assert st["outcome"] == "done", st["error"]
    assert (models.concept_dir("m", "toasty") / "concept.json").exists() and other.exists()
    assert sorted(p.name for p in other.parent.iterdir()) == ["vector.safetensors"]


def test_pi_learns_a_stored_concept_without_a_description(monkeypatch):
    started = []

    class Proc:
        pid = 4242

        def wait(self):
            return 0
    monkeypatch.setattr(spawn.subprocess, "Popen", lambda cmd, **k: started.append(cmd) or Proc())
    _stored()
    plan = P.learn_plan("humorous", "m")
    assert plan.pop("read")["path"] == str(_stored())
    assert plan == dict(name="humorous", model="m", source="own", taken=None,
                        texts="texts: written by DeepSeek-V4.1 (2026-10-20)", notes=[],
                        description="dry humour", writer="DeepSeek-V4.1", corpus=None, engine=None)
    out = spawn.learn("humorous", "", "m", None, "ds4", PROXY)
    assert started[0][3:7] == ["concept", "learn", "humorous", "m"] and "--description" not in started[0]
    assert P.learn_plan("toasty", "m")["source"] == "write" and P.learn_plan("list", "m")["taken"]
    assert P.learn_plan("fluffy", "m")["texts"] == "texts: hand-written by Claude Fable 5.1 (2026-10-05)"
    assert out["job"].startswith("humorous-")


def test_the_texts_line_says_who_wrote_them():
    from metalscope import config
    from metalscope.concepts import shipped_dir, texts_line
    d = _stored()
    assert texts_line(d) == 'texts: written by DeepSeek-V4.1 from "dry humour" (2026-10-20)'
    assert texts_line(d, request=False) == "texts: written by DeepSeek-V4.1 (2026-10-20)"   # concept NAME's
    (d / "writing.json").unlink()
    assert texts_line(d) == 'texts: written by DeepSeek-V4.1 from "dry humour" (2026-10-20) (instructions not kept)'
    (d / "concept.json").write_text(json.dumps(dict(title="x")))
    assert texts_line(d) == "texts: no record of who wrote them"
    assert texts_line(config.home() / "concepts" / "toasty") == "texts: each model writes its own"   # a definition
    # Every shipped concept says it was written by hand, and when; its request is never the grader's style.
    from metalscope.learn import calibrate as K
    for name in ("angry", "doubt", "duty", "explain-reasoning", "fluffy", "flux", "robotic", "stoic"):
        where = shipped_dir(name)
        assert texts_line(where).startswith("texts: hand-written by Claude Fable 5.1 (2026-10-0"), name
        meta = json.loads((where / "concept.json").read_text())
        assert K.style_of(meta) == K.style_of({k: v for k, v in meta.items() if k != "learned"}), name
    assert config.home() not in shipped_dir("fluffy").parents


def test_every_way_in_refuses_a_bad_input_in_the_same_words_before_any_job(monkeypatch):
    """concept learn's ways in (the command line, top's confirm and start, the job the server starts) take their checks from one
    plan (plan.learn_plan): a bad input gets the same words on each, and no job is made for it."""
    import re
    from metalscope import cli
    from metalscope.learn import command as Cmd, plan as P
    monkeypatch.setattr(P, "pick_engine", lambda name, url=None: "ds4")
    monkeypatch.setattr(Cmd, "_main", lambda *a, **k: pytest.fail("a job started"))
    _stored()
    for name in ("humorous", "crunchy"):
        vec = models.vector_path("m", name)
        vec.parent.mkdir(parents=True, exist_ok=True)
        vec.write_text("v")
    need = "toasty needs a description (--description): one line saying what it means"
    for name, desc, said in (("toasty", "", need), ("toasty", "   ", need),
                             ("list", "", "'list' is a command word, so it cannot name a concept: pick another name"),
                             ("humorous", "", "a steering vector named 'humorous' already exists for m"),
                             # taken, and no description: told it is taken, not to add a description first
                             ("crunchy", "", "a steering vector named 'crunchy' already exists for m")):
        assert P.learn_plan(name, "m", desc)["taken"] == said
        with pytest.raises(ValueError, match=f"^{re.escape(said)}$"):
            spawn.learn(name, desc, "m")
        for job in ([], ["--engine", "ds4", "--url", PROXY, "--job", "j-20261119-000000", "--origin", "server"]):
            with pytest.raises(SystemExit, match=f"^error: {re.escape(said)}$"):
                cli.main(["concept", "learn", name, "m"] + (["--description", desc] if desc else []) + job)
    said = "on ds4 the corpus writer is the served model (m), not other: ds4 serves one model"
    with pytest.raises(ValueError, match=f"^{re.escape(said)}$"):
        spawn.learn("toasty", "d", "m", "other", "ds4")
    with pytest.raises(SystemExit, match=f"^error: {re.escape(said)}$"):
        cli.main(["concept", "learn", "toasty", "m", "--description", "d", "--writer", "other"])
    assert state.list_jobs() == []


def test_the_plan_says_what_will_run(tmp_path):
    """Where the texts come from is decided once, in the plan: the description and writer the job uses, the supplied
    folder as an absolute path, the engine, the texts read, and the notes."""
    from metalscope.learn import plan as P
    d = _stored()
    p = P.learn_plan("humorous", "m", "something else", engine="ds4")
    assert (p["source"], p["description"], p["writer"], p["corpus"], p["engine"]) == ("own", "dry humour", "DeepSeek-V4.1",
                                                                                       None, "ds4")
    assert p["read"]["path"] == str(d)
    assert p["notes"] == ["the description given is ignored: humorous's texts have their own"]
    src = _corpus(tmp_path / "c", learned=dict(writer="claude-opus-5-5", request="crisp textures"))
    p = P.learn_plan("toasty", "m", None, str(src))
    assert (p["source"], p["description"], p["writer"], p["corpus"]) == ("corpus", "crisp textures", "claude-opus-5-5",
                                                                          str(src.resolve()))
    assert p["read"]["log"]["supplied"] == str(src.resolve())
    p = P.learn_plan("toasty", "m", "  Toasty   things. ")
    assert (p["description"], p["writer"], p["read"], p["taken"]) == ("Toasty things.", "m", None, None)
    assert P.learn_plan("toasty", "m")["taken"] is None             # no description yet (top's confirm): not asked
