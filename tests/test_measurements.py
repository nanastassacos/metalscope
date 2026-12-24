"""docs/measurements.md is scripts/measurements.py's output from the bench files in docs/bench/ (a checkout's: the sdist
carries neither): regenerate it with python3 scripts/measurements.py."""

import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "measurements.py"
pytestmark = pytest.mark.skipif(not SCRIPT.exists() or not (ROOT / "docs" / "bench").is_dir(),
                                reason="a checkout's scripts and docs")


@pytest.fixture(scope="module")
def gen():
    spec = importlib.util.spec_from_file_location("measurements", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_the_doc_is_the_generators_output(gen):
    assert gen.DOC.read_text() == gen.render(), "docs/measurements.md is stale: python3 scripts/measurements.py"


def test_watched_columns_the_newest_run_and_overnight_from_the_files(gen, tmp_path):
    def put(name, when, speed, **kw):
        (tmp_path / name).write_text(json.dumps(dict(model="Qwen4-35B-A3B-oQ8e-mtp", engine="omlx", when=when,
                                                     speed=speed, **kw)))
    old = [dict(traced=False, step=None, tps=126.0), dict(traced=True, step="off", layers=0, tps=112.2)]
    put("a.json", "2026-12-09 22:44", old, overnight=True)
    put("b.json", "2026-12-12 01:00", old + [
        dict(traced=True, step="medium", layers=13, tps=92.2),
        dict(traced=True, step="medium", layers=13, watched="board", tps=90.1),
        dict(traced=True, step="medium", layers=13, watched="attention screen", tps=88.0),
        dict(traced=False, step=None, again=True, tps=120.0)], overnight=True, edit=dict(na="no word edit"))
    (tmp_path / "c.json").write_text(json.dumps(dict(model="X-llama", engine="llama", when="2026-12-11 03:00",
                                                     speed=old, lookup=dict(rows=[dict(target=1000, seconds=3.46),
                                                                                  dict(target=4000, na="refused")]))))
    doc = gen.render(tmp_path)
    assert "Runs of 2026-12-12 were made overnight" in " ".join(doc.splitlines())       # a.json's 12-09: not shown
    assert "| Qwen4 35B A3B oQ8e (MTP) | oMLX | 2026-12-12 | 126 | 112.2 |  | 92.2 |  | 90.1 | 88 |" in doc
    assert "| X-llama | llama.cpp | 2026-12-11 | 126 | 112.2 |  |  |  |  |  |" in doc
    assert doc.index("Qwen4 35B") < doc.index("X-llama")
    on_request = doc.split("## On request")[1]
    assert "| X-llama | llama.cpp | 2026-12-11 |  | 3.5 | ? |" in on_request and "Qwen4" not in on_request


def test_the_engram_inspection_has_a_column_a_length(gen, tmp_path):
    """Runs of different --contexts: each time under its own length, blank where a run did not ask it."""
    def put(name, model, **kw):
        (tmp_path / name).write_text(json.dumps(dict(model=model, engine="omlx", when="2026-12-23 22:15", **kw)))
    rows = lambda *ts: dict(rows=[dict(target=t, seconds=s) for t, s in ts])   # noqa: E731
    put("a.json", "A", lookup=rows((1000, 0.76), (4000, 2.3), (128000, 82.24)))
    put("b.json", "B", lookup=rows((1000, 1.61), (16000, 16.38)), edit=dict(first_s=0.28))
    put("c.json", "C", edit=dict(first_s=0.46))
    table = gen.render(tmp_path).split("## On request")[1].splitlines()
    assert "| model | engine | run | word edit | engram, 1,000 | engram, 4,000 | engram, 16,000 | engram, 128,000 |" in table
    assert "| A | oMLX | 2026-12-23 |  | 0.8 | 2.3 |  | 82 |" in table
    assert "| B | oMLX | 2026-12-23 | 0.3 | 1.6 |  | 16 |  |" in table
    assert "| C | oMLX | 2026-12-23 | 0.5 |  |  |  |  |" in table


def test_the_memory_section_appears_once_a_run_has_the_reading(gen, tmp_path):
    speed = [dict(traced=False, step=None, tps=126.0)]
    (tmp_path / "a.json").write_text(json.dumps(dict(model="Qwen4-35B-A3B-oQ8e-mtp", engine="omlx", when="2026-12-09 22:44", speed=speed)))
    assert "## Memory" not in gen.render(tmp_path)
    rows = [dict(target=0, traced=False, prompt_tokens=41, idle=30.11, read=30.4, write=30.52),
            dict(target=0, traced=True, prompt_tokens=41, idle=30.2, read=30.9, write=31.26),
            dict(target=16000, traced=False, prompt_tokens=15871, idle=30.1, read=33.0, write=32.0),
            dict(target=16000, traced=True, prompt_tokens=15871, idle=30.1, read=41.04, write=36.5),
            dict(target=64000, traced=False, na="refused: too long"), dict(target=64000, traced=True, na="refused: too long")]
    (tmp_path / "b.json").write_text(json.dumps(dict(model="Qwen4-35B-A3B-oQ8e-mtp", engine="omlx", when="2026-12-22 01:00",
                                                     speed=speed, memory=dict(rows=rows))))
    (tmp_path / "c.json").write_text(json.dumps(dict(model="X-llama", engine="llama", when="2026-12-22 03:00", speed=speed,
                                                     memory=dict(na="no memory reading on this engine"))))
    out = gen.render(tmp_path)
    table = out.split("## Memory")[1].splitlines()
    assert "| Qwen4 35B A3B oQ8e (MTP) | oMLX | 2026-12-22 | 41 | 30.1 | 30.4 | 30.5 | 30.9 | 31.3 |" in table
    assert "| Qwen4 35B A3B oQ8e (MTP) | oMLX | 2026-12-22 | 15,871 | 30.1 | 33.0 | 32.0 | 41.0 | 36.5 |" in table
    assert "| Qwen4 35B A3B oQ8e (MTP) | oMLX | 2026-12-22 | ~64,000 | refused | refused | refused | refused | refused |" in table
    assert not any("X-llama" in line for line in table)


def test_each_section_from_the_newest_run_that_has_it_and_the_memory_cells(gen, tmp_path):
    """A --memory-only run updates the Memory table alone; a cell with no sample is –, an n/a says its reason, a
    refused row keeps its largest sample; one rounding from the stored value; a day run on an overnight date named."""
    def put(name, when, **kw):
        (tmp_path / name).write_text(json.dumps(dict(dict(model="Qwen4-35B-A3B-oQ8e-mtp", engine="omlx", when=when), **kw)))
    rows = lambda **w: [dict(target=0, traced=False, prompt_tokens=41, idle=60.0, read=61.0, write=60.5),   # noqa: E731
                        dict(target=0, traced=True, prompt_tokens=41, idle=60.0, read=62.0, write=61.0, **w)]
    put("a.json", "2026-12-21 03:37", speed=[dict(traced=False, step=None, tps=131.7)], edit=dict(first_s=0.29),
        memory=dict(rows=rows()), overnight=True)
    put("b.json", "2026-12-22 10:00", speed=[], memory=dict(rows=rows(save=70.0) + [
        dict(target=1000, traced=False, prompt_tokens=1035, idle=60.0, read=91.05, write=None),
        dict(target=1000, traced=True, idle=60.0, read=108.2, na="refused: Insufficient Memory"),
        dict(target=4000, traced=False, na="no reading: timed out"), dict(target=4000, traced=True, na="refused: x")]))
    put("c.json", "2026-12-21 08:00", model="Qwen3.5-2B-4bit", speed=[dict(traced=False, step=None, tps=310.5)],
        overnight=False)
    doc = gen.render(tmp_path)
    assert "| Qwen4 35B A3B oQ8e (MTP) | oMLX | 2026-12-21 | 131.7 |" in doc.split("## On request")[0]
    assert "| Qwen4 35B A3B oQ8e (MTP) | oMLX | 2026-12-21 | 0.3 |" in doc.split("## On request")[1]
    table = doc.split("## Memory")[1].splitlines()
    assert "| Qwen4 35B A3B oQ8e (MTP) | oMLX | 2026-12-22 | 41 | 60.0 | 61.0 | 60.5 | 62.0 | 61.0 |" in table
    assert "| Qwen4 35B A3B oQ8e (MTP) | oMLX | 2026-12-22 | 1,035 | 60.0 | 91.1 | – | 108.2 | refused |" in table
    assert "| Qwen4 35B A3B oQ8e (MTP) | oMLX | 2026-12-22 | ~4,000 | no reading | no reading | no reading | refused | refused |" in table
    assert not any("2026-12-21" in line for line in table)
    lead = " ".join(doc.split("## Writing speed")[0].split())
    assert "Runs of 2026-12-21 were made overnight with the machine not in use, but for Qwen3.5 2B 4bit on oMLX." in lead


def test_a_run_with_a_front_end_attached_to_every_row_is_left_out(gen, tmp_path):
    """bench --top, or front ends found attached (``watchers``): every traced row was watched, so its "lenses off"
    is not the table's. The older unwatched run of the model stays the one shown."""
    row = lambda tps: [dict(traced=False, step=None, tps=126.0), dict(traced=True, step="off", layers=0, tps=tps)]
    for name, when, tps, kw in (("a.json", "2026-12-09 22:44", 112.2, {}), ("b.json", "2026-12-23 07:40", 102.3, dict(watchers=2)),
                                ("c.json", "2026-12-24 01:00", 104.0, dict(top="board"))):
        (tmp_path / name).write_text(json.dumps(dict(model="Qwen4-35B-A3B-oQ8e-mtp", engine="omlx", when=when,
                                                     speed=row(tps), **kw)))
    doc = gen.render(tmp_path)
    assert "| 2026-12-09 | 126 | 112.2 |" in doc and "102.3" not in doc and "104" not in doc
