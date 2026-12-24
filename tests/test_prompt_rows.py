"""Every prompt row's attention, as kept and served: float16 weights saved (an older trace's float32 still read), a saved
reply's rows by range (store.read_rows, /scope/api/traces/ID/attn), the live prompt_attn event bounded to the prompt's
last livestream.PROMPT_EVENT_ROWS rows (replay the same), and a prompt-row scorer's every row through the capture."""

import asyncio
import json
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

from metalscope import config
from metalscope.capture import CaptureSession
from metalscope.config import CaptureConfig
from metalscope.live import TraceManager, assemble
from metalscope.store import Trace, append_index, read_index, read_rows
from tests.helpers import Tok
from tests.hosted_helpers import drain, wait_saved


def js(x):
    return json.loads(json.dumps(x))


def attn_trace(home, name, n=40, layers=(0, 2), A=4, C=6, half=True, empty=(), **meta):
    """A saved, indexed trace of n rows with attention at ``layers`` (row q's sources q, q - 1, ..; weights halving),
    the weights float16 as saved now (``half``), else float32 as saved before; rows in ``empty`` hold none (-1 / NaN),
    as rows before read_from do; ``meta`` added to its meta. Its folder."""
    dt = np.float16 if half else np.float32
    src = np.maximum(-1, np.arange(n)[:, None] - np.arange(A)[None]).astype(np.int32)
    w = np.where(src >= 0, 0.5 ** (1 + np.arange(A)), 0).astype(dt)
    srcall = np.maximum(-1, np.arange(n)[:, None] - np.arange(C)[None]).astype(np.int32)
    wall = np.where(srcall >= 0, 0.4 ** (1 + np.arange(C)), 0).astype(dt)
    ent, entall = np.full(n, 1.5, np.float32), np.full(n, 2.0, np.float32)
    for q in empty:
        src[q] = srcall[q] = -1
        w[q] = wall[q] = ent[q] = entall[q] = np.nan
    arrays = {"attn_all_src/-1": srcall, "attn_all_w/-1": wall, "attn_all_ent/-1": entall,
              "input_ids/-1": np.arange(n, dtype=np.int32)}
    for k, l in enumerate(layers):
        arrays.update({f"attn_src/{l}": src, f"attn_w/{l}": (w * (k + 1) / len(layers)).astype(dt),
                       f"attn_ent/{l}": ent + k})
    path = Trace(arrays, list(range(n)), [f"<{i}>" for i in range(n)], n - 5, dict(attn_layers=list(layers), **meta)).save(
        config.traces_dir() / name)
    append_index(dict(id=name, path=str(path), conversation="c", client="pi-1", prompt_tokens=n - 5, time=1.0))
    return path


def test_attention_weights_are_saved_as_float16_and_the_rest_as_before():
    """assemble: attn_w and attn_all_w float16 (as router_probs), filed by position or one step after another, NaN
    where no step holds a row; their sources and entropies as before (int32, float32)."""
    w = np.array([[[[0.5, 0.25]], [[0.125, 0.0]]]], np.float32).transpose(1, 0, 2, 3)          # [2 layers, 1, 1, 2]
    for step_pos in ({}, {0: 2}):
        parts = {"attn_w/-1": [(0, w, 0, (0, 1))], "attn_src/-1": [(0, np.zeros((2, 1, 1, 2), np.int32), 0, (0, 1))],
                 "attn_ent/-1": [(0, np.ones((2, 1, 1), np.float32), 0, (0, 1))],
                 "attn_all_w/-1": [(0, np.array([[[0.3, 0.1]]], np.float32), 0, None)]}
        out = assemble(parts, step_pos)
        assert out["attn_w/1"].dtype == out["attn_all_w/-1"].dtype == np.float16
        assert out["attn_src/0"].dtype == np.int32 and out["attn_ent/0"].dtype == np.float32
        np.testing.assert_array_equal(out["attn_w/0"][-1], [0.5, 0.25])
        if step_pos:
            assert np.isnan(out["attn_w/0"][:2]).all() and (out["attn_src/0"][:2] == -1).all()


def test_store_read_rows_reads_a_records_rows_alone_as_np_load_would(home):
    """store.read_rows: rows lo..hi-1 of the records it picks, each read off the npz alone, the same as np.load's arrays
    sliced: integer, float16 and float32 records, 1-D and 2-D; a range past the last row cut there."""
    path = attn_trace(home, "t", n=300)
    with np.load(path / "arrays.npz") as z:
        whole = {k: z[k] for k in z.files}
    for lo, hi in ((0, 10), (17, 250), (290, 400), (300, 310)):
        got = read_rows(path, lambda key: key.startswith("attn"), lo, hi)
        assert sorted(got) == sorted(k for k in whole if k.startswith("attn"))
        for k, a in got.items():
            assert a.dtype == whole[k].dtype
            np.testing.assert_array_equal(a, whole[k][lo:hi], err_msg=k)


def test_store_read_rows_keeps_a_traces_records_inflated_for_the_next_range(home, monkeypatch):
    """A deflated record cannot be sought in: read_rows inflates each record once and keeps it (the last
    store.ROWS_KEPT traces), so a later range opens nothing; a record not asked before is read then; a re-saved trace,
    or one pushed out, is read again; the views are read-only."""
    import zipfile
    from metalscope import store
    path, other = attn_trace(home, "t", n=300), attn_trace(home, "u", n=50)
    with np.load(path / "arrays.npz") as z:
        whole = {k[:-4] if k.endswith(".npy") else k: z[k] for k in z.files}
    opened = []
    real = zipfile.ZipFile
    monkeypatch.setattr(store.zipfile, "ZipFile", lambda *a, **k: (len(a) > 1 or opened.append(a[0]), real(*a, **k))[1])
    ents = lambda key: key.startswith("attn_all")
    read = lambda lo, hi, want=ents, at=path: read_rows(at, want, lo, hi)
    assert sorted(read(0, 10)) == ["attn_all_ent/-1", "attn_all_src/-1", "attn_all_w/-1"] and len(opened) == 1
    for lo, hi in ((250, 300), (128, 256), (0, 10)):
        for k, a in read(lo, hi).items():
            np.testing.assert_array_equal(a, whole[k][lo:hi], err_msg=k)
            assert not a.flags.writeable
    assert len(opened) == 1, "a later range inflates nothing again"
    got = read(200, 210, lambda key: key.startswith("attn"))
    assert len(opened) == 2 and len(got) == 9 and all((got[k] == whole[k][200:210]).all() for k in got)
    read(200, 210, lambda key: key.startswith("attn"))
    assert len(opened) == 2
    read(0, 5, at=other)
    read(0, 5)
    assert len(opened) == 3                                  # two traces kept
    read(0, 5, at=attn_trace(home, "v", n=20))
    read(0, 5)
    assert len(opened) == 4                                  # u, read least lately, pushed out by v; t kept
    read(0, 5, at=other)
    assert len(opened) == 5
    resaved = attn_trace(home, "t", n=60)
    assert resaved == path and len(read(0, 100)["attn_all_ent/-1"]) == 60 and len(opened) == 6


@pytest.mark.parametrize("half", [True, False])
def test_the_attn_route_serves_a_saved_replys_rows_by_range_as_the_live_stream_sends_them(home, monkeypatch, half):
    """/api/traces/ID/attn?from=&to=: each row as the live stream's ``attn`` (livestream._attn of the saved records),
    null where the row holds none, row q at ``at + k``; at most livestream.ATTN_RANGE_MAX rows a call, none past the
    last; float16 weights read as float32, and a trace saved before (float32 weights) the same way. 400 for a range
    that is none, 404 for an unknown trace."""
    from metalscope import livestream
    from metalscope.livestream import _attn, add_ref
    from tests.helpers import scope_client
    path = attn_trace(home, "t", n=40, half=half, empty=(3, 4))
    c = scope_client()
    got = c.get("/scope/api/traces/t/attn?from=2&to=9").json()
    assert got["at"] == 2 and len(got["rows"]) == 7 and got["rows"][1] is None and got["rows"][2] is None
    t = Trace.load(path)
    refs: dict = {}
    for kind in ("attn_all_src", "attn_all_w", "attn_all_ent"):
        add_ref(refs, kind, -1, None, t.get(kind)[None], 0)
    for kind in ("attn_src", "attn_w", "attn_ent"):
        add_ref(refs, kind, -1, [0, 2], np.stack([t.get(kind, 0), t.get(kind, 2)])[:, None], 0)
    assert got["rows"] == js([_attn(refs, q) for q in range(2, 9)])
    row = got["rows"][3]                                                        # row 5
    assert row["layers"] == [0, 2] and row["L"][1] == [[5, 0.5], [4, 0.25], [3, 0.125], [2, 0.0625]]
    assert row["top"][0] == [5, round(float(np.float16(0.4) if half else np.float32(0.4)), 5)]
    tail = c.get("/scope/api/traces/t/attn?from=38&to=50").json()
    assert tail["at"] == 38 and len(tail["rows"]) == 2 and tail["rows"] == js([_attn(refs, q) for q in (38, 39)])
    assert c.get("/scope/api/traces/t/attn?from=40&to=50").json() == dict(at=40, rows=[])
    assert livestream.ATTN_RANGE_MAX >= 1000
    monkeypatch.setattr(livestream, "ATTN_RANGE_MAX", 5)
    assert len(c.get("/scope/api/traces/t/attn?from=0&to=40").json()["rows"]) == 5
    assert c.get("/scope/api/traces/t/attn?from=5&to=5").status_code == 400
    assert c.get("/scope/api/traces/t/attn?from=-1&to=5").status_code == 400
    assert c.get("/scope/api/traces/nope/attn?from=0&to=5").status_code == 404


def test_the_attn_route_refuses_a_reply_lacking_the_conversations_first_tokens(home):
    """meta ``tokens_cut`` (a prompt prefix served from a cache): its attention's sources are the whole conversation's
    positions, its rows not, so 409, as placed refuses it and replay leaves its attention out."""
    from tests.helpers import scope_client
    attn_trace(home, "cut", n=40, tokens_cut=True)
    r = scope_client().get("/scope/api/traces/cut/attn?from=0&to=10")
    assert r.status_code == 409 and r.json()["detail"] == "that reply lacks the conversation's first tokens"


def test_the_prompt_attn_event_carries_the_prompts_last_rows_alone_live_and_replayed(home, monkeypatch):
    """A traced prefill scores its every prompt row (all saved), but the live prompt_attn event, built off the
    scheduler's thread, carries only the prompt's last PROMPT_EVENT_ROWS (here 5: rows 14..18 of a 20-token prompt;
    row 19 chose the first reply token), and the saved reply replays the same event; the rest are read by range."""
    from mlx_lm.models.cache import make_prompt_cache
    from metalscope import livestream
    from metalscope.livestream import replay
    from tests.helpers import projected_llama
    monkeypatch.setattr(livestream, "PROMPT_EVENT_ROWS", 5)
    config.save_settings(mode="on")
    model = projected_llama()
    mgr = TraceManager()
    tracer = mgr.attach(model, "tiny", Tok())
    loop = asyncio.new_event_loop()
    q = mgr.hub.subscribe(loop, "me", attn=True)
    prompt = list(range(1, 21))
    mgr.register("r1", "on", dict(client="me"), model=model)
    cache = make_prompt_cache(model)

    def fwd(ids, phase):
        mgr.rows_for(tracer, ["r1"], phase)
        out = model(mx.array([ids]), cache=cache)
        mgr.clear_rows(tracer)
        return int(mx.argmax(out[0, -1]).item())
    mgr.note_prompt("r1", len(prompt), prompt=prompt, tracer=tracer)
    fwd(prompt[:-1], "prefill")
    fed, outputs = prompt[-1], []
    for _ in range(3):
        fed = fwd([fed], "decode")
        outputs.append(fed)
    mgr.finish("r1", prompt, outputs, tracer)
    wait_saved(mgr, 1)
    mgr.streamer.pool.submit(lambda: None).result()
    events = drain(loop, q)
    rows = [e for e in events if e["type"] == "prompt_attn"]
    assert len(rows) == 1 and rows[0]["at"] == 14 and len(rows[0]["rows"]) == 5 and all(rows[0]["rows"])
    entry = read_index()[0]
    t = Trace.load(entry["path"])
    assert np.isfinite(t.get("attn_all_ent")[:19]).all(), "every prompt row saved"
    again = replay(t, tracer, entry["id"], attn=True)
    assert [e for e in again if e["type"] == "prompt_attn"] == rows
    assert not any(e["type"] == "prefill" for e in again), "no prefill events: clients count them as tokens read"
    loop.close()


def test_a_prompt_row_scorer_scores_every_row_a_prefill_reads_in_its_own_windows(monkeypatch):
    """Where the adapter has a prompt-row scorer that serves the call (``select.rows``: qsa_rows on oMLX's QSA models),
    a traced prefill hands it every row it reads, past the general path's cap (PROMPT_ATTN_MAX), the whole call's
    queries and keys; the step's records are its ``records``' for windows of its ``window`` rows (the weights float16).
    A decode step keeps the general path; a scorer that does not serve the call (``usable`` False) leaves the general
    path its capped rows."""
    import metalscope.capture as C
    from mlx_lm.models.cache import make_prompt_cache
    from metalscope.adapters import generic
    from tests.helpers import projected_llama
    monkeypatch.setattr(C, "PROMPT_ATTN_MAX", 3)
    model = projected_llama(layers=2)
    calls, windows, serve = [], [], [True]

    def scorer(module, x, cache, pos, q, keys, S, R, taken=None):
        calls.append((x.shape[1], q.shape[2], keys.shape[2], S, R))

        def scores(a, b, A):
            raise AssertionError("records builds the window")
        scores.window = 4
        scores.records = lambda got, A, layers, T, a, heads=False: windows.append((a, T)) or fake(len(layers), A, S - R + a, T)
        return scores

    def fake(na, A, p0, T):
        pos = mx.arange(p0, p0 + T, dtype=mx.int32)
        src = mx.broadcast_to(mx.concatenate([pos[:, None], mx.full((T, A - 1), -1, mx.int32)], -1), (na, 1, T, A))
        w = mx.where(src >= 0, 0.5, 0.0)
        top = mx.concatenate([pos[:, None], mx.full((T, C.ATTN_ALL - 1), -1, mx.int32)], -1)[None]
        return [src, w, mx.ones((na, 1, T)), top, mx.where(top >= 0, 0.5, 0.0), mx.ones((1, T))]

    def select(module, x, cache, position_ids, R, S):
        return None                 # every key: the general path's dense scores
    select.rows = SimpleNamespace(usable=lambda module, q, keys: serve[0], scorer=scorer)
    session = CaptureSession(CaptureConfig(logits_topk=5, attn=4))
    generic.install_attention(session, model.model, select)
    session.hook(model, generic.output_hook(session, 100))
    cache = make_prompt_cache(model)
    S = 0
    for T, prompt_len, every in ((10, 28, True), (12, 28, True), (6, 28, False), (1, 0, False)):
        serve[0] = every
        session.set_rows([0], prompt_len=prompt_len)
        if prompt_len:              # a prefill chunk: no logits read
            model.model(mx.array([list(range(1, T + 1))]), cache=cache)
        else:                       # a decode step
            model(mx.array([[5]]), cache=cache)
        S += T
        mx.eval(session.pending_arrays())
        session.end_step()
        recs = {(r.kind, r.layer): np.array(r.value) for r in session.drain()}
        src = recs[("attn_src", 1)][0, :, 0]
        if every:
            assert src.tolist() == list(range(S - T, S)), "every row, past the cap"
            assert recs[("attn_w", 0)].dtype == recs[("attn_all_w", -1)].dtype == np.float16
        elif prompt_len:            # the general path: the prompt's last 3 rows alone
            assert (src[:3] == -1).all() and (src[3:] >= 0).all()
        else:
            assert (src >= 0).all()
    assert calls == [(10, 10, 10, 10, 10), (10, 10, 10, 10, 10), (12, 12, 22, 22, 12), (12, 12, 22, 22, 12)]
    assert windows == [(0, 4), (4, 4), (8, 2), (0, 4), (4, 4), (8, 4)]
    session.close()


def test_assemble_builds_the_heads_block_from_its_first_row_with_heads_to_its_last():
    """assemble with ``firsts``: the heads' block (attn_hw) only over the rows its steps hold with heads (a step's NaN
    rows at either end left out), its first row in ``firsts``; filed by position or one step after another (right-
    aligned, as the rows beside it). Without ``firsts``, every row as before; none with heads: left out."""
    H, A = 2, 3
    hw = lambda v: np.full((2, 1, 1, H, A), v, np.float32)             # noqa: E731  [layers, B, T, H, A]
    src = lambda T: np.zeros((2, 1, T, A), np.int32)                     # noqa: E731
    for step_pos in ({}, {0: 0, 1: 5, 2: 6, 3: 7}):
        def parts(heads=(0.5, 0.25)):
            return {"attn_src/-1": [(s, src(T), 0, (0, 1)) for s, T in enumerate((5, 1, 1, 1))],
                    "attn_hw/-1": [(s, hw(v), 0, (0, 1)) for s, v in zip((1, 2, 3), (*heads, np.nan))]}
        firsts: dict = {}
        out = assemble(parts(), step_pos, firsts)
        assert out["attn_src/0"].shape[0] == 8 and out["attn_hw/1"].dtype == np.float16
        assert firsts == {"attn_hw": 5} and out["attn_hw/0"].shape == (2, H, A)
        np.testing.assert_array_equal(out["attn_hw/1"][:, 0, 0], [0.5, 0.25])
        whole = assemble(parts(), step_pos)
        assert whole["attn_hw/0"].shape == (8, H, A) and np.isnan(whole["attn_hw/0"][[0, 4, 7]]).all()
        firsts = {}
        assert "attn_hw/0" not in assemble(parts((np.nan, np.nan)), step_pos, firsts) and not firsts


def test_a_heads_block_kept_from_its_first_row_reads_as_the_whole_record_and_one_saved_before_too(home):
    """A heads' block saved from row k on (meta attn_hw_from; the member stored uncompressed) reads as the whole record,
    NaN outside its rows: store.read_rows (its rows read off the file alone, never kept), Trace.rows and get, an
    opened trace's rows. A trace saved before (no attn_hw_from, every row, deflated) reads the same."""
    import zipfile
    from metalscope import store
    n, k, H, A = 50, 30, 4, 3
    whole = np.full((n, H, A), np.nan, np.float16)
    whole[k:45] = np.random.default_rng(0).random((15, H, A))
    base = {"attn_src/3": np.zeros((n, A), np.int32), "input_ids/-1": np.arange(n, dtype=np.int32)}
    new = Trace(base | {"attn_hw/3": whole[k:45]}, list(range(n)), ["x"] * n, 40, {"attn_hw_from": k}).save(
        config.traces_dir() / "new")
    old = config.traces_dir() / "old"
    old.mkdir()
    np.savez_compressed(old / "arrays.npz", **base, **{"attn_hw/3": whole})
    (old / "meta.json").write_text(json.dumps(dict(tokens=list(range(n)), token_text=["x"] * n, prompt_len=40)))
    with zipfile.ZipFile(new / "arrays.npz") as z:
        assert z.getinfo("attn_hw/3.npy").compress_type == zipfile.ZIP_STORED
        assert z.getinfo("attn_src/3.npy").compress_type == zipfile.ZIP_DEFLATED
    for path, first in ((new, k), (old, 0)):
        t = Trace.load(path)
        assert len(t.arrays["attn_hw/3"]) == (45 - k if first else n)
        np.testing.assert_array_equal(t.get("attn_hw", 3), whole)
        for lo, hi in ((0, 10), (25, 35), (40, 60), (44, 46), (50, 55), (31, 32)):
            got = read_rows(path, lambda key: True, lo, hi, {"attn_hw": first})
            assert len(got["attn_hw/3"]) == len(got["attn_src/3"]) == max(0, min(hi, n) - lo)
            np.testing.assert_array_equal(got["attn_hw/3"], whole[lo:hi], err_msg=f"{path.name} {lo}..{hi}")
            np.testing.assert_array_equal(t.rows("attn_hw/3", lo, hi), whole[lo:hi])
            with Trace.opened(path) as lazy:
                np.testing.assert_array_equal(lazy.rows("attn_hw/3", lo, hi), whole[lo:hi])
    kept = next(a for key, (_, a) in store._rows.items() if key[0] == str(new / "arrays.npz"))
    assert isinstance(kept["attn_hw/3"], store._Stored) and isinstance(kept["attn_src/3"], np.ndarray)
