"""Each head's attention weight on its layer's kept sources (settings ``attn_heads``, oMLX): the capture's heads' block
(attn_hw) against a float64 softmax of the model's own queries and keys, its mean over the heads the layer's row, the
setting off leaving the records as they were, and the block through the save, the live feed, the replay and the attn
route; scripts/attn_heads.py's measure."""

import asyncio
import base64
import importlib.util
import json
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest

from metalscope import config
from metalscope.adapters import generic, install
from metalscope.capture import CaptureSession
from metalscope.config import CaptureConfig
from metalscope.live import TraceManager
from metalscope.store import Trace, read_index
from tests.helpers import Tok, projected_llama
from tests.hosted_helpers import drain, wait_saved
from tests.test_capture import _kept_qk

A = 6


def heads_reference(q, K, scale, rows, keep=None):
    """Each head's float64 softmax of the call's rows ``rows`` (indices into q's T; q [1, H, T, D], K [1, Hk, S, D], the
    call's T rows the last T of its S keys): [H, len(rows), S]; ``keep`` [S] bool, the keys a selection lets in."""
    H, T, S = q.shape[1], q.shape[2], K.shape[2]
    rows = np.asarray(rows)
    s = np.einsum("hrd,hsd->hrs", q[0][:, rows], np.repeat(K[0], H // K.shape[1], axis=0)) * scale
    ok = np.arange(S)[None] <= (S - T + rows)[:, None]
    if keep is not None:
        ok = ok & keep[None]
    s = np.where(ok, s, -np.inf)
    P = np.exp(s - s.max(-1, keepdims=True))
    return P / P.sum(-1, keepdims=True)


def check_heads(recs, layer, P, rows, H):
    """The step's heads' block at ``layer`` for its rows ``rows`` against P [H, len(rows), S]: [B, T, H, A] float16,
    each head's weight at each kept source, 0 past them, and its mean over the heads the layer's row (attn_w) within
    float16."""
    src, w, hw = recs[("attn_src", layer)][0], recs[("attn_w", layer)][0], recs[("attn_hw", layer)][0]
    assert hw.shape == (src.shape[0], H, A) and hw.dtype == np.float16
    for k, t in enumerate(rows):
        ok = src[t] >= 0
        assert ok.any()
        np.testing.assert_allclose(hw[t][:, ok], P[:, k, src[t][ok]], rtol=2e-3, atol=1e-6)    # float16
        assert (hw[t][:, ~ok] == 0).all()
        np.testing.assert_allclose(hw[t].astype(np.float64).mean(0)[ok], w[t][ok], rtol=2e-3, atol=1e-5)


@pytest.mark.parametrize("how", ["stacked", "layer_by_layer", "quantized", "select"])
def test_each_heads_weight_on_its_layers_kept_sources_and_their_mean_is_the_layers_row(monkeypatch, how):
    """With ``attn_heads`` a step that records attention records each head's softmax weight on its layer's A heaviest
    sources (attn_hw [na, B, T, heads, A], float16; GQA's KV heads serve their query heads), for a decode, an MTP-like
    window and (``attn_heads`` "prompt") a traced prefill's prompt rows (windows of PROMPT_WINDOW); the mean over the
    heads is attn_w. The same when each layer is reduced alone (ATTN_STACK_MAX), from a quantized cache, and where a
    selection names each row's keys as positions (Flash Next's QSA: the block follows the sources, not the keys'
    order)."""
    import metalscope.capture as C
    from mlx_lm.models.cache import QuantizedKVCache, make_prompt_cache
    if how == "layer_by_layer":
        monkeypatch.setattr(C, "ATTN_STACK_MAX", 0)
    monkeypatch.setattr(C, "PROMPT_WINDOW", 4)
    kept = _kept_qk(monkeypatch)
    model = projected_llama(**(dict(heads=2, kv_heads=1) if how == "quantized" else {}))
    attns = [layer.self_attn for layer in model.model.layers]
    H = attns[0].num_attention_heads
    odd = lambda S: (np.arange(S) % 2 == 1) | (np.arange(S) == 0)          # noqa: E731

    def select(module, x, cache, position_ids, R, S):                       # each row's keys as positions
        def keys(a=0, b=R):
            k = np.nonzero(odd(S - R + b))[0][::-1].copy()                    # not in position order
            return mx.array(np.broadcast_to(k, (b - a, len(k))), dtype=mx.int32), None
        return keys
    session = CaptureSession(CaptureConfig(logits_topk=5, attn=A, attn_heads="prompt"))
    if how == "select":
        generic.install_attention(session, model.model, select)
        session.hook(model, generic.output_hook(session, 100))
    else:
        install(session, model)
    assert session.attn_heads == H
    errors = []
    session.on_error = errors.append
    cache = make_prompt_cache(model) if how != "quantized" else [QuantizedKVCache(group_size=32, bits=8) for _ in attns]
    rng = np.random.default_rng(3)
    S = 0
    for T, prompt_len in ((10, 10), (1, 0), (3, 0)):        # a traced prefill (no logits), a decode, a 3-row window
        session.set_rows([0], prompt_len=prompt_len)
        ids = mx.array([rng.integers(0, 100, T).tolist()])
        (model.model if prompt_len else model)(ids, cache=cache)
        S += T
        mx.eval(session.pending_arrays())
        session.end_step()
        recs = {(r.kind, r.layer): np.array(r.value) for r in session.drain()}
        assert not errors, errors
        for l, a in enumerate(attns):
            q, K = kept[id(a)]
            if how == "select":     # a prefill window's keys end at its own last row; each row reads its own
                for t in range(T):
                    p = S - T + t
                    P = heads_reference(q[:, :, t:t + 1], K[:, :, :p + 1], a.scale, [0], odd(p + 1))
                    check_heads(recs, l, P, [t], H)
            else:
                check_heads(recs, l, heads_reference(q, K, a.scale, range(T)), range(T), H)
    session.close()


def test_with_the_setting_off_the_records_are_as_before_and_the_heads_change_none_of_them():
    """``attn_heads`` off (the default): the six attention records alone, no attn_hw; True: the same six, byte for byte,
    and the heads' block beside them on the steps outside a traced prefill (the reply's rows); "prompt": on its prompt
    rows too. A step whose scores cannot be read (two requests' rows) has the block too, NaN, so a trace's rows stay
    aligned."""
    from mlx_lm.models.cache import make_prompt_cache
    assert CaptureConfig().attn_heads is False and config.capture_config().attn_heads is False
    out = []
    for heads in (False, True, "prompt"):
        model = projected_llama()
        session = CaptureSession(CaptureConfig(logits_topk=5, attn=A, attn_heads=heads))
        install(session, model)
        cache = make_prompt_cache(model)
        got = []
        for ids, prompt_len in (([[1, 2, 3, 4, 5]], 5), ([[6]], 0), ([[7, 8]], 0)):   # a traced prefill, then the reply
            session.set_rows([0], prompt_len=prompt_len)
            (model.model if prompt_len else model)(mx.array(ids), cache=cache)
            mx.eval(session.pending_arrays())
            session.end_step()
            got.append({(r.kind, r.layer): np.array(r.value) for r in session.drain()})
        session.set_rows(None)
        model(mx.array([[1, 2], [3, 4]]))                                     # two rows, no cache: none read
        mx.eval(session.pending_arrays())
        session.end_step()
        got.append({(r.kind, r.layer): np.array(r.value) for r in session.drain()})
        session.close()
        out.append(got)
    for i, (off, on, prompt) in enumerate(zip(*out)):
        assert not [k for k in off if k[0] == "attn_hw"]
        assert {k for k in prompt if k[0] == "attn_hw"} == {("attn_hw", l) for l in range(3)}
        assert {k for k in on if k[0] == "attn_hw"} == (set() if i == 0 else {("attn_hw", l) for l in range(3)})
        for key, a in off.items():
            for got in (on, prompt):
                assert a.dtype == got[key].dtype and a.tobytes() == got[key].tobytes(), key
    batch = out[1][-1][("attn_hw", 1)]
    assert batch.shape == (2, 2, 8, A) and np.isnan(batch).all()


def run_reply(mgr, model, tracer, rid, prompt, steps=3):
    """A traced reply through the manager as oMLX runs one: its prompt noted, a prefill, ``steps`` decodes."""
    from mlx_lm.models.cache import make_prompt_cache
    mgr.register(rid, "on", dict(client="me"), model=model)
    cache = make_prompt_cache(model)

    def fwd(ids, phase):
        mgr.rows_for(tracer, [rid], phase)
        out = model(mx.array([ids]), cache=cache)
        mgr.clear_rows(tracer)
        return int(mx.argmax(out[0, -1]).item())
    mgr.note_prompt(rid, len(prompt), prompt=prompt, tracer=tracer)
    fwd(prompt[:-1], "prefill")
    fed, outputs = prompt[-1], []
    for _ in range(steps):
        fed = fwd([fed], "decode")
        outputs.append(fed)
    mgr.finish(rid, prompt, outputs, tracer)
    return outputs


def heads_of(a: dict) -> list:
    """A row's ``Hn``/``Hb`` (livestream._attn) as [layer][head, source] float16 arrays, as top decodes them."""
    return [np.frombuffer(base64.b64decode(b), "<f2").reshape(a["Hn"], -1) for b in a["Hb"]]


@pytest.mark.parametrize("heads", [True, "prompt", False])
def test_the_heads_block_is_saved_sent_replayed_and_served_by_range(home, heads):
    """settings ``attn_heads`` true: the saved trace keeps attn_hw/<layer> ([rows, heads, A] float16, stored
    uncompressed) from its first row with heads (meta attn_hw_from: the prompt's last row; "prompt": 0), read back NaN
    before it; the live feed's ``attn`` carries ``Hn`` and ``Hb`` (each layer's [heads, its sources in ``L``]
    float16, their mean ``L``'s weight), never on prompt_attn's rows; the replay sends the same events and /attn the
    same rows (``heads=0`` without them). False or absent: none of it, and the trace's other records as before."""
    import zipfile
    from metalscope.livestream import replay
    from tests.helpers import scope_client
    with pytest.raises(ValueError):
        config.save_settings(attn_heads="yes")
    config.save_settings(mode="on", **({"attn_heads": heads} if heads else {}))
    model = projected_llama()
    mgr = TraceManager()
    tracer = mgr.attach(model, "tiny", Tok())
    loop = asyncio.new_event_loop()
    q = mgr.hub.subscribe(loop, "me", attn=True)
    prompt = list(range(1, 13))
    run_reply(mgr, model, tracer, "r1", prompt)
    wait_saved(mgr, 1)
    mgr.streamer.pool.submit(lambda: None).result()
    events = json.loads(json.dumps(drain(loop, q)))
    toks = [e for e in events if e["type"] == "token"]
    at, rows = next((e["at"], e["rows"]) for e in events if e["type"] == "prompt_attn")
    assert not any(r and ("Hb" in r or "Hn" in r) for r in rows), "prompt rows' heads go by range"
    entry = read_index()[0]
    t = Trace.load(entry["path"])
    n = len(t.tokens)
    if not heads:
        assert "attn_hw" not in t.kinds() and "attn_hw_from" not in t.meta and all("Hb" not in e["attn"] for e in toks)
        return
    first = 0 if heads == "prompt" else len(prompt) - 1
    assert t.meta["attn_hw_from"] == first and "attn_hw_to" not in t.meta
    with zipfile.ZipFile(Path(entry["path"]) / "arrays.npz") as z:
        assert {i.compress_type for i in z.infolist() if i.filename.startswith("attn_hw/")} == {zipfile.ZIP_STORED}
        assert {i.compress_type for i in z.infolist() if not i.filename.startswith("attn_hw/")} == {zipfile.ZIP_DEFLATED}
    assert t.layers("attn_hw") == t.layers("attn_w") == [0, 1, 2]
    for l in range(3):
        hw, w = t.get("attn_hw", l), t.get("attn_w", l)
        assert t.arrays[f"attn_hw/{l}"].shape == (n - first, 8, w.shape[-1])
        assert hw.shape == (n, 8, w.shape[-1]) and hw.dtype == np.float16
        has = np.isfinite(w).all(-1)
        assert has[:len(prompt)].all()
        has[:first] = False
        assert (np.isfinite(hw).all((-1, -2)) == has).all()
        np.testing.assert_allclose(hw[has].astype(np.float64).mean(1), w[has], rtol=2e-3, atol=1e-5)
    for e in toks:
        a = e["attn"]
        assert a["Hn"] == 8 and "H" not in a and len(a["Hb"]) == len(a["L"]) == 3
        for pairs, hs in zip(a["L"], heads_of(a)):
            assert hs.shape == (8, len(pairs))
            np.testing.assert_allclose(hs.astype(np.float64).mean(0), [w for _, w in pairs], rtol=2e-3, atol=2e-5)
    again = replay(t, tracer, entry["id"], attn=True)
    assert [e for e in again if e["type"] == "token"] == toks
    assert [e for e in again if e["type"] == "prompt_attn"][0]["rows"] == rows
    c = scope_client()
    got = c.get(f"/scope/api/traces/{entry['id']}/attn?from=0&to={n}").json()["rows"]
    assert got[len(prompt) - 1] == toks[0]["attn"]
    assert [r and "Hb" in r for r in got] == [heads == "prompt" or q >= first for q in range(n)]
    bare = c.get(f"/scope/api/traces/{entry['id']}/attn?from=0&to={n}&heads=0").json()["rows"]
    assert bare == [{k: v for k, v in r.items() if k not in ("Hn", "Hb")} for r in got]
    assert bare[at:at + len(rows)] == rows


def test_the_measure_script_ranks_heads_on_a_range_of_a_saved_reply(home, capsys):
    """scripts/attn_heads.py: for one row of a saved trace and a source range, the heads by their weight there, each
    layer's mean (the mean of its heads), and how many heads hold 80% of a layer's weight there."""
    script = Path(__file__).parent.parent / "scripts" / "attn_heads.py"
    spec = importlib.util.spec_from_file_location("attn_heads", script)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    n, layers, Hn = 20, (3, 7), 4
    src = np.full((n, A), -1, np.int32)
    src[:, :3] = [5, 6, 12]
    hw = np.zeros((n, Hn, A), np.float16)
    hw[:, :, 0] = [0.8, 0.1, 0.1, 0.0]          # source 5: head 0 holds 80%
    hw[:, :, 1] = [0.0, 0.4, 0.0, 0.0]          # source 6
    hw[:, :, 2] = [0.1, 0.1, 0.1, 0.9]          # source 12: outside the range
    arrays = {"input_ids/-1": np.arange(n, dtype=np.int32)}
    for k, l in enumerate(layers):
        x = hw * (k + 1) / 2
        arrays.update({f"attn_src/{l}": src, f"attn_hw/{l}": x.astype(np.float16),
                       f"attn_w/{l}": x.astype(np.float32).mean(1).astype(np.float16)})
    path = Trace(arrays, list(range(n)), [f"<{i}>" for i in range(n)], 15, {}).save(config.traces_dir() / "t")
    m = mod.measure(path, 16, 4, 8)
    assert m["row"] == 16 and m["layers"] == [3, 7]
    np.testing.assert_allclose(m["layer_means"], [(0.9 + 0.5) / 4 * 0.5, (0.9 + 0.5) / 4], rtol=1e-3)
    assert [(l, h) for l, h, _ in m["top"][:3]] == [(7, 0), (7, 1), (3, 0)]
    np.testing.assert_allclose([s for *_, s in m["top"][:3]], [0.8, 0.5, 0.4], rtol=1e-3)
    assert m["hold80"] == [2, 2]                 # 0.8 and 0.5 of 1.4: two heads to pass 80%
    mod.main([str(path), "1", "4", "8"])                         # reply token 1: row 15 + 1 - 1 = 15
    out = capsys.readouterr().out
    assert "row 15" in out and "L7 h0" in out


def test_the_measure_script_counts_the_sources_the_heads_grid_counts(home):
    """scripts/attn_heads.py counts as top's heads grid (livestream.counted): a source past the row never, the
    template's only with ``template`` (top's a), and with ``win`` only those fewer than win tokens back (top's w)."""
    script = Path(__file__).parent.parent / "scripts" / "attn_heads.py"
    spec = importlib.util.spec_from_file_location("attn_heads", script)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    n, Hn = 20, 2
    src = np.full((n, A), -1, np.int32)
    src[:, :3] = [4, 5, 17]                     # 4 the template's; 17 past row 16
    hw = np.zeros((n, Hn, A), np.float16)
    hw[:, :, :3] = [[0.5, 0.25, 0.125], [0.25, 0.125, 0.5]]
    arrays = {"input_ids/-1": np.arange(n, dtype=np.int32), "attn_src/3": src, "attn_hw/3": hw,
              "attn_w/3": hw.astype(np.float32).mean(1).astype(np.float16)}
    text = [f"<{i}>" for i in range(n)]
    text[4] = "<|im_end|>"
    path = Trace(arrays, list(range(n)), text, 15, {}).save(config.traces_dir() / "t")
    share = lambda **k: mod.measure(path, 16, 0, 19, **k)["shares"][0].tolist()      # noqa: E731
    assert share() == [0.25, 0.125]
    assert share(template=True) == [0.75, 0.375]
    assert share(template=True, win=13) == [0.75, 0.375] and share(template=True, win=12) == [0.25, 0.125]
    m = mod.measure(path, 16, 0, 19)
    assert m["recorded"][0].tolist() == [0.75, 0.375] and m["sink"] is None     # 17 is past the row: not recorded


def test_the_measure_script_reads_a_layers_share_off_its_row_as_tops_band(home):
    """scripts/attn_heads.py's layer mean is the layer row's weight on the counted sources (attn_w: top's band, and its
    heads grid's mean), not its heads' mean: a row whose attn_w differs from its heads' mean gives attn_w's."""
    script = Path(__file__).parent.parent / "scripts" / "attn_heads.py"
    spec = importlib.util.spec_from_file_location("attn_heads", script)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    n, Hn = 20, 2
    src = np.full((n, A), -1, np.int32)
    src[:, :2] = [5, 6]
    hw = np.zeros((n, Hn, A), np.float16)
    hw[:, :, :2] = [[0.5, 0.25], [0.25, 0.25]]               # heads' mean on 5..6: 0.625
    w = np.zeros((n, A), np.float16)
    w[:, :2] = [0.25, 0.25]                                  # the layer row's: 0.5
    arrays = {"input_ids/-1": np.arange(n, dtype=np.int32), "attn_src/3": src, "attn_hw/3": hw, "attn_w/3": w}
    path = Trace(arrays, list(range(n)), [f"<{i}>" for i in range(n)], 15, {}).save(config.traces_dir() / "t")
    m = mod.measure(path, 16, 0, 19)
    assert m["layer_means"].tolist() == [0.5] and m["shares"][0].mean() == 0.625


def test_the_measure_script_gives_each_heads_sink_where_the_heads_have_sinks(home, capsys):
    """Where the trace has each head's own mass (attn_hmass: V4.1 with attn_heads), the script gives each head's sink,
    1 less it, beside what the head recorded."""
    script = Path(__file__).parent.parent / "scripts" / "attn_heads.py"
    spec = importlib.util.spec_from_file_location("attn_heads", script)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    n, Hn = 20, 2
    src = np.full((n, A), -1, np.int32)
    src[:, :2] = [5, 6]
    hw = np.zeros((n, Hn, A), np.float16)
    hw[:, :, :2] = [[0.5, 0.25], [0.125, 0.125]]
    arrays = {"input_ids/-1": np.arange(n, dtype=np.int32), "attn_src/3": src, "attn_hw/3": hw,
              "attn_w/3": hw.astype(np.float32).mean(1).astype(np.float16),
              "attn_hmass/3": np.tile(np.array([0.75, 0.25], np.float16), (n, 1))}
    path = Trace(arrays, list(range(n)), [f"<{i}>" for i in range(n)], 15, {}).save(config.traces_dir() / "t")
    m = mod.measure(path, 16, 0, 19)
    assert m["sink"][0].tolist() == [0.25, 0.75] and m["recorded"][0].tolist() == [0.75, 0.25]
    np.testing.assert_allclose(m["sink"], np.clip(1 - arrays["attn_hmass/3"][16].astype(np.float32), 0, 1)[None])
    mod.main([str(path), "1", "0", "19"])
    out = capsys.readouterr().out
    assert "sink" in out and "75.0%" in out


def test_at_the_cap_the_heads_block_goes_first_and_the_rest_is_kept(home, monkeypatch):
    """A step that would pass the trace's cap with its heads' block but not without keeps the rest (its attention and
    read-outs) and no heads from its position on (meta attn_hw_to); the cap proper stops the trace only after."""
    from metalscope import live
    config.save_settings(mode="on", attn_heads=True)
    sizes = []
    real = TraceManager._over_cap
    monkeypatch.setattr(TraceManager, "_over_cap", lambda self, rt, n, step, fed, heads=0:
                        sizes.append((n, heads)) or real(self, rt, n, step, fed, heads))
    prompt = list(range(1, 13))

    def run():
        model = projected_llama()
        mgr = TraceManager()
        tracer = mgr.attach(model, "tiny", Tok())
        run_reply(mgr, model, tracer, "r1", prompt)
        wait_saved(mgr, 1)
        return Trace.load(max((home / "traces").rglob("meta.json"), key=lambda p: p.stat().st_mtime_ns).parent)
    whole = run()
    assert whole.meta["attn_hw_from"] == len(prompt) - 1 and "attn_hw_to" not in whole.meta
    (n0, h0), (n1, h1), (n2, h2) = sizes[:3]               # the prefill (no heads), then a decode step each
    assert h0 == 0 and h1 == h2 > 0
    monkeypatch.setattr(live, "TRACE_MAX_BYTES", n0 + n1 + n2 - h2)
    t = run()
    assert t.meta["attn_hw_from"] == 11 and t.meta["attn_hw_to"] == 12 and t.meta["capped"] == 13
    assert t.arrays["attn_hw/0"].shape[0] == 1 and np.isnan(t.get("attn_hw", 0)[12]).all()
    assert (t.get("attn_src", 0)[11:13] >= 0).any(-1).all() and (t.get("logit_ids")[11:13] >= 0).all()


def _sizes_spy(monkeypatch) -> list:
    """Each _over_cap call's (bytes, heads' bytes): a step's kept records, as close_step weighs them."""
    sizes = []
    real = TraceManager._over_cap
    monkeypatch.setattr(TraceManager, "_over_cap", lambda self, rt, n, step, fed, heads=0:
                        sizes.append((n, heads)) or real(self, rt, n, step, fed, heads))
    return sizes


def test_heads_the_cap_dropped_go_to_no_client_and_the_drop_is_logged_and_served(home, monkeypatch, caplog):
    """Once the cap dropped the heads (meta attn_hw_to) the live feed sends none either (the trace and the feed agree),
    a warning says so, and /placed answers ``heads_to`` for top to say why the heads stop."""
    import logging
    from metalscope import live
    from tests.helpers import scope_client
    config.save_settings(mode="on", attn_heads=True)
    sizes = _sizes_spy(monkeypatch)
    prompt = list(range(1, 13))

    def run(sub: bool):
        model = projected_llama()
        mgr = TraceManager()
        tracer = mgr.attach(model, "tiny", Tok())
        loop = asyncio.new_event_loop()
        q = mgr.hub.subscribe(loop, None, attn=True) if sub else None
        run_reply(mgr, model, tracer, "r1", prompt)
        wait_saved(mgr, 1)
        mgr.streamer.pool.submit(lambda: None).result()
        return [e for e in json.loads(json.dumps(drain(loop, q))) if e["type"] == "token"] if sub else None
    run(False)
    (n0, _), (n1, _), (n2, h2) = sizes[:3]
    monkeypatch.setattr(live, "TRACE_MAX_BYTES", n0 + n1 + n2 - h2)
    with caplog.at_level(logging.WARNING, logger="metalscope"):
        toks = run(True)
    assert "Hb" in toks[0]["attn"] and all("Hb" not in e["attn"] for e in toks[1:]) and len(toks) == 3
    assert any("per-head weights pass the trace cap" in r.getMessage() and "position 12" in r.getMessage()
               and "GB in memory)" in r.getMessage()
               for r in caplog.records)
    entry = read_index()[0]
    assert Trace.load(entry["path"]).meta["attn_hw_to"] == 12
    assert scope_client().get(f"/scope/api/traces/{entry['id']}/placed").json()["heads_to"] == 12
    # A step past the cap outright (without its heads too): the trace stops there (meta capped), its heads go to no
    # client either, and /placed's heads_to is where the trace stops.
    monkeypatch.setattr(live, "TRACE_MAX_BYTES", n0 + n1 + n2 - h2 - 1)
    toks = run(True)
    assert "Hb" in toks[0]["attn"] and all("Hb" not in e["attn"] for e in toks[1:]) and len(toks) == 3
    entry = read_index()[0]
    meta = Trace.load(entry["path"]).meta
    assert meta["capped"] == 12 and "attn_hw_to" not in meta
    assert scope_client().get(f"/scope/api/traces/{entry['id']}/placed").json()["heads_to"] == 12


def test_prompt_heads_that_would_take_the_replys_room_start_at_a_later_chunk(home, monkeypatch):
    """attn_heads "prompt" on a prompt read in two chunks: where the first chunk's heads with the rest of the prompt's
    would leave less than HEADS_RESERVE under the cap, its heads are not kept (nor sent): the block starts at the
    second chunk and runs through the reply, one range, nothing dropped past it (no attn_hw_to)."""
    from metalscope import live
    config.save_settings(mode="on", attn_heads="prompt")
    sizes = _sizes_spy(monkeypatch)
    prompt = list(range(1, 13))

    def run():
        from mlx_lm.models.cache import make_prompt_cache
        model = projected_llama()
        mgr = TraceManager()
        tracer = mgr.attach(model, "tiny", Tok())
        mgr.register("r1", "on", dict(client="me"), model=model)
        cache = make_prompt_cache(model)

        def fwd(ids, phase):
            mgr.rows_for(tracer, ["r1"], phase)
            out = model(mx.array([ids]), cache=cache)
            mgr.clear_rows(tracer)
            return int(mx.argmax(out[0, -1]).item())
        mgr.note_prompt("r1", len(prompt), prompt=prompt, tracer=tracer)
        fwd(prompt[:6], "prefill")
        fwd(prompt[6:-1], "prefill")
        fed, outputs = prompt[-1], []
        for _ in range(3):
            fed = fwd([fed], "decode")
            outputs.append(fed)
        mgr.finish("r1", prompt, outputs, tracer)
        wait_saved(mgr, 1)
        return Trace.load(max((home / "traces").rglob("meta.json"), key=lambda p: p.stat().st_mtime_ns).parent)
    whole = run()
    assert whole.meta["attn_hw_from"] == 0 and np.isfinite(whole.get("attn_hw", 0)[:6]).all()
    (n1, h1), (n2, _) = sizes[:2]
    assert h1 > 0
    cap = 10 ** 9
    monkeypatch.setattr(live, "TRACE_MAX_BYTES", cap)
    # Room at the second chunk (it and the prompt's last row at its bytes a row), none at the first.
    monkeypatch.setattr(live, "HEADS_RESERVE", cap - (n1 - h1 + n2 + n2 // 5 + 1))
    t = run()
    hw = t.get("attn_hw", 0)
    assert t.meta["attn_hw_from"] == 6 and "attn_hw_to" not in t.meta and "capped" not in t.meta
    assert np.isnan(hw[:6]).all() and np.isfinite(hw[6:]).all() and len(hw) == len(t.tokens)
    assert (t.get("attn_src", 0)[:6] >= 0).any(-1).all()                  # the rest of the first chunk kept


def test_prompt_heads_skip_a_chunk_none_of_whose_rows_are_scored(home, monkeypatch):
    """attn_heads "prompt" where only the prompt's last rows are scored (capture.PROMPT_ATTN_MAX): a chunk before them
    has no heads' block (all NaN, it counted toward the cap), the one they start in has; the trace's block is the same."""
    from mlx_lm.models.cache import make_prompt_cache
    from metalscope import capture
    config.save_settings(mode="on", attn_heads="prompt")
    monkeypatch.setattr(capture, "PROMPT_ATTN_MAX", 3)
    sizes = _sizes_spy(monkeypatch)
    prompt = list(range(1, 13))
    model = projected_llama()
    mgr = TraceManager()
    tracer = mgr.attach(model, "tiny", Tok())
    mgr.register("r1", "on", dict(client="me"), model=model)
    cache = make_prompt_cache(model)

    def fwd(ids, phase):
        mgr.rows_for(tracer, ["r1"], phase)
        out = model(mx.array([ids]), cache=cache)
        mgr.clear_rows(tracer)
        return int(mx.argmax(out[0, -1]).item())
    mgr.note_prompt("r1", len(prompt), prompt=prompt, tracer=tracer)
    fwd(prompt[:6], "prefill")                      # rows 0-5: none scored (from 9 on)
    fwd(prompt[6:-1], "prefill")                    # rows 6-10: 9 and 10
    fed, outputs = prompt[-1], []
    for _ in range(2):
        fed = fwd([fed], "decode")
        outputs.append(fed)
    mgr.finish("r1", prompt, outputs, tracer)
    wait_saved(mgr, 1)
    assert [h for _, h in sizes] == [0, 6000, 1200, 1200]
    t = Trace.load(max((home / "traces").rglob("meta.json"), key=lambda p: p.stat().st_mtime_ns).parent)
    assert t.meta["attn_hw_from"] == 9 and t.arrays["attn_hw/0"].shape[0] == 4


def test_the_measure_script_says_why_a_row_has_no_heads(home):
    """scripts/attn_heads.py on a row outside the heads' block: before it (the reply's rows only, or a later start),
    or from where the trace cap stopped them."""
    script = Path(__file__).parent.parent / "scripts" / "attn_heads.py"
    spec = importlib.util.spec_from_file_location("attn_heads", script)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    n = 20

    def saved(name, first, to=None, prompt_len=15):
        hw = np.full(((to or n) - first, 2, A), 0.25, np.float16)
        arrays = {"input_ids/-1": np.arange(n, dtype=np.int32), "attn_src/0": np.zeros((n, A), np.int32),
                  "attn_w/0": np.full((n, A), 0.25, np.float16), "attn_hw/0": hw}
        meta = {"attn_hw_from": first, **({"attn_hw_to": to} if to else {})}
        return Trace(arrays, list(range(n)), ["x"] * n, prompt_len, meta).save(config.traces_dir() / name)
    reply = saved("a", 14)
    with pytest.raises(SystemExit, match="start at row 14 \\(prompt rows: settings attn_heads \"prompt\" keeps those"):
        mod.measure(reply, 3, 0, 1)
    later = saved("b", 8, to=17)
    with pytest.raises(SystemExit, match="start at row 8 \\(the rows before were not scored or left the reply"):
        mod.measure(later, 3, 0, 1)
    with pytest.raises(SystemExit, match="the trace cap stopped them at row 17"):
        mod.measure(later, 18, 0, 1)
    assert mod.measure(later, 16, 0, 1)["row"] == 16


def test_token_kinds_is_tops_rule_for_reply_tokens_too():
    """livestream.token_kinds, the scripts' kinds: the prompt's by prompt_kinds; a reply token the template's (0) where
    it is a special (the tokenizer's: the feed never sends one, and top counts its gap as the template's) or its text is
    a chat special's, else the reply's (4)."""
    from metalscope.livestream import token_kinds
    texts = ["<|im_start|>", "user", "\n", " hi", " ok", "</think>", "EOS", "<|im_end|>"]
    ids = [1, 2, 3, 4, 5, 6, 7, 8]
    assert token_kinds(texts, ids, 4, {7}) == [0, 0, 0, 2, 4, 0, 0, 0]
    assert token_kinds(texts, ids, 4, set()) == [0, 0, 0, 2, 4, 0, 4, 0]
