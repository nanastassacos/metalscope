import mlx.core as mx
import numpy as np
import pytest
from mlx.utils import tree_flatten

from metalscope.capture import CaptureSession
from metalscope.config import CaptureConfig
from metalscope.hooks import add_hook
from metalscope.hooks import is_hooked
from metalscope.adapters import install
from tests.helpers import tiny_llama, tiny_moe


TOKENS = mx.array([[1, 5, 9, 2, 7]])


def test_hook_is_transparent_and_removable():
    model = tiny_llama()
    keys_before = [k for k, _ in tree_flatten(model.parameters())]
    ref = model(TOKENS)
    layer = model.model.layers[1]
    cls = type(layer)
    seen = []
    remove = add_hook(layer, lambda m, a, k, out: seen.append(out.shape))
    out = model(TOKENS)
    assert seen == [(1, 5, 64)]
    assert mx.array_equal(out, ref)
    assert isinstance(layer, cls)
    assert [k for k, _ in tree_flatten(model.parameters())] == keys_before
    remove()
    assert type(layer) is cls
    model(TOKENS)
    assert len(seen) == 1


def test_hook_can_replace_output():
    model = tiny_llama()
    ref = model(TOKENS)
    remove = add_hook(model.model.layers[0], lambda m, a, k, out: out * 0)
    assert not mx.allclose(model(TOKENS), ref)
    remove()
    assert mx.array_equal(model(TOKENS), ref)


def test_residual_norms_match_manual_forward():
    model = tiny_llama()
    session = CaptureSession(CaptureConfig(layers=[0, 2]))
    assert install(session, model) == "generic"
    model(TOKENS)
    mx.eval(session.pending_arrays())
    session.end_step()
    recs = {(r.kind, r.layer): r.value for r in session.drain()}
    session.close()

    h = model.model.embed_tokens(TOKENS)
    expected = {}
    for i, layer in enumerate(model.model.layers):
        h = layer(h, mask="causal", cache=None)
        expected[i] = np.linalg.norm(np.array(h.astype(mx.float32)), axis=-1)
    assert set(recs) == {(k, l) for k in ("resid_norm", "resid_write_norm") for l in (0, 2)}
    np.testing.assert_allclose(recs[("resid_norm", 2)], expected[2], rtol=1e-5)


def test_router_and_logits():
    model = tiny_moe()
    session = CaptureSession(CaptureConfig(layers=[], router=True, logits_topk=5))
    install(session, model)
    logits = model(TOKENS)
    mx.eval(session.pending_arrays())
    session.end_step()
    recs = {(r.kind, r.layer): r.value for r in session.drain()}
    assert recs[("router_ids", 0)].shape == (1, 5, 2)
    probs = recs[("router_probs", 1)]
    assert np.all(probs > 0) and np.all(probs.sum(-1) <= 1 + 1e-5)
    top = np.argsort(-np.array(logits.astype(mx.float32))[0, -1])[:5]
    assert set(recs[("logit_ids", -1)][0, -1]) == set(top)
    assert recs[("logit_entropy", -1)].shape == (1, 5)


def test_disabled_session_records_nothing():
    model = tiny_llama()
    session = CaptureSession(CaptureConfig())
    install(session, model)
    session.enabled = False
    model(TOKENS)
    assert session.pending_arrays() == []


def test_router_matches_model_selection():
    model = tiny_moe()
    block = model.model.layers[0].mlp
    seen = {}
    # Reference: the block's own selection, recomputed from its real input.
    remove = add_hook(block, lambda m, a, k, out: seen.setdefault("x", a[0]))
    session = CaptureSession(CaptureConfig(layers=[], router=True))
    install(session, model)
    model(TOKENS)
    mx.eval(session.pending_arrays())
    session.end_step()
    recs = {(r.kind, r.layer): r.value for r in session.drain()}
    remove()
    gates = mx.softmax(block.gate(seen["x"]).astype(mx.float32), axis=-1)
    expected = np.sort(np.array(mx.argpartition(gates, kth=-2, axis=-1)[..., -2:]), axis=-1)
    np.testing.assert_array_equal(np.sort(recs[("router_ids", 0)], axis=-1), expected)


def test_logit_lens_last_layer_matches_logits():
    model = tiny_llama()
    session = CaptureSession(CaptureConfig(layers=[2], residual_norm=False, logits_topk=3, logit_lens_topk=3))
    install(session, model)
    model(TOKENS)
    mx.eval(session.pending_arrays())
    session.end_step()
    recs = {(r.kind, r.layer): r.value for r in session.drain()}
    # Lens at the last layer is the model's own readout; head hook fired once.
    np.testing.assert_array_equal(recs[("lens_ids", 2)], recs[("logit_ids", -1)])
    np.testing.assert_allclose(recs[("lens_logp", 2)], recs[("logit_logp", -1)], rtol=1e-5)
    assert np.all(np.diff(recs[("lens_logp", 2)], axis=-1) <= 0)


def test_row_selection_and_owners():
    model = tiny_llama()
    batch = mx.array([[1, 5, 9], [2, 7, 3], [4, 4, 8]])
    session = CaptureSession(CaptureConfig(layers=[1], logits_topk=3))
    install(session, model)

    session.set_rows([])                      # nothing selected: hooks no-op
    model(batch)
    assert session.pending_arrays() == []

    session.set_rows([2, 0], owners=["req-c", "req-a"])
    model(batch)
    mx.eval(session.pending_arrays())
    session.end_step()
    recs = {(r.kind, r.layer): r for r in session.drain()}
    norm = recs[("resid_norm", 1)]
    assert norm.owners == ["req-c", "req-a"] and norm.value.shape == (2, 3)

    # Same values as recording every row and picking rows 2 and 0.
    session.set_rows(None)
    model(batch)
    mx.eval(session.pending_arrays())
    session.end_step()
    full = {(r.kind, r.layer): r.value for r in session.drain()}
    np.testing.assert_allclose(norm.value, full[("resid_norm", 1)][[2, 0]], rtol=1e-5)
    np.testing.assert_array_equal(recs[("logit_ids", -1)].value, full[("logit_ids", -1)][[2, 0]])


def test_lens_layer_subset():
    model = tiny_llama()  # 3 layers
    session = CaptureSession(CaptureConfig(residual_norm=False, logit_lens_topk=2, lens_every=2, lens_last=1))
    install(session, model)
    model(TOKENS)
    mx.eval(session.pending_arrays())
    session.end_step()
    lens_layers = sorted({r.layer for r in session.drain() if r.kind == "lens_ids"})
    assert lens_layers == [0, 2]  # every 2nd (0, 2) plus the last (2)


def test_batched_and_per_layer_paths_agree():
    """Short steps are reduced stacked at step end; long ones per layer."""
    model = tiny_moe()
    long_tokens = mx.array([list(range(1, 25))])  # 24 tokens > BATCH_MAX_TOKENS
    out = {}
    for name, toks in (("long", long_tokens), ("short", long_tokens[:, :8])):
        session = CaptureSession(CaptureConfig(router=True))
        install(session, model)
        model(toks)
        mx.eval(session.pending_arrays())
        session.end_step()
        out[name] = {(r.kind, r.layer): r.value for r in session.drain()}
        session.close()
    for key in [("resid_norm", 0), ("resid_norm", 1), ("router_probs", 1)]:
        np.testing.assert_allclose(out["short"][key], out["long"][key][:, :8], rtol=1e-4, atol=1e-6)
    np.testing.assert_array_equal(np.sort(out["short"][("router_ids", 0)], -1), np.sort(out["long"][("router_ids", 0)][:, :8], -1))


def test_chunked_logit_stats_match_unchunked(monkeypatch):
    import metalscope.capture as cap
    model = tiny_llama()
    toks = mx.array([list(range(1, 41))])
    got = {}
    for chunk in (1000, 16):
        monkeypatch.setattr(cap, "LOGIT_CHUNK_TOKENS", chunk)
        session = CaptureSession(CaptureConfig(layers=[], residual_norm=False, logits_topk=4))
        install(session, model)
        model(toks)
        mx.eval(session.pending_arrays())
        session.end_step()
        got[chunk] = {r.kind: r.value for r in session.drain()}
        session.close()
    for kind in ("logit_ids", "logit_logp", "logit_entropy"):
        np.testing.assert_allclose(got[16][kind], got[1000][kind], rtol=1e-5, atol=1e-6)


def test_jlens_identity_equals_logit_lens_and_word_directions():
    """J = I reduces the Jacobian lens to the logit lens (paper, Methods); a word's direction (vectors.from_lens) dotted
    with the residual is its lens logit before the norm's per-position scale."""
    model = tiny_llama()
    d = 64
    eye = {l: mx.eye(d) for l in range(3)}
    vocab_rows = model.lm_head.weight[mx.array([3, 7])]           # two words
    gamma = model.model.norm.weight
    from metalscope.jlens import Lens, concept_vectors
    lens = Lens(eye)
    directions = concept_vectors(lens, 1, vocab_rows, gamma)
    session = CaptureSession(CaptureConfig(residual_norm=False, logit_lens_topk=4, jlens=eye, jlens_topk=4))
    install(session, model)
    model(TOKENS)
    mx.eval(session.pending_arrays())
    session.end_step()
    recs = {(r.kind, r.layer): r.value for r in session.drain()}
    for l in range(3):
        np.testing.assert_array_equal(recs[("jlens_ids", l)], recs[("lens_ids", l)])
    h = model.model.embed_tokens(TOKENS)
    for layer in model.model.layers[:2]:
        h = layer(h, mask="causal", cache=None)
    rms = mx.sqrt(mx.mean(h.astype(mx.float32) ** 2, axis=-1, keepdims=True) + 1e-5)
    lens_logits = model.lm_head(model.model.norm(h))[..., mx.array([3, 7])]
    score = h.astype(mx.float32) @ directions.T
    np.testing.assert_allclose(np.array(score) / np.array(rms), np.array(lens_logits), rtol=2e-2, atol=2e-3)


def test_batched_lens_reads_equal_one_layer_at_a_time(monkeypatch):
    """Every read layer of both lenses through one LM-head call (capture._lens_reads) gives what reading each layer
    on its own does, for a decode step and for a prompt chunk."""
    import metalscope.capture as C
    model = tiny_llama()
    J = {l: mx.random.normal((64, 64), key=mx.random.key(l)) * 0.2 + mx.eye(64) for l in range(3)}

    def run(rows, tokens):
        monkeypatch.setattr(C, "LENS_BATCH_ROWS", rows)
        s = CaptureSession(CaptureConfig(residual_norm=False, logit_lens_topk=10, lens_every=1, jlens=J, jlens_topk=7))
        install(s, model)
        model(tokens)
        mx.eval(s.pending_arrays())
        s.end_step()
        out = {(r.kind, r.layer): np.array(r.value) for r in s.drain()}
        s.close()
        return out
    for tokens in (mx.array([[5]]), TOKENS):
        one, together = run(1, tokens), run(64, tokens)
        lens_keys = [k for k in one if k[0].startswith(("jlens_", "lens_"))]
        assert {k[0] for k in lens_keys} == {"jlens_ids", "jlens_logp", "lens_ids", "lens_logp"}     # no lens entropy
        assert one[("jlens_ids", 0)].shape[-1] == 7 and one[("lens_ids", 0)].shape[-1] == 10
        assert set(lens_keys) == {k for k in together if k[0].startswith(("jlens_", "lens_"))}
        for k in lens_keys:   # the same words; p to the matmul kernel's rounding (one row vs many)
            if k[0].endswith("_ids"):
                np.testing.assert_array_equal(one[k], together[k], err_msg=str(k))
            else:
                np.testing.assert_allclose(one[k], together[k], rtol=0, atol=5e-3, err_msg=str(k))


def test_with_a_lens_tail_a_prompt_chunk_reads_both_lenses_only_at_its_end(monkeypatch):
    """With lens_tail, a step longer than it reads both lenses on its last rows only (the rows before empty: ids -1,
    log-p -inf), the logit lens alone too; without (the default: /jlens learn's scoring), every row."""
    import metalscope.capture as C
    monkeypatch.setattr(C, "BATCH_MAX_TOKENS", 2)                  # a 6-token prompt takes the per-layer path
    model = tiny_llama()
    eye = {l: mx.eye(64) for l in range(3)}

    def run(jlens, tail=3):
        s = CaptureSession(CaptureConfig(residual_norm=False, logit_lens_topk=4, lens_every=1, jlens=jlens,
                                         jlens_topk=4 if jlens else 0, lens_tail=tail))
        install(s, model)
        model(TOKENS)
        mx.eval(s.pending_arrays())
        s.end_step()
        out = {(r.kind, r.layer): np.array(r.value) for r in s.drain()}
        s.close()
        return out
    both, alone, every = run(eye), run(None), run(eye, tail=0)
    T = TOKENS.shape[1]
    assert T > 3
    for l in range(3):
        for out, kind in ((both, "lens"), (both, "jlens"), (alone, "lens")):
            ids, lp = out[(f"{kind}_ids", l)], out[(f"{kind}_logp", l)]
            assert ids.shape == (1, T, 4) and (ids[0, :T - 3] == -1).all() and (ids[0, T - 3:] >= 0).all(), kind
            assert np.isneginf(lp[0, :T - 3]).all() and (f"{kind}_entropy", l) not in out
            np.testing.assert_array_equal(ids[0, T - 3:], every[(f"{kind}_ids", l)][0, T - 3:])   # the end, as read whole
        assert (every[("jlens_ids", l)] >= 0).all() and (every[("lens_ids", l)] >= 0).all()


def test_tailed_lens_reads_share_one_readout_call():
    """A step's tailed reads (both lenses, every read layer) go through the LM head together, as untailed ones do,
    and read the same as one at a time."""
    import metalscope.capture as C
    model = tiny_llama()
    eye = {l: mx.eye(64) for l in range(3)}

    def run(rows):
        C.LENS_BATCH_ROWS, saved = rows, C.LENS_BATCH_ROWS
        try:
            s = CaptureSession(CaptureConfig(residual_norm=False, logit_lens_topk=4, lens_every=1, jlens=eye,
                                             jlens_topk=4, lens_tail=3))
            install(s, model)
            calls, readout = [], s.readout
            s.readout = lambda x: calls.append(x.shape) or readout(x)
            model(TOKENS)
            mx.eval(s.pending_arrays())
            s.end_step()
            out = {(r.kind, r.layer): np.array(r.value) for r in s.drain()}
            s.close()
            return calls, out
        finally:
            C.LENS_BATCH_ROWS = saved
    (calls, together), (_, one) = run(64), run(1)
    assert calls == [(6, 3, 64)]                     # 3 layers x 2 lenses, the last 3 rows each
    for k, v in one.items():
        if k[0].endswith("_ids"):
            np.testing.assert_array_equal(v, together[k], err_msg=str(k))
    assert (together[("lens_ids", 0)][0, :TOKENS.shape[1] - 3] == -1).all()


def test_failing_hook_never_breaks_the_model():
    model = tiny_llama()
    ref = model(TOKENS)
    def boom(*_):
        raise RuntimeError("capture bug")
    told = []
    remove = add_hook(model.model.layers[1], boom, told.append)
    assert mx.array_equal(model(TOKENS), ref)
    assert [str(e) for e in told] == ["capture bug"]                    # its owner is told why
    remove()
    assert not is_hooked(model.model.layers[1])


def test_lens_arrays_usable_from_another_thread(tmp_path):
    import threading
    from metalscope import jlens
    lens = jlens.Lens({0: mx.eye(4), 1: mx.eye(4) * 2}, dict(checkpoint="t"))
    jlens.save(lens, tmp_path / "L")
    loaded = {}
    t = threading.Thread(target=lambda: loaded.setdefault("l", jlens.load(tmp_path / "L")))
    t.start(); t.join()
    out = loaded["l"].jacobians[1] @ mx.ones((4,))
    assert mx.allclose(out, mx.full((4,), 2.0))


def test_block_topk_finds_the_same_k_as_a_plain_argpartition():
    """_topk_ids searches only the k blocks with the largest maxima: the same values as argpartition over the whole
    vocabulary (ids may differ only between equal entries), with or without padding, any leading shape."""
    from metalscope.capture import TOPK_BLOCK, _topk_ids
    for V in (8 * TOPK_BLOCK, 10_007):
        z = mx.random.normal((2, 3, V), key=mx.random.key(V))
        for k in (1, 10):
            ids = _topk_ids(z, k)
            assert ids.shape == (2, 3, k)
            got = np.sort(np.array(mx.take_along_axis(z, ids, axis=-1)), axis=-1)
            want = np.sort(np.array(z), axis=-1)[..., -k:]
            np.testing.assert_array_equal(got, want)
    small = mx.random.normal((4, 100))
    np.testing.assert_array_equal(np.sort(np.array(mx.take_along_axis(small, _topk_ids(small, 5), axis=-1))),
                                  np.sort(np.array(small))[..., -5:])


def test_the_entropy_of_logits_with_masked_out_choices_is_a_number():
    """Inkling 2 masks its padded vocabulary with -inf: those choices add nothing (0 x -inf is NaN, and one NaN in a
    token event makes the dock's JSON parser drop the event)."""
    z = mx.array([[[2.0, 0.5, -1.0, 0.0]]])
    masked = mx.concatenate([z, mx.full((1, 1, 3), -mx.inf)], axis=-1)
    ids, logp, ent = CaptureSession._topk_stats(masked, 2)
    _, want_logp, want = CaptureSession._topk_stats(z, 2)
    assert np.isfinite(np.array(ent)).all()
    np.testing.assert_allclose(np.array(ent), np.array(want), rtol=1e-5)
    np.testing.assert_allclose(np.array(logp), np.array(want_logp), rtol=1e-5)
    assert np.array(ids).tolist() == [[[0, 1]]]


def test_a_lens_reads_a_layers_state_when_it_is_that_wide():
    """record_residual's ``state`` (Inkling 2's state at a visit, its width by layer): a J as wide as a layer's state
    reads the state, also when that is the residual's width; with no state, one as wide as the residual reads the
    residual; in one deferred flush with mixed widths (a decode step) and on the per-layer path (a prompt chunk). The
    residual's norm is the residual's."""
    D, V, k = 8, 40, 5
    key = lambda i: mx.random.key(i)
    W = mx.random.normal((V, D), key=key(1))
    J = {0: mx.random.normal((D, 3 * D), key=key(2)), 1: mx.random.normal((D, 2 * D), key=key(3)),
         2: mx.random.normal((D, D), key=key(4)), 3: mx.random.normal((D, D), key=key(5))}
    for T in (3, 20):
        s = CaptureSession(CaptureConfig(jlens=J, jlens_topk=k))
        s.readout = lambda x: x.astype(mx.float32) @ W.T
        h = {l: mx.random.normal((1, T, D), key=key(10 + l)) for l in range(4)}
        state = {0: mx.random.normal((1, T, 3 * D), key=key(20)), 1: mx.random.normal((1, T, 2 * D), key=key(21)),
                 2: mx.random.normal((1, T, D), key=key(22))}
        for l in range(4):
            s.record_residual(l, h[l], state.get(l))
        mx.eval(s.pending_arrays())
        s.end_step()
        recs = {(r.kind, r.layer): np.array(r.value) for r in s.drain()}
        for l in range(4):
            logits = np.array(state.get(l, h[l]) @ J[l].T @ W.T)
            np.testing.assert_array_equal(recs[("jlens_ids", l)], np.argsort(-logits, axis=-1)[..., :k], err_msg=f"{T} {l}")
            np.testing.assert_allclose(recs[("resid_norm", l)], np.linalg.norm(np.array(h[l]), axis=-1), rtol=1e-5)


def test_flash_next_records_what_each_layer_wrote_into_each_stream():
    """resid_write_norm: a layer's output streams less the streams it read (the previous layer's write applied; layer 0
    reads the embedding's), a norm per stream, beside hc_stream_norm. The same with the writes deferred or applied at
    once, on the stacked path (a decode step) and the per-layer one (a prompt chunk), for selected rows, and for a layer
    whose input was not recorded (a layer subset)."""
    from tests.helpers import FlashNextLike, flash_next_writes
    model = FlashNextLike(layers=3, hc=4)
    batch = mx.array([[3, 17, 5, 42, 9] * 5, [7, 1, 8, 2, 6] * 5])
    for defer in (True, False):
        model.model.defer = defer
        for T in (1, 3, 24):                                    # 24 > BATCH_MAX_TOKENS: reduced layer by layer
            ids = batch[:, :T]
            want = flash_next_writes(model, ids)
            for layers, rows in ((None, None), ([0, 2], [1])):
                s = CaptureSession(CaptureConfig(layers=layers, residual_norm=False))
                assert install(s, model) == "qwen4_exp"
                s.set_rows(rows)
                model(ids)
                mx.eval(s.pending_arrays())
                s.end_step()
                recs = {(r.kind, r.layer): np.array(r.value) for r in s.drain()}
                s.close()
                for l in layers or range(3):
                    got = recs[("resid_write_norm", l)]
                    assert got.shape == (len(rows or (0, 1)), T, 4) and got.dtype == np.float32
                    np.testing.assert_allclose(got, want[l][rows or slice(None)], rtol=1e-4, atol=1e-6,
                                               err_msg=f"defer={defer} T={T} layer {l} rows {rows}")
                    assert ("hc_stream_norm", l) in recs
                assert {k for k, _ in recs} == {"hc_stream_norm", "resid_write_norm"}
    assert (want > 0).all() and not np.allclose(want[0], want[1])


def test_a_conventional_decoder_records_what_each_layer_wrote_into_its_one_stream():
    """The generic adapter's resid_write_norm: a layer's output less the residual it read (layer 0 reads the
    embedding), one stream [B, T, 1], on the stacked path (a decode step) and the per-layer one (a prompt chunk), for
    selected rows and a layer subset. A session with no rows to record records nothing."""
    model = tiny_llama()
    batch = mx.array([[3, 17, 5, 42, 9] * 5, [7, 1, 8, 2, 6] * 5])
    for T in (1, 3, 24):                                        # 24 > BATCH_MAX_TOKENS: reduced layer by layer
        ids = batch[:, :T]
        h, want = model.model.embed_tokens(ids), []
        for layer in model.model.layers:
            out = layer(h, mask="causal" if T > 1 else None, cache=None)
            want.append(np.linalg.norm(np.array((out - h).astype(mx.float32)), axis=-1)[..., None])
            h = out
        for layers, rows in ((None, None), ([0, 2], [1])):
            s = CaptureSession(CaptureConfig(layers=layers))
            assert install(s, model) == "generic"
            s.set_rows(rows)
            model(ids)
            mx.eval(s.pending_arrays())
            s.end_step()
            recs = {(r.kind, r.layer): np.array(r.value) for r in s.drain()}
            s.close()
            for l in layers or range(3):
                got = recs[("resid_write_norm", l)]
                assert got.shape == (len(rows or (0, 1)), T, 1) and got.dtype == np.float32
                np.testing.assert_allclose(got, want[l][rows or slice(None)], rtol=1e-4, atol=1e-6,
                                           err_msg=f"T={T} layer {l} rows {rows}")
            assert {k for k, _ in recs} == {"resid_norm", "resid_write_norm"}
            assert {l for k, l in recs if k == "resid_write_norm"} == set(layers or range(3))
    s = CaptureSession(CaptureConfig())
    install(s, model)
    s.set_rows([])
    model(batch[:, :3])
    assert s.pending_arrays() == [] and s._stash == {}
    s.close()


def test_a_forward_stopped_part_way_leaves_nothing_of_its_streams_past_its_step():
    """The qwen4_exp adapter keeps the last layer's streams from one layer's hook to the next (session.carry): a forward
    that stops part way (a raise, a prefill split over the layers) leaves nothing of them once its step ends, and the
    next whole forward pairs each layer's input and output as before."""
    import gc
    import weakref
    from tests.helpers import FlashNextLike, flash_next_writes
    model = FlashNextLike(layers=3, hc=4)
    ids = mx.array([[3, 17, 5]])
    s = CaptureSession(CaptureConfig(residual_norm=False))
    install(s, model)
    s.set_rows(None)
    inner = model.model
    h, write, kept = mx.tile(inner.embed_tokens(ids), (1, 1, 4)), None, []
    for layer in inner.layers[:2]:                              # layers[:2] only: the last layer never runs
        r = layer(h, mask="causal", write=write, defer_write=True)
        kept += [weakref.ref(x) for x in r]
        h, write = r[0], r[1:]
    kept.append(weakref.ref(s.carry["streams"]))
    mx.eval(s.pending_arrays())
    s.end_step()
    s.drain()
    del h, write, r, layer
    gc.collect()
    assert s.carry == {} and not any(ref() is not None for ref in kept)
    model(ids)
    mx.eval(s.pending_arrays())
    s.end_step()
    recs = {(r.kind, r.layer): np.array(r.value) for r in s.drain()}
    s.close()
    want = flash_next_writes(model, ids)
    for l in range(3):
        np.testing.assert_allclose(recs[("resid_write_norm", l)], want[l], rtol=1e-4, atol=1e-6, err_msg=f"layer {l}")


def _kept_qk(monkeypatch):
    """The queries and keys each ProjectedAttention call computed, by layer object: the reference reads the model's
    own (a wrapper on the class, so the capture's own wrap sits around it)."""
    from tests.helpers import ProjectedAttention
    kept, orig = {}, ProjectedAttention._prepare_projected_qkv

    def keep(self, *a, **k):
        out = orig(self, *a, **k)
        K = out[1] if hasattr(out[1], "shape") else mx.dequantize(*out[1], group_size=a[3].group_size, bits=a[3].bits)
        kept[id(self)] = (np.array(out[0].astype(mx.float32), np.float64), np.array(K.astype(mx.float32), np.float64))
        return out
    monkeypatch.setattr(ProjectedAttention, "_prepare_projected_qkv", keep)
    return kept


def _attn_reference(q, K, scale, R, keep=None):
    """Row-wise float64 softmax of the call's last R rows (q [1, H, T, D], K [1, Hk, S, D]): (head-mean weights [R, S],
    the heads' mean entropy [R])."""
    H, T, S = q.shape[1], q.shape[2], K.shape[2]
    s = np.einsum("hrd,hsd->hrs", q[0, :, T - R:], np.repeat(K[0], H // K.shape[1], axis=0)) * scale
    ok = np.arange(S)[None] <= (S - R + np.arange(R))[:, None]
    if keep is not None:
        ok = ok & keep
    s = np.where(ok, s, -np.inf)
    P = np.exp(s - s.max(-1, keepdims=True))
    P /= P.sum(-1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        ent = -np.where(P > 0, P * np.log(P), 0).sum(-1).mean(0)
    return P.mean(0), ent


@pytest.mark.parametrize("how", ["stacked", "layer_by_layer", "quantized"])
def test_attention_records_are_the_softmax_of_the_models_own_queries_and_keys(monkeypatch, how):
    """A step that reads its logits records each attention layer's head-mean softmax (its top ``attn`` sources, the
    heads' mean entropy) and the layers' mean row's top 40 with its entropy, as llama-server and ds4 do, for every row
    of a short step (a decode, an MTP verify window); a long one's (a prompt chunk, whose rows choose no reply token)
    are -1 / NaN, none scored. The weights are a float64 softmax's from the q the model computed and the keys its cache holds; sources are
    positions; GQA's KV heads serve their query heads. The same whether the layers' scores go through one softmax
    (a short context's) or each layer's is reduced first (a long one's, ATTN_STACK_MAX), and from a quantized cache
    (its keys dequantized: the reference's too)."""
    import metalscope.capture as C
    from mlx_lm.models.cache import QuantizedKVCache, make_prompt_cache
    from metalscope.capture import ATTN_ALL
    from tests.helpers import projected_llama
    if how == "layer_by_layer":
        monkeypatch.setattr(C, "ATTN_STACK_MAX", 0)
    kept = _kept_qk(monkeypatch)
    model = projected_llama(**(dict(heads=2, kv_heads=1) if how == "quantized" else {}))
    attns = [layer.self_attn for layer in model.model.layers]
    session = CaptureSession(CaptureConfig(logits_topk=5, attn=6))
    install(session, model)
    assert session.attn_layers == [0, 1, 2]
    session.set_rows([0])
    cache = make_prompt_cache(model) if how != "quantized" else [QuantizedKVCache(group_size=32, bits=8) for _ in attns]
    rng = np.random.default_rng(1)
    S = 0
    for T in (20, 1, 3, 1):                                     # a prompt chunk, a decode, a 3-row window, a decode
        model(mx.array([rng.integers(0, 100, T).tolist()]), cache=cache)
        S += T
        mx.eval(session.pending_arrays())
        session.end_step()
        recs = {(r.kind, r.layer): r.value for r in session.drain()}
        if T > 16:
            assert recs[("attn_src", 0)].shape == (1, T, 6) and (recs[("attn_src", 0)] == -1).all()
            assert np.isnan(recs[("attn_all_ent", -1)]).all() and np.isnan(recs[("attn_w", 2)]).all()
            continue
        R = T
        Ws = []
        for l, a in enumerate(attns):
            q, K = kept[id(a)]
            assert K.shape[2] == S
            W, ent = _attn_reference(q, K, a.scale, R)
            Ws.append(W)
            src, w = recs[("attn_src", l)][0], recs[("attn_w", l)][0]       # [T, A]
            assert src.shape == (T, 6) and (src[:T - R] == -1).all() and np.isnan(recs[("attn_ent", l)][0, :T - R]).all()
            for r in range(R):
                t = T - R + r
                assert (src[t] <= S - R + r).all(), "no source past the row"
                np.testing.assert_array_equal(src[t], np.argsort(-W[r], kind="stable")[:6])
                np.testing.assert_allclose(w[t], W[r][src[t]], atol=1e-6)
                np.testing.assert_allclose(recs[("attn_ent", l)][0, t], ent[r], atol=1e-5)
        M = np.mean(Ws, axis=0)
        src_all, w_all = recs[("attn_all_src", -1)][0], recs[("attn_all_w", -1)][0]
        assert src_all.shape == (T, ATTN_ALL)
        for r in range(R):
            t, n = T - R + r, min(ATTN_ALL, S - R + r + 1)              # a row attends its keys up to itself
            np.testing.assert_array_equal(np.sort(src_all[t, :n]), np.sort(np.argsort(-M[r])[:n]))
            np.testing.assert_allclose(w_all[t, :n], M[r][src_all[t, :n]], atol=1e-6)
            assert (src_all[t, n:] == -1).all() and (w_all[t, n:] == 0).all()
            with np.errstate(divide="ignore", invalid="ignore"):
                h = -np.where(M[r] > 0, M[r] * np.log(M[r]), 0).sum()
            np.testing.assert_allclose(recs[("attn_all_ent", -1)][0, t], h, atol=1e-5)
    session.close()
    assert not any("_prepare_projected_qkv" in a.__dict__ for a in attns), "closing puts the methods back"


@pytest.mark.parametrize("how", ["stacked", "layer_by_layer", "quantized"])
def test_attention_keeps_to_the_keys_a_selection_lets_a_row_attend(monkeypatch, how):
    """``select`` (Flash Next's QSA) narrows the keys beyond the causal ones, as a mask or as each row's positions
    (only those keys read; a filler it marks out, or a later key, is not attended): a key it drops gets no weight and
    is never a source; the rest are the softmax over the kept keys; the layers' mean row is over all positions, also
    when one layer gives positions and another a mask. From a quantized cache a row's keys are gathered packed, then
    dequantized: the same as the dequantized keys'."""
    import metalscope.capture as C
    from mlx_lm.models.cache import QuantizedKVCache, make_prompt_cache
    from metalscope.adapters import generic
    from tests.helpers import projected_llama
    if how == "layer_by_layer":
        monkeypatch.setattr(C, "ATTN_STACK_MAX", 0)
    kept = _kept_qk(monkeypatch)
    model = projected_llama(layers=2, **(dict(heads=2, kv_heads=1) if how == "quantized" else {}))
    attns = [l.self_attn for l in model.model.layers]
    seen = []
    odd = lambda S: (np.arange(S) % 2 == 1) | (np.arange(S) == 0)          # position 0 and the odd ones

    def select(*a):                 # at the call: what builds the keys at the step's end
        return lambda: keys_of(*a)

    def keys_of(module, x, cache, position_ids, R, S):
        i = next(j for j, m in enumerate(attns) if m is module)
        seen.append((i, x.shape[1], R, S))
        if R == 1 and i == 1:
            return mx.array(np.broadcast_to(odd(S), (R, S)))
        if R == 1:
            return mx.array(np.nonzero(odd(S))[0][None], dtype=mx.int32), None
        order = np.concatenate([np.nonzero(odd(S))[0], np.nonzero(~odd(S))[0]])[::-1].copy()   # every key, kept ones marked
        return mx.array(np.broadcast_to(order, (R, S)), dtype=mx.int32), mx.array(np.broadcast_to(odd(S)[order], (R, S)))
    session = CaptureSession(CaptureConfig(logits_topk=5, attn=4))
    errors = []
    session.on_error = errors.append
    generic.install_attention(session, model.model, select)
    session.hook(model, generic.output_hook(session, 100))
    session.set_rows([0])
    cache = make_prompt_cache(model) if how != "quantized" else [QuantizedKVCache(group_size=32, bits=8) for _ in attns]
    for ids, R in (([5, 6, 7, 8, 9, 10, 11], 7), ([12], 1)):          # a window's rows, then a decode row
        model(mx.array([ids]), cache=cache)
        mx.eval(session.pending_arrays())
        session.end_step()
        recs = {(r.kind, r.layer): r.value for r in session.drain()}
        assert not errors, errors
        S = cache[0].offset
        Ws = []
        for i, a in enumerate(attns):
            q, K = kept[id(a)]
            W, ent = _attn_reference(q, K, a.scale, R, keep=odd(S)[None])
            Ws.append(W)
            src, w = recs[("attn_src", i)][0], recs[("attn_w", i)][0]
            for r in range(R):
                t = S - R + r
                got = src[r][src[r] >= 0]
                assert len(got) == min(1 + (t + 1) // 2, 4) and odd(S)[got].all() and (got <= t).all()
                assert sorted(got.tolist()) == sorted(np.argsort(-W[r])[:len(got)].tolist())
                np.testing.assert_allclose(w[r][:len(got)], W[r][got], atol=1e-6)
                np.testing.assert_allclose(recs[("attn_ent", i)][0, r], ent[r], atol=1e-5)
        M = np.mean(Ws, axis=0)
        for r in range(R):
            sa, wa = recs[("attn_all_src", -1)][0, r], recs[("attn_all_w", -1)][0, r]
            ok = sa >= 0
            assert ok.sum() == (M[r] > 0).sum() and odd(S)[sa[ok]].all()
            np.testing.assert_allclose(wa[ok], M[r][sa[ok]], atol=1e-6)
            m = M[r][M[r] > 0]
            np.testing.assert_allclose(recs[("attn_all_ent", -1)][0, r], -(m * np.log(m)).sum(), atol=1e-5)
    assert seen == [(0, 7, 7, 7), (1, 7, 7, 7), (0, 1, 1, 8), (1, 1, 1, 8)] and not errors
    session.close()


def test_attention_is_recorded_only_where_a_step_reads_its_logits_and_rows_it_cannot_read_are_empty():
    """No records for a step whose logits are not read (oMLX's prompt chunks skip the LM head) or with ``attn`` 0; a
    step of several requests' rows (no cache offset to read keys by) still gets them, empty, so the rows of every
    trace stay aligned."""
    from mlx_lm.models.cache import make_prompt_cache
    from tests.helpers import projected_llama
    model = projected_llama()
    session = CaptureSession(CaptureConfig(logits_topk=5, attn=4))
    install(session, model)
    session.set_rows([0])
    cache = make_prompt_cache(model)
    model.model(mx.array([[1, 2, 3, 4]]), cache=cache)          # hidden states only: no logits read
    mx.eval(session.pending_arrays())
    session.end_step()
    assert not [r for r in session.drain() if r.kind.startswith("attn")]
    session.config = CaptureConfig(logits_topk=5, attn=0)
    model(mx.array([[5]]), cache=cache)
    mx.eval(session.pending_arrays())
    session.end_step()
    assert not [r for r in session.drain() if r.kind.startswith("attn")]
    session.config = CaptureConfig(logits_topk=5, attn=4)
    session.set_rows(None)
    model(mx.array([[1, 2], [3, 4]]))                          # two rows, no cache
    mx.eval(session.pending_arrays())
    session.end_step()
    recs = {(r.kind, r.layer): r.value for r in session.drain()}
    assert recs[("attn_src", 1)].shape == (2, 2, 4) and (recs[("attn_src", 1)] == -1).all()
    assert np.isnan(recs[("attn_w", 1)]).all() and np.isnan(recs[("attn_ent", 2)]).all()
    assert recs[("attn_all_src", -1)].shape == (2, 2, 40) and np.isnan(recs[("attn_all_ent", -1)]).all()
    session.close()


def test_attention_hooks_are_on_only_while_attention_is_recorded():
    """With ``attn`` 0 nothing of the attention capture is on the model (no query-keeping attribute, no post-hook): it
    goes on when the config records attention and the session syncs (ModelTracer.use_attn), once however often it
    syncs, and off again with it or at close."""
    from mlx_lm.models.cache import make_prompt_cache
    from tests.helpers import projected_llama
    model = projected_llama()
    attns = [layer.self_attn for layer in model.model.layers]
    off = lambda: not any(is_hooked(a) or "_prepare_projected_qkv" in a.__dict__ for a in attns)  # noqa: E731
    session = CaptureSession(CaptureConfig(logits_topk=5, attn=0))
    install(session, model)
    assert session.attn_layers == [0, 1, 2] and off()
    session.config = CaptureConfig(logits_topk=5, attn=4)
    session.sync_attn()
    session.sync_attn()
    assert all(len(a.__dict__["_metalscope_hooks"]) == 1 and "_prepare_projected_qkv" in a.__dict__ for a in attns)
    session.set_rows([0])
    model(mx.array([[1, 2, 3]]), cache=make_prompt_cache(model))
    mx.eval(session.pending_arrays())
    session.end_step()
    assert any(r.kind == "attn_src" for r in session.drain())
    session.config = CaptureConfig(logits_topk=5, attn=0)
    session.sync_attn()
    assert off()
    session.config = CaptureConfig(logits_topk=5, attn=4)
    session.sync_attn()
    assert not off()
    session.close()
    assert off()


@pytest.mark.parametrize("form", ["named_tuple", "shaped_proxy"])
def test_keys_the_capture_cannot_read_give_no_attention_quietly(form):
    """TurboQuant's caches hand attention a named tuple of codec state (mlx-vlm's kv_sequence_length tells it from a
    quantized cache's plain (packed, scales, biases)), or, served by oMLX, mlx-vlm's _QuantizedStateProxy, which has a
    shape but is no array: its keys are not read, and the step's rows are recorded empty without a failure (which
    would mark every traced step partial)."""
    from typing import NamedTuple
    from mlx_lm.models.cache import QuantizedKVCache
    from tests.helpers import projected_llama

    class Codes(NamedTuple):
        packed: mx.array
        scales: mx.array
        biases: mx.array

    class Proxy(tuple):     # the cache's state as the model reads it, with the shape a test of hasattr would take
        @property
        def shape(self):
            return (*self[0].shape[:-1], self[0].shape[-1] * 4)

    class CodecCache(QuantizedKVCache):
        def update_and_fetch(self, keys, values):
            k, v = super().update_and_fetch(keys, values)
            return (Codes(*k) if form == "named_tuple" else Proxy(k)), v
    model = projected_llama(heads=2, kv_heads=1)
    session = CaptureSession(CaptureConfig(logits_topk=5, attn=4))
    errors = []
    session.on_error = errors.append
    install(session, model)
    session.set_rows([0])
    cache = [CodecCache(group_size=32, bits=8) for _ in model.model.layers]
    for ids in ([1, 2, 3, 4], [5]):
        model(mx.array([ids]), cache=cache)
        mx.eval(session.pending_arrays())
        session.end_step()
        recs = {(r.kind, r.layer): r.value for r in session.drain()}
        assert not errors, errors
        assert recs[("attn_src", 0)].shape == (1, len(ids), 4) and (recs[("attn_src", 0)] == -1).all()
        assert np.isnan(recs[("attn_all_ent", -1)]).all()
    session.close()


def test_key_scores_are_float32_sums_of_the_keys_as_held():
    """The dense path's scores (adapters.generic._key_scores) read the keys as the cache holds them (a slice of its
    buffer, bf16, fp16 or float32) with no float32 copy of them, each a float32 sum: within float32 rounding of a
    float64 product, also where MLX's float32 matmul is not (general float32 inputs)."""
    from metalscope.adapters.generic import _key_scores
    mx.random.seed(3)
    for Hk, GR, D, S, dtype, start in ((2, 4, 8, 37, mx.bfloat16, 0), (2, 64, 40, 300, mx.float16, 5),
                                       (4, 6, 256, 2000, mx.bfloat16, 0), (2, 12, 64, 500, mx.float32, 3)):
        buf = (mx.random.normal((1, Hk, S + 9, D)) * 0.4).astype(dtype)
        K = buf[..., start:start + S, :]
        q = (mx.random.normal((Hk, GR, D)) * 0.4).astype(dtype)
        want = np.einsum("hjd,hsd->hjs", np.array(q.astype(mx.float32), np.float64),
                         np.array(K[0].astype(mx.float32), np.float64))
        got = _key_scores(q, K)
        assert got.dtype == mx.float32 and got.shape == (Hk, GR, S)
        np.testing.assert_allclose(np.array(got), want, atol=4e-6 * max(1.0, np.abs(want).max()), err_msg=f"D {D}")


def test_a_forward_that_raises_leaves_none_of_its_attention_pinned_past_the_next_rows(monkeypatch):
    """The attention closures (and the queries kept for them) hold slices of the whole cache's keys until the step's
    end: a forward that raised never reaches it, so the next set_rows (the scheduler's clear_rows) lets them go."""
    from mlx_lm.models.cache import make_prompt_cache
    from tests.helpers import projected_llama
    model = projected_llama()
    session = CaptureSession(CaptureConfig(logits_topk=5, attn=4))
    install(session, model)
    session.set_rows([0])
    def boom(*a):
        raise RuntimeError("out of memory")
    monkeypatch.setattr(type(model.model.layers[-1].mlp), "__call__", boom)     # after the last attention ran
    with pytest.raises(RuntimeError):
        model(mx.array([[1, 2, 3]]), cache=make_prompt_cache(model))
    monkeypatch.undo()
    assert session._attn, "the forward kept its attention for a step's end it never reached"
    session.set_rows([])
    assert not session._attn and not [k for k in session.carry if isinstance(k, tuple) and k[0] == "attn_q"]
    session.close()


def test_an_attention_reduction_that_cannot_be_built_leaves_its_rows_empty_and_says_so(monkeypatch):
    """A step's attention reduction that raises while it is built (not only a layer's scores) is a hook failure: the
    step still gets its six records, -1 / NaN over its rows, so every trace's rows stay aligned."""
    import metalscope.capture as C
    from mlx_lm.models.cache import make_prompt_cache
    from tests.helpers import projected_llama
    model = projected_llama()
    session = CaptureSession(CaptureConfig(logits_topk=5, attn=4))
    errors = []
    session.on_error = errors.append
    install(session, model)
    session.set_rows([0])

    def broken(*a):
        raise ValueError("cannot reduce")
    monkeypatch.setattr(C, "_softmax_stats", broken)
    model(mx.array([[1, 2, 3]]), cache=make_prompt_cache(model))
    mx.eval(session.pending_arrays())
    session.end_step()
    recs = {(r.kind, r.layer): np.array(r.value) for r in session.drain()}
    assert [str(e) for e in errors] == ["cannot reduce"]
    assert recs[("attn_src", 2)].shape == (1, 3, 4) and (recs[("attn_src", 2)] == -1).all()
    assert np.isnan(recs[("attn_w", 0)]).all() and np.isnan(recs[("attn_ent", 1)]).all()
    assert recs[("attn_all_src", -1)].shape == (1, 3, 40) and np.isnan(recs[("attn_all_ent", -1)]).all()
    session.close()


@pytest.mark.parametrize("dtype", ["bfloat16", "float16"])
def test_a_quantized_caches_keys_are_scored_packed_as_their_dequantized_copy_is(dtype):
    """A call that reads every key of a quantized cache reads them packed (adapters.generic.Packed: no dequantized
    copy of the whole cache, 205 MB a layer at 100k keys): its scores equal, bit for bit, those of the keys
    mx.dequantize gives, at 4 and 8 bits and group sizes 32 to 128, from a cache's view of a longer buffer. Values
    that span two words (6 bits) are dequantized first, as before."""
    from metalscope.adapters.generic import Packed, _key_reader, _key_scores
    for bits in (4, 6, 8):
        for gs, D in ((32, 64), (64, 256), (128, 128)):
            mx.random.seed(bits + gs)
            K = (mx.random.normal((1, 2, 300, D)) * 3).astype(getattr(mx, dtype))
            view = tuple(x[..., :257, :] for x in mx.quantize(K, group_size=gs, bits=bits))
            S, read = _key_reader(view, type("Cache", (), dict(group_size=gs, bits=bits))())
            assert S == 257 and isinstance(read(), Packed) == (bits != 6) and read().shape == (1, 2, 257, D)
            q = mx.random.normal((2, 3, D)).astype(getattr(mx, dtype))
            want = _key_scores(q, mx.dequantize(*view, group_size=gs, bits=bits))
            np.testing.assert_array_equal(np.array(_key_scores(q, read())), np.array(want), err_msg=f"{bits} {gs}")
