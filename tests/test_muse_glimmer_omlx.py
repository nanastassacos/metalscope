"""Muse Glimmer's adapter (adapters/muse_glimmer.py) on oMLX's own model code (mlx-vlm's muse_glimmer as oMLX 0.8.7
vendors it, omlx/patches/mlx_vlm_muse_glimmer_compat): a tiny random model in bf16 with six window layers (a window of
8) and two full ones, its head's scale and soft-cap, the caches oMLX makes for it (a RotatingKVCache per window layer).
Skipped unless omlx is importable (oMLX's code and its MLX build ship only inside the app, so the dev venv skips this
file: run it under the app's Python):

    PYTHONPATH=<main checkout>/.venv/lib/python3.11/site-packages scripts/omlx-python -m pytest -q \
        tests/test_muse_glimmer_omlx.py
"""

import gc
import weakref

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from mlx.utils import tree_map

pytest.importorskip("omlx.patches.mlx_vlm_muse_glimmer_compat")

from omlx.patches.mlx_vlm_muse_glimmer_compat import apply_mlx_vlm_muse_glimmer_compat_patch  # noqa: E402

apply_mlx_vlm_muse_glimmer_compat_patch()                       # as oMLX loads it: the vendored module, not mlx-vlm's

from mlx_vlm.models.cache import KVCache, RotatingKVCache  # noqa: E402
from mlx_vlm.models.muse_glimmer import language as lang  # noqa: E402
from mlx_vlm.models.muse_glimmer.config import ModelConfig, TextConfig, VisionConfig  # noqa: E402

from metalscope import adapters  # noqa: E402
from metalscope.adapters import generic  # noqa: E402
from metalscope.adapters import muse_glimmer as mg  # noqa: E402
from metalscope.capture import CaptureSession  # noqa: E402
from metalscope.config import CaptureConfig  # noqa: E402
from metalscope.hooks import add_hook  # noqa: E402

H, HEADS, KV, D, L, WIN = 64, 4, 2, 32, 8, 8
FULL, WINDOW = [3, 7], [0, 1, 2, 4, 5, 6]
A = 32                                                          # more sources than any row's keys: every one kept
SDPA = mg._sdpa(lang)          # the module's function every attention call goes through, by oMLX version
PROMPT = mx.array([[(7 * i + 3) % 60 for i in range(20)]])     # past the window, past 16 rows: a traced prefill
STEP1, STEP2 = mx.array([[5]]), mx.array([[9]])                 # steps on the ring (its slots past the window reused)
CHUNK = mx.array([[4, 2, 7, 11, 1]])                            # a short chunk after them: the ring put in order


def tiny(quantized=False):
    cfg = TextConfig(hidden_size=H, intermediate_size=128, num_hidden_layers=L, num_attention_heads=HEADS,
                     num_key_value_heads=KV, head_dim=D, vocab_size=64, sliding_window=WIN)
    mx.random.seed(0)
    lm = lang.LanguageModel(cfg)
    noisy = lambda p: p + 0.3 * mx.random.normal(p.shape)      # noqa: E731
    lm.update(tree_map(noisy, lm.parameters()))
    lm.update(tree_map(lambda p: p.astype(mx.bfloat16), lm.parameters()))
    if quantized:                                               # as the checkpoint: affine 4-bit, groups of 64
        nn.quantize(lm, group_size=64, bits=4, class_predicate=lambda _p, m: isinstance(m, nn.Linear))
    mx.eval(lm.parameters())
    lm.eval()
    return lm


@pytest.fixture(scope="module")
def lm():
    return tiny()


def test_the_model_is_omlxs_and_its_layers_as_the_checkpoints(lm):
    assert "omlx/patches/mlx_vlm_muse_glimmer_compat" in lang.__file__
    assert [i for i, layer in enumerate(lm.model.layers) if not layer.is_sliding] == FULL
    assert [type(c) for c in lm.make_cache()] == [KVCache if i in FULL else RotatingKVCache for i in range(L)]
    assert adapters.find_adapter(lm) is mg


def run(lm, ids, cache=None, rows=None, prompt_len=0, **cfg):
    """One traced forward: its records, each layer call's (input, output) and the logits."""
    session = CaptureSession(CaptureConfig(**cfg))
    assert adapters.install(session, lm) == "muse_glimmer"
    if rows is not None:
        session.set_rows(rows, prompt_len=prompt_len)
    calls = {}
    removers = [add_hook(layer, lambda _m, a, _k, out, i=i: calls.__setitem__(i, (a[0], out)))
                for i, layer in enumerate(lm.model.layers)]
    try:
        logits = lm(ids, cache=cache).logits
        mx.eval(logits, session.pending_arrays())
        session.end_step()
    finally:
        for r in removers:
            r()
    recs = {(r.kind, r.layer): np.array(r.value) for r in session.drain()}
    session.close()
    return recs, calls, logits, session


def f32(x):
    return np.array(x.astype(mx.float32))


@pytest.mark.parametrize("ids", [PROMPT, CHUNK], ids=["prompt-chunk", "step"])
def test_capture_equals_the_model_read_directly(lm, ids):
    """Each layer's residual and what it added (its output less its input: layer 0's, the normed embedding) against
    the layer's own; the last layer's lens is the model's output to the bit, through the head's scale and soft-cap
    (the head without them is not)."""
    recs, calls, logits, session = run(lm, ids, logits_topk=5, logit_lens_topk=5)
    assert session.n_layers == L and session.routing is None
    for i, (x, out) in calls.items():
        np.testing.assert_allclose(recs[("resid_norm", i)], np.linalg.norm(f32(out), axis=-1), rtol=1e-5)
        added = np.linalg.norm(f32(out - x), axis=-1)            # the difference in the model's bf16, as recorded
        np.testing.assert_allclose(recs[("resid_write_norm", i)][..., 0], added, rtol=1e-5)
    np.testing.assert_array_equal(recs[("lens_ids", L - 1)], recs[("logit_ids", -1)])
    np.testing.assert_array_equal(recs[("lens_logp", L - 1)], recs[("logit_logp", -1)])
    z = np.array(generic.readout(lm)(calls[L - 1][1]).astype(mx.float32))
    plain = z - np.log(np.exp(z - z.max(-1, keepdims=True)).sum(-1, keepdims=True)) - z.max(-1, keepdims=True)
    assert not np.allclose(np.sort(plain, -1)[..., ::-1][..., :5], recs[("logit_logp", -1)], atol=1e-2)


def test_traced_equals_untraced(lm):
    """With everything recorded (attention and its heads, the lens, the logits) the logits are the untraced ones to
    the bit: a prompt past the window, two steps on the ring, a chunk after them."""
    plain_cache, cache = lm.make_cache(), lm.make_cache()
    seq = (PROMPT, STEP1, STEP2, CHUNK)
    want = [lm(ids, cache=plain_cache).logits for ids in seq]
    got = [run(lm, ids, cache=cache, rows=[0], prompt_len=20 if ids is PROMPT else 0, attn=A, attn_heads=True,
               logits_topk=5, logit_lens_topk=5)[2] for ids in seq]
    for a, b in zip(got, want):
        np.testing.assert_array_equal(f32(a), f32(b))


def reference_calls(lm, seq):
    """Each forward's each layer's (queries [1, H, R, D], keys by position [1, Hk, S, D]) as the attention reads them,
    from the same tokens on a cache that keeps every key at every layer (no ring), untraced."""
    calls, real = [], getattr(lang, SDPA)

    def keep(queries, keys, *a, **k):
        calls[-1].append((queries, keys))
        return real(queries, keys, *a, **k)
    setattr(lang, SDPA, keep)
    try:
        cache = [KVCache() for _ in range(L)]
        for ids in seq:
            calls.append([])
            mx.eval(lm(ids, cache=cache).logits)
    finally:
        setattr(lang, SDPA, real)
    return calls


def reference_attention(q, keys, window, scale):
    """Each head's softmax over the keys a row attends (causal; a window layer's last ``window`` positions), numpy:
    [heads, R, S]."""
    q, k = f32(q)[0], f32(keys)[0]
    Hq, R, _ = q.shape
    S = k.shape[1]
    k = np.repeat(k, Hq // k.shape[0], axis=0)
    z = np.einsum("hrd,hsd->hrs", q, k) * scale
    row = np.arange(S - R, S)[:, None]
    ok = np.arange(S)[None] <= row
    if window:
        ok &= np.arange(S)[None] > row - window
    z = np.where(ok[None], z, -np.inf)
    p = np.exp(z - z.max(-1, keepdims=True))
    return p / p.sum(-1, keepdims=True)


SHORT = mx.array([[3, 1, 4, 1, 5]])                              # a prompt inside the window
STEPS = [mx.array([[t]]) for t in (9, 2, 6, 5, 3, 5)]           # decodes from 6 keys to 11: the ring fills, then wraps


@pytest.mark.parametrize("quantized,seq", [(False, "past-window"), (True, "past-window"), (False, "decode-wraps")],
                         ids=["bf16", "quantized-prefill-path", "decode-fills-and-wraps-the-ring"])
def test_attention_weights_are_the_engines(quantized, seq, monkeypatch):
    """A prompt's rows (a traced prefill, in windows), two steps on the ring and a short chunk after; or a prompt inside
    the window and decodes one at a time before the ring is full, filling it and wrapping it: at every layer,
    each source's weight is the head mean of the softmax over the keys the layer lets the row read (a window layer's
    last 8 positions, as positions; a full layer's every earlier key), each head's weight too, a row's weights sum to
    1; the layers' mean row is the two full layers' alone. Quantized: the prompt through oMLX's own prefill path for
    quantized projections (its mirror of the attention, here from 2 rows on)."""
    model = tiny(quantized)
    if quantized:
        from omlx.patches import qwen35_q4_mlp as q4
        routed = []
        real_qmm = q4._linear_qmm
        monkeypatch.setattr(q4, "_linear_qmm", lambda *a: routed.append(1) or real_qmm(*a))
        monkeypatch.setattr(lang.Attention, "__call__",
                            q4._make_patched_muse_attention(lang.Attention.__call__, q4._QMM_VARIANT, 2, 1 << 30))
    seq = (PROMPT, STEP1, STEP2, CHUNK) if seq == "past-window" else (SHORT, *STEPS)
    want = reference_calls(model, seq)
    cache = model.make_cache()
    for n, ids in enumerate(seq):
        recs = run(model, ids, cache=cache, rows=[0], prompt_len=ids.shape[1] if n == 0 else 0, attn=A,
                   attn_heads="prompt", logits_topk=5)[0]
        if quantized and n == 0 and not routed:
            pytest.skip("oMLX's quantized prefill path does not take this host or these shapes")
        assert sorted(l for kind, l in recs if kind == "attn_src") == list(range(L))
        P = {}
        for i in range(L):
            q, keys = want[n][i]
            P[i] = reference_attention(q, keys, WIN if i in WINDOW else None, model.model.layers[i].self_attn.scale)
            src, w, hw = recs[("attn_src", i)][0], recs[("attn_w", i)][0], recs[("attn_hw", i)][0]
            S = keys.shape[2]
            for r in range(ids.shape[1]):
                p, live = S - ids.shape[1] + r, src[r] >= 0
                assert live.sum() == (min(WIN, p + 1) if i in WINDOW else p + 1), (n, i, r)
                assert src[r][live].max() <= p and src[r][live].min() > (p - WIN if i in WINDOW else -1)
                np.testing.assert_allclose(w[r][live], P[i][:, r].mean(0)[src[r][live]], atol=2e-3,
                                           err_msg=f"{n} {i} {r}")
                np.testing.assert_allclose(hw[r][:, live], P[i][:, r][:, src[r][live]], atol=2e-3)
                np.testing.assert_allclose(w[r][live].sum(), 1, atol=2e-3)
        M = np.mean([P[i].mean(0) for i in FULL], axis=0)               # [R, S]
        asrc, aw = recs[("attn_all_src", -1)][0], recs[("attn_all_w", -1)][0]
        for r in range(ids.shape[1]):
            live = asrc[r] >= 0
            np.testing.assert_allclose(aw[r][live], M[r][asrc[r][live]], atol=2e-3)
            np.testing.assert_allclose(aw[r][live].sum(), 1, atol=2e-3)


@pytest.mark.parametrize("seq", ["past-window", "decode-fills-and-wraps-the-ring"])
def test_attention_scored_at_key_width_records_what_the_keys_own_width_does(lm, monkeypatch, seq):
    """A prompt's rows (a traced prefill, in windows), two steps on the ring and a short chunk after; or a prompt inside
    the window and decodes filling the ring and wrapping it: the full layers' scores laid out key_width wide
    (KEY_BUCKET 4,096; 8, the width changing during the run), the window layers' at the ring's window while it fills
    (its slots past that), and every attention record (the mixed records) bit-equal to the keys' and slots' own
    width's (KEY_BUCKET 1)."""
    import metalscope.capture as C
    widths, scores, window = [], generic._scores, mg._window_scores

    def spy(*a):
        out = scores(*a)
        widths.append((out[0].shape[-1], C.key_width(out[2])))
        return out

    def spy_window(q, keys, *a):
        out = window(q, keys, *a)
        L = keys.shape[2]
        widths.append((out[0].shape[-1], L if C.KEY_BUCKET == 1 else max(L, WIN)))
        return out
    monkeypatch.setattr(generic, "_scores", spy)
    monkeypatch.setattr(mg, "_window_scores", spy_window)
    seq = (PROMPT, STEP1, STEP2, CHUNK) if seq == "past-window" else (SHORT, *STEPS)

    def records(bucket):
        monkeypatch.setattr(C, "KEY_BUCKET", bucket)
        widths.clear()
        cache = lm.make_cache()
        out = [{k: v for k, v in run(lm, ids, cache=cache, rows=[0], prompt_len=ids.shape[1] if n == 0 else 0, attn=A,
                                    attn_heads="prompt", logits_topk=5)[0].items() if k[0].startswith("attn")}
               for n, ids in enumerate(seq)]
        assert widths and all(got == want for got, want in widths), widths
        return out
    exact = records(1)
    for bucket in (8, 4096):
        for step, (want, got) in enumerate(zip(exact, records(bucket))):
            assert want.keys() == got.keys()
            for key in want:
                np.testing.assert_array_equal(got[key], want[key], err_msg=f"KEY_BUCKET {bucket}, step {step}, {key}")


def test_attention_off_leaves_the_language_modules_attention_as_it_was(lm):
    """The queries are read where each layer calls the language module's attention, only while attention is
    recorded: off, or once the session closes, the module's own function is back."""
    real = getattr(lang, SDPA)
    session = CaptureSession(CaptureConfig(logits_topk=5))
    adapters.install(session, lm)
    assert getattr(lang, SDPA) is real
    session.config.attn = 8
    session.sync_attn()
    assert getattr(lang, SDPA) is not real
    session.close()
    assert getattr(lang, SDPA) is real


def attn_session(model, errors=None):
    session = CaptureSession(CaptureConfig(attn=A, logits_topk=5))
    session.on_error = (errors if errors is not None else []).append
    assert adapters.install(session, model) == "muse_glimmer"
    return session


@pytest.mark.parametrize("first", [0, 1], ids=["oldest-closed-first", "newest-closed-first"])
def test_two_sessions_closed_in_either_order_leave_the_modules_function_and_hold_neither(first):
    """Two models' sessions wrap the one language module's function in turn; closed in either order, the module's own
    function is back, and the first session (whose readout holds its whole model) is let go as soon as it closes, while
    the other still records."""
    real = getattr(lang, SDPA)
    a, b = tiny(), tiny()
    sessions = [attn_session(a), attn_session(b)]
    assert getattr(lang, SDPA) is not real
    gone = weakref.ref(sessions[0])
    sessions[first].close()
    if first == 0:
        sessions[0] = None
        gc.collect()
        assert gone() is None
    sessions[1 - first].close()
    assert getattr(lang, SDPA) is real
    sessions.clear()
    gc.collect()
    assert gone() is None


def test_another_models_call_between_a_layers_attention_and_its_hook_is_not_recorded_as_its(monkeypatch):
    """oMLX may run another model of this module on another thread between a layer handing its queries to the module's
    attention and its hook reading them: the hook takes only its own call's (its cache), else says it failed (the trace
    then says so) and the step's attention rows are left empty, as a failing hook leaves them; the other model's
    session takes its own call's."""
    a, b = tiny(), tiny()
    real, nested, errs_a, errs_b = getattr(lang, SDPA), [], [], []

    def between(queries, keys, *x, cache=None, **k):          # beneath both wrappers: b's layer 3 runs a's layer 3
        out = real(queries, keys, *x, cache=cache, **k)
        if cache is cache_b[3] and not nested:
            nested.append(1)
            a.model.layers[3].self_attn(mx.zeros((1, 1, H), mx.bfloat16), None, cache_a[3])
        return out
    monkeypatch.setattr(lang, SDPA, between)
    sa, sb = attn_session(a, errs_a), attn_session(b, errs_b)
    cache_a, cache_b = a.make_cache(), b.make_cache()
    for s in (sa, sb):
        s.set_rows([0])
    mx.eval(b(CHUNK, cache=cache_b).logits, sb.pending_arrays())
    assert nested and sorted(sa._attn) == [3]                     # a: its own call at layer 3 only
    sb.end_step()
    recs_b = {(r.kind, r.layer): np.array(r.value) for r in sb.drain()}
    assert len(errs_b) == 1 and "no queries kept" in str(errs_b[0]) and not errs_a
    assert all((recs_b[("attn_src", i)] < 0).all() for i in range(L))
    sa.close()
    sb.close()
    assert getattr(lang, SDPA) is between


def test_a_replaced_module_function_is_a_hook_failure_not_silent_empty_rows(lm, monkeypatch):
    """Something replacing the module's function after the session wrapped it (oMLX's TurboQuant swaps any mlx-vlm
    module's for its own): every layer's hook says it failed, so the trace is marked; closing leaves that function."""
    errors, real = [], getattr(lang, SDPA)
    session = attn_session(lm, errors)
    theirs = lambda *a, **k: real(*a, **k)                  # noqa: E731
    monkeypatch.setattr(lang, SDPA, theirs)
    session.set_rows([0])
    mx.eval(lm(CHUNK, cache=lm.make_cache()).logits, session.pending_arrays())
    session.end_step()
    recs = {(r.kind, r.layer): np.array(r.value) for r in session.drain()}
    assert len(errors) == L and all((recs[("attn_src", i)] < 0).all() for i in range(L))
    session.close()
    assert getattr(lang, SDPA) is theirs


def test_steering_moves_the_layer_it_targets_and_nothing_when_zero(lm):
    """A vector at layer 2 moves layer 2's output by exactly it; a zero vector leaves the logits as they were to the
    bit."""
    from metalscope.steer import SteerPlan, SteerSession
    v = 0.5 * np.random.default_rng(1).standard_normal(H).astype(np.float32)
    outs = {}

    def forward(plan):
        steer = SteerSession(lambda rid, why: pytest.fail(why))
        steer.install(lm)
        rm = add_hook(lm.model.layers[2], lambda _m, _a, _k, out: outs.__setitem__("l2", out))
        if plan is not None:
            steer.set_rows([(0, "s", plan)], 1, "decode")
        try:
            logits = lm(PROMPT, cache=lm.make_cache()).logits
            mx.eval(logits, outs["l2"])
            return logits, f32(outs["l2"])
        finally:
            rm()
            steer.close()
    plain, base = forward(None)
    zero, same = forward(SteerPlan({2: np.zeros(H, np.float32)}, "all", {}))
    np.testing.assert_array_equal(f32(zero), f32(plain))
    np.testing.assert_array_equal(same, base)
    _, moved = forward(SteerPlan({2: v}, "all", {}))
    want = f32(mx.array(base).astype(mx.bfloat16) + mx.array(v).astype(mx.bfloat16))
    np.testing.assert_array_equal(moved, want)


def test_the_served_wrapper_is_read():
    """oMLX serves it through its VLM adapter around the multimodal model: found through it, its head (scale and
    soft-cap) read through the language model it wraps."""
    from mlx_vlm.models.muse_glimmer import Model
    from omlx.models.vlm import VLMModelAdapter
    lm = tiny()
    top = Model(ModelConfig(text_config=lm.config, vision_config=VisionConfig(
        hidden_size=32, intermediate_size=64, num_attention_heads=2, num_hidden_layers=1),
        out_hidden_size=32, projector_hidden_size=32))
    top.language_model = lm
    served = VLMModelAdapter(top)
    assert adapters.find_adapter(served) is mg and adapters.layer_count(served) == L
    h = mx.random.normal((1, 2, H)).astype(mx.bfloat16)
    np.testing.assert_array_equal(f32(mg.readout(served)(h)), f32(mg.readout(lm)(h)))


def test_a_long_verify_window_is_read_whole(lm):
    """0.8.9 verifies up to 32 rows at once here (with a drafter): every row's attention at every layer is the softmax
    over the keys the layer lets it read, as a short step's."""
    ids = mx.array([[(5 * i + 2) % 60 for i in range(32)]])
    want, cache = reference_calls(lm, (SHORT, ids))[1], lm.make_cache()
    mx.eval(lm(SHORT, cache=cache).logits)
    session = CaptureSession(CaptureConfig(attn=A, logits_topk=5))
    adapters.install(session, lm)
    session.set_rows([0])
    session.reply_row = 0
    mx.eval(lm(ids, cache=cache).logits, session.pending_arrays())
    session.end_step()
    got = {(r.kind, r.layer): np.array(r.value) for r in session.drain()}
    session.close()
    for i in range(L):
        P = reference_attention(*want[i], WIN if i in WINDOW else None, lm.model.layers[i].self_attn.scale).mean(0)
        src, w = got[("attn_src", i)][0], got[("attn_w", i)][0]
        for r in range(32):
            live = src[r] >= 0
            assert live.sum() == min(WIN if i in WINDOW else A, 5 + r + 1), (i, r)
            np.testing.assert_allclose(w[r][live], P[r][src[r][live]], atol=2e-3, err_msg=f"{i} {r}")
