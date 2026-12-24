"""Mistral 5 Nano's adapter (adapters/mistral_large5.py) on oMLX's own model code (omlx/patches/mistral_large5, 0.8.7):
a tiny random model in bf16 with its three leaky streams, recurrent and attention layers (one with an indexer,
one sharing its selection), dense, MoE and FFN-less blocks, an MTP head and oMLX's Metal kernels. Skipped unless omlx
is importable (oMLX's code and its MLX build ship only inside the app, so the dev venv skips this file: run it under
the app's Python):

    PYTHONPATH=.venv/lib/python3.11/site-packages scripts/omlx-python -m pytest -q tests/test_mistral_large5_omlx.py
"""

import mlx.core as mx
import numpy as np
import pytest
from mlx.utils import tree_map, tree_map_with_path

pytest.importorskip("omlx.patches.mistral_large5.language")

from omlx.patches.mistral_large5 import language as lang  # noqa: E402
from omlx.patches.mistral_large5 import moe  # noqa: E402
from omlx.patches.mistral_large5.config import TextConfig  # noqa: E402

from metalscope import adapters  # noqa: E402
from metalscope.adapters import mistral_large5 as ml5  # noqa: E402
from metalscope.capture import CaptureSession  # noqa: E402
from metalscope.config import CaptureConfig  # noqa: E402
from metalscope.hooks import add_hook  # noqa: E402
from metalscope.mtp import mtp_decode, window_starts  # noqa: E402

H, S, E, K, TOPK = 64, 3, 16, 4, 8
# 0 recurrent + dense FFN, 1 attention (its indexer) + MoE, 2 recurrent + MoE, 3 recurrent without FFN, 4 attention
# sharing 1's selection + MoE, 5 recurrent + MoE.
PATTERN = "M-*EMEM*EME"
MOE, ATTN, RECURRENT = [1, 2, 4, 5], [1, 4], [0, 2, 3, 5]
PROMPT = mx.array([[(7 * i + 3) % 60 for i in range(20)]])     # past the indexer's 8 keys, past 16 rows: a chunk
SHORT = mx.array([[5, 9, 2]])                                  # a step: stacked records
WINDOW = mx.array([[4, 2, 7, 11]])                             # an MTP verify window (depth 3)


def tiny(mtp=False):
    cfg = TextConfig(
        hidden_size=H, num_attention_heads=4, num_key_value_heads=1, head_dim=16, intermediate_size=64,
        vocab_size=64, hybrid_layer_pattern=PATTERN, index_topk_pattern=["D", "F", "D", "D", "S", "D"],
        linear_num_key_heads=2, linear_num_value_heads=2, linear_key_head_dim=32, linear_value_head_dim=64,
        n_routed_experts=E, num_experts_per_tok=K, moe_intermediate_size=32, moe_latent_size=32,
        index_topk=TOPK, index_n_heads=2, index_head_dim=16,
        mtp_config=dict(n_layers=1, depth=3, is_moe=True, shortcut_moe=True,
                        dsa=dict(topk=TOPK, n_heads=2, head_dim=16)) if mtp else None)
    mx.random.seed(0)
    lm = lang.LanguageModel(cfg)
    if mtp:
        lm.attach_mtp()
    noisy = lambda p: p + 0.3 * mx.random.normal(p.shape) if mx.issubdtype(p.dtype, mx.floating) else p  # noqa: E731
    lm.update(tree_map(noisy, lm.parameters()))
    f32_kept = ("read_logit", "write_logit", "retention_logit", "router_biases")      # float32 in the checkpoint
    lm.update(tree_map_with_path(lambda k, p: p.astype(mx.float32 if k.endswith(f32_kept) else mx.bfloat16)
                                 if mx.issubdtype(p.dtype, mx.floating) else p, lm.parameters()))
    mx.eval(lm.parameters())
    lm.eval()                                                   # as oMLX's loader leaves it: its served paths
    if mtp:
        lm.configure_mtp(True, 3)
    return lm


@pytest.fixture(scope="module")
def lm():
    return tiny()


def run(lm, ids, cache=None, rows=None, prompt_len=0, **cfg):
    """One traced forward: its records, each layer call's (input streams, output streams, selection) and the logits."""
    session = CaptureSession(CaptureConfig(**cfg))
    assert adapters.install(session, lm) == "mistral_large5"
    if rows is not None:
        session.set_rows(rows, prompt_len=prompt_len)
    calls = {}
    removers = [add_hook(layer, lambda _m, a, _k, out, i=i: calls.__setitem__(i, (a[0], *out)))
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


@pytest.mark.parametrize("ids", [PROMPT, SHORT], ids=["prompt-chunk", "step"])
def test_capture_equals_the_model_read_directly(lm, ids):
    """Each layer's streams, the head's mix before its norm, what the layer added (its output less what its writes
    keep of its input: numpy from the retention logits) and the logit lens through the head read, against the layer's
    own input and output; the last layer's lens is the model's output."""
    recs, calls, logits, session = run(lm, ids, logits_topk=5, logit_lens_topk=5)
    assert session.n_layers == 6 and session.hc_count == S
    read = 1 / (1 + np.exp(-f32(lm.model.wide_residual_readout.read_logit)))
    read = np.array(mx.array(read).astype(mx.bfloat16).astype(mx.float32))
    for i, (x, out, _) in calls.items():
        o, xi = f32(out), f32(mx.broadcast_to(x, out.shape))
        np.testing.assert_allclose(recs[("hc_stream_norm", i)], np.linalg.norm(o, axis=-1), rtol=1e-5)
        mix = np.array(mx.array((o * read[:, None]).sum(-2)).astype(mx.bfloat16).astype(mx.float32))
        np.testing.assert_allclose(recs[("resid_norm", i)], np.linalg.norm(mix, axis=-1), rtol=1e-5)
        layer, keep = lm.model.layers[i], np.ones(S, np.float32)
        for w in (layer.attention_wide_residual, layer.ffn_wide_residual):
            if w is not None:
                keep *= 1 - w.max_forget / (1 + np.exp(f32(w.retention_logit)))
        added = np.linalg.norm(o - keep[:, None] * xi, axis=-1)
        np.testing.assert_allclose(recs[("resid_write_norm", i)], added, rtol=1e-3, atol=1e-3)
        if i:                                                   # past the embeddings, the input is the size of a write
            assert not np.allclose(added, np.linalg.norm(o - xi, axis=-1), rtol=1e-2), "the leak taken out"
    np.testing.assert_array_equal(recs[("lens_ids", 5)], recs[("logit_ids", -1)])
    np.testing.assert_array_equal(recs[("lens_logp", 5)], recs[("logit_logp", -1)])
    inner = lm.model                                            # an earlier layer: the head over its mix, in float32
    z = lm._project_logits(inner.norm(ml5.head_read(inner)(calls[2][1].reshape(*ids.shape, -1))))
    assert (recs[("lens_ids", 2)][..., 0] == np.argmax(np.array(z), -1)).mean() > 0.9


def test_installed_on_one_thread_it_records_a_forward_on_another(lm):
    """oMLX loads the model (and metalscope installs) on one thread and runs forwards on its engine's own, with a
    stream of that thread: nothing the hooks read may be a graph still waiting on the installing thread's stream."""
    import threading
    session = CaptureSession(CaptureConfig(router=True, logits_topk=5, logit_lens_topk=5))
    adapters.install(session, lm)
    got = {}

    def forward():
        try:
            with mx.stream(mx.new_stream(mx.gpu)):
                session.set_rows([0])
                logits = lm(SHORT, cache=lm.make_cache()).logits
                mx.async_eval(logits, *session.pending_arrays())
                mx.eval(logits)
                session.end_step()
                got["recs"] = {(r.kind, r.layer) for r in session.drain()}
        except Exception as exc:                                # noqa: BLE001
            got["error"] = exc
    t = threading.Thread(target=forward)
    t.start()
    t.join()
    session.close()
    assert "error" not in got, got.get("error")
    assert ("resid_write_norm", 0) in got["recs"] and ("router_ids", MOE[0]) in got["recs"]


def test_the_lens_reads_through_the_models_own_head_read(lm):
    """The lens's norm is the readout's own fused kernel (a one-stream readout, factor exactly 1) and the mix its
    arithmetic, so readout(head_read(streams)) is the model's logits to the bit, on random streams too."""
    inner = lm.model
    streams = (3 * mx.random.normal((1, 7, S, H), key=mx.random.key(3))).astype(mx.bfloat16)
    want = lm._project_logits(inner.wide_residual_readout.read_normed(streams, inner.norm))
    got = ml5.readout(lm)(ml5.head_read(inner)(streams.reshape(1, 7, -1)))
    np.testing.assert_array_equal(np.array(got), np.array(want))


def test_a_j_lens_attaches_to_the_streams_or_the_mix(lm):
    """A J-lens reads the streams (J: H x 3H) or the head's mix (H x H) through the same readout: J = I on the mix is
    the logit lens to the bit; J = each stream's read factor side by side (the mix as a product) all but always the
    same top token. (Fitting one: not built, test_the_served_wrapper_is_read_and_a_fit_is_refused.)"""
    f = mx.sigmoid(lm.model.wide_residual_readout.read_logit.astype(mx.float32)).astype(mx.bfloat16)
    eye = mx.eye(H, dtype=mx.float32)
    wide = mx.concatenate([eye * f[s].astype(mx.float32) for s in range(S)], axis=1)
    for J, exact in ((eye, True), (wide, False)):
        recs = run(lm, PROMPT, logit_lens_topk=5, jlens={2: J, 4: J}, jlens_topk=5)[0]
        for i in (2, 4):
            if exact:
                np.testing.assert_array_equal(recs[("jlens_ids", i)], recs[("lens_ids", i)])
            else:
                assert (recs[("jlens_ids", i)][..., 0] == recs[("lens_ids", i)][..., 0]).mean() > 0.9


def test_traced_equals_untraced(lm):
    """With everything recorded (routing, attention and its heads, both lenses, the logits) the logits are the
    untraced ones to the bit: a prompt chunk, then a step on its cache."""
    plain_cache, cache = lm.make_cache(), lm.make_cache()
    want = [lm(PROMPT, cache=plain_cache).logits, lm(SHORT, cache=plain_cache).logits]
    got = [run(lm, ids, cache=cache, rows=[0], router=True, attn=8, attn_heads=True, logits_topk=5,
               logit_lens_topk=5)[2] for ids in (PROMPT, SHORT)]
    for a, b in zip(got, want):
        np.testing.assert_array_equal(np.array(a), np.array(b))


def routes_seen(monkeypatch):
    """Each MoE call's (layer, ids, weights) as ``_route`` returns them."""
    seen, real = [], moe.MistralLatentMoE._route

    def route(self, x):
        out = real(self, x)
        seen.append((self, *out))
        return out
    monkeypatch.setattr(moe.MistralLatentMoE, "_route", route)
    return seen


@pytest.mark.parametrize("ids", [PROMPT, SHORT], ids=["prompt-chunk", "step"])
def test_routing_recorded_is_the_engines_selection(lm, monkeypatch, ids):
    """At the MoE layers only, the experts and weights ``_route`` returned, as returned (its order, 3.16 in all)."""
    seen = routes_seen(monkeypatch)
    recs, _, _, session = run(lm, ids, router=True, layers=[])
    assert session.routing.meta() == dict(rule="nemochonk", k=K, exact=True, shared=1, num_experts=E)
    layer_of = {id(lm.model.layers[i].mlp): i for i in MOE}
    assert sorted(layer_of[id(b)] for b, *_ in seen) == MOE
    assert sorted(l for kind, l in recs if kind == "router_ids") == MOE
    for block, inds, w in seen:
        i = layer_of[id(block)]
        np.testing.assert_array_equal(recs[("router_ids", i)], np.array(inds).astype(np.int32))
        np.testing.assert_array_equal(recs[("router_probs", i)], np.array(w))
        np.testing.assert_allclose(recs[("router_probs", i)].sum(-1), 3.16, rtol=1e-5)


def reference_attention(q, keys, topk, scale):
    """Each head's softmax over the keys a row reads (its selection's, causal; every earlier key without one), dense
    over the keys: [heads, R, S], numpy from the call's queries [1, heads, R, D] and keys [1, 1, S, D]."""
    q, k = f32(q)[0], f32(keys)[0, 0]
    Hq, R, _ = q.shape
    Sk = k.shape[0]
    z = np.einsum("hrd,sd->hrs", q, k) * scale
    pos = np.arange(Sk - R, Sk)
    ok = np.arange(Sk)[None] <= pos[:, None]
    if topk is not None:
        sel = np.zeros((R, Sk), bool)
        np.put_along_axis(sel, np.array(topk)[0], True, axis=-1)
        ok &= sel
    z = np.where(ok[None], z, -np.inf)
    p = np.exp(z - z.max(-1, keepdims=True))
    return p / p.sum(-1, keepdims=True)


@pytest.mark.parametrize("prompt_len", [20, 6], ids=["sparse", "dense"])
def test_attention_weights_are_the_engines(lm, prompt_len):
    """The attention of a prompt's rows (a traced prefill: every row, in windows) and of the step after it, at the two
    attention layers only: each source's weight is the head mean of the softmax over the keys the layer's own
    selection let the row read (20 keys: 8 of them, the second layer by the first's selection; 6: every earlier key),
    each head's weights too, and a row's weights sum to 1."""
    prompt = PROMPT[:, :prompt_len]
    seen = {}

    def keep(i, attn):
        removers.append(add_hook(attn.qkv_proj, lambda _m, _a, _k, out: seen.__setitem__(("q", i), out)))
        removers.append(add_hook(attn, lambda _m, a, k, out: seen.__setitem__(("sel", i), (out[1], k["cache"]))))
    cache = lm.make_cache()
    for ids, prompt_rows in ((prompt, prompt_len), (SHORT[:, :1], 0)):
        removers = []
        for i in ATTN:
            keep(i, lm.model.layers[i].self_attn)
        recs = run(lm, ids, cache=cache, rows=[0], prompt_len=prompt_rows, attn=TOPK, attn_heads="prompt",
                   logits_topk=5)[0]
        for r in removers:
            r()
        assert sorted(l for kind, l in recs if kind == "attn_src") == ATTN
        for i in ATTN:
            attn = lm.model.layers[i].self_attn
            out, c = seen[("q", i)], seen[("sel", i)][1]
            kv = c[0] if attn.indexer is not None else c
            q = out[..., :attn.q_size].reshape(1, ids.shape[1], 4, 16).transpose(0, 2, 1, 3)
            topk = seen[("sel", i)][0]
            assert (topk is None) == (prompt_len <= TOPK)
            if i == 4 and topk is not None:
                np.testing.assert_array_equal(np.array(topk), np.array(seen[("sel", 1)][0]))
            P = reference_attention(q, kv.keys[..., :kv.offset, :], topk, attn.scale)        # [heads, R, S]
            src, w, hw = recs[("attn_src", i)][0], recs[("attn_w", i)][0], recs[("attn_hw", i)][0]
            for r in range(ids.shape[1]):
                live = src[r] >= 0
                np.testing.assert_allclose(w[r][live], P[:, r].mean(0)[src[r][live]], atol=2e-3, err_msg=f"{i} {r}")
                np.testing.assert_allclose(hw[r][:, live], P[:, r][:, src[r][live]], atol=2e-3, err_msg=f"{i} {r}")
                np.testing.assert_allclose(w[r][live].sum(), 1, atol=2e-3)
                assert live.sum() == min(TOPK, kv.offset - ids.shape[1] + r + 1)


@pytest.mark.parametrize("prompt_len", [20, 6], ids=["sparse", "dense"])
def test_attention_scored_at_key_width_records_what_the_keys_own_width_does(lm, monkeypatch, prompt_len):
    """A prompt's rows (a traced prefill, in windows) and steps after it: the layers' mean row built key_width wide
    (KEY_BUCKET 4,096; 8, the width changing during the run) where the indexer names each row's keys, the scores laid
    out so where every key is read, and every attention record bit-equal to the keys' own width's (KEY_BUCKET 1)."""
    import metalscope.capture as C

    def records(bucket):
        monkeypatch.setattr(C, "KEY_BUCKET", bucket)
        cache = lm.make_cache()
        return [{k: v for k, v in run(lm, ids, cache=cache, rows=[0], prompt_len=rows, attn=TOPK, attn_heads="prompt",
                                      logits_topk=5)[0].items() if k[0].startswith("attn")}
                for ids, rows in ((PROMPT[:, :prompt_len], prompt_len), (SHORT[:, :1], 0), (WINDOW, 0))]
    exact = records(1)
    assert len(exact[-1]) == 2 * 4 + 3
    for bucket in (8, 4096):
        for step, (want, got) in enumerate(zip(exact, records(bucket))):
            assert want.keys() == got.keys()
            for key in want:
                np.testing.assert_array_equal(got[key], want[key], err_msg=f"KEY_BUCKET {bucket}, step {step}, {key}")


def test_steering_changes_the_stream_it_targets_and_nothing_when_zero(lm):
    """A vector on stream 1 at layer 2 moves layer 2's output by exactly that on stream 1, the other streams not at
    all; a zero vector leaves the logits as they were to the bit."""
    from metalscope.steer import SteerPlan, SteerSession
    v = np.zeros((S, H), np.float32)
    v[1] = 0.5 * np.random.default_rng(1).standard_normal(H)
    outs = {}

    def forward(plan):
        steer = SteerSession(lambda rid, why: pytest.fail(why))
        steer.install(lm)
        rm = add_hook(lm.model.layers[2], lambda _m, _a, _k, out: outs.__setitem__("l2", out[0]))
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
    zero, same = forward(SteerPlan({2: np.zeros(S * H, np.float32)}, "all", {}))
    np.testing.assert_array_equal(np.array(zero), np.array(plain))
    np.testing.assert_array_equal(same, base)
    _, moved = forward(SteerPlan({2: v.reshape(-1)}, "all", {}))
    np.testing.assert_array_equal(moved[..., [0, 2], :], base[..., [0, 2], :])
    want = f32(mx.array(base[..., 1, :]).astype(mx.bfloat16) + mx.array(v[1]).astype(mx.bfloat16))
    np.testing.assert_array_equal(moved[..., 1, :], want)


COMPILES_ONE_ROW = not hasattr(lang, "is_nax_available")         # oMLX 0.8.9 (the name is 0.8.7's hardware check)


@pytest.fixture
def verify_path(monkeypatch):
    """The recurrent layers' compiled verify call (``_verify_gdp``) wherever it is eligible but for the hardware: oMLX
    0.8.7 takes it only where NAX is available, 0.8.9 on any GPU."""
    monkeypatch.setattr(lang, "is_nax_available", lambda: True, raising=False)


def test_mtp_windows_line_up(verify_path, monkeypatch):
    """MTP decode (depth 3) on a 12-token prompt: a verify window of 4 is placed at 12 by the first attention layer's
    cache; after a rollback keeping 2, the next at 14. Untraced, the recurrent layers run their compiled verify call;
    traced with PLAIN_VERIFY_WHILE_ROUTING on (the user's choice; off by default), their plain call, which records
    every window row's routing (at every MoE layer, the recurrent ones included, as ``_route`` returned it), every
    stream as the same tokens read without MTP, and logits equal to the untraced window's. The MTP head's draft
    records nothing."""
    monkeypatch.setattr(ml5, "PLAIN_VERIFY_WHILE_ROUTING", True)
    lm = tiny(mtp=True)
    assert mtp_decode(lm)
    prompt = PROMPT[:, :12]
    caches = [lm.make_cache() for _ in range(4)]
    for c in caches:
        lm(prompt, cache=c)
    lm(WINDOW, cache=caches[3], return_hidden=True)              # a window's first call builds the compiled one
    compiled = lambda: {(i, k): v for i in RECURRENT for k, v in vars(lm.model.layers[i]).items()  # noqa: E731
                        if k.startswith("_gdp_block_") or k == "_verify_gdp"}
    blocks = compiled()
    assert sorted(i for i, _ in blocks) == RECURRENT
    untraced = lm(WINDOW, cache=caches[0], return_hidden=True)
    assert window_starts(caches[0], 4, 1) == [12]
    seen = routes_seen(monkeypatch)
    session = CaptureSession(CaptureConfig(router=True, logits_topk=5, logit_lens_topk=5))
    adapters.install(session, lm)
    session.set_rows([0])
    traced = lm(WINDOW, cache=caches[1], return_hidden=True)
    mx.eval(traced.logits, session.pending_arrays())
    session.end_step()
    n, trunk = len(session.records), list(seen)
    lm.mtp_forward(traced.hidden_states[:, -1:], WINDOW[:, -1:], lm.make_mtp_cache())
    mx.eval(session.pending_arrays())
    session.end_step()
    assert len(session.records) == n, "the draft head is not recorded"
    recs = {(r.kind, r.layer): np.array(r.value) for r in session.drain()}
    session.close()
    np.testing.assert_array_equal(np.array(traced.logits), np.array(untraced.logits))
    assert window_starts(caches[1], 4, 1) == [12]
    assert compiled() == blocks, "the compiled calls put back"
    layer_of = {id(lm.model.layers[i].mlp): i for i in MOE}
    assert sorted(layer_of[id(b)] for b, *_ in trunk) == MOE
    for block, inds, _ in trunk:
        np.testing.assert_array_equal(recs[("router_ids", layer_of[id(block)])], np.array(inds).astype(np.int32))
    plain = run(lm, WINDOW, cache=caches[2])[0]
    for i in range(6):
        np.testing.assert_allclose(recs[("hc_stream_norm", i)], plain[("hc_stream_norm", i)], rtol=2e-2)
    lm.rollback_speculative_cache(caches[1], traced.gdn_states, 1, 4)
    lm(mx.array([[8, 1, 3, 6]]), cache=caches[1], return_hidden=True)
    assert window_starts(caches[1], 4, 1) == [14]


def test_with_the_switch_off_a_verify_window_keeps_the_compiled_call_and_its_recurrent_layers_no_routing(
        verify_path, monkeypatch):
    """PLAIN_VERIFY_WHILE_ROUTING False (the default, oMLX's own path): traced verify windows give the logits of a
    model with no session. The first window's call builds each compiled block (plain, inside the quiet call), the
    second traces it on placeholders (``_route`` quiet) and runs it; on both, routing is recorded at the attention
    layers' MoE only."""
    monkeypatch.setattr(ml5, "PLAIN_VERIFY_WHILE_ROUTING", False)
    lms = [tiny(mtp=True), tiny(mtp=True)]
    session, errors = CaptureSession(CaptureConfig(router=True)), []
    session.on_error = errors.append
    adapters.install(session, lms[1])
    outs, routed = [[], []], []
    for j, lm in enumerate(lms):
        c, traced = lm.make_cache(), j == 1
        session.set_rows([])
        lm(PROMPT[:, :12], cache=c)
        for w in (WINDOW, mx.array([[8, 1, 3, 6]])):
            if traced:
                session.set_rows([0])
            out = lm(w, cache=c, return_hidden=True)
            mx.eval(out.logits, session.pending_arrays())
            outs[j].append(np.array(out.logits))
            if traced:
                session.end_step()
                routed.append(sorted(r.layer for r in session.drain() if r.kind == "router_ids"))
            lm.rollback_speculative_cache(c, out.gdn_states, 3, 4)
    assert all(any(k.startswith("_gdp_block_") for k in vars(lms[1].model.layers[i])) for i in RECURRENT)
    session.close()
    assert not errors
    for a, b in zip(*outs):
        np.testing.assert_array_equal(a, b)
    assert routed == [[i for i in MOE if i in ATTN]] * 2


@pytest.mark.parametrize("plain", [False, True], ids=["switch-off", "switch-on"])
def test_a_one_token_step_records_the_routing_its_layers_ran_outside_a_compiled_call(monkeypatch, plain):
    """MTP off, a reply a token a forward: oMLX 0.8.7 runs every layer plain and every MoE layer's routing is recorded;
    0.8.9 compiles the recurrent layers' one-row steps too, so theirs is not, and only the attention layers' is. The
    prompt chunk keeps every layer's on both; with PLAIN_VERIFY_WHILE_ROUTING so does every step, the logits the same."""
    monkeypatch.setattr(ml5, "PLAIN_VERIFY_WHILE_ROUTING", plain)
    lms = [tiny(), tiny()]
    session, errors = CaptureSession(CaptureConfig(router=True)), []
    session.on_error = errors.append
    adapters.install(session, lms[1])
    outs, routed = [[], []], []
    for lm, out in zip(lms, outs):
        session.set_rows([0])
        c = lm.make_cache()
        for ids in (PROMPT, *(mx.array([[t]]) for t in (8, 1, 3))):
            logits = lm(ids, cache=c).logits
            mx.eval(logits, session.pending_arrays())
            out.append(np.array(logits))
            session.end_step()
            got = sorted(r.layer for r in session.drain() if r.kind == "router_ids")
            if lm is lms[1]:
                routed.append(got)
    session.close()
    assert not errors
    for a, b in zip(*outs):
        np.testing.assert_array_equal(a, b)
    assert routed == [MOE] + [[i for i in MOE if i in ATTN] if COMPILES_ONE_ROW and not plain else MOE] * 3


@pytest.mark.parametrize("plain", [False, True], ids=["switch-off", "switch-on"])
def test_a_session_not_recording_leaves_the_compiled_verify_call(verify_path, monkeypatch, plain):
    """With a session installed (routing asked) but recording no row, the recurrent layers' verify call is oMLX's own
    whichever way PLAIN_VERIFY_WHILE_ROUTING is set: it builds its compiled block on a window's first call and runs it
    on the next, the logits those of a model with no session."""
    monkeypatch.setattr(ml5, "PLAIN_VERIFY_WHILE_ROUTING", plain)
    lms = [tiny(mtp=True), tiny(mtp=True)]
    session = CaptureSession(CaptureConfig(router=True))
    adapters.install(session, lms[1])
    session.set_rows([])
    assert not session.active
    caches = [lm.make_cache() for lm in lms]
    outs = [[], []]
    for j, (lm, c) in enumerate(zip(lms, caches)):
        lm(PROMPT[:, :12], cache=c)
        for w in (WINDOW, mx.array([[8, 1, 3, 6]])):
            out = lm(w, cache=c, return_hidden=True)
            outs[j].append(np.array(out.logits))
            lm.rollback_speculative_cache(c, out.gdn_states, 3, 4)
    assert all(any(k.startswith("_gdp_block_") for k in vars(lms[1].model.layers[i])) for i in RECURRENT)
    assert not session.records
    session.close()
    for a, b in zip(*outs):
        np.testing.assert_array_equal(a, b)


def test_an_error_inside_the_compiled_verify_call_leaves_routing_recorded_after_it(verify_path, monkeypatch):
    """An exception out of oMLX's compiled verify call passes through it, and ``_route`` is not left quiet: the next
    forward records routing at every MoE layer, the recurrent ones included."""
    def boom(self, streams, cache, sink):
        raise RuntimeError("boom")
    monkeypatch.setattr(lang.MistralLarge5DecoderLayer, "_verify_gdp", boom)
    lm = tiny(mtp=True)
    session = CaptureSession(CaptureConfig(router=True))
    adapters.install(session, lm)
    cache = lm.make_cache()
    session.set_rows([])
    lm(PROMPT[:, :12], cache=cache)
    session.set_rows([0])
    with pytest.raises(RuntimeError, match="boom"):
        lm(WINDOW, cache=cache, return_hidden=True)              # a verify window
    mx.eval(session.pending_arrays())
    session.end_step()
    session.drain()
    logits = lm(SHORT, cache=lm.make_cache()).logits                # no verify window: every layer's plain call
    mx.eval(logits, session.pending_arrays())
    session.end_step()
    routed = sorted(r.layer for r in session.drain() if r.kind == "router_ids")
    session.close()
    assert routed == MOE


def test_the_served_wrapper_is_read_and_a_fit_is_refused():
    """oMLX serves it through its VLM adapter around the multimodal model: found through it, its head read through the
    language model it wraps. A J-lens fit is refused, not fitted wrong."""
    from omlx.models.vlm import VLMModelAdapter
    from omlx.patches.mistral_large5.config import ModelConfig
    from omlx.patches.mistral_large5.model import Model
    lm = tiny()
    top = Model(ModelConfig(text_config=lm.config))
    top.language_model = lm
    served = VLMModelAdapter(top)
    assert adapters.find_adapter(served) is ml5 and adapters.layer_count(served) == 6
    h = mx.random.normal((1, 2, H)).astype(mx.bfloat16)
    np.testing.assert_array_equal(np.array(ml5.readout(served)(h)), np.array(ml5.readout(lm)(h)))
    with pytest.raises(NotImplementedError):
        with adapters.differentiable(served, [0], False):
            pass
