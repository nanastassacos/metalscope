"""A traced prefill's prompt rows scored by adapters.qsa_rows (oMLX's own QSA kernels) against the general path
(generic._window / _scores + qwen4_exp._qsa_keys + CaptureSession._attn_records), through what the server runs:
generic.install_attention's hooks on oMLX's vendored Qwen4 attention layer (Qwen4 35B A3B's geometry, random weights,
the indexer 8-bit as oQ8e) over its own QSAKVCache, fed chunks through its own __call__. Skipped unless omlx is
importable and the GPU has tensor units (qsa_nax.nax_available); run it under the app's Python:

    PYTHONPATH=.venv/lib/python3.11/site-packages scripts/omlx-python -m pytest -q tests/test_qsa_rows_omlx.py
"""

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

pytest.importorskip("omlx.patches")

from omlx.patches.mlx_vlm_qwen4_exp_compat import apply_mlx_vlm_qwen4_exp_compat_patch  # noqa: E402

apply_mlx_vlm_qwen4_exp_compat_patch()
from mlx_vlm.models.qwen4_exp import language as lang  # noqa: E402
from mlx_vlm.models.qwen4_exp import qsa_fast, qsa_nax  # noqa: E402
from mlx_vlm.models.qwen4_exp.config import TextConfig  # noqa: E402

from omlx.patches.qwen35_verify_qmm import set_verify_qmm_armed  # noqa: E402

import metalscope.capture as C  # noqa: E402
from metalscope.adapters import generic, qsa_rows, qwen4_exp  # noqa: E402
from metalscope.capture import ATTN_ALL, CaptureSession  # noqa: E402
from metalscope.config import CaptureConfig  # noqa: E402

if not qsa_nax.nax_available():
    pytest.skip("no tensor units: qsa_rows serves none", allow_module_level=True)

# Qwen4 35B A3B's attention (its config.json's text_config, the fields an attention layer reads).
TEXT = dict(model_type="qwen4_moe_text", hidden_size=2048, num_attention_heads=16, num_key_value_heads=2, head_dim=256,
            indexer_budget=2048, indexer_compress_ratio=4, indexer_head_dim=128, indexer_kv_heads=1, indexer_n_heads=4,
            num_hidden_layers=4, full_attention_interval=4, hc_count=4, hc_lowrank=256, rms_norm_eps=1e-6,
            output_gate_type="sigmoid", partial_rotary_factor=0.25, vocab_size=1024, linear_num_value_heads=32,
            linear_num_key_heads=16, linear_key_head_dim=128, linear_value_head_dim=128, linear_conv_kernel_dim=4,
            num_experts=256, num_experts_per_tok=8, shared_expert_intermediate_size=512, moe_intermediate_size=512,
            max_position_embeddings=1048576,
            rope_parameters=dict(mrope_interleaved=True, mrope_section=[11, 11, 10], partial_rotary_factor=0.25,
                                 rope_theta=10000000, type="default"))


class Inner(nn.Module):
    """What generic.install_attention reads: ``layers``, each with a ``self_attn``."""
    def __init__(self, attns):
        super().__init__()
        self.layers = [Layer(a) for a in attns]


class Layer(nn.Module):
    def __init__(self, attn):
        super().__init__()
        self.self_attn = attn


@pytest.fixture(scope="module")
def attns():
    mx.set_memory_limit(2 << 30)            # oMLX's memory guard: stay small beside a served model
    mx.set_cache_limit(256 << 20)
    tc = TextConfig.from_dict(TEXT)
    mx.random.seed(0)
    out = []
    for _ in range(2):
        m = lang.Qwen4ExpAttention(tc)
        nn.quantize(m, group_size=64, bits=8)
        m.set_dtype(mx.bfloat16)
        mx.eval(m.parameters())
        out.append(m)
    return out


def run(attns, monkeypatch, fast: bool, chunks, cap: int = 1 << 20, noted: bool = True, qchunk=None, spans=None,
        heads: bool = False, window: bool = False):
    """Each chunk (rows) fed through both layers on their own caches as a traced prefill's forward, the attention
    recorded by the server's hooks (qsa_rows where ``fast``, else the general path with every row under its cap).
    ``noted``: qsa_rows reads the selection oMLX's sparse attention kernels ran (taking), else recomputes it all;
    ``qchunk``: oMLX's query chunk (its native kernels' rows a launch); ``spans``: each call's noted run (p0, p1, S);
    ``window``: the last chunk is an MTP verify window, called as oMLX's verify forward calls it (its rows choose
    reply tokens: the step reads logits)."""
    monkeypatch.setattr(C, "PROMPT_ATTN_MAX", cap)
    if not fast:
        monkeypatch.setattr(qsa_rows, "usable", lambda *a: False)
    if not noted:
        monkeypatch.setattr(qsa_rows, "taking", lambda *a: None)
    if qchunk:
        monkeypatch.setattr(qsa_fast, "_native_causal_query_chunk", lambda n: qchunk)
    if spans is not None:
        engines = qsa_rows._engines

        def spy(taken, S):
            got = engines(taken, S)
            spans.append((*got[:2], S))
            return got
        monkeypatch.setattr(qsa_rows, "_engines", spy)
    session = CaptureSession(CaptureConfig(layers=[], residual_norm=False, attn=25,
                                           attn_heads="prompt" if heads else False))     # the prompt rows' heads too
    errors = []
    session.on_error = errors.append
    generic.install_attention(session, Inner(attns), qwen4_exp._qsa_keys)
    caches = [lang.QSAKVCache() for _ in attns]
    rng, S, out = mx.random.key(7), 0, []
    for T in chunks:
        k1, rng = mx.random.split(rng)
        x = (mx.random.normal((1, T, TEXT["hidden_size"]), key=k1) * 0.5).astype(mx.bfloat16)
        verify = window and len(out) == len(chunks) - 1
        session.set_rows([0], prompt_len=0 if verify else sum(chunks))
        if verify:
            session.reply_row = 0 if T > C.BATCH_MAX_TOKENS else None
            session.emit("logit_ids", -1, mx.zeros((1, T, 1), dtype=mx.int32))
            set_verify_qmm_armed(True, row_exact=T <= C.BATCH_MAX_TOKENS)
        try:
            for m, c in zip(attns, caches):
                mx.eval(m(x, mask="causal", cache=c, position_ids=None, target_verify=verify))
        finally:
            set_verify_qmm_armed(False)
        S += T
        mx.eval(session.pending_arrays())
        session.end_step()
        out.append({(r.kind, r.layer): np.array(r.value) for r in session.drain()})
    session.close()
    monkeypatch.undo()
    assert not errors, errors
    return out


def same(fast, slow, chunks):
    """qsa_rows' records ``fast`` as the general path's ``slow``, each chunk's, within float16 and summation order.
    Per-layer top 25 and the mean row's top 100: the same sources (order swaps only among weights tied within 1e-3),
    weights within 1e-3 relative (float16), entropies within 1e-3 nats; no source past its row."""
    S = 0
    for T, f, s in zip(chunks, fast, slow):
        assert f[("attn_src", 0)].shape == (1, T, 25) and f[("attn_all_src", -1)].shape == (1, T, ATTN_ALL)
        for kind in ("attn_src", "attn_w", "attn_ent", "attn_all_src", "attn_all_w", "attn_all_ent"):
            for layer in (0, 1) if not kind.startswith("attn_all") else (-1,):
                a, b = f[(kind, layer)], s[(kind, layer)]
                assert a.shape == b.shape, kind
                if kind.endswith("_w"):
                    assert a.dtype == np.float16
                    np.testing.assert_allclose(np.sort(a, -1), np.sort(b, -1), rtol=1e-3, atol=1e-5, err_msg=kind)
                elif kind.endswith("_ent"):
                    np.testing.assert_allclose(a, b, atol=1e-3, err_msg=kind)
                    assert np.isfinite(a).all(), "every row scored"
                else:
                    w, v = f[(kind[:-3] + "w", layer)], s[(kind[:-3] + "w", layer)]
                    differ = (np.sort(a, -1) != np.sort(b, -1)).any(-1)
                    for r in zip(*np.nonzero(differ)):      # only sources tied at the cutoff may differ
                        only = set(a[r].tolist()) ^ set(b[r].tolist())
                        cut = min(w[r][w[r] > 0].min(), v[r][v[r] > 0].min())
                        weight = {**dict(zip(a[r].tolist(), w[r].tolist())), **dict(zip(b[r].tolist(), v[r].tolist()))}
                        assert all(abs(weight[j] - cut) <= 1e-3 * cut + 1e-5 for j in only), (kind, r)
                    rows = np.arange(S, S + T).reshape((1,) * (a.ndim - 2) + (T, 1))
                    assert (a <= rows).all(), "no source past its row"
                    assert (a[..., 0] >= 0).all(), "every row scored"
        S += T


def test_qsa_rows_scores_every_prompt_row_as_the_general_path_does(attns, monkeypatch):
    """Two chunks (2,600 rows: past QSA's 2,048-key budget part way; then 700, every row past it): every row of each
    scored by qsa_rows on the selection oMLX's prefill ran, the same records as the general path's (``same``)."""
    chunks = (2600, 700)
    fast, slow = run(attns, monkeypatch, True, chunks), run(attns, monkeypatch, False, chunks)
    same(fast, slow, chunks)
    assert ATTN_ALL == fast[0][("attn_all_src", -1)].shape[-1]


def test_qsa_rows_reads_the_selection_oMLX_ran(attns, monkeypatch):
    """The rows' selection read from oMLX's sparse attention kernels (qsa_fast's, as its prefill hands them each query
    chunk at its q_offset) where they ran, recomputed elsewhere: with query chunks of 177 rows, the first call's
    gathered rows (positions 2,051-2,599) run as 177 x 3 and an 18-row tail under the kernels' 24 (recomputed, as the
    dense rows before 2,051), the second call's (2,600-3,299, a call past position 0) every one. The records: the
    recomputed path's (the same blocks: exactly, the mean row's sums within float32 rounding, its sources as ``same``
    compares them), and the general path's (``same``)."""
    chunks = (2600, 700)
    spans = []
    noted = run(attns, monkeypatch, True, chunks, qchunk=177, spans=spans)
    assert spans == [(2051, 2582, 2600)] * 2 + [(2600, 3300, 3300)] * 2, spans
    recomputed = run(attns, monkeypatch, True, chunks, noted=False)
    for f, r in zip(noted, recomputed):
        assert f.keys() == r.keys()
        # The mean row's sums are atomic adds, in no set order: within float32 rounding, and two sources tied within it
        # may swap (attn_all_src: ``same`` below).
        for key in f:
            if key[0] in ("attn_all_w", "attn_all_ent"):
                np.testing.assert_allclose(f[key], r[key], rtol=1e-5, atol=1e-6, err_msg=str(key))
            elif key[0] != "attn_all_src":
                np.testing.assert_array_equal(f[key], r[key], err_msg=str(key))
    same(noted, recomputed, chunks)
    same(noted, run(attns, monkeypatch, False, chunks), chunks)


def test_qsa_rows_scores_past_the_general_paths_cap(attns, monkeypatch):
    """With the general path's cap at 100 rows, qsa_rows still scores every row it reads: the cap is the general
    path's alone."""
    fast = run(attns, monkeypatch, True, (300,), cap=100)[0]
    assert np.isfinite(fast[("attn_all_ent", -1)]).all() and (fast[("attn_src", 1)][..., 0] >= 0).all()
    slow = run(attns, monkeypatch, False, (300,), cap=100)[0]
    assert np.isnan(slow[("attn_all_ent", -1)][0, :200]).all() and np.isfinite(slow[("attn_all_ent", -1)][0, 200:]).all()


def test_qsa_rows_heads_block_is_the_general_paths(attns, monkeypatch):
    """With ``attn_heads``: qsa_rows' heads' block (each of the 16 heads' weight on its layer's 25 sources, float16) is
    the general path's where a row's sources are the same, its mean over the heads the layer's attn_w; the six records
    as without it (``same``)."""
    chunks = (2600, 700)
    fast, slow = run(attns, monkeypatch, True, chunks, heads=True), run(attns, monkeypatch, False, chunks, heads=True)
    same(fast, slow, chunks)
    for T, f, s in zip(chunks, fast, slow):
        for layer in (0, 1):
            hf, hs = f[("attn_hw", layer)][0], s[("attn_hw", layer)][0]
            assert hf.shape == hs.shape == (T, 16, 25) and hf.dtype == np.float16
            mean = hf.astype(np.float64).mean(1)
            np.testing.assert_allclose(mean, f[("attn_w", layer)][0], rtol=2e-3, atol=1e-5)
            alike = (f[("attn_src", layer)][0] == s[("attn_src", layer)][0]).all(-1)
            assert alike.mean() > 0.9
            np.testing.assert_allclose(hf[alike], hs[alike], rtol=3e-3, atol=2e-5)


def test_qsa_rows_mean_row_scratch_is_one_width_a_call(attns, monkeypatch):
    """Every window of a call adds its layers' mean row up in a scratch of one width, key_width of the call's keys, not
    of the window's last key (a scratch a little wider each window, up to SCRATCH_MAX bytes, is one MLX's pool never
    reuses); the records as at the keys' own width (KEY_BUCKET 1): each layer's exactly, the mean row's as ``same``
    compares them (its sums are atomic adds, in no set order: run to run its entropy differs in float32 rounding at
    any width, and now and then two sources tied within it swap)."""
    chunks = (2600, 700)
    widths, mean_row = [], qsa_rows.mean_row

    def spy(W, sel, end, k, width):
        widths.append((end, width))
        return mean_row(W, sel, end, k, width)
    monkeypatch.setattr(qsa_rows, "mean_row", spy)          # run() undoes it at its end
    wide = run(attns, monkeypatch, True, chunks)
    assert sorted({end for end, _ in widths}) == [1024, 2048, 2600, 3300]
    assert all(width == C.key_width(2600 if end <= 2600 else 3300) for end, width in widths), widths
    assert {width for _, width in widths} == {3072, 3584}
    monkeypatch.setattr(C, "KEY_BUCKET", 1)
    exact = run(attns, monkeypatch, True, chunks)
    for w, e in zip(wide, exact):
        assert w.keys() == e.keys()
        for key in w:
            if not key[0].startswith("attn_all"):
                np.testing.assert_array_equal(w[key], e[key], err_msg=str(key))
    same(wide, exact, chunks)


@pytest.mark.parametrize("rows", [17, 23, 64, 512])
def test_a_long_verify_windows_rows_are_read_on_the_selection_oMLX_ran(attns, monkeypatch, rows):
    """A verify window past 16 rows (oMLX 0.8.9's copies: up to 512) is not row-exact: it attends as a prompt chunk
    does, its blocks picked by the prefill's kernels, so qsa_rows reads them the same way: every row's records, the heads
    included, the general path's."""
    chunks, spans = (2600, rows), []
    fast = run(attns, monkeypatch, True, chunks, heads=True, window=True, spans=spans)
    assert spans[-1] == (2600, 2600 + rows, 2600 + rows) if rows >= 24 else True, spans
    slow = run(attns, monkeypatch, False, chunks, heads=True, window=True)
    same(fast, slow, chunks)
    assert np.isfinite(fast[1][("attn_hw", 0)]).all()
