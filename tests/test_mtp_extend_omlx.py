"""patch_mtp_next's and patch_mtp_reconcile's wrappers on oMLX's own ``extend`` (its MTP patch's, where a request joins a
batch that decodes with MTP) over mlx-lm's own GenerationBatch and a tiny llama: each reply's last token, which oMLX feeds
there, is recorded and steered as any other. The MTP states are set by hand (the llama has no MTP head): what a verify
window that rejected its last draft leaves. Skipped unless omlx is importable (run it under the app's Python):

    PYTHONPATH=.venv/lib/python3.11/site-packages scripts/omlx-python -m pytest -q tests/test_mtp_extend_omlx.py
"""
from collections import deque
from types import SimpleNamespace

import mlx.core as mx
import pytest

pytest.importorskip("omlx.patches")
import omlx.scheduler  # noqa: E402,F401  its cache classes, before a cache is made

from mlx_lm.generate import GenerationBatch  # noqa: E402
from mlx_lm.models.cache import make_prompt_cache  # noqa: E402
from omlx.patches.mlx_lm_mtp import batch_generator as bg  # noqa: E402
from metalscope import config, steer  # noqa: E402
from metalscope.live import TraceManager  # noqa: E402
from metalscope.omlx import patches, patches_mtp  # noqa: E402
from metalscope.store import Trace  # noqa: E402
from tests.helpers import Tok, projected_llama  # noqa: E402
from tests.hosted_helpers import wait_saved  # noqa: E402
from tests.test_live import _same_records  # noqa: E402
from tests.test_steer import install_vector  # noqa: E402

A, B = [t % 90 + 1 for t in range(40)], [t * 7 % 90 + 1 for t in range(33)]
SAID, DRAFT = {"a": [70, 71, 72], "b": [60, 61, 62]}, 9        # what was accepted, the third in place of a draft


@pytest.fixture
def patched(monkeypatch):
    """oMLX's MTP patch and metalscope's on it, all taken off after the test; which of oMLX's three ways to feed those
    tokens ran."""
    bg.apply()
    for name in ("next", "extend"):
        monkeypatch.setattr(GenerationBatch, name, getattr(GenerationBatch, name))
    for name in ("_set_singleton_mrope_delta", "_set_batched_mrope_deltas", "_reconcile_mtp_to_standard"):
        monkeypatch.setattr(bg, name, getattr(bg, name))
    for obj, name in ((GenerationBatch, "next"), (bg, "rows"), (bg, "reconcile")):
        monkeypatch.setattr(obj, f"_metalscope_patched_patch_mtp_{name}", False, raising=False)
    monkeypatch.setattr(patches, "APPLIED", set())
    patches_mtp.patch_mtp_next()
    patches_mtp.patch_mtp_rows(bg)
    patches_mtp.patch_mtp_reconcile(bg)
    ways = set()

    def noted(name, orig):
        def way(*a):
            done = orig(*a)
            if done:
                ways.add(name)
            return done
        return way
    for name in ("_feed_batch_mains_to_standard", "_feed_next_main_to_standard", "_reconcile_mtp_to_standard"):
        monkeypatch.setattr(bg, name, noted(name, getattr(bg, name)))
    return ways


def _model():
    """The llama as oMLX's verify call wants it: its logits and hidden states with ``return_hidden``."""
    model = projected_llama()
    model.set_dtype(mx.float32)

    class Verifying(type(model)):
        def __call__(self, inputs, cache=None, return_hidden=False, **_):
            out = super().__call__(inputs, cache=cache)
            return SimpleNamespace(logits=out, hidden_states=out) if return_hidden else out
    model.__class__ = Verifying
    model._omlx_mtp_decode_enabled = True
    return model


def _serve(monkeypatch, home, prompts, ends, steered, joins=True):
    """``prompts`` ({rid: ids}) decoded together: a window whose last draft is rejected, then (``joins``) a request that
    joins, else the token in the draft's place fed as a decode step; then two steps. ``ends``: what is queued at the
    join, "fed" nothing, "queued" two tokens (oMLX reads the whole history again). ({rid: trace}, {rid: its RequestTrace})"""
    model, mgr = _model(), TraceManager()
    monkeypatch.setattr(patches, "MANAGER", mgr)
    monkeypatch.setattr(patches_mtp, "MANAGER", mgr)
    tracer = mgr.attach(model, "tiny", Tok())
    uids = {rid: n for n, rid in enumerate(prompts)}
    monkeypatch.setattr(patches._current, "scheduler",
                        SimpleNamespace(uid_to_request_id={**{n: r for r, n in uids.items()}, 9: "new"}, requests={}),
                        raising=False)

    def ran(rids, fn, phase="decode"):
        mgr.rows_for(tracer, rids, phase)
        try:
            return fn()
        finally:
            mgr.clear_rows(tracer)

    def batch_of(rid, uid, ids):
        cache = make_prompt_cache(model)
        ran([rid], lambda: mx.eval(model(mx.array([ids[:-1]]), cache=cache)), "prefill")
        cache = [type(c).merge([c]) for c in cache]
        return ran([rid], lambda: GenerationBatch(
            model, [uid], mx.array(ids[-1:]), cache, [list(ids[:-1])], [None], lambda lp: mx.argmax(lp, axis=-1), [[]],
            [SimpleNamespace(matcher=lambda: None)], [100]))
    for rid, ids in prompts.items():
        mgr.register(rid, "on", {}, model=model, steer=steer.parse_header("calm@0.5") if steered else None)
        mgr.note_prompt(rid, len(ids))
    rids = list(prompts)
    batch = batch_of(rids[0], 0, prompts[rids[0]])
    for rid in rids[1:]:
        GenerationBatch.extend(batch, batch_of(rid, uids[rid], prompts[rid]))
    ran(rids, lambda: mx.eval(model(mx.array([[*SAID[r][:2], DRAFT] for r in rids]), cache=batch.prompt_cache,
                                    return_hidden=True)))
    for c in batch.prompt_cache:
        c.trim(1)
    for row, rid in zip(batch.tokens, rids):
        row += SAID[rid][:2]
    batch._next_tokens, batch._next_logprobs = mx.array([SAID[r][2] for r in rids]), [mx.zeros(100) for _ in rids]
    if joins:
        rest = [(5, mx.zeros(100), "draft")] if ends == "queued" else []
        states = {uids[r]: bg._MtpState(uid=uids[r], chain=True, next_main=mx.array([SAID[r][2]], mx.uint32), queue=deque(
            [(SAID[r][2], mx.zeros(100), "verify"), *rest] if rest else [])) for r in rids}
        if len(rids) == 1:
            batch._omlx_mtp_state = states[0]
        else:
            batch._omlx_mtp_batch_state = bg._MtpBatchState(states=states)
        batch.extend(batch_of("new", 9, [3, 1, 4, 1, 5]))
        assert getattr(patches._current, "outer_rows", None) is None and not tracer.capture.active
        if ends == "fed":
            batch.tokens[:len(rids)] = [row + SAID[r][2:] for row, r in zip(batch.tokens, rids)]   # as its next() says
    else:
        ran(rids, batch._step)
    now = rids + ["new"] * joins
    assert len(batch.uids) == len(now)
    while len(batch.tokens[0]) < len(prompts[rids[0]]) + 5:
        ran(now, batch._step)
    out, kept = {}, {r: mgr.requests[r] for r in rids}
    for n, rid in enumerate(rids):
        ids = batch.tokens[n]
        assert ids[:len(prompts[rid]) + 3] == prompts[rid] + SAID[rid]
        mgr.finish(rid, prompts[rid], ids[len(prompts[rid]):] + [0], tracer)
        wait_saved(mgr, n + 1)
        out[rid] = Trace.load(max((home / "traces").rglob("meta.json"), key=lambda p: p.stat().st_mtime_ns).parent)
    return out, kept


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("METALSCOPE_HOME", str(tmp_path))
    config.save_settings(mode="on", steer=True)
    install_vector()
    return tmp_path


@pytest.mark.parametrize("steered", [False, True])
@pytest.mark.parametrize("prompts", [dict(a=A), dict(a=A, b=B)], ids=["the one left of a batch", "a batch of two"])
def test_the_tokens_fed_as_a_request_joins_are_recorded_and_steered(patched, monkeypatch, home, prompts, steered):
    got, kept = _serve(monkeypatch, home, prompts, "fed", steered)
    assert patched == {"_feed_next_main_to_standard" if len(prompts) == 1 else "_feed_batch_mains_to_standard"}
    want, _ = _serve(monkeypatch, home, prompts, "fed", steered, joins=False)
    for rid, ids in prompts.items():
        t = got[rid]
        assert t.tokens[:len(ids) + 3] == ids + SAID[rid] and t.tokens == want[rid].tokens
        assert not t.meta.get("partial") and not kept[rid].steer_partial and kept[rid].steer_failed is None
        _same_records(t, want[rid], rid)


@pytest.mark.parametrize("prompts", [dict(a=A), dict(a=A, b=B)], ids=["the one left of a batch", "a batch of two"])
def test_a_history_read_again_as_a_request_joins_marks_the_trace(patched, monkeypatch, home, prompts):
    """Tokens still queued: oMLX reads each prompt and reply again. No row keeps the rejected draft's records."""
    got, kept = _serve(monkeypatch, home, prompts, "queued", True)
    assert patched == {"_reconcile_mtp_to_standard"}
    want, _ = _serve(monkeypatch, home, prompts, "fed", True, joins=False)
    for rid, ids in prompts.items():
        assert kept[rid].steer_partial and "so far again" in got[rid].meta["partial"][0]
        n = len(ids) + 2                                                          # the row of the draft's place
        norm = [t.get("resid_norm", 0)[n] for t in (got[rid], want[rid])]
        assert abs(norm[0] - norm[1]) < 1e-3
