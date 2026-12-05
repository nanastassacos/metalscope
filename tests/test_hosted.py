"""The shared hosted/ code on an engine other than ds4: reading real captures llama-server's patch wrote (format 6,
families 3 and 4, no routing, the last layer not read), filing one as a trace (CHANGE 1: no router records with 0
experts a token), and the message for a layer the engine does not read (CHANGE 2)."""

import asyncio
import re
from pathlib import Path

import numpy as np
import pytest

from metalscope import config
from metalscope.ds4 import host as ds4_host
from metalscope.ds4.host import Ds4Host
from metalscope.hosted import frames
from metalscope.hosted.backend import HostedTracer, Run
from metalscope.hosted.frames import ScopeReader
from metalscope.live import TraceManager
from metalscope.store import Trace, read_index
from tests.hosted_helpers import wait_saved
from tests.test_ds4 import Tok
from tests.test_ds4_engine import FakeDs4, L, ScopeWriter

FIXTURES = Path(__file__).parent / "fixtures"
IM_END = 248046        # <|im_end|> in Qwen3.5's and Qwen3.6's vocabulary: the reply's stop token
LLAMA_PATCH = Path(frames.__file__).parents[1] / "llama" / "metalscope.patch"


class LlamaLike(Ds4Host):
    """A host as llama-server's will be, as far as the shared code reads it: reads no routing, leaves out the last
    layer. Its server answers as the stand-in ds4-server does (tokenize route, completions)."""
    name, server = "llama", "llama-server"
    routing, lookup, jlens = {}, {}, frozenset()
    max_lens = 0
    last_layer_read = False
    steer_from = 1
    short_sums = ""


class QwenTok(Tok):
    all_special_ids = [IM_END]


# ---------------------------------------------------------------- reading a real capture

@pytest.mark.parametrize("name, family, n_layer, n_expert, prompt, sampled", [
    ("llama-qwen35-2b.bin", "qwen35", 24, 0, 20, [822, 59904, IM_END]),
    ("llama-qwen35moe-35b.bin", "qwen35moe", 40, 256, 24, [IM_END]),
])
def test_a_llama_capture_reads_as_format_6(name, family, n_layer, n_expert, prompt, sampled):
    """Qwen3.5 2B and Qwen3.6 35B as the patched llama-server wrote them (step 1 and 2's runs): the header's family is
    the architecture, one stream, no experts a token, no lens; the last layer's norms are NaN (its output is not read)
    and layer 0's write norm too (the embedding is not read); END_ is the fed reply and the stop token after it."""
    r = ScopeReader(FIXTURES / name, "llama")
    steps = r.poll()
    h = r.header
    assert (h.family, h.n_layer, h.n_hc, h.n_embd, h.k, h.n_expert, h.lens) == (family, n_layer, 1, 2048, 0, n_expert, [])
    assert r.end is not None and r.end.finish == frames.DONE and r.end.stopped is None
    assert r.end.sampled == sampled and r.end.sampled[-1] == IM_END
    assert len(r.prompt) == prompt and r.rsum is None and r.logit_ids == [] and r.jlens == []
    fed = [int(t) for s in steps for t in s.tokens]
    assert fed == r.prompt + r.end.sampled[:-1]               # the stop token is sampled, never fed
    for st in steps:
        assert st.experts.shape == (n_layer, st.T, 0) and st.weights.shape == (n_layer, st.T, 0)
        assert np.isnan(st.stream_norm[-1]).all() and np.isfinite(st.stream_norm[:-1]).all()
        assert np.isnan(st.write_norm[0]).all() and np.isnan(st.write_norm[-1]).all()
        assert np.isfinite(st.write_norm[1:-1]).all()
        assert st.lens_ids is None and st.jlens_ids is None
        if st.R:                                              # a decode the head read: its output rows
            assert st.out_ids.shape == (st.R, h.topk) and st.out_entropy.shape == (st.R,)
            assert np.isnan(st.resid_norm[:, -1]).all() and np.isfinite(st.resid_norm[:, :-1]).all()
        else:                                                 # a prompt chunk with no output row: no head reads
            assert st.out_ids is None and st.resid_norm is None
    assert steps[0].R == 0 and all(st.R == 1 for st in steps[1:])
    assert steps[-1].out_ids[-1, 0] == IM_END                 # the last head row's likeliest token is the stop


def test_the_llama_patch_writes_the_families_the_reader_names():
    """llama-server's patch numbers a model by its architecture (MS_ARCHS) as frames.FAMILIES does, and lists the
    final norm its lenses read through for every family llama/host.py says reads a J-lens."""
    from metalscope.llama import host as llama_host
    added = "\n".join(ln[1:] for ln in LLAMA_PATCH.read_text().splitlines() if ln.startswith("+") and not ln.startswith("+++"))
    m = re.search(r"MS_ARCHS\[\] = \{(.*?)\n\};", added, re.S)
    assert m, f"no MS_ARCHS among {LLAMA_PATCH.name}'s added lines"
    rows = re.findall(r'\{ "(\w+)",\s*(\d+), MS_NORM_(\w+) \}', m[1])
    written = {int(i): a for a, i, _ in rows}
    assert written == {1: "qwen4exp", 3: "qwen35", 4: "qwen35moe"}
    assert all(frames.FAMILIES[i] == llama_host.FAMILIES[a] for i, a in written.items())     # the family, not the arch
    assert len(set(frames.FAMILIES.values())) == len(frames.FAMILIES)        # one id a family, across engines
    assert {llama_host.FAMILIES[a] for a, _, norm in rows if norm != "NONE"} == llama_host.HOST.jlens


# ---------------------------------------------------------------- CHANGE 1: no routing read, no router records

def test_a_capture_with_no_experts_files_no_router_records_so_no_routing_reaches_the_trace_or_the_stream(tmp_path):
    """The 2B's capture filed through Run: the trace has its tokens, stream and write norms (the last layer NaN) and
    the head's top 10, but no router_ids / router_probs (empty ones would be filed as routing, and the live stream
    would report expert_k = 0), so no routing meta and no experts in the stream's tokens."""
    config.save_settings(mode="on")
    mgr = TraceManager()
    t = HostedTracer(LlamaLike(), "q2b-llama", QwenTok(), "qwen35", 24, 1, 2048, 0, 0)
    mgr.tracers[id(t)] = t
    loop = asyncio.new_event_loop()
    q = mgr.hub.subscribe(loop, None)
    mgr.register("rid-llama", "on", dict(conversation="c1", turn=1, client="pi-1"))
    path = tmp_path / "r.bin"
    path.write_bytes((FIXTURES / "llama-qwen35-2b.bin").read_bytes())
    run = Run("rid-llama", t, path, manager=mgr)
    run.pump()
    run.finish(True)
    wait_saved(mgr, 1)
    loop.run_until_complete(asyncio.sleep(0.05))
    events = []
    while not q.empty():
        events.append(q.get_nowait())
    (entry,) = read_index()
    tr = Trace.load(entry["path"])
    assert len(tr.tokens) == 20 + 2 and tr.prompt_len == 20 and tr.meta["adapter"] == "llama"
    assert "router_ids" not in tr.kinds() and "router_probs" not in tr.kinds()
    assert "routing" not in tr.meta and not entry["experts"] and not tr.meta.get("partial")
    assert np.isnan(tr.get("hc_stream_norm", 23)).all() and np.isfinite(tr.get("hc_stream_norm", 22)).all()
    tokens = [e for e in events if e["type"] == "token"]
    assert [e["id"] for e in tokens] == [822, 59904]
    assert not any(k in e for e in tokens for k in ("experts", "expert_w", "expert_k"))


# ---------------------------------------------------------------- CHANGE 2: the layer the engine does not read

@pytest.fixture
def engine_on(monkeypatch, tmp_path):
    """A HostedEngine on ``host`` in front of the stand-in server, whose residual sums leave out the last layer (as
    llama-server's: RSUM count 0, its rows NaN)."""
    from metalscope.hosted import engine as E, vocab
    from tests.test_ds4_engine import E as E_, HC, V

    class Vocab:
        def decode(self, ids):
            return ""

        def __len__(self):
            return V

    monkeypatch.setattr(ds4_host, "model_shape", lambda _g: dict(family="qwen35", n_layer=L, n_hc=HC, n_embd=E_, k=0,
                                                                  n_expert=0))
    monkeypatch.setattr(vocab, "tokenizer_for", lambda _g, _cache: Vocab())
    monkeypatch.setattr(E, "read_gguf_meta", lambda _g: {"tokenizer.ggml.eos_token_id": 0})
    rsum = ScopeWriter.rsum

    def without_the_last(self, sink, n, total, last):
        n, total, last = list(n), np.array(total), np.array(last)
        n[-1], total[-1], last[-1] = 0, 0.0, np.nan
        rsum(self, sink, n, total, last)
    monkeypatch.setattr(ScopeWriter, "rsum", without_the_last)

    def make(host):
        return E.HostedEngine(host, "tiny", tmp_path / "m.gguf", "http://server",
                              transport=__import__("httpx").MockTransport(FakeDs4()))
    return make


def test_asking_for_the_last_layer_where_it_is_not_read_says_so(engine_on):
    eng = engine_on(LlamaLike())
    mean, last = eng.residuals([[5, 6, 7, 8, 9, 10]], [1, L - 2], sink=4)
    assert np.isfinite(mean).all() and np.isfinite(last).all()
    with pytest.raises(RuntimeError, match=rf"^llama does not read layer {L - 1}, the last \(its output is not in the "
                                           rf"capture\): measure at layers 0 to {L - 2}$"):
        eng.residuals([[5, 6, 7, 8, 9, 10]], [1, L - 1], sink=4)


def test_concept_learn_reads_and_steers_where_the_host_can(engine_on):
    """The engine takes the host's limits (concepts/run.py profile, learn/gpu.py sweep): llama.cpp reads layers 0 to
    n-2 and steers from layer 1, and its host measures the served model (measure_served), as ds4's does."""
    from metalscope.llama.host import HOST as llama
    assert (llama.last_layer_read, llama.steer_from) == (False, 1) and "measure_served" in llama.caps
    assert (LlamaLike.last_layer_read, LlamaLike.steer_from) == (llama.last_layer_read, llama.steer_from)
    eng = engine_on(LlamaLike())
    assert eng.residual_layers() == list(range(L - 1)) and eng.steer_from == 1
    eng = engine_on(ds4_host.HOST)
    assert eng.residual_layers() == list(range(L)) and eng.steer_from == 0 and "measure_served" in ds4_host.HOST.caps


def test_a_short_sum_on_ds4_keeps_its_own_message(engine_on):
    eng = engine_on(ds4_host.HOST)
    with pytest.raises(RuntimeError, match=r"^ds4 summed fewer than the prompt's 2 rows at layers \[5\] \(a V4.1 "):
        eng.residuals([[5, 6, 7, 8, 9, 10]], [1, L - 1], sink=4)
