"""A saved reply's live events rebuilt (livestream.replay), and the routes that list saved replies and serve their
events (/scope/api/replies, /scope/api/traces/ID/events): the events equal what a subscriber asking for everything
received while the reply ran (prefill events aside: the prompt's chunks are not kept)."""

import asyncio
import json

import mlx.core as mx

from metalscope import config
from metalscope.live import TraceManager
from metalscope.livestream import replay
from metalscope.store import Trace, read_index
from tests.helpers import Tok, tiny_llama, tiny_moe
from tests.hosted_helpers import drain, wait_saved

ALL = dict(experts=True, lens=True, writes=True)


def js(events):
    """As a client reads them (tuples and lists alike)."""
    return json.loads(json.dumps(events))


def rebuilt(tracer, **asks):
    """The newest saved reply's events, rebuilt."""
    entry = read_index()[0]
    return js(replay(Trace.load(entry["path"]), tracer, entry["id"], **(asks or ALL)))


def received(loop, q):
    return js([e for e in drain(loop, q) if e["type"] != "prefill"])


class SpecialTok(Tok):
    all_special_ids = [7]


def omlx_reply(make=tiny_llama, tok=None, reply=(11, 7, 12, 13), mtp=False, stop=None, asks=ALL):
    """A traced reply on the oMLX path (close_step): the prompt in one chunk without its last token, then one token a
    step (``mtp``: the windows of test_live's MTP test, a draft rejected; ``stop``: a stop token fed after the reply),
    with a subscriber asking ``asks``. The live events, the tracer, the manager."""
    from mlx_lm.models.cache import make_prompt_cache
    config.save_settings(mode="on")
    model = make()
    model._omlx_mtp_decode_enabled = mtp
    mgr = TraceManager()
    tracer = mgr.attach(model, "tiny", tok or Tok())
    loop = asyncio.new_event_loop()
    q = mgr.hub.subscribe(loop, None, **asks)
    mgr.register("r1", "on", dict(client="pi-1", conversation="c", turn=2), model=model)
    prompt = list(range(1, 21)) if mtp else [1, 5, 9]
    if stop is not None:
        mgr.note_prompt("r1", len(prompt), {stop})
    cache = make_prompt_cache(model)

    def fwd(ids):
        mgr.rows_for(tracer, ["r1"])
        out = model(mx.array([ids]), cache=cache)
        mgr.clear_rows(tracer)
        return [int(v) for v in mx.argmax(out[0], axis=-1).tolist()]
    fwd(prompt[:-1])
    if mtp:
        g0 = fwd(prompt[-1:])[0]
        w1 = fwd([g0, 5, 6])                          # draft 5 accepted, draft 6 rejected
        for c in cache:
            c.trim(1)
        w2 = fwd([w1[1], 7, 8])
        outputs = [g0, 5, w1[1], 7, 8, w2[2]]
    else:
        # The last token is never fed, unless a stop token follows it (fed once more, then dropped).
        for t in [prompt[-1], *reply[:-1]] + ([reply[-1], stop] if stop is not None else []):
            fwd([t])
        outputs = list(reply)
    mgr.finish("r1", prompt, outputs, tracer)
    wait_saved(mgr, 1)
    return received(loop, q), tracer, mgr


def test_a_saved_reply_replays_as_the_live_stream_sent_it_with_its_lens(home):
    """A dense model: every token's p, alts, entropy, the lens's top 1 a layer and each layer's top 10, the writes and
    their shares; the start (model, conversation, turn), the end (trace id, n_tokens, text), in order."""
    live, tracer, _ = omlx_reply(tok=Tok())
    tokens = [e for e in live if e["type"] == "token"]
    assert [e["id"] for e in tokens] == [11, 7, 12, 13] and all(e["lens10"] and e["writes"] for e in tokens)
    assert live[0]["model"] == "tiny" and live[-1]["type"] == "end"
    assert rebuilt(tracer) == live
    entry = read_index()[0]
    assert entry["replay"] and entry["rid"] == "r1" and live[-1]["trace_id"] == entry["id"]


def test_a_special_token_is_counted_not_announced_in_the_replay_too(home):
    live, tracer, _ = omlx_reply(tok=SpecialTok())
    assert [(e["i"], e["id"]) for e in live if e["type"] == "token"] == [(0, 11), (2, 12), (3, 13)]
    assert rebuilt(tracer) == live


def test_each_ask_left_out_is_left_out_of_the_replay(home):
    """A subscriber that asked for nothing: no lens10, no writes, no experts; the replay asked the same agrees."""
    live, tracer, _ = omlx_reply(make=tiny_moe, asks={})
    assert not any(k in e for e in live for k in ("lens10", "writes", "experts"))
    assert rebuilt(tracer, experts=False) == live


def test_a_routed_reply_replays_each_tokens_own_routing(home):
    """A MoE model: each fed token's experts are those of the forward it was fed into; the last, never fed, has none."""
    live, tracer, _ = omlx_reply(make=tiny_moe)
    tokens = [e for e in live if e["type"] == "token"]
    assert all("experts" in e for e in tokens[:-1]) and "experts" not in tokens[-1]
    assert rebuilt(tracer) == live


def test_an_mtp_reply_replays_as_mtp_live_announced_it(home):
    """MTP verify windows, a draft rejected: the saved rows are the kept tokens' forwards, so one step a row gives
    what MtpLive gave, every token's dist, lens, writes and routing (here the last token was never fed)."""
    live, tracer, _ = omlx_reply(make=tiny_moe, mtp=True)
    tokens = [e for e in live if e["type"] == "token"]
    assert len(tokens) == 6 and all("experts" in e and e["lens10"] and e["writes"] for e in tokens[:-1])
    assert rebuilt(tracer) == live


def test_a_stop_token_fed_once_more_differs_only_in_the_last_tokens_routing(home):
    """GLM-4.5: the stop token was fed after the last token, so the last token's forward ran (its routing went out
    live) but the trace keeps no row past the reply: the replay's last token has no experts; all else agrees."""
    live, tracer, _ = omlx_reply(make=tiny_moe, stop=63)
    got = rebuilt(tracer)
    last = [e for e in live if e["type"] == "token"][-1]
    assert [e["id"] for e in live if e["type"] == "token"] == [11, 7, 12, 13] and "experts" in last
    for k in ("experts", "expert_w", "expert_k"):
        last.pop(k)
    assert got == live


def test_a_capped_reply_replays_the_tokens_it_kept_and_the_whole_end(home, monkeypatch):
    """Past the cap the trace keeps no rows: the replay announces the kept tokens, the end is the whole reply's (as
    it went out), and capped follows it, as live."""
    from metalscope import live as live_mod
    monkeypatch.setattr(live_mod, "TRACE_MAX_BYTES", 4 * 296)     # the prompt chunk (2) and two decode steps
    live, tracer, _ = omlx_reply(make=tiny_moe, reply=(11, 12, 13, 14, 15))
    t = Trace.load(read_index()[0]["path"])
    assert t.meta["capped"] == 4 and live[-1] == dict(type="capped", rid="r1", client="pi-1", tokens=1)
    got = rebuilt(tracer)
    assert [e["id"] for e in got if e["type"] == "token"] == [11]
    assert got == [e for e in live if e["type"] != "token" or e["i"] < 1]
    assert got[-2]["n_tokens"] == 5 and got[-2]["text"] == "<11><12><13><14><15>"


# -- ds4: filed by position


def ds4_run(tmp_path, write, rid="rid-1"):
    """A ds4 request whose capture ``write(ScopeWriter)`` writes, with a subscriber asking for everything."""
    from metalscope.hosted.backend import Run
    from tests.test_ds4 import tracer
    config.save_settings(mode="on")
    mgr, t = TraceManager(), tracer()
    mgr.tracers[id(t)] = t
    loop = asyncio.new_event_loop()
    q = mgr.hub.subscribe(loop, None, **ALL)
    mgr.register(rid, "on", dict(conversation="c", turn=1, client="pi-2", model="tiny-ds4"))
    path = tmp_path / "r.bin"
    write(path)
    run = Run(rid, t, path, manager=mgr)
    run.pump()
    run.finish(True)
    wait_saved(mgr, 1)
    loop.run_until_complete(asyncio.sleep(0.05))
    return received(loop, q), t


def test_a_ds4_reply_replays_with_its_stop_token_counted(tmp_path):
    """Prompt chunks, a step a reply token, the stop token (0, special) last and never fed."""
    from tests.test_ds4 import write_request
    live, t = ds4_run(tmp_path, lambda p: write_request(p, [1, 2, 3, 4, 5, 6], [11, 12, 13, 0]))
    assert [e["id"] for e in live if e["type"] == "token"] == [11, 12, 13] and live[-1]["n_tokens"] == 4
    assert rebuilt(t) == live


def test_a_ds4_reply_past_a_reused_prompt_prefix_replays(tmp_path):
    """ds4 reused the first 6 prompt rows (read_from 6): its rows start there, and the reply replays as usual."""
    from tests.test_ds4 import ScopeWriter

    def write(path):
        prompt, replies = list(range(1, 11)), [11, 12, 13, 0]
        w = ScopeWriter(path, [0, 4, 5])
        w.prompt(prompt)
        w.step(6, prompt[6:], out_top=replies[0])
        for j, tok in enumerate(replies[:-1]):
            w.step(len(prompt) + j, [tok], out_top=replies[j + 1])
        w.end(replies)
    live, t = ds4_run(tmp_path, write)
    assert Trace.load(read_index()[0]["path"]).read_from == 6
    assert [e["id"] for e in live if e["type"] == "token"] == [11, 12, 13]
    assert rebuilt(t) == live


def test_a_ds4_reply_with_its_j_lens_and_an_mtp_verify_replays(tmp_path):
    """Both lenses (the J-lens's words, the logit lens's beside them) and a verify forward that kept two rows."""
    from tests.test_ds4 import ScopeWriter

    def write(path):
        w = ScopeWriter(path, [0, 5], jlens=[0, 4])
        w.prompt([1, 2, 3])
        w.step(0, [1, 2, 3], out_top=11)
        w.step(3, [11, 12], out_top=[12, 13], head_rows=2)
        w.step(5, [13], out_top=0)
        w.end([11, 12, 13, 0])
    live, t = ds4_run(tmp_path, write)
    first = [e for e in live if e["type"] == "token"][0]
    assert first["lens_by"] == "jlens" and first["lens_logit"] and first["lens10_logit"]
    assert rebuilt(t) == live


def test_text_ds4_inserted_into_the_reply_replays_as_it_went_out(tmp_path):
    """A tool-error suffix ds4 fed mid-reply (meta inserted): one step, not announced, live and replayed alike."""
    import struct
    from tests.test_ds4 import ScopeWriter

    def write(path):
        w = ScopeWriter(path, [0])
        w.prompt([1, 2, 3])
        w.step(0, [1, 2, 3], out_top=11)
        w.step(3, [11], out_top=12)
        w.rec(b"SUFX", struct.pack("<II", 4, 2))
        w.step(4, [50, 51], out_top=13)
        w.step(6, [13], out_top=0)
        w.end([11, 50, 51, 13, 0])
    live, t = ds4_run(tmp_path, write)
    assert Trace.load(read_index()[0]["path"]).meta["inserted"] == [[4, 2]]
    assert rebuilt(t) == live


# -- the routes


def test_the_replies_route_lists_the_newest_replayable_chats_of_the_models_loaded_here(home):
    """Oldest first, at most ``last`` (5 by default, 1 to 20): only replies saved with their read-outs (``replay``), of
    a model loaded here, not an automated run's."""
    from metalscope.live import MANAGER
    from tests.helpers import scope_client
    (home / "traces").mkdir()
    lines = []
    for i in range(9):
        path = home / "traces" / f"t{i}"
        path.mkdir()
        lines.append(dict(id=f"t{i}", rid=f"rid-{i}", path=str(path), time=100 + i, model="tiny", conversation="c",
                          turn=i, client="pi-1", generated_tokens=10 + i, replay=True))
    lines[8].update(replay=False)                          # saved before the read-outs were kept
    lines[7].update(client="calibrate-x")                  # an automated run
    lines[6].update(model="other")                         # a model not loaded here
    lines[5].update(client=None)                           # no client: a chat
    config.index_path().write_text("".join(json.dumps(e) + "\n" for e in lines))
    t = MANAGER.attach(tiny_llama(), "/models/tiny", Tok())  # oMLX names a model by its path
    try:
        c = scope_client()
        got = c.get("/scope/api/replies").json()["replies"]
        assert [r["id"] for r in got] == ["t1", "t2", "t3", "t4", "t5"]
        assert got[-1] == dict(id="t5", rid="rid-5", model="tiny", conversation="c", turn=5, started=105, n_tokens=15)
        assert [r["id"] for r in c.get("/scope/api/replies", params=dict(last=2)).json()["replies"]] == ["t4", "t5"]
        assert len(c.get("/scope/api/replies", params=dict(last=20)).json()["replies"]) == 6
        for bad in (0, 21):
            assert c.get("/scope/api/replies", params=dict(last=bad)).status_code == 400
    finally:
        MANAGER.tracers.pop(id(t.model), None)
    assert scope_client().get("/scope/api/replies").json() == dict(replies=[])         # nothing loaded


def test_the_events_route_serves_a_saved_reply_as_the_live_stream_sent_it(home):
    """Its events with the asks a subscriber passes; 404 for an unknown trace, 409 for one saved without its
    read-outs or of a model not loaded here."""
    from metalscope.live import MANAGER
    from tests.helpers import scope_client
    live, tracer, mgr = omlx_reply(make=tiny_moe)
    entry = read_index()[0]
    c = scope_client()
    url = f"/scope/api/traces/{entry['id']}/events"
    assert c.get(url).status_code == 409                                              # its model is not loaded here
    MANAGER.tracers[id(tracer.model)] = tracer
    try:
        got = c.get(url, params=ALL).json()["events"]
        assert got == live and got[0]["rid"] == "r1" and got[0]["client"] == "pi-1"
        assert got[-1] == dict(type="end", rid="r1", client="pi-1", trace_id=entry["id"], n_tokens=4,
                               text="<11><7><12><13>")
        plain = c.get(url).json()["events"]
        assert [e["id"] for e in plain if e["type"] == "token"] == [11, 7, 12, 13]
        assert not any(k in e for e in plain for k in ("experts", "lens10", "writes"))
        assert c.get("/scope/api/traces/nope/events").status_code == 404
        index = config.index_path()
        index.write_text("".join(json.dumps(dict(json.loads(l), replay=False)) + "\n" for l in index.read_text().splitlines()))
        r = c.get(url)
        assert r.status_code == 409 and r.json()["detail"] == "this reply was saved without its read-outs"
    finally:
        MANAGER.tracers.pop(id(tracer.model), None)


def test_a_hosted_trace_keeps_no_read_out_or_attention_of_its_prompt_chunks(tmp_path):
    """A ds4 / llama-server prompt in chunks, each chunk's last row read by the head: only the rows from the prompt's
    last on (those that chose reply tokens) are filed with read-outs and attention (livestream.HEAD_KINDS), so the
    prompt counts no fill against the cap; the saved prompt rows are -1 / NaN, meta attn_layers names the layers, and
    the reply replays as it went out, its attention and prompt event included."""
    from metalscope.hosted.backend import Run
    from metalscope.livestream import HEAD_KINDS
    from tests.test_ds4 import tracer, write_request
    config.save_settings(mode="on")
    mgr, t = TraceManager(), tracer()
    mgr.tracers[id(t)] = t
    loop = asyncio.new_event_loop()
    q = mgr.hub.subscribe(loop, None, attn=True, **ALL)
    mgr.register("r", "on", dict(client="pi-2", model="tiny-ds4"))
    path, prompt, replies = tmp_path / "r.bin", list(range(1, 11)), [11, 12, 13, 0]
    write_request(path, prompt, replies, attn=[1, 3])
    run = Run("r", t, path, manager=mgr, asked=("attn",))
    run.pump()
    rt = mgr.requests["r"]
    first = {k: min(rt.step_pos[s] for s, *_ in ps) for k, ps in rt.parts.items()}
    heads = [k for k in first if k.split("/")[0] in HEAD_KINDS]
    assert {k.split("/")[0] for k in heads} == HEAD_KINDS - {"jlens_ids", "jlens_logp"}
    assert all(first[k] == len(prompt) - 1 for k in heads) and first["input_ids/-1"] == 0
    run.finish(True)
    wait_saved(mgr, 1)
    entry = read_index()[0]
    trace = Trace.load(entry["path"])
    assert trace.meta["attn_layers"] == [1, 3]
    assert (trace.get("logit_ids")[:9] == -1).all() and (trace.get("logit_ids")[9:, 0] >= 0).all()
    assert (trace.get("attn_src", 3)[:9] == -1).all() and (trace.get("attn_src", 3)[9:, 0] >= 0).all()
    live = received(loop, q)
    assert [e["type"] for e in live][:2] == ["start", "prompt"] and all("attn" in e for e in live if e["type"] == "token")
    assert js(replay(trace, t, entry["id"], attn=True, **ALL)) == live


class Reads(dict):
    """A trace's arrays that note each one read."""

    def __init__(self, arrays):
        super().__init__(arrays)
        self.read = []

    def __getitem__(self, key):
        self.read.append(key)
        return super().__getitem__(key)


def test_a_replay_reads_only_the_kinds_its_asks_need_once_each_and_lazily_from_disk(home):
    """Asking nothing reads the read-outs a token event carries (the output's top 10, the lenses' top 1), not the
    routing, the lenses' top 10 or the writes; asking all reads those too; each array once. A trace opened lazily
    (store.Trace.opened: the route's) replays the same as one loaded whole."""
    from metalscope.livestream import replay_kinds
    live, tracer, _ = omlx_reply(make=tiny_moe, asks={})
    entry = read_index()[0]
    trace = Trace.load(entry["path"])
    trace.arrays = Reads(trace.arrays)
    assert js(replay(trace, tracer, entry["id"])) == live
    assert {k.split("/")[0] for k in trace.arrays.read} == {"logit_ids", "logit_logp", "logit_entropy", "lens_ids"}
    trace.arrays.read.clear()
    everything = js(replay(trace, tracer, entry["id"], **ALL))
    assert len(trace.arrays.read) == len(set(trace.arrays.read))
    assert {k.split("/")[0] for k in trace.arrays.read} == {k.split("/")[0] for k in trace.arrays} - {"input_ids"}
    assert {k.split("/")[0] for k in trace.arrays} - {"input_ids"} <= replay_kinds(**ALL)
    with Trace.opened(entry["path"]) as lazy:
        assert js(replay(lazy, tracer, entry["id"], **ALL)) == everything
        assert js(replay(lazy, tracer, entry["id"])) == live


def test_a_reply_missing_its_conversations_first_tokens_replays_without_its_attention(tmp_path):
    """meta tokens_cut (a prompt prefix served from a cache, not kept): the attention's sources are the whole
    conversation's positions, the prompt the trace keeps starts later, so the replay sends no prompt event and no
    token's attention; all else as without the ask."""
    from tests.test_ds4 import write_request
    _, t = ds4_run(tmp_path, lambda p: write_request(p, list(range(1, 11)), [11, 12, 13, 0], attn=[1, 3]))
    entry = read_index()[0]
    trace = Trace.load(entry["path"])
    whole = js(replay(trace, t, entry["id"], attn=True, **ALL))
    assert whole[1]["type"] == "prompt" and all("attn" in e for e in whole if e["type"] == "token")
    trace.meta["tokens_cut"] = 4
    cut = js(replay(trace, t, entry["id"], attn=True, **ALL))
    for e in whole:
        e.pop("attn", None)
    assert cut == js(replay(trace, t, entry["id"], **ALL)) == [e for e in whole if e["type"] != "prompt"]
