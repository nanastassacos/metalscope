"""A saved reply's live events rebuilt (livestream.replay), and the routes that list saved replies and sessions and serve
their events (/scope/api/replies, /scope/api/sessions, /scope/api/traces/ID/events): the events equal what a subscriber asking for everything
received while the reply ran (prefill events aside: the prompt's chunks are not kept)."""

import asyncio
import json

import mlx.core as mx
import numpy as np

from metalscope import config
from metalscope.live import TraceManager
from metalscope.livestream import replay
from metalscope.store import Trace, read_index
from tests.helpers import SizedTok, Tok, tiny_llama, tiny_moe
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
    assert entry["replay"] and entry["rid"] == "r1" and live[-1]["trace_id"] == entry["id"] and entry["engine"] == "omlx"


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
    for k in ("experts", "expert_w", "expert_k", "expert_layers"):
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
    assert rebuilt(t) == live and read_index()[0]["engine"] == "ds4"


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


def test_the_replies_route_lists_one_sessions_replies(home):
    """With ``conversation`` (and ``client``): that session's alone, of any model that opens here (one not loaded with
    its vocabulary table too), up to SESSION_REPLIES_MAX; no client named: a session without one."""
    from metalscope import models
    from metalscope.live import MANAGER
    from metalscope.web import SESSION_REPLIES_MAX
    from tests.helpers import scope_client
    (home / "traces").mkdir()
    lines = []
    for i, (client, conv) in enumerate([("pi-1", "a"), ("pi-1", "b"), ("pi-2", "a"), ("pi-1", "a"), (None, "a"), ("pi-1", "a")]):
        (home / "traces" / f"t{i}").mkdir()
        lines.append(dict(id=f"t{i}", rid=f"rid-{i}", path=str(home / "traces" / f"t{i}"), time=100 + i, model="tiny",
                          conversation=conv, turn=1, client=client, generated_tokens=1, replay=True))
    lines[5].update(model="other")
    config.index_path().write_text("".join(json.dumps(e) + "\n" for e in lines))
    t = MANAGER.attach(tiny_llama(), "/models/tiny", Tok())
    try:
        c = scope_client()
        ids = lambda **q: [r["id"] for r in c.get("/scope/api/replies", params=dict(last=50, **q)).json()["replies"]]
        assert ids(client="pi-1", conversation="a") == ["t0", "t3"]
        assert ids(conversation="a") == ["t4"]
        assert [r["id"] for r in c.get("/scope/api/replies", params=dict(last=20)).json()["replies"]] == \
            ["t0", "t1", "t2", "t3", "t4"]                                                       # no session: loaded models'
        assert c.get("/scope/api/replies", params=dict(last=50)).status_code == 400                 # 20 without one
        assert c.get("/scope/api/replies", params=dict(last=SESSION_REPLIES_MAX + 1, conversation="a")).status_code == 400
        models.check_shape("other", models.shape_of(3, 1, 64))
        models.save_vocab("other", SizedTok())
        assert ids(client="pi-1", conversation="a") == ["t0", "t3", "t5"]
    finally:
        MANAGER.tracers.pop(id(t.model), None)


def test_the_placed_route_maps_a_context_to_the_replies_whose_fed_ids_begin_it(home):
    """/api/traces/ID/placed: lookup.placed of that reply's fed ids, an exact id prefix only, with the first position
    each read (and that reply's own). A sibling retry at the same place whose ids differ, another conversation's, a
    trace lacking its first tokens: not placed. That reply without its first tokens or its ids: 409."""
    from tests.helpers import scope_client
    (home / "traces").mkdir()
    ids = list(range(100, 120))
    rows = [("t0", "a", ids[:8], 5, {"read_from": 2}), ("t1", "a", ids[:5] + [7, 7, 7], 5, {}), ("t2", "b", ids[:12], 9, {}),
            ("t3", "a", ids[:12], 9, {"tokens_cut": True}), ("now", "a", ids, 14, {"read_from": 7}),
            ("cut", "a", ids, 14, {"tokens_cut": True})]
    lines = []
    for name, conv, fed, p, extra in rows:
        path = home / "traces" / name
        path.mkdir()
        (path / "meta.json").write_text(json.dumps(dict(tokens=fed, prompt_len=p, **extra)))
        lines.append(dict(id=name, path=str(path), conversation=conv, client="pi-1", prompt_tokens=p))
    (home / "traces" / "bare").mkdir()                     # no meta.json: no token ids
    lines.append(dict(id="bare", path=str(home / "traces" / "bare"), conversation="a", client="pi-1"))
    config.index_path().write_text("".join(json.dumps(e) + "\n" for e in lines))
    c = scope_client()
    assert c.get("/scope/api/traces/now/placed").json() == dict(replies=[dict(trace="t0", start=5, n=3, read_from=2)],
                                                                read_from=7, lenders=[dict(trace="t1", read_from=0, to=5),
                                                                                      dict(trace="t0", read_from=2, to=7)], heads_to=None)
    assert c.get("/scope/api/traces/cut/placed").status_code == 409
    assert c.get("/scope/api/traces/bare/placed").status_code == 409
    assert c.get("/scope/api/traces/nope/placed").status_code == 404


def test_a_reply_its_template_rendered_again_is_placed_by_its_prompt_and_lends_no_row_past_where_its_ids_part(home):
    """lookup.placed: an earlier reply whose prompt begins the context but whose own tokens the chat template rendered
    again (a token added after its first: Mistral's newline after [THINK]) placed ``exact: False``, ``n`` its span in
    the context, ``shift`` from where its tokens sit one later; an exact one as ever. A sibling of the same prompt that
    went another way, long or short (one token of it met again), not placed. lookup.lenders: its rows lent only up to
    where its ids part, none of its re-rendered tokens'."""
    from metalscope.lookup import lenders
    from tests.helpers import scope_client
    (home / "traces").mkdir()
    ids = list(range(100, 160))
    rows = [("t0", ids[:8], 5, 0), ("re", ids[:11] + ids[12:32], 10, 0), ("sib", ids[:11] + list(range(1, 21)), 10, 0),
            ("short", ids[:11] + [5, 112], 10, 0), ("now", ids, 50, 40)]
    lines = []
    for name, fed, p, rf in rows:
        path = home / "traces" / name
        path.mkdir()
        (path / "meta.json").write_text(json.dumps(dict(tokens=fed, prompt_len=p, read_from=rf)))
        lines.append(dict(id=name, path=str(path), conversation="a", client="pi-1", prompt_tokens=p))
    config.index_path().write_text("".join(json.dumps(e) + "\n" for e in lines))
    got = scope_client().get("/scope/api/traces/now/placed").json()
    assert got["replies"] == [dict(trace="t0", start=5, n=3, read_from=0),
                              dict(trace="re", start=10, n=22, read_from=0, exact=False, shift=[[12, 1]])]
    assert dict(trace="re", read_from=0, to=11) in got["lenders"] and max(x["to"] for x in got["lenders"]) == 11
    assert got["lenders"] == lenders(lines[-1], json.loads((home / "traces" / "now" / "meta.json").read_text()))


def test_prompt_rows_a_cache_served_are_lent_only_by_a_trace_of_the_same_tokens_model_engine_steer_and_layers(home):
    """lookup.lenders: for a reply whose prompt a cache served (read_from), the traces whose rows stand for those it did
    not read: the same conversation, model, engine, steer and attention layers, its own fed ids agreeing up to each row
    (``to``: where they part, at most read_from), each from its own read_from; the same prompt read whole (a sibling) or
    an earlier turn. Another steer, model, engine or layers, ids parting at once, a trace that read nothing before it:
    none. A reply that read its whole prompt: none asked."""
    from metalscope.lookup import lenders
    (home / "traces").mkdir()
    ids, L = list(range(100, 140)), [3, 7]
    rows = [("whole", ids, 0, {}, {}),                                  # the same prompt read whole: lends 0..29
            ("part", ids[:12] + [1] + ids[13:], 0, {}, {}),             # parts at 12: lends 0..11
            ("turn1", ids[:20], 4, {}, {}),                             # an earlier turn, read from 4: lends 4..19
            ("steered", ids, 0, {}, dict(steer="honesty:0.2")),
            ("model", ids, 0, {}, dict(model="other")),
            ("engine", ids, 0, {}, dict(engine="ds4")),
            ("layers", ids, 0, dict(attn_layers=[3]), {}),
            ("cut", ids, 0, dict(tokens_cut=True), {}),
            ("late", ids, 30, {}, {}),                                  # read nothing before 30 itself
            ("first", [5] + ids[1:], 0, {}, {}),                        # parts at 0
            ("now", ids, 30, {}, {})]
    lines = []
    for name, fed, rf, meta, entry in rows:
        path = home / "traces" / name
        path.mkdir()
        (path / "meta.json").write_text(json.dumps(dict(tokens=fed, prompt_len=35, read_from=rf, attn_layers=L) | meta))
        lines.append(dict(id=name, path=str(path), conversation="a", client=None, model="tiny", engine="omlx", steer=None,
                          prompt_tokens=35) | entry)
    config.index_path().write_text("".join(json.dumps(e) + "\n" for e in lines))
    now = lines[-1]
    meta = json.loads((home / "traces" / "now" / "meta.json").read_text())
    assert lenders(now, meta) == [dict(trace="whole", read_from=0, to=30), dict(trace="part", read_from=0, to=12),
                                  dict(trace="turn1", read_from=4, to=20)]
    assert lenders(now | dict(steer="honesty:0.2"), meta) == [dict(trace="steered", read_from=0, to=30)]
    assert lenders(now, meta | dict(read_from=0)) == []
    from tests.helpers import scope_client
    assert scope_client().get("/scope/api/traces/now/placed").json()["lenders"][0] == dict(trace="whole", read_from=0, to=30)


def test_a_lender_lends_the_rows_it_holds_under_the_same_steer_alone(home):
    """lookup.lenders: a lender's ``read_from`` is the first row it holds attention at (its attn_all_ent; the general
    path keeps a prompt's last rows alone), one holding none of the rows it would lend is left out (top's note then
    says the cache served them); one whose steer accepted, layers or positions differ from the reply's, the index's
    label the same, is left out too. Each meta.json is read again once it changed (store.meta_fields)."""
    from metalscope.lookup import lenders
    (home / "traces").mkdir()
    ids, L = list(range(100, 140)), [3, 7]
    steer = dict(label="calm@0.3", accepted="calm@0.3/8", layers=[8], positions="all")
    rows = [("tail", ids, 20, steer), ("none", ids, 35, steer), ("early", ids[:10] + [1] + ids[11:], 0, steer),
            ("other", ids, 0, steer | dict(accepted="calm@0.3/9", layers=[9])), ("now", ids, 30, steer)]
    lines = []
    for name, fed, held, st in rows:
        path = home / "traces" / name
        path.mkdir()
        (path / "meta.json").write_text(json.dumps(dict(tokens=fed, prompt_len=35, read_from=30 if name == "now" else 0,
                                                        attn_layers=L, steer=st)))
        np.savez_compressed(path / "arrays.npz", **{"attn_all_ent/-1": np.where(np.arange(40) >= held, 1.5, np.nan)})
        lines.append(dict(id=name, path=str(path), conversation="a", client=None, model="tiny", engine="omlx",
                          steer="calm@0.3", prompt_tokens=35))
    config.index_path().write_text("".join(json.dumps(e) + "\n" for e in lines))
    meta = json.loads((home / "traces" / "now" / "meta.json").read_text())
    assert lenders(lines[-1], meta) == [dict(trace="early", read_from=0, to=10), dict(trace="tail", read_from=20, to=30)]
    (home / "traces" / "tail" / "meta.json").write_text(json.dumps(dict(tokens=ids[:25], prompt_len=20, read_from=0,
                                                                        attn_layers=L, steer=steer)))
    assert lenders(lines[-1], meta)[1] == dict(trace="tail", read_from=20, to=25)


def test_a_failed_or_partial_steer_neither_lends_nor_borrows(home):
    """lookup.lenders: a trace whose steer failed or applied partly (meta steer ``failed``, ``partial``) lends no rows,
    listed before a valid lender or not, and a reply whose steer did borrows none; an older trace without the fields
    counts as applied whole. store.meta_fields carries both."""
    from metalscope.lookup import lenders
    from metalscope.store import meta_fields
    (home / "traces").mkdir()
    ids, L = list(range(100, 140)), [3, 7]
    steer = dict(label="calm@0.3", accepted="calm@0.3/8", layers=[8], positions="all")
    rows = [("ok", steer | dict(failed=None, partial=False)), ("failed", steer | dict(failed="no vector at L8")),
            ("partial", steer | dict(partial=True)), ("now", steer)]
    lines = []
    for name, st in rows:
        path = home / "traces" / name
        path.mkdir()
        (path / "meta.json").write_text(json.dumps(dict(tokens=ids, prompt_len=35, read_from=30 if name == "now" else 0,
                                                        attn_layers=L, steer=st)))
        np.savez_compressed(path / "arrays.npz", **{"attn_all_ent/-1": np.full(40, 1.5)})
        lines.append(dict(id=name, path=str(path), conversation="a", client=None, model="tiny", engine="omlx",
                          steer="calm@0.3", prompt_tokens=35))
    config.index_path().write_text("".join(json.dumps(e) + "\n" for e in lines))
    now, path = lines[-1], home / "traces" / "now"
    assert lenders(now, meta_fields(path)) == [dict(trace="ok", read_from=0, to=30)]
    for bad in (dict(failed="no vector at L8"), dict(partial=True)):
        (path / "meta.json").write_text(json.dumps(dict(tokens=ids, prompt_len=35, read_from=30, attn_layers=L,
                                                        steer=steer | bad)))
        assert {k: meta_fields(path)["steer"][k] for k in bad} == bad
        assert lenders(now, meta_fields(path)) == []


def test_sessions_group_the_index_by_client_and_conversation(home):
    """store.sessions: a session a client + conversation, automated runs' (any client but the old Pi extension's
    pi-<hex>: pi-edit-check too) and lines without a conversation left out, newest first; its oldest reply's title, times, turns, replies,
    tokens, the newest's context and model; live while a reply runs or one started lately; its newest replayable reply
    of a model loaded. The route: the same, capped; a model not loaded with a vocabulary table and a shape counts."""
    from metalscope.live import MANAGER
    from metalscope.store import SESSION_LIVE_S, is_automated, sessions
    assert [is_automated(c) for c in (None, "", "pi-1f3a9c0e", "pi-1", "pi-edit-check", "pi-x", "pi-", "bench")] == \
        [False, False, False, False, True, True, True, True]
    from tests.helpers import scope_client
    e = lambda i, client, conv, t, turn, **kw: dict(dict(id=f"t{i}", path="", time=t, model="tiny", conversation=conv, client=client,
                                                         turn=turn, title=f"m{i}", prompt_tokens=10 * i, generated_tokens=i, replay=True), **kw)
    entries = [e(6, "pi-1", "a", 600, 2, replay=False), e(5, "pi-2", "b", 500, 1), e(4, "pi-1", "a", 400, 2), e(3, "bench", "a", 300, 1), e(7, "pi-edit-check", "c", 250, 1),
               e(2, "pi-1", "a", 200, 1, title=""), e(1, "pi-1", "a", 100, 1), e(0, "pi-1", None, 50, 1)]
    got = sessions(entries, now=600 + SESSION_LIVE_S + 1)
    assert [(s["client"], s["id"]) for s in got] == [("pi-1", "a"), ("pi-2", "b")]
    assert got[0] == dict(id="a", client="pi-1", title="m1", first=100, last=600, turns=2, replies=4, written=13, context=60,
                          model="tiny", live=False, trace="t4")
    assert [s["live"] for s in sessions(entries, now=600 + SESSION_LIVE_S - 1)] == [True, False]
    assert [s["live"] for s in sessions(entries, now=10_000, running={("pi-2", "b")})] == [False, True]
    assert [s["trace"] for s in sessions(entries, now=0, loaded={"other"})] == [None, None]
    (home / "traces").mkdir()
    for x in entries:
        x["path"] = str(home / "traces" / x["id"])
        (home / "traces" / x["id"]).mkdir()
    config.index_path().write_text("".join(json.dumps(x) + "\n" for x in entries))
    t = MANAGER.attach(tiny_llama(), "/models/tiny", Tok())
    try:
        c = scope_client()
        assert [s["trace"] for s in c.get("/scope/api/sessions").json()["sessions"]] == ["t4", "t5"]
        assert [s["id"] for s in c.get("/scope/api/sessions", params=dict(last=1)).json()["sessions"]] == ["a"]
        for bad in (0, 201):
            assert c.get("/scope/api/sessions", params=dict(last=bad)).status_code == 400
    finally:
        MANAGER.tracers.pop(id(t.model), None)
    assert [s["trace"] for s in scope_client().get("/scope/api/sessions").json()["sessions"]] == [None, None]   # nothing loaded
    from metalscope import models
    assert not models.save_vocab("tiny", SizedTok()) and not models.models_dir().exists()      # no shape yet: no table
    models.check_shape("tiny", models.shape_of(3, 1, 64))
    assert [s["trace"] for s in scope_client().get("/scope/api/sessions").json()["sessions"]] == [None, None]
    models.save_vocab("tiny", SizedTok())
    assert [s["trace"] for s in scope_client().get("/scope/api/sessions").json()["sessions"]] == ["t4", "t5"]   # its table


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
        assert r.status_code == 409 and r.json()["detail"] == "this reply was saved without its readings"
    finally:
        MANAGER.tracers.pop(id(tracer.model), None)


# -- with its model not loaded: the checkpoint's vocabulary table (models.save_vocab)


def byte_tok(special=()):
    """A GGUF byte-level tokenizer (hosted/vocab) of the tiny models' 100 ids: 🥞's four bytes are ids 11, 7, 12 and
    13, every other id one ASCII character."""
    from metalscope.hosted.vocab import CONTROL, GgufTokenizer, _byte_decoder
    enc = {b: c for c, b in _byte_decoder().items()}
    raw = [48 + i % 75 for i in range(100)]
    for i, b in zip((11, 7, 12, 13), "🥞".encode()):
        raw[i] = b
    return GgufTokenizer([enc[b] for b in raw], [CONTROL if i in special else 1 for i in range(100)])


class Wrapped:
    """What oMLX's tokenizer offers (mlx_lm's TokenizerWrapper over an HF one): no len() of its own but its HF
    tokenizer's (``_tokenizer``), decode and convert_ids_to_tokens, no decode_bytes."""

    def __init__(self, g):
        self._tokenizer, self.all_special_ids = g, g.all_special_ids

    def decode(self, ids):
        return self._tokenizer.decode(ids)

    def convert_ids_to_tokens(self, i):
        return self._tokenizer._tokens[i]


def test_a_vocabulary_table_is_written_once_a_checkpoint_and_decodes_as_its_tokenizer(home):
    """Written on the writer's thread as a model attaches once its shape is recorded, and as its hooks install (where
    oMLX records it), not before: each id's text, a partial character's bytes (from the byte-level token, or a GGUF
    tokenizer's decode_bytes: the same), each served copy's specials; kept while current, a copy of the same
    checkpoint adding its own. Several ids decode as the tokenizer decodes them, 🥞 split over four too."""
    from metalscope import models
    g = byte_tok(special={0})
    mgr = TraceManager()
    mgr.attach(tiny_llama(), "/models/tiny", Wrapped(g))
    mgr.writer.submit(int).result()
    assert not models.models_dir().exists()                         # tracing off, no shape recorded: nothing
    config.save_settings(mode="on")
    mgr.attach(tiny_llama(), "/models/tiny", Wrapped(g))             # traced: the shape and the table
    mgr.writer.submit(int).result()
    path = models.vocab_path("tiny")
    tab = json.loads(path.read_text())
    assert len(tab["texts"]) == 100 and set(tab["bytes"]) == {"11", "7", "12", "13"} and tab["special"] == {"tiny": [0]}
    stamp = path.stat().st_mtime_ns
    assert not models.save_vocab("tiny", g) and path.stat().st_mtime_ns == stamp
    path.unlink()
    assert models.save_vocab("tiny", g) and json.loads(path.read_text()) == tab
    models.write_record(dict(name="tiny", shape=models.shape_of(3, 1, 64), served=["tiny", "tiny-ds4"]))
    assert models.save_vocab("tiny-ds4", byte_tok(special={0, 5}))
    assert json.loads(path.read_text()) == dict(tab, special={"tiny": [0], "tiny-ds4": [0, 5]})
    mine, theirs = models.saved_reader("tiny"), models.saved_reader("tiny-ds4")
    assert (mine.n_layers, mine.tokenizer.all_special_ids, theirs.tokenizer.all_special_ids) == (3, [0], [0, 5])
    for ids in ([11, 7, 12, 13], [11, 7], [3, 11, 7, 12, 13, 4], [7], [99, 100, 5]):
        assert theirs.tokenizer.decode(ids) == g.decode(ids)
    assert g.decode([11, 7, 12, 13]) == "🥞"
    assert models.saved_reader("other") is None and not models.has_vocab("other")
    for bad in ({"100": "f0"}, {"-1": "f0"}):                       # an id it does not have: unreadable, not a 500
        config.atomic_write(path, json.dumps(dict(tab, bytes=bad)))
        assert models.saved_reader("tiny") is None and not models.has_vocab("tiny")


def test_the_vocabulary_table_is_saved_off_the_callers_thread_and_never_fails_it(monkeypatch):
    """oMLX attaches on its event loop: keep_vocab returns before the save (on the writer's thread) ends, and a save
    that fails is logged."""
    import threading
    from types import SimpleNamespace
    from metalscope import models
    go, saved = threading.Event(), []

    def save(name, tok):
        go.wait(5)
        saved.append(name)
        raise RuntimeError("no")
    monkeypatch.setattr(models, "save_vocab", save)
    mgr = TraceManager()
    mgr.keep_vocab(SimpleNamespace(name="tiny", tokenizer=None))
    assert saved == []
    go.set()
    mgr.writer.submit(int).result()
    assert saved == ["tiny"]


def test_a_saved_reply_of_a_model_not_loaded_replays_from_its_vocabulary_table(home):
    """/events with nothing loaded here: the same events as with its model loaded, from its checkpoint's table and
    depth, 🥞 split over byte tokens included; without the table, 409 as before."""
    from metalscope import models
    from metalscope.live import MANAGER
    from tests.helpers import scope_client
    live, tracer, _ = omlx_reply(make=tiny_moe, tok=byte_tok(special={5}))
    entry = read_index()[0]
    assert live[-1]["text"] == "🥞" and models.has_vocab("tiny")
    c = scope_client()
    url = f"/scope/api/traces/{entry['id']}/events"
    unloaded = c.get(url, params=ALL).json()["events"], c.get(url).json()["events"]
    assert unloaded[0] == live
    MANAGER.tracers[id(tracer.model)] = tracer
    try:
        assert (c.get(url, params=ALL).json()["events"], c.get(url).json()["events"]) == unloaded
    finally:
        MANAGER.tracers.pop(id(tracer.model), None)
    models.vocab_path("tiny").unlink()
    assert c.get(url).status_code == 409


def test_sessions_and_replies_are_each_engines_own(home):
    """A server lists its own engine's sessions and replies (store.engine_lookup: the line's engine; an older line's,
    the hosted engine whose models.json names its model or whose name ends it, else oMLX), another engine's with
    ``engine``; a reply of a model with no table is listed, not opened. One session's replies (``conversation``) are
    any engine's that open."""
    from metalscope import models
    from metalscope.hosted import host
    from metalscope.store import engine_lookup
    from tests.helpers import scope_client
    (home / "traces").mkdir()
    lines = []
    for i, (name, model, engine, conv) in enumerate([("t0", "tiny", None, "a"), ("t1", "big-ds4", "ds4", "b"),
                                                     ("t2", "old-ds4", None, "c"), ("t3", "tiny-llama", "llama", "a"),
                                                     ("t4", "gone-llama", None, "d")]):
        (home / "traces" / name).mkdir()
        lines.append(dict(id=name, rid=f"rid-{i}", path=str(home / "traces" / name), time=100 + i, model=model, conversation=conv,
                          turn=1, client="pi-1", generated_tokens=1, replay=True, **({"engine": engine} if engine else {})))
    config.index_path().write_text("".join(json.dumps(e) + "\n" for e in lines))
    config.atomic_write(host("ds4").home() / "models.json", json.dumps({"old-ds4": {}}))
    assert [engine_lookup()(e) for e in lines] == ["omlx", "ds4", "ds4", "llama", "llama"]      # t4: by its name
    for m in ("tiny", "big-ds4", "old-ds4"):
        models.check_shape(m, models.shape_of(3, 1, 64))
        models.save_vocab(m, SizedTok())
    c = scope_client()
    listed = lambda **q: [(s["id"], s["trace"]) for s in c.get("/scope/api/sessions", params=q).json()["sessions"]]
    assert listed() == [("a", "t0")] and listed(engine="ds4") == [("c", "t2"), ("b", "t1")]
    assert listed(engine="llama") == [("d", None), ("a", None)]
    ids = lambda **q: [r["id"] for r in c.get("/scope/api/replies", params=q).json()["replies"]]
    assert ids() == ["t0"] and ids(engine="ds4") == ["t1", "t2"] and ids(engine="llama") == []
    assert ids(conversation="a", client="pi-1") == ["t0"]
    models.check_shape("tiny-llama", models.shape_of(3, 1, 64))
    models.save_vocab("tiny-llama", SizedTok())
    assert ids(conversation="a", client="pi-1") == ["t0", "t3"]


def test_a_saved_reply_replays_with_the_steer_it_ran_under(home):
    """Its start names the steer its meta saved (accepted, as the live start named it; an older reply's label), and
    FAILED or PARTIAL as the index does; none unsteered."""
    _, tracer, _ = omlx_reply()
    entry = read_index()[0]
    trace = Trace.load(entry["path"])
    assert "steer" not in replay(trace, tracer, entry["id"])[0]
    trace.meta["steer"] = dict(label="fluffy@0.8", failed=None, partial=False)
    assert replay(trace, tracer, entry["id"])[0]["steer"] == "fluffy@0.8"
    trace.meta["steer"] = dict(label="fluffy@0.8", accepted="fluffy@0.8/24", failed="plan: no", partial=True)
    assert replay(trace, tracer, entry["id"])[0]["steer"] == "fluffy@0.8/24 FAILED PARTIAL"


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
    assert {k.split("/")[0] for k in heads} == HEAD_KINDS - {"jlens_ids", "jlens_logp", "attn_hw", "attn_mass", "attn_hmass"}  # oMLX's; V4.1's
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


def test_held_from_is_safe_across_threads_and_keeps_its_bound(tmp_path, monkeypatch):
    """lookup.held_from from the routes' threads at once, past its bound: every answer right, no error (its cache was
    trimmed by several threads at once, unlocked: a RuntimeError or a wrong row), and HELD_KEPT entries at most."""
    import threading
    from metalscope import lookup
    monkeypatch.setattr(lookup, "HELD_KEPT", 3)
    monkeypatch.setattr(lookup, "_HELD", type(lookup._HELD)())
    ent = np.full(64, np.nan, np.float32)
    ent[40:] = 1.0
    path = Trace({"attn_all_ent/-1": ent}, list(range(64)), ["x"] * 64, 60, {}).save(tmp_path / "t")
    want = lambda rf: max(rf, 40)                                   # noqa: E731
    errors, wrong = [], []

    def ask(k):
        try:
            for i in range(300):
                rf = (k * 7 + i) % 60
                if lookup.held_from(path, rf) != want(rf):
                    wrong.append(rf)
        except Exception as exc:          # noqa: BLE001
            errors.append(exc)
    threads = [threading.Thread(target=ask, args=(k,)) for k in range(8)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    assert not errors and not wrong and len(lookup._HELD) <= 3


def test_meta_fields_keeps_tokens_only_when_asked_and_under_its_byte_bound(tmp_path, monkeypatch):
    """store.meta_fields: ``tokens=False`` parses no token array (and a cached one serves it); with tokens the cache's
    arrays stay under METAS_BYTES, the oldest let go; ``heads_to`` is meta attn_hw_to."""
    from metalscope import store
    monkeypatch.setattr(store, "_metas", type(store._metas)())
    monkeypatch.setattr(store, "METAS_BYTES", 3 * 1000 * 4)
    paths = []
    for k in range(5):
        meta = dict(tokens=list(range(1000)), prompt_len=10, **({"attn_hw_to": 7} if k == 0 else {}))
        (tmp_path / f"t{k}").mkdir()
        (tmp_path / f"t{k}" / "meta.json").write_text(json.dumps(meta))
        paths.append(tmp_path / f"t{k}")
    light = store.meta_fields(paths[0], tokens=False)
    assert "tokens" not in light and light["heads_to"] == 7 and store.meta_fields(paths[1])["heads_to"] is None
    assert store.meta_fields(paths[0], tokens=False) is light                         # cached
    full = store.meta_fields(paths[0])
    assert full["tokens"].shape == (1000,) and store.meta_fields(paths[0], tokens=False) is full
    for p in paths[1:]:
        store.meta_fields(p)
    held = [f for _, f in store._metas.values()]
    assert sum(f["tokens"].nbytes for f in held) <= 3 * 4000 and len(held) == 3       # the two oldest let go


def test_a_stored_record_read_after_its_trace_was_saved_again_is_refused(tmp_path):
    """A heads' block read by its rows (store._Stored) from a file saved again since its header was read: OSError,
    never another file's bytes at its offset."""
    import zipfile
    import pytest
    from metalscope import store
    a = np.arange(40, dtype=np.float16).reshape(10, 4)
    path = Trace({"attn_hw/0": a}, list(range(10)), ["x"] * 10, 5, {}).save(tmp_path / "t")
    with zipfile.ZipFile(path / "arrays.npz") as z:
        s = store._stored(str(path / "arrays.npz"), z.getinfo("attn_hw/0.npy"))
    np.testing.assert_array_equal(s.rows(2, 4), a[2:4])
    Trace({"attn_hw/0": a[::-1].copy()}, list(range(10)), ["x"] * 10, 5, {}).save(tmp_path / "t")
    with pytest.raises(OSError, match="saved again"):
        s.rows(2, 4)
