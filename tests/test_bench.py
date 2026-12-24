"""metalscope bench against a stand-in server: what it sends, the table, the n/a paths, and that it puts back the
lens step whatever happens (and never touches the global tracing mode)."""

import contextlib
import io
import json

import pytest

from metalscope import bench, cli, client, config, livecheck, store

STEPS = [dict(name=name, n=n, layers=list(range(48 - n, 48))) for name, n in zip(config.LENS_SIZES, (4, 15, 47))]
CALM = dict(name="angry", reader=dict(layer=8), steer=dict(layer=8, strength=0.6, basis="chat"))


class FakeServer:
    """A client.Client's answers: status, lens steps, concepts, the lens step set, the engram inspection, and chat
    streams as a server streams them (a reply cut at max_tokens: every token; one that stopped: all but the stop
    token), pieces 0.01 s apart (traced: 0.02 s). Each traced reply leaves the trace ``last``."""

    def __init__(self, **kw):
        self.url = "http://x"
        self.s = dict(caps=["edit_at", "lookup", "token_prompts"], active=0, step=2, read_step=None, band=[18, 44],
                      steer_enabled=True, concepts=[CALM], words=["tiger"], lookup_fails=[], edit_fails=None,
                      too_long=10_000, fail_at=None, step_fails=[], finish="length", posts=[], chats=[], fresh=[],
                      feeds=[], events=3, engine="llama", heads_read=True, prompts=[], bookkeeping=None, steps=[0, 0.0], watchers=None, open=0, unwatched=0)
        self.s.update(kw)

    def status(self, timeout=3, fresh=False):
        self.s["fresh"].append(fresh)
        bk = dict(traced_steps=self.s["steps"][0], bookkeeping_s=self.s["steps"][1]) if self.s["bookkeeping"] else {}
        if self.s["watchers"] is not None:      # None: a server from before the field; bench's own feed counts too
            bk["watchers"] = self.s["watchers"] + self.s["open"]
        return dict(engine=self.s["engine"], caps=self.caps(), mode="off", active=self.s["active"],
                    models=[dict(name="M")], **bk)

    def caps(self):
        return self.s["caps"]

    def served(self):
        return ["M"]

    def tokenize(self, text):
        return [0] * (len(text) // 4)

    def get(self, path, timeout=60):
        if path.startswith("/scope/api/lens/layers"):
            return dict(model="M", at=self.s["step"], steps=STEPS, **({"edit_band": self.s["band"]} if self.s["band"] else {}))
        if path.startswith("/scope/api/concepts"):
            return dict(steer_enabled=self.s["steer_enabled"], concepts=self.s["concepts"])
        raise AssertionError(path)

    def post(self, path, body, timeout=60):
        self.s["posts"].append((path, body))
        if path == "/scope/api/lens/layers":
            if self.s["step_fails"]:
                raise self.s["step_fails"].pop(0)
            self.s["step"] = body["step"]
            return {}
        if path == "/scope/api/lookup":
            if self.s["lookup_fails"]:
                why = self.s["lookup_fails"].pop(0)
                raise client.ServerError(f"HTTP 409: {why}", 409, why)
            return dict(ids=[1, 2, 3])
        raise AssertionError(path)                # never /scope/api/mode

    def _open(self, method, path, body, timeout, headers):
        """The live feed: ``events`` token events, then its end (a real one stays open until bench closes it)."""
        assert method == "GET" and path.startswith("/scope/api/live?")
        self.s["feeds"].append((path, self.s["step"]))
        self.s["open"] += 1
        s = self.s

        class Feed(io.BytesIO):
            def close(self):
                s["open"] -= not self.closed
                super().close()
        return Feed(b": connected\n\n" + b'data: {"type":"token"}\n\n' * self.s["events"])

    def stream(self, path, body, timeout=900, headers=None):
        traced = headers[config.HEADER] == "on"
        assert headers[config.CLIENT_HEADER] == "bench" and body["stream"] and body["temperature"] == 0.0
        self.s["unwatched"] += not self.s["open"]
        self.s["chats"].append((traced, self.s["step"], headers.get(config.EDIT_HEADER)))
        if self.s["fail_at"] is not None and len(self.s["chats"]) > self.s["fail_at"]:
            raise self.s["fail_with"]
        if headers.get(config.EDIT_HEADER) and self.s["edit_fails"]:
            raise client.ServerError("HTTP 400", 400, self.s["edit_fails"])
        prompt = sum(len(m["content"]) for m in body["messages"]) // 4
        if prompt > self.s["too_long"]:
            raise client.ServerError("HTTP 400", 400, "the prompt is longer than the context")
        if traced:
            # The settings' attn_heads, as the server reads them at a traced request (oMLX: heads_read): the heads'
            # block from the first reply row (True) or the first row ("prompt"), and 500 bytes more.
            heads = config.load_settings().get("attn_heads") if self.s["heads_read"] else None
            if self.s["heads_read"] == "prompt as true" and heads == "prompt":     # a server that ignores "prompt"
                heads = True
            if self.s["heads_read"] == "replies only" and body["max_tokens"] == bench.SHORT_REPLY:   # none on prompts read
                heads = None
            self.s["prompts"].append((heads, body["messages"][0]["content"], body["max_tokens"]))
            first = 0 if heads == "prompt" else prompt if heads else None
            if self.s["bookkeeping"]:     # the server's own time a traced step (``bookkeeping``: off, on), summed
                self.s["steps"][0] += body["max_tokens"]
                self.s["steps"][1] += body["max_tokens"] * self.s["bookkeeping"][first is not None] / 1000
            self.s["last"] = dict(id=f"t{len(self.s['chats'])}", decode_tps=50.0, bytes=1000 + 500 * (first is not None),
                                  lens_step=config.lens_name(self.s["step"] if self.s["read_step"] is None else self.s["read_step"]),
                                  meta=dict(read_from=0, **({store.HEADS_FROM: first} if first is not None else {})))
        n, dt = body["max_tokens"], 0.02 if traced else 0.01
        streamed = n if self.s["finish"] == "length" else n - 1
        for i in range(streamed):
            yield 0.5 + i * dt, dict(choices=[dict(delta=dict(content="x"))])
        yield 0.5 + (streamed - 1) * dt, dict(choices=[dict(delta={}, finish_reason=self.s["finish"])])
        yield 0.5 + (streamed - 1) * dt, dict(choices=[], usage=dict(completion_tokens=n, prompt_tokens=prompt))


SERVERS, SLEPT = [], []


@pytest.fixture(autouse=True)
def saved(monkeypatch):
    """Each traced reply saved at once (the newest server's), its request id in its meta; the rests not slept."""
    SERVERS.clear()
    SLEPT.clear()
    monkeypatch.setattr(bench.time, "sleep", SLEPT.append)
    monkeypatch.setattr(livecheck, "saved_traces", lambda t0, model, n=1, wait=20, client=livecheck.CLIENT:
                        [SERVERS[-1].s["last"]])
    monkeypatch.setattr(livecheck, "trace_meta", lambda e: dict(request_id="r1", prompt_len=5, **e.get("meta", {})))
    real = livecheck.word_vectors           # without a J-lens: none made (a POST here is an AssertionError)
    monkeypatch.setattr(livecheck, "word_vectors", lambda server, model, say, jlens:
                        list(server.s["words"]) if jlens else real(server, model, say, jlens))
    monkeypatch.setattr(bench, "machine", lambda: "Test Mac, 64 GB")
    monkeypatch.setattr(bench, "memory_reader", lambda engine: None)      # no admin API asked


def fake(**kw):
    SERVERS.append(FakeServer(**kw))
    return SERVERS[-1]


def run(srv, **kw):
    return bench.run(srv, {}, **dict(dict(repeats=1, contexts=[1000], max_tokens=20, log=lambda s: None), **kw))


def test_tps_counts_the_gaps_between_streamed_tokens():
    assert bench.tps(dict(tokens=300, finish="length", first_s=1.0, last_s=3.99)) == 100.0     # 299 gaps
    assert bench.tps(dict(tokens=300, finish="stop", first_s=1.0, last_s=3.98)) == 100.0       # stop token unstreamed
    assert bench.tps(dict(tokens=None, pieces=12, finish="length", first_s=0.0, last_s=1.1)) == 10.0   # no usage
    assert bench.tps(dict(tokens=1, finish="length", first_s=0.0, last_s=1.0)) is None
    assert bench.tps(dict(tokens=300, first_s=None, last_s=None)) is None


def test_the_conversation_is_deterministic_and_about_as_long_as_asked():
    a, b = bench.conversation(8000), bench.conversation(8000)
    assert a == b and a[-1]["role"] == "user" and [m["role"] for m in a[:2]] == ["user", "assistant"]
    assert 8000 <= sum(len(m["content"]) for m in a) < 8800


@pytest.mark.parametrize("finish", ["length", "stop"])
def test_a_full_run_measures_everything_and_puts_back_the_lens_step(finish):
    srv = fake(finish=finish)
    res = run(srv, repeats=2, contexts=[1000, 4000])
    assert srv.s["fresh"][0] is True                                # the idle check reads status afresh
    assert [(r["traced"], r["step"], r.get("layers")) for r in res["speed"]] == \
        [(False, None, None), (True, "off", 0)] + [(True, s["name"], s["n"]) for s in STEPS] + \
        [(True, "medium", 15)] * 2 + [(False, None, None)]
    assert [r.get("watched") for r in res["speed"]] == [None] * 5 + ["board", "attention screen", None]
    assert [r.get("events") for r in res["speed"]] == [None] * 5 + [3, 3, None]
    assert srv.s["feeds"] == [("/scope/api/live?experts=true&lens=true&writes=true", 1),
                              ("/scope/api/live?experts=true&lens=true&writes=true&attn=true", 1)]
    assert [r.get("again") for r in res["speed"]] == [None] * 7 + [True] and res["speed"][-1]["tps"] == 100.0
    assert all(len(r["runs"]) == 2 and "warmup" in r and "read_at" not in r for r in res["speed"])
    assert res["speed"][0]["tps"] == 100.0 and res["speed"][1]["tps"] == 50.0
    assert res["speed"][1]["runs"][0]["server_tps"] == 50.0 and res["speed"][1]["runs"][0]["lens_step"] == "off"
    assert res["speed"][2]["runs"][0]["lens_step"] == "small"
    assert srv.s["chats"][0][:2] == (False, 2) and srv.s["chats"][3][:2] == (True, config.LENS_OFF)
    assert srv.s["chats"][6][:2] == (True, 0)
    assert all(p != "/scope/api/mode" for p, _ in srv.s["posts"])     # the global mode is left alone
    ed = res["edit"]
    assert ed["at"] == 10 and ed["of"] == 20 and ed["steer"] == "remove~tiger/18-44" and ed["written"] == 10
    assert srv.s["chats"][-3][2] == "r1@10 remove~tiger/18-44" and srv.s["chats"][-3][1] == config.LENS_STEP_DEFAULT
    rows = res["lookup"]["rows"]
    assert [r["target"] for r in rows] == [1000, 4000] and all("seconds" in r and r["read"] == 3 for r in rows)
    assert abs(rows[0]["prompt_tokens"] - 1000) < 60
    assert srv.s["step"] == 2 and res["restored"] == dict(lens_step=2)
    lines = bench.table(res)
    assert lines[0].startswith("M · llama · Test Mac, 64 GB") and "http://x" not in lines[0]
    text = "\n".join(lines)
    assert "—" not in text and "tracing off" in text and "the live feed sent nothing" not in text
    assert "  watched, board (medium) " in text and "  watched, attention screen (medium) " in text
    assert "tracing on, 47 layers read (large)" in text and "fewest" not in text
    at = [k for k, line in enumerate(lines) if line.startswith(("  tracing off ", "  tracing on, lenses off ", "  tracing on, 4 layers"))]
    assert len(at) == 3 and at == list(range(at[0], at[0] + 3)) and " 50.0  " + "█" * 8 + " " * 8 + "  -50%" in lines[at[1]]
    again = [line for line in lines if line.startswith("  tracing off, again ")]
    assert len(again) == 1 and again[0].endswith("+0%") and lines.index(again[0]) == at[0] + 7
    assert "Engram inspection (the conversation read twice)" in text and "until the new word appears" in text


@pytest.mark.parametrize("exc", [client.ServerError("POST /v1/chat/completions: HTTP 500: boom", 500, "boom"),
                                 KeyboardInterrupt()])
def test_an_error_or_ctrl_c_midway_still_puts_back_the_lens_step(exc, tmp_path, monkeypatch, capsys):
    srv = fake(fail_at=6, fail_with=exc, step=1)
    monkeypatch.setattr(bench, "pick", lambda backend, model=None: (srv, "M"))
    with pytest.raises(SystemExit):
        bench.main(repeats=1, contexts=[1000], max_tokens=20, json_path=str(tmp_path / "b.json"))
    assert srv.s["step"] == 1
    saved = json.loads((tmp_path / "b.json").read_text())
    assert saved["restored"] == dict(lens_step=1) and len(saved["speed"]) == 4 and saved["error"]
    assert saved["speed"][-1]["runs"] == [] and "warmup" not in saved["speed"][-1]       # medium cut short
    out = capsys.readouterr().out
    assert "put back: lens medium" in out and "stopped early" in out


def test_the_restore_survives_ctrl_c_once_and_says_what_it_could_not_put_back():
    def putter(*fails):
        calls, fails = [], list(fails)

        def put(k):
            calls.append(k)
            if fails:
                raise fails.pop(0)
        return put, calls
    logs = []
    put, calls = putter(KeyboardInterrupt())
    assert livecheck.restore(put, 2, logs.append) == dict(lens_step=2) and calls == [2, 2] and logs == []
    put, calls = putter(KeyboardInterrupt(), KeyboardInterrupt())
    assert livecheck.restore(put, 2, logs.append) == dict(lens_step="not put back to large (interrupted)")
    put, calls = putter(client.ServerError("HTTP 409: gone", 409))           # a refusal: not asked again
    assert livecheck.restore(put, 2, logs.append) == dict(lens_step="not put back to large (HTTP 409: gone)") and calls == [2]
    assert logs == ["  ! could not put the lens back to large (interrupted): set it with - + in the board's LENS",
                    "  ! could not put the lens back to large (HTTP 409: gone): set it with - + in the board's LENS"]
    # A server from before the sizes, found at its step 4: said as the nearest size, not an IndexError.
    put, calls = putter(client.ServerError("HTTP 409: gone", 409))
    assert livecheck.restore(put, 4, logs.append) == dict(lens_step="not put back to large (HTTP 409: gone)")


def test_a_server_from_before_the_sizes_is_put_back_and_said_so(monkeypatch, tmp_path, capsys):
    srv = fake(step=3)                                              # one of its five steps
    monkeypatch.setattr(bench, "pick", lambda backend, model=None: (srv, "M"))
    bench.main(repeats=1, contexts=[], max_tokens=20)
    assert srv.s["step"] == 3 and "put back: lens medium" in capsys.readouterr().out


def test_ctrl_c_midway_then_inside_the_restore_still_puts_the_step_back():
    srv = fake(step=2, fail_at=4, fail_with=KeyboardInterrupt())     # stopped at small's warm-up
    put, first = srv.post, []

    def post(path, body, timeout=60):
        if body.get("step") == 2 and not first:
            first.append(1)
            raise KeyboardInterrupt()
        return put(path, body, timeout)
    srv.post = post
    res = {}
    with pytest.raises(KeyboardInterrupt):
        bench.run(srv, res, repeats=1, contexts=[1000], max_tokens=20, log=lambda s: None)
    assert srv.s["step"] == 2 and res["restored"] == dict(lens_step=2)


def test_each_measurement_starts_after_a_rest():
    res = run(fake(), rest=7, contexts=[1000, 4000])
    assert SLEPT == [7] * (8 + 1 + 2) and res["rest"] == 7          # 8 speed rows, the edit, each conversation
    SLEPT.clear()
    assert run(fake(), rest=0)["rest"] == 0 and SLEPT == []


def test_a_busy_server_is_refused_and_nothing_changed():
    srv = fake(active=1)
    with pytest.raises(SystemExit, match="tracing 1 request"):
        run(srv)
    assert srv.s["posts"] == [] and srv.s["chats"] == []


def test_a_reply_read_at_another_step_is_flagged():
    srv = fake(read_step=2)
    res = run(srv)
    assert [r.get("read_at") for r in res["speed"]] == [None] + [["large"]] * 3 + [None, ["large"], ["large"], None]
    text = "\n".join(bench.table(res))
    assert "read at large, not small" in text and "read at large, not off" in text and "read at large, not large" not in text


def test_na_where_the_server_cannot():
    res = run(fake(caps=[]))
    assert res["lookup"] == dict(na="no engram on this model here")
    assert res["edit"]["na"].startswith("this server has no word edit")
    srv = fake(caps=["edit_at", "lookup"], lookup_fails=["M has no engram"] * 2, too_long=2000)
    res = run(srv, contexts=[1000, 16000])
    a, b = res["lookup"]["rows"]
    assert a["na"] == "M has no engram" and b["na"] == "refused: the prompt is longer than the context"
    text = "\n".join(bench.table(res))
    assert "n/a: M has no engram" in text
    assert any("after ~16,000 tokens of conversation" in l and "n/a: refused" in l for l in text.splitlines())
    assert run(fake(steer_enabled=False))["edit"]["na"] == "steering is off (metalscope steering on)"
    assert run(fake(words=[], concepts=[]))["edit"]["na"] == "no word vector or concept to edit with"


def test_the_edit_removes_a_word_over_the_servers_band():
    """Inkling 2's band: the last block's visits, not the workspace band."""
    srv = fake(band=[42, 46])
    res = run(srv)
    assert res["edit"]["steer"] == "remove~tiger/42-46" and "first_s" in res["edit"]
    assert [c[2] for c in srv.s["chats"] if c[2]] == ["r1@10 remove~tiger/42-46"]


def test_the_edit_without_a_j_lens_still_runs_and_falls_back_to_a_concept():
    res = run(fake(band=None))          # no edit_band: no J-lens (DeepSeek V4.1 on ds4), no word vector: the concept's
    assert res["edit"]["steer"] == "angry@0.6/8" and "first_s" in res["edit"]
    assert "no J-lens on this model: no word to edit with" in res["edit"]["notes"]
    res = run(fake(words=[]))                        # a J-lens but no word vector: the concept's steer too
    assert res["edit"]["steer"] == "angry@0.6/8" and "first_s" in res["edit"]


def test_an_edit_the_server_refuses_is_na_with_its_reason():
    res = run(fake(edit_fails="that reply's tokens are not kept here"))
    assert res["edit"]["na"] == "that reply's tokens are not kept here" and res["edit"]["at"] == 10
    assert "n/a: that reply's tokens are not kept here" in "\n".join(bench.table(res))


def test_the_engram_inspection_is_asked_once_more_when_omlx_gave_back_expert_slots():
    slots = "oMLX gave back expert slots during the reading: ask again"
    srv = fake(lookup_fails=[slots])
    row = run(srv)["lookup"]["rows"][0]
    assert row["retried"] == slots and "seconds" in row and "na" not in row
    row = run(fake(lookup_fails=[slots, slots]))["lookup"]["rows"][0]          # once only
    assert row["na"] == slots and "seconds" not in row


G = 1 << 30
REAL_READER = bench.memory_reader       # before the fixture stands in for it


@pytest.fixture
def mem(monkeypatch):
    """oMLX's count a fake: 20 GB idle; samples at known times from each reply's start (sent 1 s apart, a reply's
    first text 0.5 s in and its end 1 s in): 41 GB reading, 35 writing, 50 while a trace is saved."""
    clock = [1000.0]

    def tick():
        clock[0] += 1
        return clock[0]
    monkeypatch.setattr(bench.time, "time", tick)

    @contextlib.contextmanager
    def sampling(now, every=bench.MEM_EVERY):
        at = clock[0]
        yield [(at + 0.1, 30 * G), (at + 0.4, 41 * G), (at + 0.6, 33 * G), (at + 0.9, 35 * G), (at + 1.2, 50 * G)]
    monkeypatch.setattr(bench, "sampling", sampling)
    monkeypatch.setattr(bench, "memory_reader", lambda engine: (lambda: 20 * G) if engine == "omlx" else None)


def test_memory_is_sampled_reading_and_writing_a_fresh_prompt_of_each_length_untraced_then_traced(mem, monkeypatch):
    """oMLX's count while one fresh prompt of each length is read and answered: idle before, the largest sample
    before the first text, from it to the reply's end, and traced while its trace is saved; its own replies after one
    untraced reply (what the step before left goes with it), at the default lens size, each after a rest."""
    srv = fake(engine="omlx", too_long=3000)
    res = run(srv, contexts=[1000, 4000], heads="off")
    rows = res["memory"]["rows"]
    assert [(r["target"], r["traced"]) for r in rows] == [(0, False), (0, True), (1000, False), (1000, True), (4000, False), (4000, True)]
    assert all((r["idle"], r["read"], r["write"]) == (20.0, 41.0, 35.0) for r in rows[:4])
    assert [r.get("save") for r in rows[:4]] == [None, 50.0, None, 50.0] and "save" not in rows[0]
    assert rows[2]["prompt_tokens"] and rows[2]["tokens"] == bench.MEM_REPLY and rows[2]["tps"] and rows[2]["finish"] == "length"
    assert all("refused" in r["na"] and r["read"] == 50.0 for r in rows[4:])      # refused: noted, its largest sample kept
    chats = srv.s["chats"][-7:]                     # one untraced reply, then the rows (the refused two included)
    assert [t for t, step, _ in chats] == [False, False, True, False, True, False, True]
    assert {step for _, step, _ in chats} == {config.LENS_STEP_DEFAULT}
    fresh = [m for _, m, n in srv.s["prompts"] if n == bench.MEM_REPLY]
    assert len(set(fresh)) == len(fresh) == 2, "a nonce first: nothing from the prompt cache"
    out = "\n".join(bench.table(res))
    assert "Memory, GB" in out and "idle  reading  writing" in out and "20.00    41.00    35.00" in out
    assert "n/a: refused" in out
    # Another engine: no reading, said so, nothing sent for it; the table has no memory block.
    srv = fake(engine="llama")
    res = run(srv)
    assert "no memory reading" in res["memory"]["na"] and "Memory, GB" not in "\n".join(bench.table(res))
    # The admin API not answering: said so before anything is sent.
    def broken():
        raise OSError("refused")
    monkeypatch.setattr(bench, "memory_reader", lambda engine: broken)
    srv = fake(engine="omlx")
    n = len(run(srv, heads="off")["speed"])
    assert "no memory reading: refused" in run(fake(engine="omlx"), heads="off")["memory"]["na"] and n


def test_memory_rows_done_are_kept_when_the_run_is_stopped_during_them(mem, monkeypatch, tmp_path):
    """ctrl+c (or the overnight script's SIGTERM) during the memory step: the rows done are saved, as speed rows are."""
    full = fake(engine="omlx")
    run(full, heads="off")
    srv = fake(engine="omlx", fail_at=len(full.s["chats"]) - 2, fail_with=KeyboardInterrupt())   # at the 3rd row
    monkeypatch.setattr(bench, "pick", lambda backend, model=None: (srv, "M"))
    with pytest.raises(SystemExit):
        bench.main(repeats=1, contexts=[1000], max_tokens=20, json_path=str(tmp_path / "b.json"), heads="off")
    saved = json.loads((tmp_path / "b.json").read_text())
    assert saved["error"] == "stopped (ctrl+c)" and [r.get("write") for r in saved["memory"]["rows"]] == [35.0, 35.0, None]


def test_memory_only_measures_the_memory_rows_alone(mem, capsys):
    srv = fake(engine="omlx")
    res = run(srv, only_memory=True)
    assert res["speed"] == [] and "edit" not in res and "lookup" not in res and len(res["memory"]["rows"]) == 4
    assert len(srv.s["chats"]) == 5                    # one untraced reply, then the four rows
    with pytest.raises(SystemExit, match="--memory-only: nothing to measure"):
        run(fake(engine="ds4"), only_memory=True)
    bench.main(model="Q", backend="omlx", only_memory=True, plan_only=True)
    out = capsys.readouterr().out
    rows = [line.split(None, 1)[1] for line in out.splitlines() if line[:5].strip().isdigit()]
    assert rows == ["memory (oMLX's count) reading and answering a short prompt and ~1,000, 4,000, 16,000 tokens, "
                    "tracing off and on"] and "heads rows" not in out and "each row" not in out
    bench.main(backend="llama", only_memory=True, plan_only=True)
    assert "--memory-only: nothing to measure" in capsys.readouterr().out


def test_memory_with_top_attached_is_measured_unwatched_and_not_at_all_with_heads_only(mem):
    srv = fake(engine="omlx")
    res = run(srv, top="board")
    assert [r.get("write") for r in res["memory"]["rows"]] == [35.0] * 4 and res["top"] == "board"
    assert len(srv.s["feeds"]) == len(res["speed"])     # the speed rows' feeds alone
    assert srv.s["unwatched"] == 3 + 5                  # the word edit's, the engram inspection's, then the memory step's
    assert "top" not in run(fake(engine="omlx"), top="board", only_memory=True)
    assert "memory" not in run(fake(engine="omlx"), top="board", only_heads=True)


def test_omlx_with_its_memory_guard_off_gives_no_reading(monkeypatch):
    """oMLX reports 0 bytes with its guard off (memory_pressure.enabled false): not a reading of 0."""
    from metalscope.omlx import admin
    activity = dict(active_models=dict(model_memory_used=5, memory_pressure=dict(enabled=False, current_bytes=0)))
    monkeypatch.setattr(admin.Admin, "_admin", lambda self, method, path, body=None, timeout=10: activity)
    res = bench.memory(None, "M", [], print, now=REAL_READER("omlx"))
    assert res == dict(na="no memory reading: oMLX's memory guard is off: it counts nothing")
    activity["active_models"]["memory_pressure"] = dict(enabled=True, current_bytes=7 * G)
    assert REAL_READER("omlx")() == 7 * G


def test_sampling_reads_until_the_block_ends_and_leaves_out_a_failed_reading():
    import time as real
    vals = iter([1, OSError("x"), 3])

    def now():
        v = next(vals, 4)
        if isinstance(v, Exception):
            raise v
        return v
    with bench.sampling(now, every=0.001) as got:
        end = real.monotonic() + 2
        while len(got) < 3 and real.monotonic() < end:
            pass
    assert [v for _, v in got][:3] == [1, 3, 4]
    n, end = len(got), real.monotonic() + 0.05
    while real.monotonic() < end:
        pass
    assert len(got) == n, "stopped on leaving"


def test_contexts_empty_skips_the_engram_inspection_and_repeats_must_be_above_0(monkeypatch, capsys):
    srv = fake()
    res = run(srv, contexts=[])
    assert res["lookup"] == dict(skipped=True) and all(p != "/scope/api/lookup" for p, _ in srv.s["posts"])
    assert "Engram" not in "\n".join(bench.table(res))
    got = []
    monkeypatch.setattr(bench, "main", lambda **k: got.append(k))
    cli.main(["bench", "--contexts", ""])
    cli.main(["bench", "--quick", "--model", "M"])
    cli.main(["bench", "--rest", "5", "--quick", "--overnight"])
    assert got[0]["contexts"] == [] and (got[1]["repeats"], got[1]["contexts"], got[1]["model"]) == (1, [1000], "M")
    assert [k["rest"] for k in got] == [None, 0, 5.0]                # --quick: no rest unless --rest says
    assert [k["overnight"] for k in got] == [False, False, True]
    with pytest.raises(SystemExit):
        cli.main(["bench", "--repeats", "0"])
    assert "0 is not above 0" in capsys.readouterr().err
    with pytest.raises(SystemExit, match="--rest"):
        cli.main(["bench", "--rest", "-1"])
    with pytest.raises(SystemExit, match="--rest"):
        cli.main(["bench", "--rest", "nan"])


def test_client_stream_yields_each_event_with_its_time(monkeypatch):
    body = (b'data: {"choices":[{"delta":{"content":"a"}}]}\n\n: ping\n\ndata: {"choices":[]}\n\ndata: [DONE]\n\n')
    c = client.Client("http://x", api_key="")
    monkeypatch.setattr(c, "_open", lambda *a: io.BytesIO(body))
    got = list(c.stream("/v1/chat/completions", {}))
    assert [e for _, e in got] == [{"choices": [{"delta": {"content": "a"}}]}, {"choices": []}]
    assert all(t >= 0 for t, _ in got)


def test_writing_speeds_get_a_bar_against_the_fastest_and_the_change_from_tracing_off():
    res = dict(max_tokens=300, repeats=3, speed=[
        dict(traced=False, step=None, tps=16.0),
        dict(traced=True, step="off", layers=0, tps=15.7),
        dict(traced=True, step="small", layers=3, tps=15.3),
        dict(traced=True, step="medium", layers=7, tps=None, read_at=["large"]),
        dict(traced=False, step=None, again=True, tps=15.8)])
    assert bench.table(res) == [
        f"{'Writing speed (300 tokens, median of 3)':<46} tokens/s",
        f"  {'tracing off':<44}     16.0  " + "█" * 16,
        f"  {'tracing on, lenses off':<44}     15.7  " + "█" * 15 + "▊   -2%",
        f"  {'tracing on, 3 layers read (small)':<44}     15.3  " + "█" * 15 + "▎   -4%",
        f"  {'tracing on, 7 layers read (medium)':<44}        ?" + " " * 24 + "  read at large, not medium",
        f"  {'tracing off, again':<44}     15.8  " + "█" * 15 + "▊   -1%"]        # the drift from the first
    assert max(map(len, bench.table(res)[:4])) < 80


def test_a_watched_row_the_live_feed_sent_nothing_says_so_and_overnight_marks_the_file(monkeypatch, tmp_path, capsys):
    srv = fake(events=0)
    monkeypatch.setattr(bench, "pick", lambda backend, model=None: (srv, "M"))
    bench.main(repeats=1, contexts=[], max_tokens=20, json_path=str(tmp_path / "b.json"), overnight=True)
    saved = json.loads((tmp_path / "b.json").read_text())
    assert saved["overnight"] is True and [r["events"] for r in saved["speed"] if r.get("watched")] == [0, 0]
    assert capsys.readouterr().out.count("the live feed sent nothing") == 2
    bench.main(repeats=1, contexts=[], max_tokens=20, json_path=str(tmp_path / "c.json"))
    assert "overnight" not in json.loads((tmp_path / "c.json").read_text())


def test_watching_closes_the_feed_on_leaving():
    """A real socket left open by the server: shut down on leaving, so the reader blocked on it ends at once."""
    import socket
    a, b = socket.socketpair()
    b.sendall(b": connected\n\ndata: {}\n\n")

    class Resp:                                 # http.client.HTTPResponse's parts bench touches
        fp = a.makefile("rb")
        closed = False

        def __iter__(self):
            return iter(self.fp.readline, b"")

        def close(self):
            self.closed = True
    r, srv = Resp(), fake()
    srv._open = lambda *args: r
    with bench.watching(srv, bench.WATCH["board"]) as got:
        assert got["events"] in (0, 1)
    assert r.closed and got["events"] == 1 and a.recv(1) == b""       # shut down: the reader saw its end
    b.close()
    a.close()


# ---------------------------------------------------------------- per-head attention (settings attn_heads, oMLX)

HEADS_ROWS = ["heads off (medium)", "heads on (medium)", "heads off, again (medium)"]


def test_heads_rows_on_omlx_between_watched_and_untraced_again_off_elsewhere_and_put_back():
    """oMLX: at medium, heads off, on, off again, each also reading fresh prompts (a nonce first) of each context
    length; every other traced reply with attn_heads off whatever the settings said; the settings put back as they
    were, byte for byte."""
    config.save_settings(attn_heads="prompt")
    before = config.settings_path().read_text()
    srv = fake(engine="omlx")
    res = run(srv, repeats=2, contexts=[1000, 4000])
    labels = [bench.label(r) for r in res["speed"]]
    assert labels[7:] == HEADS_ROWS + ["tracing off, again"] and len(labels) == 11
    assert labels[5:7] == ["watched, board (medium)", "watched, attention screen (medium)"]
    on = [p for p in srv.s["prompts"] if p[0] is True]
    assert len(on) == 3 + 2 * 2 and all(p[0] is False for p in srv.s["prompts"] if p[0] is not True)
    pf = [p[1] for p in srv.s["prompts"] if p[1].startswith("Session ")]
    assert len(pf) == 3 * 2 * 2 and len(set(pf)) == len(pf)             # each prompt fresh: none from the cache
    heads = res["speed"][7:10]
    assert [r["heads"] for r in heads] == [False, True, False] and heads[2]["again"] is True
    assert [r["bytes"] for r in heads] == [1000, 1500, 1000] and not any("heads_kept" in r for r in heads)
    assert all(r["runs"][0]["heads_from"] is None for r in (heads[0], heads[2])) and heads[1]["runs"][0]["heads_from"] > 0
    p = heads[1]["prefill"]
    assert [x["target"] for x in p] == [1000, 4000] and all(len(x["runs"]) == 2 and x["cached"] == 0 for x in p)
    assert abs(p[0]["prompt_tokens"] - 1000) < 60 and p[0]["tps"] == round(p[0]["prompt_tokens"] / 0.5, 1)
    assert res["was"]["attn_heads"] == "prompt" and res["restored"] == dict(lens_step=2, attn_heads="prompt")
    assert config.settings_path().read_text() == before
    lines = bench.table(res)
    at = lines.index(next(line for line in lines if line.startswith("Per-head attention at medium (median of 2)")))
    assert lines[at + 3].split() == ["decode", "1k", "4k", "MB", "s", "MB", "s"]
    assert lines[at + 5].startswith("  heads on    ") and lines[at + 6].split()[:6] == \
        ["against", "heads", "off", "+0.0%", "+0.0%", "+0.0%"] and "+50.0%" in lines[at + 6]
    assert max(len(line) for line in lines[at:at + 8]) < 80
    assert "  heads on (medium)  " in "\n".join(lines)                  # in the writing speeds too


def test_heads_prompt_from_unset_leaves_the_settings_without_it():
    config.save_settings(mode="off")
    before = config.settings_path().read_text()
    srv = fake(engine="omlx")
    res = run(srv, heads="prompt", only_heads=True)
    assert [bench.label(r) for r in res["speed"]] == \
        ["heads off (medium)", "heads on (medium)", "heads on, prompt too (medium)", "heads off, again (medium)"]
    assert {p[0] for p in srv.s["prompts"]} == {False, True, "prompt"}
    assert res["restored"] == dict(lens_step=2, attn_heads=None) and res["was"]["attn_heads"] is None
    assert config.settings_path().read_text() == before and "attn_heads" not in config.load_settings()
    assert "edit" not in res and "lookup" not in res and all(c[0] for c in srv.s["chats"])     # traced only
    assert "+50.0%" in "\n".join(bench.heads_table(res))


@pytest.mark.parametrize("how", ["ctrl+c", "SIGTERM"])
def test_a_stop_in_the_heads_on_row_still_puts_back_attn_heads_and_the_lens(how, tmp_path, monkeypatch):
    import os
    import signal
    config.save_settings(attn_heads=True)
    before = config.settings_path().read_text()
    srv = fake(engine="omlx", step=0)
    real = srv.stream

    def stream(path, body, timeout=900, headers=None):
        if headers[config.HEADER] == "on" and config.load_settings().get("attn_heads") is True:
            if how == "SIGTERM":
                os.kill(os.getpid(), signal.SIGTERM)        # bench.main's handler: a KeyboardInterrupt here
                for _ in range(10_000):
                    pass
            raise KeyboardInterrupt()
        yield from real(path, body, timeout, headers)
    srv.stream = stream
    monkeypatch.setattr(bench, "pick", lambda backend, model=None: (srv, "M"))
    with pytest.raises(SystemExit):
        bench.main(repeats=1, contexts=[1000], max_tokens=20, json_path=str(tmp_path / "b.json"), only_heads=True)
    saved = json.loads((tmp_path / "b.json").read_text())
    assert saved["error"] == f"stopped ({how})" and [r["heads"] for r in saved["speed"]] == [False, True]
    assert saved["restored"] == dict(lens_step=0, attn_heads=True) and srv.s["step"] == 0
    assert config.settings_path().read_text() == before


def test_attn_heads_put_back_survives_ctrl_c_once(monkeypatch):
    calls, logs = [], []

    def save(*drop, **changes):
        calls.append((drop, changes))
        if len(calls) < 3:
            raise KeyboardInterrupt()
    monkeypatch.setattr(config, "save_settings", save)
    assert bench.put_back_heads(None, logs.append) == dict(attn_heads="not put back to unset (interrupted)")
    assert calls == [(("attn_heads",), {})] * 2 and "could not put attn_heads back to unset" in logs[0]
    assert bench.put_back_heads("prompt", logs.append) == dict(attn_heads="prompt")


def test_heads_rows_only_where_they_can_be_measured():
    srv = fake()                                                     # llama
    res = run(srv)
    assert not any("heads" in r for r in res["speed"])
    assert res["heads_na"] == "per-head attention is oMLX's and ds4's, not llama's"
    assert "n/a: per-head attention is oMLX's and ds4's" in "\n".join(bench.table(res))
    for heads in ("on", "prompt"):                                   # ds4: "prompt" is "on" (no prompt rows to add)
        res = run(fake(engine="ds4"), only_heads=True, heads=heads)
        assert [r["heads"] for r in res["speed"]] == [False, True, False] and "heads_na" not in res
        assert not any(r.get("heads_kept") for r in res["speed"])
    assert "heads_na" not in run(fake(), heads="off")
    for srv, why in ((fake(), "oMLX's"), (fake(engine="omlx"), "--heads off")):
        with pytest.raises(SystemExit, match=why):
            run(srv, heads="off" if why == "--heads off" else "on", only_heads=True)
        assert srv.s["posts"] == [] and srv.s["chats"] == []
    config.save_settings(attn=False)
    srv = fake(engine="omlx")
    with pytest.raises(SystemExit, match="attention is off"):
        run(srv, only_heads=True)
    assert srv.s["chats"] == [] and "attn_heads" not in config.load_settings()


def test_a_heads_row_whose_replies_kept_no_heads_is_flagged():
    res = run(fake(engine="omlx", heads_read=False), only_heads=True)
    assert [r.get("heads_kept") for r in res["speed"]] == [None, ["none"], None]
    assert "heads on none, not as asked" in "\n".join(bench.table(res))


def test_a_prompt_row_kept_as_true_or_prompts_read_without_heads_are_flagged():
    """A "prompt" row whose heads start at the reply (a server reading "prompt" as true), and a heads-on row whose
    prompts read kept none while its replies did: each flagged with what was kept."""
    res = run(fake(engine="omlx", heads_read="prompt as true"), only_heads=True, heads="prompt")
    assert [r.get("heads_kept") for r in res["speed"]] == [None, None, ["reply rows"], None]
    assert "heads on reply rows, not as asked" in "\n".join(bench.table(res))
    res = run(fake(engine="omlx", heads_read="replies only"), only_heads=True, heads="prompt")
    assert [r.get("heads_kept") for r in res["speed"]] == [None, ["none"], ["none"], None]
    assert [bench.heads_kept(dict(heads_from=hf, prompt_len=68, read_from=rf)) for hf, rf in
            ((None, 64), (67, 64), (64, 64), (66, 64), (67, 67), (10, 20))] == \
        ["none", "reply rows", "prompt rows", "prompt rows", "reply rows", "row 10"]
    # Three Nano replies on oMLX (2026-12-24), all alike: the cache served the prompt but its last row, and the heads
    # are on every reply row. It read "prompt rows", so attn_heads true was flagged; "prompt" keeps the same block.
    nano = dict(heads_from=58, prompt_len=59, read_from=58)
    assert [bench.heads_kept(nano, h) for h in (True, "prompt")] == ["reply rows", "prompt rows"]


def test_settings_bench_could_not_write_back_stop_it_before_anything_changes():
    """settings.json with another key save_settings refuses (hand-edited): bench says which and changes nothing,
    rather than failing midway and saying it could not put attn_heads back."""
    config.save_settings(mode="on", attn_heads=True)
    path = config.settings_path()
    path.write_text(path.read_text().replace('"mode": "on"', '"mode": "on", "trace_budget": -1'))
    before = path.read_text()
    srv = fake(engine="omlx")
    with pytest.raises(SystemExit, match="trace_budget must be a number of bytes above 0; fix it first"):
        run(srv)
    assert srv.s["posts"] == [] and srv.s["chats"] == [] and path.read_text() == before
    path.write_text(before.replace('"attn_heads": true', '"attn": true'))
    run(fake(), heads="off")                       # attn_heads unset and no heads rows: nothing to write, so it runs


def test_the_plan_sends_nothing_and_says_the_rows_and_the_time(monkeypatch, capsys):
    def nothing(*a, **kw):
        raise AssertionError("the plan asked a server")
    monkeypatch.setattr(bench, "pick", nothing)
    monkeypatch.setattr(client, "serving", nothing)
    folder = config.home() / "traces" / "x"
    folder.mkdir(parents=True)
    config.index_path().write_text("".join(json.dumps(dict(id=f"t{i}", path=str(folder), time=i, model="Q",
                                                            decode_tps=v)) + "\n" for i, v in enumerate((90, 110))))
    bench.main(model="Q", backend="omlx", heads="prompt", only_heads=True, plan_only=True)
    out = capsys.readouterr().out
    assert "nothing sent · Q · omlx" in out and "fresh prompts" in out and "~1,000, 4,000, 16,000 tokens" in out
    rows = [line.split(None, 1)[1] for line in out.splitlines() if line[:5].strip().isdigit()]
    assert rows == [r + " + prompts read" for r in ["heads off (medium)", "heads on (medium)",
                                                    "heads on, prompt too (medium)", "heads off, again (medium)"]]
    # Each row: 60 s, 4 replies of 300 tokens at 100 a second (+1 s each), 3 prompts of each length read at 1,500.
    assert "about 9 min: writing at 100 tokens/s (the median of the model's last 2 saved traces)" in out
    assert "put back to unset" in out and not config.settings_path().exists()
    bench.main(plan_only=True, json_path="b.json")
    out = capsys.readouterr().out
    assert "the served model · the one backend serving a model" in out and "heads rows on oMLX and ds4 only" in out
    assert "tracing off" in out and "word edit" in out and "engram inspection after 1,000" in out
    assert "writing at 60 tokens/s (assumed)" in out and "every repeat in b.json" in out
    bench.main(backend="llama", plan_only=True)
    out = capsys.readouterr().out
    assert "no heads rows" in out and "heads on" not in out
    bench.main(backend="ds4", heads="prompt", only_heads=True, plan_only=True)
    rows = [line.split(None, 1)[1] for line in capsys.readouterr().out.splitlines() if line[:5].strip().isdigit()]
    assert rows == [r + " + prompts read" for r in ["heads off (medium)", "heads on (medium)", "heads off, again (medium)"]]
    bench.main(backend="llama", only_heads=True, plan_only=True)
    assert "--heads-only: nothing to measure" in capsys.readouterr().out


def test_save_settings_drops_the_keys_it_is_given():
    config.save_settings(attn_heads=True, mode="on")
    assert config.load_settings()["attn_heads"] is True
    assert "attn_heads" not in config.save_settings("attn_heads") and config.load_settings()["mode"] == "on"
    config.save_settings("attn_heads")                                  # already unset: nothing to drop


def test_the_cli_passes_the_heads_options(monkeypatch, capsys):
    got = []
    monkeypatch.setattr(bench, "main", lambda **k: got.append(k))
    cli.main(["bench"])
    cli.main(["bench", "--heads", "prompt", "--heads-only", "--plan"])
    cli.main(["bench", "--heads-rounds", "4", "--no-prompts"])
    cli.main(["bench", "--memory-only"])
    asked = [tuple(k[x] for x in ("heads", "only_heads", "plan_only", "rounds", "prompts", "top", "only_memory")) for k in got]
    assert asked == [("on", False, False, 1, True, None, False), ("prompt", True, True, 1, True, None, False),
                     ("on", False, False, 4, False, None, False), ("on", False, False, 1, True, None, True)]
    with pytest.raises(SystemExit):
        cli.main(["bench", "--heads-only", "--memory-only"])
    with pytest.raises(SystemExit):
        cli.main(["bench", "--heads", "yes"])
    assert "invalid choice" in capsys.readouterr().err


def test_heads_table_cells_never_run_together():
    """A change of 100% or more is shown whole (+168%), each cell apart from the next."""
    row = lambda h, tps, b: dict(heads=h, step="medium", traced=True, tps=tps, bytes=b, save_s=0.01)   # noqa: E731
    res = dict(repeats=1, speed=[row(False, 100.0, 1e6), row(True, 101.8, 2.68e6), row(False, 100.0, 1e6)])
    against = next(line for line in bench.heads_table(res) if "against heads off" in line)
    assert against.split()[3:6] == ["+1.8%", "+168%", "+0.0%"]


def test_heads_rounds_bracket_each_on_row_with_off_rows_and_give_the_mean_cost_and_its_spread():
    """--heads-rounds 3: off, on, off, on, off, on, off, numbered; each on row against the mean of the off rows on
    either side; the mean change over the rounds and its standard deviation; the server's own ms a step (bk) where its
    status says; --no-prompts: no prompts read, so a decode-only table."""
    srv = fake(engine="omlx", bookkeeping=(1.0, 1.25))
    res = run(srv, only_heads=True, rounds=3, prompts=False)
    rows = res["speed"]
    assert [r["heads"] for r in rows] == [False, True] * 3 + [False] and [r["round"] for r in rows] == [1, 1, 2, 2, 3, 3, 4]
    assert [bench.label(r) for r in rows[:2]] == ["heads off #1 (medium)", "heads on #1 (medium)"]
    assert all(r["prefill"] == [] for r in rows) and not [p for p in srv.s["prompts"] if p[1].startswith("Session ")]
    assert [r["bookkeeping_ms"] for r in rows[:2]] == [1.0, 1.25] and res["rounds"] == 3
    rows[3]["tps"] = rows[3]["tps"] * 0.9                   # round 2's on row 10% slower
    lines = bench.table(res)
    at = lines.index(next(line for line in lines if line.startswith("Per-head attention")))
    assert lines[at + 3].split() == ["decode", "bk", "MB", "s"]
    against = [line.split()[3:5] for line in lines if line.strip().startswith("against heads off")]
    assert against == [["+0.0%", "+25.0%"], ["-10.0%", "+25.0%"], ["+0.0%", "+25.0%"]]
    mean = next(line for line in lines if line.strip().startswith("heads on, mean of 3"))
    sd = lines[lines.index(mean) + 1]
    assert mean.split()[5:7] == ["-3.3%", "+25.0%"] and sd.split()[2:4] == ["5.8", "0.0"]
    assert max(len(line) for line in lines[at:lines.index(sd) + 1]) < 80
    one = run(fake(engine="omlx"), only_heads=True)       # one round and a server without bookkeeping_s: as before
    assert "round" not in one["speed"][0] and "bookkeeping_ms" not in one["speed"][0] and one["speed"][0]["prefill"]


def test_the_plan_of_a_decode_only_four_round_run(monkeypatch, capsys):
    monkeypatch.setattr(bench, "pick", lambda *a: (_ for _ in ()).throw(AssertionError("asked")))
    bench.main(model="Q", backend="omlx", only_heads=True, plan_only=True, rounds=4, prompts=False, repeats=5)
    out = capsys.readouterr().out
    rows = [line.split(None, 1)[1] for line in out.splitlines() if line[:5].strip().isdigit()]
    assert rows == [f"heads {h} #{k} (medium)" for k in range(1, 5) for h in ("off", "on")] + ["heads off #5 (medium)"]
    assert "writing alone (no prompts read)" in out and "prompts read at" not in out
    # 9 rows of 60 s and 6 replies of 300 tokens at 60 a second (+1 s each): 9 * (60 + 36) s = 14.4 min.
    assert "about 14 min" in out


# ---------------------------------------------------------------- top attached (--top), front ends already attached


def test_order_with_top_leaves_out_the_watched_rows_and_nothing_else():
    for kw in (dict(), dict(heads="prompt"), dict(only_heads=True), dict(rounds=2)):
        assert bench.order(STEPS, top="board", **kw) == [r for r in bench.order(STEPS, **kw) if not r.get("watched")]


@pytest.mark.parametrize("top, screen", [("board", "board"), ("attention", "attention screen")])
def test_top_attached_watches_every_row_and_the_prompts_the_heads_rows_read(top, screen):
    srv = fake(engine="omlx")
    res = run(srv, top=top)
    rows = res["speed"]
    assert [bench.label(r) for r in rows] == \
        ["tracing off", "tracing on, lenses off"] + [f"tracing on, {s['n']} layers read ({s['name']})" for s in STEPS] + \
        HEADS_ROWS + ["tracing off, again"]
    assert [path for path, _ in srv.s["feeds"]] == [f"/scope/api/live?{bench.WATCH[screen]}"] * len(rows)
    assert all(r["events"] == 3 for r in rows) and res["top"] == top and srv.s["open"] == 0
    assert any(p[1].startswith("Session ") for p in srv.s["prompts"])
    assert srv.s["unwatched"] == 3                   # the word edit's two replies and the engram inspection's
    lines = bench.table(res)
    at = next(k for k, line in enumerate(lines) if line.startswith("Writing speed (20 tokens, median of 1)"))
    assert lines[at + 1] == f"  top attached: {screen}" and lines[at + 2].startswith("  tracing off ")
    only = fake(engine="omlx")
    run(only, top=top, only_heads=True)
    assert only.s["unwatched"] == 0 and len(only.s["feeds"]) == 3


def test_top_attached_an_untraced_row_sends_nothing_and_is_not_flagged():
    res = run(fake(events=0), top="board")
    assert "\n".join(bench.table(res)).count("the live feed sent nothing") == sum(r["traced"] for r in res["speed"])


@pytest.mark.parametrize("n, line", [(1, "  1 front end attached: every traced row watched"),
                                     (2, "  2 front ends attached: every traced row watched")])
def test_front_ends_already_attached_are_said_and_kept(n, line):
    logs = []
    res = run(fake(watchers=n), log=logs.append, top="board")     # bench's own feeds not counted
    assert res["watchers"] == n and logs.count(line) == 1 and bench.table(res).count(line) == 1
    assert logs.index(line) < next(k for k, s in enumerate(logs) if "writing," in s)


def test_no_front_ends_or_a_server_that_does_not_say_leave_no_note():
    for n in (0, None):
        logs = []
        res = run(fake(watchers=n), log=logs.append)
        assert "watchers" not in res and "top" not in res
        assert "attached" not in "\n".join(logs + bench.table(res))


def test_the_plan_and_the_json_say_top_is_attached(monkeypatch, tmp_path, capsys):
    bench.main(backend="omlx", plan_only=True, top="attention")
    out = capsys.readouterr().out
    assert "\n  top attached: attention screen (not in the word edit, engram inspection or memory)\n" in out and "watched" not in out
    bench.main(backend="omlx", plan_only=True, top="board", only_heads=True)
    assert "\n  top attached: board\n" in capsys.readouterr().out
    bench.main(plan_only=True)
    assert "top attached" not in capsys.readouterr().out
    srv = fake()
    monkeypatch.setattr(bench, "pick", lambda backend, model=None: (srv, "M"))
    bench.main(repeats=1, contexts=[], max_tokens=20, json_path=str(tmp_path / "b.json"), top="board")
    assert json.loads((tmp_path / "b.json").read_text())["top"] == "board"


def test_the_cli_takes_each_screen(monkeypatch, capsys):
    got = []
    monkeypatch.setattr(bench, "main", lambda **k: got.append(k))
    for top in bench.TOP:
        cli.main(["bench", "--top", top])
    assert [k["top"] for k in got] == ["board", "attention"]
    with pytest.raises(SystemExit):
        cli.main(["bench", "--top", "steer"])
    assert "invalid choice" in capsys.readouterr().err
