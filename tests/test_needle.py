"""metalscope needle: the text it builds, what it asks the user, the one request it sends."""
import pytest

from metalscope import backends, cli, client, config, livecheck, needle
from metalscope.learn import grade, state

STATUS = dict(
    omlx=dict(up=True, url="http://o", tracing="on", models=[
        dict(name="Big-oQ8e", ctx=262144, loaded=False), dict(name="Small-oQ4e", ctx=32768, loaded=True)]),
    ds4=dict(up=True, ready=True, url="http://d", serving="V-ds4", orphaned=[], models=[
        dict(name="V-ds4", ctx=1048576, loaded=True), dict(name="Other-ds4", ctx=4096, loaded=False)]),
    llama=dict(up=False, ready=False, url="http://l", serving=None, orphaned=[], models=[
        dict(name="G-llama", ctx=8192, loaded=False)]),
    memory_free=40, mode="off")


def test_the_same_seed_gives_the_same_text_and_another_seed_another():
    a, b, c = needle.messages(2000, 0.5, 7), needle.messages(2000, 0.5, 7), needle.messages(2000, 0.5, 8)
    assert a == b != c
    text = a[0]["content"]
    assert a[0]["role"] == "user" and text.startswith("Volume 2-50. ") and text.count(needle.NEEDLE) == 1
    assert text.endswith(f"Question: {needle.QUESTION} Answer in a few words.")
    assert abs(len(text) / needle.CHARS_PER_TOKEN - 2000) < 100          # about the length asked for


def test_the_needle_sits_at_its_depth_and_is_the_only_mention_of_its_answer():
    where = []
    for depth in (0.0, 0.5, 1.0):
        text = needle.messages(4000, depth, 3)[0]["content"]
        assert text.lower().count(needle.ANSWER) == 1
        where.append(text.index(needle.NEEDLE) / len(text))
    assert where[0] < 0.05 and 0.45 < where[1] < 0.55 and where[2] > 0.9


def test_chars_a_token_is_measured_where_the_server_tokenizes():
    class Server:
        def __init__(self, caps): self._caps = caps
        def caps(self): return self._caps
        def tokenize(self, text): return list(range(len(text) // 5))
    assert needle.chars_a_token(Server([])) == needle.CHARS_PER_TOKEN
    assert abs(needle.chars_a_token(Server(["token_prompts"])) - 5) < 0.01


@pytest.mark.parametrize("text, n", [("8000", 8000), ("8,000", 8000), ("8k", 8000), ("64K", 64000), (" 0.5k ", 500)])
def test_tokens_reads_a_count_as_typed(text, n):
    assert needle.tokens(text) == n


@pytest.mark.parametrize("text", ["", "k", "lots", "0", "-3k", "8kk"])
def test_tokens_refuses_what_is_no_count(text):
    with pytest.raises(ValueError):
        needle.tokens(text)


def test_choices_are_the_models_that_can_answer_now():
    # oMLX loads the model a request names: each of its models; a hosted engine: the one it serves; a stopped one: none
    assert [(m["name"], m["engine"], m["ctx"], m["loaded"]) for m in needle.choices(STATUS)] == [
        ("Big-oQ8e", "omlx", 262144, False), ("Small-oQ4e", "omlx", 32768, True), ("V-ds4", "ds4", 1048576, True)]
    loading = dict(STATUS, ds4=dict(STATUS["ds4"], ready=False))
    assert [m["name"] for m in needle.choices(loading)] == ["Big-oQ8e", "Small-oQ4e"]
    assert needle.choices(dict(STATUS, omlx=dict(STATUS["omlx"], up=False), ds4=dict(STATUS["ds4"], up=False))) == []


def test_pick_model_takes_a_number_a_part_of_a_name_or_enter_for_the_loaded_one(capsys):
    found = needle.choices(STATUS)
    answers = lambda *a: (lambda it: lambda prompt: next(it))(iter(a))
    assert needle.pick_model(found, answers(""))["name"] == "Small-oQ4e"            # the first loaded
    assert needle.pick_model(found, answers("1"))["name"] == "Big-oQ8e"
    assert needle.pick_model(found, answers("ds4"))["name"] == "V-ds4"
    assert needle.pick_model(found, answers("9", "oq", "3"))["name"] == "V-ds4"      # out of range, two names, then 3
    out = capsys.readouterr().out
    assert "262,144" in out and "loaded" in out and "a number from 1 to 3" in out


def test_pick_context_takes_a_count_or_enter_for_the_default(capsys):
    answers = lambda *a: (lambda it: lambda prompt: next(it))(iter(a))
    assert needle.pick_context(32768, answers("")) == needle.CONTEXT
    assert needle.pick_context(None, answers("many", "16k")) == 16000
    assert "is not a token count" in capsys.readouterr().out


class FakeServer:
    def __init__(self, reply="A spoonful of pickled ginger.", thought="", error=None):
        self.sent, self.reply, self.thought, self.error = [], reply, thought, error

    def caps(self):
        return []

    def post(self, path, body, timeout=60, headers=None):
        self.sent.append((path, body, headers))
        if self.error:
            raise client.ServerError(self.error)
        return dict(choices=[dict(message=dict(content=self.reply, reasoning_content=self.thought))],
                    usage=dict(prompt_tokens=7911))


@pytest.fixture
def served(monkeypatch):
    server = FakeServer()
    monkeypatch.setattr(backends, "status", lambda: STATUS)
    monkeypatch.setattr(state, "busy", lambda: None)
    monkeypatch.setattr(client, "for_model", lambda name: server)
    monkeypatch.setattr(grade, "thinking_fields", lambda model, think, srv=None: {"thinking": think})
    monkeypatch.setattr(livecheck, "saved_traces", lambda t0, model, wait=0, client="x": [dict(id="t-1")] if client is None else [])
    monkeypatch.setattr(config, "load_settings", lambda: dict(mode="off"))
    return server


def test_main_sends_one_traced_unsteered_chat_and_says_where_to_look(served, capsys):
    assert needle.main("Small-oQ4e", 2000, depth=0.9, seed=5, interactive=False) is True
    (path, body, headers), = served.sent
    assert path == "/v1/chat/completions" and headers == {config.HEADER: "on", config.STEER_HEADER: ""}   # no client name: a chat
    assert body["model"] == "Small-oQ4e" and body["messages"] == needle.messages(2000, 0.9, 5)
    assert (body["max_tokens"], body["temperature"], body["stream"], body["thinking"]) == (needle.MAX_TOKENS, 0.0, False, False)
    out = capsys.readouterr().out
    assert "about 2,000 tokens to Small-oQ4e (omlx), the needle at 90%, thinking off, seed 5" in out
    assert "reply: A spoonful of pickled ginger." in out and "found (pickled ginger) · 7,911 prompt tokens" in out
    assert 'trace t-1 · in metalscope top: the session "Volume 2-90"' in out


def test_main_without_a_terminal_takes_the_first_model_and_the_default_context(served, capsys):
    needle.main(interactive=False)
    body = served.sent[0][1]
    assert body["model"] == "Big-oQ8e" and body["messages"][0]["content"].startswith("Volume 8-50. ")


def test_main_on_a_terminal_asks_for_what_is_not_given(served, capsys):
    asked = []
    answers = iter(["3", "4k"])
    needle.main(ask_user=lambda prompt: (asked.append(prompt), next(answers))[1], interactive=True)
    assert asked == ["model [2]: ", f"context length in tokens, up to 1,048,576 [{needle.CONTEXT:,}]: "]
    body = served.sent[0][1]
    assert body["model"] == "V-ds4" and body["messages"][0]["content"].startswith("Volume 4-50. ")
    served.sent.clear()
    needle.main("Big-oQ8e", 2000, ask_user=lambda prompt: pytest.fail("asked"), interactive=True)   # both given: nothing asked
    assert served.sent[0][1]["model"] == "Big-oQ8e"


def test_main_a_new_seed_each_run_unless_given(served, capsys):
    needle.main("Small-oQ4e", 2000, interactive=False)
    needle.main("Small-oQ4e", 2000, interactive=False)
    assert served.sent[0][1]["messages"] != served.sent[1][1]["messages"]


def test_main_says_not_found_and_thinking_on_asks_for_a_longer_reply(served, capsys):
    served.reply, served.thought = "I could not find it.", "Let me look."
    assert needle.main("Small-oQ4e", 2000, think=True, interactive=False) is False
    body = served.sent[0][1]
    assert body["max_tokens"] == needle.THINK_TOKENS and body["thinking"] is True
    out = capsys.readouterr().out
    assert "not found (pickled ginger)" in out and "it thought first" in out


def test_main_refuses_before_sending(served, monkeypatch):
    with pytest.raises(SystemExit, match="runs at a context of 32,768 tokens: ask for at most 32,720"):
        needle.main("Small-oQ4e", 32768, interactive=False)
    with pytest.raises(SystemExit, match="Nope cannot answer now .*Big-oQ8e, Small-oQ4e, V-ds4"):
        needle.main("Nope", 2000, interactive=False)
    with pytest.raises(SystemExit, match="--depth"):
        needle.main("Small-oQ4e", 2000, depth=1.5, interactive=False)
    monkeypatch.setattr(state, "busy", lambda: "a job is running: learning crunchy")
    with pytest.raises(SystemExit, match="not now: a job is running"):
        needle.main("Small-oQ4e", 2000, interactive=False)
    monkeypatch.setattr(state, "busy", lambda: None)
    monkeypatch.setattr(backends, "status", lambda: dict(omlx=dict(up=False, models=[]), memory_free=None, mode="off"))
    with pytest.raises(SystemExit, match="no model can answer"):
        needle.main(interactive=False)
    assert served.sent == []


def test_main_passes_on_a_server_error_and_a_reply_no_trace_was_saved_for(served, monkeypatch, capsys):
    served.error = "the prompt needs 112.7 GB"
    with pytest.raises(SystemExit, match="error: the prompt needs 112.7 GB"):
        needle.main("Small-oQ4e", 2000, interactive=False)
    served.error = None
    monkeypatch.setattr(livecheck, "saved_traces", lambda *a, **k: [])
    needle.main("Small-oQ4e", 2000, interactive=False)
    assert "no trace was saved (metalscope doctor)" in capsys.readouterr().out


def test_main_says_when_attention_recording_is_off(served, monkeypatch, capsys):
    monkeypatch.setattr(config, "load_settings", lambda: dict(mode="on", attn=False))
    needle.main("Small-oQ4e", 2000, interactive=False)
    assert "attention recording is off" in capsys.readouterr().out


def test_the_command_line_hands_its_arguments_to_main(monkeypatch):
    got = []
    monkeypatch.setattr(needle, "main", lambda *a: got.append(a))
    cli.main(["needle", "Small-oQ4e", "--context", "64k", "--depth", "0.1", "--seed", "4", "--think", "--max-tokens", "9"])
    cli.main(["needle"])
    assert got == [("Small-oQ4e", 64000, 0.1, 4, True, 9), (None, None, needle.DEPTH, None, False, None)]
