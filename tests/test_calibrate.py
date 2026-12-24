"""Calibration (learn.calibrate): graded conversations, the dose search, each model's chat format, runaway doses,
calibrate jobs, and a calibration per served copy."""
import json
import types

import pytest

from metalscope import models
from metalscope.learn import command as Cmd, plan as P, spawn, state
from tests.helpers import learn_job


pytestmark = pytest.mark.usefixtures("all_served", "dose_units")


CKPT = "Qwen3.8-Flash-Next"      # the checkpoint the calibration tests' served model ``m`` is linked to: its chat format


def _row(arc, dose, turn, attempt=1, failed=None, answer="a" * 50):
    """One recorded attempt as calibrate.converse records it."""
    return dict(arc=arc, dose=dose, turn=turn, attempt=attempt, failed=failed, user=f"{arc} {turn}?", answer=answer,
                text=f"t</think>{answer}", tool=failed == "tool", seconds=1.0)


def _grade(arc, dose, turn, style=2, coherence=3, broken=False, useful=None):
    g = dict(arc=arc, dose=dose, turn=turn, kind="turn", style=style, coherence=coherence, broken=broken)
    return g if useful is None else dict(g, useful=useful)


def test_a_good_reply_is_useful_too_unless_its_grade_has_no_useful():
    from metalscope.learn import calibrate as K
    rows = [_row(a, d, t) for d in (0.0, 0.4) for a in K.ARCS for t in range(1, 7)]
    # useful 1 is not good, 2 and 3 are; a grade the grader left useful out of: style and coherence only.
    use = {1: 1, 2: 2, 3: 3, 4: None, 5: 0}
    grades = [_grade(a, 0.4, t, useful=use.get(t, 3)) for a in K.ARCS for t in range(1, 7)]
    why = K.verdicts(rows, grades, 0.4)
    assert why[("casual", 1)] == ["not useful"] and why[("casual", 5)] == ["not useful"]
    assert why[("casual", 2)] == why[("casual", 3)] == why[("casual", 4)] == why[("casual", 6)] == []
    assert K.tally(rows, grades, 0.4)["good"] == 12 and "not useful" in K.WHY_NOT
    # Plain by the same rule: an unstyled plain reply was never good; useful only adds a reason.
    plain = [_grade(a, 0.0, t, style=0, useful=1 if t == 1 else 3) for a in K.ARCS for t in range(1, 7)]
    assert K.verdicts(rows, plain, 0.0)[("casual", 1)] == ["style too low", "not useful"]
    assert K.tally(rows, plain, 0.0)["good"] == 0


def test_a_good_reply_is_styled_coherent_first_try_and_before_the_first_break():
    from metalscope.learn import calibrate as K
    rows = [_row(a, 0.4, t) for a in K.ARCS for t in range(1, 7)]
    grades = [_grade(a, 0.4, t) for a in K.ARCS for t in range(1, 7)]
    assert len(K.good_turns(rows, grades, 0.4)) == 18
    # casual turn 2 needed a retry: never good, though graded well; the conversation goes on.
    rows = [r for r in rows if (r["arc"], r["turn"]) != ("casual", 2)]
    rows += [_row("casual", 0.4, 2, attempt=1, failed="tool"), _row("casual", 0.4, 2, attempt=2)]
    # dinner breaks at turn 4: 4, 5 and 6 are not good, even graded styled; explain turn 1 is only a hint (style 1).
    grades = [_grade(a, 0.4, t, broken=(a, t) == ("dinner", 4), style=1 if (a, t) == ("explain", 1) else 2)
              for a in K.ARCS for t in range(1, 7)]
    good = K.good_turns(rows, grades, 0.4)
    assert ("casual", 2) not in good and ("casual", 3) in good
    assert [t for a, t in good if a == "dinner"] == [1, 2, 3] and ("explain", 1) not in good and len(good) == 13
    # Coherence 1 is not good either; an ungraded turn is not good and breaks nothing.
    grades = [g for g in grades if (g["arc"], g["turn"]) != ("explain", 2)]
    grades = [dict(g, coherence=1) if (g["arc"], g["turn"]) == ("explain", 3) else g for g in grades]
    assert sorted(t for a, t in K.good_turns(rows, grades, 0.4) if a == "explain") == [4, 5, 6]
    t = K.tally(rows, grades, 0.4)
    assert (t["good"], t["turns"], t["attempts"], t["failed"], t["graded"]) == (11, 18, 19, dict(tool=1, thinking=0, short=0), 17)
    assert K.failed_share(rows, 0.4) == pytest.approx(1 / 19) and K.tally(rows, grades, 0.9)["coherence"] is None
    # The mean grades over the graded turns (16 at style 2, explain 1 at style 1; one coherence 1 among 3s).
    assert K.mean_grade(grades, 0.4, "style") == round(33 / 17, 2) and t["coherence"] == K.mean_grade(grades, 0.4, "coherence") == round(49 / 17, 2)
    assert K.mean_grade(grades, 0.9, "style") is None
    assert all(w in K.WHY_NOT for why in K.verdicts(rows, grades, 0.4).values() for w in why)
    # A turn still failing after every attempt breaks its conversation, even graded as not broken.
    rows = [r for r in rows if (r["arc"], r["turn"]) != ("explain", 5)]
    rows += [_row("explain", 0.4, 5, attempt=a, failed="short") for a in (1, 2, 3)]
    assert sorted(t for a, t in K.good_turns(rows, grades, 0.4) if a == "explain") == [4]


def test_the_search_rules():
    from metalscope.learn import calibrate as K
    # 0.1 either side of the best tried (most good, ties lower), within 0.1-0.9, not run, nothing above a dose that broke.
    assert K.second_pass({0.2: 5, 0.4: 15, 0.6: 16, 0.8: 3}, set()) == [0.5, 0.7]
    assert K.second_pass({0.2: 14, 0.4: 15}, set()) == [0.3, 0.5]
    assert K.second_pass({0.1: 3, 0.2: 14}, set()) == [0.3]                    # 0.1 below was run
    assert K.second_pass({0.2: 0, 0.4: 6, 0.6: 6, 0.8: 2}, set()) == [0.3, 0.5]
    assert K.second_pass({0.2: 0, 0.4: 2, 0.6: 9, 0.8: 10}, set()) == [0.7, 0.9]
    assert K.second_pass({0.8: 4, 0.9: 9}, set()) == []                        # 1.0 is past the top
    assert K.second_pass({0.2: 8, 0.4: 3}, {0.4}) == [0.1, 0.3]
    assert K.second_pass({0.2: 8, 0.4: 3}, {0.2}) == [0.1]
    assert K.best({0.2: 5, 0.3: 14, 0.4: 17}) == 0.4 and K.best({0.2: 5, 0.4: 9, 0.6: 9}) == 0.4
    assert K.summary_text(dict(default_dose=0.3, good=14, turns=18)) == "14/18 good @0.3"


def _asks_through_a_client(monkeypatch, failures):
    """An ask that posts through a real client.Client whose requests meet ``failures`` in turn (what urlopen raises,
    or "cut": a 500 whose body is cut short, as oMLX out of memory sends), then a whole reply; and the asks made."""
    import http.client
    import io
    import urllib.error

    from metalscope import client
    asks = []

    class Resp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    class Cut(io.BytesIO):
        def read(self, *a):
            raise http.client.IncompleteRead(b"x")

    def urlopen(req, timeout):
        asks.append(req.full_url)
        if len(asks) > len(failures):
            return Resp(b'{"ok": true}')
        f = failures[len(asks) - 1]
        raise urllib.error.HTTPError(req.full_url, 500, "err", {}, Cut()) if f == "cut" else f
    monkeypatch.setattr(client.urllib.request, "urlopen", urlopen)
    return (lambda prompt: client.Client("http://omlx", api_key="").post("/v1/completions", {})), asks


def test_a_dropped_reply_is_asked_again_after_a_pause_and_a_refusal_is_not(monkeypatch):
    """A reply the server dropped (out of memory: a 500 cut short, the connection reset) is asked again after a pause,
    each drop logged, in the conversations and the grading alike. Not asked again: a refusal (4xx), steering that
    could not be set up (it would fail again), no server listening, a timeout (the request may still be running)."""
    import socket
    import urllib.error

    from metalscope import client
    from metalscope.learn import calibrate as K
    monkeypatch.setattr(K, "DROP_PAUSES", (0, 0))
    prefix = "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
    good = dict(text="t</think>" + "a" * 50, answer="a" * 50, tool=False, seconds=1.0)
    rows, said = [], []
    ask, asks = _asks_through_a_client(monkeypatch, ["cut", urllib.error.URLError(ConnectionResetError("reset"))])
    K.converse(lambda prompt: ask(prompt) and good, prefix, ["hi", "and?"], rows.append, log=said.append)
    assert len(asks) == 4 and [(r["turn"], r["attempt"]) for r in rows] == [(1, 1), (2, 1)]
    assert said == ["the server dropped the reply (1): asking again in 0 s",
                    "the server dropped the reply (2): asking again in 0 s"]
    steer = client.ServerError("POST /v1/completions: HTTP 503: metalscope could not set up steering: no vector", 503,
                               "metalscope could not set up steering: no vector")
    for exc in (client.ServerError("POST /v1/completions: HTTP 400: bad", 400, "bad"), steer):
        def refused(prompt, exc=exc):
            said.append("asked")
            raise exc
        said.clear()
        with pytest.raises(client.ServerError) as got:
            K.converse(refused, prefix, ["hi"], rows.append, log=said.append)
        assert got.value is exc and said == ["asked"]
    for failure, why in ((urllib.error.URLError(ConnectionRefusedError("refused")), "no metalscope server at http://omlx"),
                         (urllib.error.URLError(socket.timeout("timed out")), "timed out"),
                         (TimeoutError("timed out"), "timed out")):
        ask, asks = _asks_through_a_client(monkeypatch, [failure] * 3)
        with pytest.raises(client.ServerError, match=why):
            K.converse(ask, prefix, ["hi"], rows.append, log=said.append)
        assert len(asks) == 1, failure
    ask, asks = _asks_through_a_client(monkeypatch, ["cut"] * 3)
    with pytest.raises(K.Dropped) as got:
        K.converse(ask, prefix, ["hi"], rows.append, log=said.append)
    assert str(got.value) == "the server dropped the reply 3 times (last: POST /v1/completions: HTTP 500: )"
    assert len(asks) == 3 and isinstance(got.value.__cause__, client.ServerError)
    # The grader: a drop asked again, then graded; dropped every time, that version is left ungraded.
    grades = json.dumps([dict(turn=1, kind="turn", style=2, coherence=3, broken=False, why="")])
    ask, asks = _asks_through_a_client(monkeypatch, ["cut"])
    got = K.grade_file(lambda prompt: ask(prompt) and grades, "text", "casual", {"V1": [(1, "turn")]}, log=said.append)
    assert got["V1"][0]["style"] == 2 and len(asks) == 2
    ask, asks = _asks_through_a_client(monkeypatch, ["cut"] * 9)
    said.clear()
    assert K.grade_file(ask, "text", "casual", {"V1": [(1, "turn")]}, log=said.append) == {"V1": None}
    assert len(asks) == 3 and said[-1] == ("grading casual V1: the server dropped the reply 3 times "
                                          "(last: POST /v1/completions: HTTP 500: ); left ungraded")


def test_a_grading_reply_without_grades_is_logged_with_how_it_ended():
    """A grader reply with no usable grades: its finish, its token count (server_ask's ``said``) and its start."""
    from metalscope.learn import calibrate as K
    said = []

    def ask(prompt):
        return "Let me compare the versions. " * 20
    ask.said = dict(finish="length", tokens=4096)
    assert K.grade_file(ask, "text", "casual", {"V1": [(1, "turn")]}, log=said.append) == {"V1": None}
    assert len(said) == K.GRADE_ATTEMPTS
    assert said[0] == ("grading casual V1: attempt 1, no usable grades in the reply (finish length, 4096 tokens): "
                       + repr(("Let me compare the versions. " * 20)[:200]))


def test_a_calibration_whose_replies_are_dropped_every_time_says_what_happened_and_what_to_do(monkeypatch):
    import http.client

    from metalscope import config
    from metalscope.learn import calibrate as K
    from metalscope.omlx import admin as omlx_admin
    server, _ = _calibration_setup(monkeypatch, lambda dose, turn: 2)
    monkeypatch.setattr(K, "DROP_PAUSES", (0, 0))

    def dropped(self, *a, **k):
        raise http.client.IncompleteRead(b"x")
    monkeypatch.setattr(_ChatSession, "complete", dropped)
    for engine, log in (("omlx", f"oMLX's log says why: {omlx_admin.OMLX_LOG}"),
                        ("ds4", f"ds4-server's log says why: {config.home() / 'ds4' / 'ds4-server.log'}")):
        server.status = lambda engine=engine: dict(engine=engine)
        with pytest.raises(RuntimeError) as exc:
            K.calibrate("toy", "m", server=server, log=lambda m: None)
        assert str(exc.value) == ("the server dropped the reply 3 times (last: IncompleteRead(1 bytes read)); "
                                  f"out of memory? {log}; run it again: metalscope concept calibrate toy m")
        assert isinstance(exc.value.__cause__, K.Dropped)


def test_the_qwen_opening_is_the_templates_system_message_without_tools():
    from metalscope.learn import calibrate as K
    # Qwen3.8 (Flash Next, on either engine, a linked copy too): its effort sentence at low, then the system text.
    low = ("<|im_start|>system\nReasoning effort is set to low. Keep your thinking brief and focused, moving directly to "
           "the conclusion without unnecessary elaboration.\n\nYou are a helpful assistant.<|im_end|>\n")
    models.link("flash", "Qwen3.8-Flash-Next")
    assert K.context("Qwen3.8-Flash-Next-oQ4e-mtp") == K.context("Qwen3.8-Flash-Next-ds4-q4k") == K.context("flash") == low
    # Qwen3.6's and Qwen3.5's templates have no effort sentence.
    plain = "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
    assert K.context("Qwen3.6-35B-A3B-MLX-4bit") == K.context("mlx-community/Qwen3.5-2B-4bit") == plain
    assert K.render_chat(low, [], "Hey!") == low + "<|im_start|>user\nHey!<|im_end|>\n<|im_start|>assistant\n<think>\n"
    with pytest.raises(RuntimeError, match="none of them"):
        K.context("Llama-3.1-8B")


def test_the_deepseek_v41_opening_is_its_system_message_with_thinking_on():
    from metalscope.learn import calibrate as K
    v4 = ("<｜begin▁of▁sentence｜><｜System｜>Reasoning Effort: 75 (range 1-100, the higher the value, the more thorough "
          "the reasoning)\n\nYou are a helpful assistant.")
    assert K.context("DeepSeek-V4.1-Flash-ds4-q2") == v4
    assert K.render_chat(v4, [], "Hey!") == v4 + "<｜User｜>Hey!<｜Assistant｜><think>"


def test_inkling_2_converses_in_its_channels_at_low_effort_and_its_parsed_replies_read_as_opened():
    """Inkling 2's opening is its template's: the system message, then its effort line at "low" (0.2); a turn closes
    the user's message and the model opens its own. oMLX's parser gives a reply as <think>THINKING</think>ANSWER (or the
    answer alone): read as if the prompt had opened the thinking, as the other formats' are."""
    from metalscope.learn import calibrate as K
    ink = ("<|message_system|><|content_text|>You are a helpful assistant.<|end_message|>"
           "<|message_system|><|content_text|>Thinking effort level: 0.2<|end_message|>")
    assert K.context("Inkling-2-Mini-oQ4e-mtp") == ink
    assert K.render_chat(ink, [], "Hey!") == ink + "<|message_user|><|content_text|>Hey!<|end_message|>"
    assert K.render_chat(ink, [("hi", "hm", "Hello!"), ("and?", "", "Yes.")], "more") == ink + (
        "<|message_user|><|content_text|>hi<|end_message|>"
        "<|message_model|><|content_thinking|>hm<|end_message|>"
        "<|message_model|><|content_text|>Hello!<|end_message|><|content_model_end_sampling|>"
        "<|message_user|><|content_text|>and?<|end_message|>"                               # no thinking: none rendered
        "<|message_model|><|content_text|>Yes.<|end_message|><|content_model_end_sampling|>"
        "<|message_user|><|content_text|>more<|end_message|>")
    prompt = K.render_chat(ink, [], "Hey!")
    answer = "Hello! " + "x" * 40

    def r(text):
        text = K.opened(prompt, text)
        return dict(text=text, answer=K.answer_text(text), tool=K.is_tool(text))
    assert K.opened(prompt, "<think>hm</think>" + answer) == "hm</think>" + answer
    assert r("<think>hm</think>" + answer)["answer"] == answer and K.failed(r("<think>hm</think>" + answer)) is None
    assert r(answer)["answer"] == answer and K.failed(r(answer)) is None                 # no thinking written: the answer
    assert K.failed(r("<think>still thinking")) == "thinking"                            # cut short in its thinking
    assert K.failed(r("<think>hm</think>")) == "short"                                   # a tool call alone: left out
    assert K.failed(r("<think>hm</think><|content_invoke_tool_json|>{}")) == "tool"      # unparsed, it would be seen
    assert K.history_turn("u", K.opened(prompt, "<think>hm</think>Sure.")) == ("u", "hm", "Sure.")
    assert K.history_turn("u", K.opened(prompt, "Sure.")) == ("u", "", "Sure.")
    assert K.opened("<|im_start|>system\nS<|im_end|>\n", "hm</think>Hi") == "hm</think>Hi"   # other formats: as is
    assert K._shown(K.opened(prompt, answer)) == "<think></think>" + answer
    # Mistral 5 Nano: its own opening in front where the text ends the thinking with its mark; its end token cut
    assert K._shown("hm[/THINK]Sure.</s>") == "[THINK]hm[/THINK]Sure."
    assert K._shown("[THINK]hm[/THINK]Sure.") == "[THINK]hm[/THINK]Sure."


def test_qwen4_converses_as_its_own_renderer_writes_it():
    """Qwen4 (on oMLX or llama.cpp; not Flash Next, a Qwen3.8) renders in Python shipped with the checkpoint
    (encoding_qwen4.py). The expected strings are its ``render_string`` output, pasted (thinking on, effort low): the
    effort in a system turn of its own, first; the reply opened with <think> and no newline; earlier thinking kept
    in a tight <think></think> block. oMLX hands a raw completion back as is: thinking, </think>, the answer."""
    from metalscope.learn import calibrate as K
    q4 = ("<|im_start|>system\nReasoning effort is set to low.<|im_end|>\n"
          "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n")
    assert K.context("Qwen4-35B-A3B-oQ4e") == K.context("Qwen4-35B-A3B-Q4_K_M-llama") == q4
    assert K.context("Qwen3.8-Flash-Next-oQ4e-mtp") != q4 and K.context("Qwen3.6-35B-A3B-MLX-4bit") != q4
    assert K.render_chat(q4, [], "Hey!") == (
        "<|im_start|>system\nReasoning effort is set to low.<|im_end|>\n<|im_start|>system\nYou are a helpful "
        "assistant.<|im_end|>\n<|im_start|>user\nHey!<|im_end|>\n<|im_start|>assistant\n<think>")
    assert K.render_chat(q4, [("hi", "hm", "Hello!"), ("and?", "", "Yes.")], "more") == (
        "<|im_start|>system\nReasoning effort is set to low.<|im_end|>\n<|im_start|>system\nYou are a helpful "
        "assistant.<|im_end|>\n<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>hm</think>Hello!"
        "<|im_end|>\n<|im_start|>user\nand?<|im_end|>\n<|im_start|>assistant\n<think></think>Yes.<|im_end|>\n"
        "<|im_start|>user\nmore<|im_end|>\n<|im_start|>assistant\n<think>")
    r = lambda text: dict(text=text, answer=K.answer_text(text), tool=K.is_tool(text))
    reply = "The user is greeting me. Keep it brief.</think>Hey! Doing well, thanks for asking. What's on your mind?"
    assert K.opened(K.render_chat(q4, [], "Hey!"), reply) == reply
    assert K.answer_text(reply) == "Hey! Doing well, thanks for asking. What's on your mind?" and K.failed(r(reply)) is None
    assert K.history_turn("Hey!", reply) == ("Hey!", "The user is greeting me. Keep it brief.",
                                             "Hey! Doing well, thanks for asking. What's on your mind?")
    # Its tool call, as its renderer writes one after the thinking.
    call = "hm</think><tool_call>\n<function=bash>\n<parameter=command>\nls\n</parameter>\n</function>\n</tool_call>"
    assert K.failed(r(call)) == "tool" and K.history_turn("ls", call) == ("ls", "hm", "(no answer)")
    assert K.failed(r("still thinking")) == "thinking"


def test_mistral_5_nano_converses_in_its_own_format_at_low_effort():
    """Mistral 5 Nano (nemochonk): its template's system prompt, then its settings at low effort (the first user turn
    only); the reply opened with [THINK], earlier thinking kept as its template renders reasoning_content (the
    expected string is the template's render, pasted). llama-server leaves its control tokens out of a completion's
    text unless asked: each reply asks for [/THINK] and [TOOL_CALLS] among config.PRESERVED_TOKENS, so the answer is
    found."""
    from metalscope.learn import calibrate as K
    nano = ('<s>[SYSTEM_PROMPT]You are a helpful assistant.[/SYSTEM_PROMPT]'
            '[MODEL_SETTINGS]{"reasoning_effort": "low"}[/MODEL_SETTINGS]')
    assert K.context("NemoChonk-Nano-95B-A7B-Preview-MXFP4") == nano
    assert K.render_chat(nano, [("hi", "hm", "Hello!")], "more") == nano + (
        "[INST]hi[/INST][THINK]hm[/THINK]Hello!</s>[INST]more[/INST][THINK]")
    r = lambda text: dict(text=text, answer=K.answer_text(text), tool=K.is_tool(text))
    answer = "Hello! " + "x" * 40
    assert r("hm[/THINK]" + answer)["answer"] == answer and K.failed(r("hm[/THINK]" + answer)) is None
    assert K.failed(r("still thinking")) == "thinking"
    assert K.failed(r('hm[/THINK][TOOL_CALLS]bash[ARGS]{"command": "ls"}')) == "tool"
    assert K.history_turn("u", "hm[/THINK]Sure.[TOOL_CALLS]x") == ("u", "hm", "Sure.")
    assert K.opened(K.render_chat(nano, [], "Hey!"), "hm[/THINK]Hi") == "hm[/THINK]Hi"
    sent = []

    class Srv:
        def complete(self, model, prompt, steer, max_tokens, traced=True, fields=None):
            sent.append(fields)
            return dict(text="hm[/THINK]" + answer, seconds=1.0)
    assert K.reply(Srv(), "m", K.render_chat(nano, [], "Hey!"), "")["answer"] == answer
    K.reply(Srv(), "m", K.render_chat("<|im_start|>system\nS<|im_end|>\n", [], "Hey!"), "")
    from metalscope import config
    assert sent == [{"preserved_tokens": config.PRESERVED_TOKENS}, None]
    assert {"[/THINK]", "[TOOL_CALLS]"} <= set(config.PRESERVED_TOKENS)


def test_conversations_render_each_template_and_fail_as_a_user_sees_it():
    from metalscope.learn import calibrate as K
    q = "<|im_start|>system\nS<|im_end|>\n"
    assert K.render_chat(q, [("hi", "hm", "Hello!")], "more") == (
        q + "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>\nhm\n</think>\n\nHello!<|im_end|>\n"
        "<|im_start|>user\nmore<|im_end|>\n<|im_start|>assistant\n<think>\n")
    d = "<｜begin▁of▁sentence｜><｜System｜>S"
    assert K.render_chat(d, [("hi", "hm", "Hello!")], "more") == (
        d + "<｜User｜>hi<｜Assistant｜><think>hm</think>Hello!<｜end▁of▁sentence｜><｜User｜>more<｜Assistant｜><think>")
    with pytest.raises(RuntimeError, match="none"):
        K.render_chat("<s>[INST] S", [], "hey")
    r = lambda text: dict(text=text, answer=K.answer_text(text), tool=K.is_tool(text))
    assert K.failed(r("hm</think>\n\n<tool_call>\n<function=bash>")) == "tool"
    assert K.failed(r("still thinking")) == "thinking" and K.failed(r("hm</think>Hi!<|im_end|>")) == "short"
    assert K.failed(r("hm</think>" + "x" * 40)) is None
    assert K.history_turn("u", "hm</think>Sure.<tool_call>x") == ("u", "hm", "Sure.")
    assert K.history_turn("u", "thinking forever") == ("u", "", "(no answer)")
    assert K.header("toy", 5, 0.4) == "toy@0.4/5" and K.header("toy", 5, 0.0) == ""
    assert K.style_of({"description": "Soft, fluffy, furry textures against hard, cold, smooth ones. No animals."}) == \
        "Soft, fluffy, furry textures"
    assert K.style_of({"description": "Soft things.", "learned": {"request": "Talk like an otaku."}}) == "Talk like an otaku"
    assert K.target_side("Cooperating (giving ground against one's gain) against defecting") == "Cooperating (giving ground against one's gain)"


def test_grades_are_read_back_only_when_every_entry_is_usable():
    from metalscope.learn import calibrate as K
    want = [(1, "turn"), (2, "turn")]
    ok = [dict(version="V2", turn=1, kind="turn", style=2, coherence=3, useful=3, broken=False, why=""),
          dict(version="V2", turn=2, kind="turn", style="3", coherence=1, useful=1, broken="true", why="loops")]
    got = K.parse_chat_grades("Here you go:\n" + json.dumps(ok) + "\nDone.", want)
    assert [(g["turn"], g["style"], g["coherence"], g["broken"]) for g in got] == [(1, 2, 3, False), (2, 3, 1, True)]
    assert K.parse_chat_grades(json.dumps(ok[:1]), want) is None                                   # one missing
    assert K.parse_chat_grades(json.dumps([ok[0], dict(ok[1], style=4)]), want) is None            # out of range
    assert K.parse_chat_grades(json.dumps([ok[0], dict(ok[1], broken=None)]), want) is None
    assert K.parse_chat_grades(json.dumps({"grades": ok}), want) is not None
    # A grader that answers every version in one array: only the asked version's entries are filed under it.
    other = [dict(g, version="V1", style=0) for g in ok]
    got = K.parse_chat_grades(json.dumps(other + ok), want, "V2")
    assert [g["style"] for g in got] == [2, 3]
    assert K.parse_chat_grades(json.dumps(other), want, "V2") is None
    assert K.parse_chat_grades(json.dumps([{k: v for k, v in g.items() if k != "version"} for g in ok]), want, "V2")
    for written in (2, "2", "v2", "Version 2", " V 2 "):                # the same version, written otherwise: kept
        assert K.parse_chat_grades(json.dumps([dict(g, version=written) for g in ok]), want, "V2") is not None
    assert K.parse_chat_grades(json.dumps([dict(g, version="Version 12") for g in ok]), want, "V2") is None
    # The grader file: versions by label only, the style looked for, no dose anywhere.
    text = K.blind_text("casual", [("V1", [_row("casual", 0.6, 1, answer=None)]), ("V2", [_row("casual", 0.0, 1)])], "Fluffy")
    assert "## Version V1" in text and "## Version V2" in text and "The style being looked for: Fluffy." in text
    assert "never finished thinking" in text and "0.6" not in text and "PROBE" not in text
    prompt = K.grade_prompt(text, "casual", "V2", 1)
    assert "6-turn conversation" in prompt and "Grade only version V2 now: every entry of V2 (1 entries)" in prompt
    assert "detects" not in prompt


class _ChatSession:
    """The calibration's conversations, faked: thinking then an answer naming its dose; at FAIL and above thinking never ends."""
    calls: list = []
    fail = 0.55
    ramble = staticmethod(lambda dose: False)  # the doses (under FAIL) whose answers run on
    stop_after = None

    def __init__(self, server, client, feed=True):
        assert not feed                    # calibration reads the replies' text only: no live feed


    def complete(self, model, prompt, steer, max_tokens, traced=True, fields=None):
        assert traced == (not steer)       # only the plain replies are traced: the strength table may be measured on them
        dose = float(steer.split("@", 1)[1].split("/", 1)[0]) if "@" in steer else 0.0
        type(self).calls.append((dose, prompt))
        if self.stop_after is not None and len(self.calls) > self.stop_after:
            raise KeyboardInterrupt("stopped")
        user = prompt.rsplit("<|im_start|>user\n", 1)[1].split("<|im_end|>", 1)[0]
        if dose >= self.fail:
            return dict(text="hmm " * 10, seconds=1.0)
        on = " and so on" * 200 if self.ramble(dose) else ""
        return dict(text=f"ok</think>A friendly reply, dose={dose:g}, to: {user}{on}<|im_end|>", seconds=1.0)

    def close(self):
        pass


def _calibration_setup(monkeypatch, style, name="toy"):
    """A served model ``m`` (a copy of CKPT, no traces) with concept ``name`` (steer layer 5); its replies from
    _ChatSession, its grades from ``style(dose, turn)`` (broken where thinking never ended). Returns the server and the
    grade requests (how many versions each file had)."""
    import re
    from types import SimpleNamespace
    from metalscope import client
    models.link("m", CKPT)
    d = models.concept_dir("m", name)               # the model's own texts: the grader's style
    d.mkdir(parents=True, exist_ok=True)
    (d / "concept.json").write_text(json.dumps(dict(description="Talk like a toy. Notes follow.")))
    (d / "pos.txt").write_text("a\n")
    prof = models.profile_path("m", name)
    prof.write_text("{}")
    listing = dict(steer_enabled=True, concepts=[dict(name=name, reader=dict(layer=5, strength=0.4))])
    monkeypatch.setattr(client, "Session", _ChatSession)
    _ChatSession.calls, _ChatSession.stop_after = [], None
    graded = []

    def post(path, body, timeout=None, headers=None):
        assert path == "/v1/chat/completions" and body["temperature"] == 0 and headers == client.UNTRACED
        assert body["chat_template_kwargs"] == {"enable_thinking": False}
        prompt = body["messages"][0]["content"]
        v = re.search(r"Grade only version (V\d+) now", prompt).group(1)
        graded.append(prompt.count("## Version "))
        section = prompt.split(f"## Version {v}\n", 1)[1].split("## Version ", 1)[0].split("</file>", 1)[0]
        out = []
        for turn, answer in re.findall(r"### V\d+ · Turn (\d+)\n\*\*User:\*\* .*\n\n\*\*Assistant:\*\* (.*)\n", section):
            if "never finished" in answer:
                out.append(dict(turn=int(turn), kind="turn", style=0, coherence=0, broken=True, why="no answer"))
            else:
                dose = float(re.search(r"dose=([\d.]+)", answer).group(1))
                out.append(dict(turn=int(turn), kind="turn", style=style(dose, int(turn)), coherence=3, broken=False, why=""))
        return {"choices": [{"message": {"content": json.dumps(out)}}]}
    return SimpleNamespace(get=lambda path: listing, post=post), graded


def test_calibration_searches_grades_everything_together_and_writes_version_4(monkeypatch):
    from metalscope.concepts import calibration_of
    from metalscope.learn import calibrate as K
    # 0.3 and 0.4 style every reply, 0.2 hints; from 0.55 thinking never ends.
    server, graded = _calibration_setup(monkeypatch, lambda dose, turn: 2 if dose >= 0.3 else 1 if dose > 0 else 0)
    progress = []
    out = K.calibrate("toy", "m", server=server, log=lambda m: None, on_progress=lambda n, of: progress.append((n, of)))
    # The progress total is exact from the first grading on (its 12 requests, 36 turns, then 18 requests).
    k = progress[-1][0]
    late = [(n, of) for n, of in progress[:-1] if n > k - 12 - 36 - 18]
    assert len(late) == 66 and all(of == max(k, n + 1) for n, of in late) and progress[-1] == (k, k)
    # Plain, 0.2, 0.4, 0.6 (every attempt failed: 0.8 skipped), then 0.1 either side of the best (0.4).
    doses = list(dict.fromkeys(d for d, _ in _ChatSession.calls))
    assert doses == [0.0, 0.2, 0.4, 0.6, 0.3, 0.5] and sum(1 for d, _ in _ChatSession.calls if d == 0.6) == 54
    assert out["passes"] == [[0.2, 0.4, 0.6], [0.3, 0.5]]
    # Every grading request holds plain and every dose run so far: 4 versions a file, then all 6 again.
    assert graded == [4] * 12 + [6] * 18
    # 0.3, 0.4 and 0.5 have 18 good each: the most, the lower on a tie. No pass or fail.
    assert (out["default_dose"], out["good"], out["turns"]) == (0.3, 18, 18)
    assert out["reason"] == "18/18 good @0.3"
    rows = {s["dose"]: s for s in out["strengths"]}
    assert (rows[0.2]["good"], rows[0.6]["good"], rows[0.6]["attempts"], rows[0.6]["failed"]["thinking"]) == (0, 0, 54, 54)
    assert out["plain"]["good"] == 0 and out["plain"]["attempts"] == 18
    # No trace on record: the built-in opening in the checkpoint's format at low reasoning effort, no tools, every
    # reply steered at its dose (thinking included: the header is per request).
    assert all(p.startswith(K.context(CKPT) + "<|im_start|>user\n") for _, p in _ChatSession.calls)
    assert all(K.QWEN_LOW in p and "# Tools" not in p for _, p in _ChatSession.calls)
    cal = json.loads(models.calibration_path("m", "toy").read_text())
    assert cal["context"].startswith("a built-in system prompt (You are a helpful assistant.), no tools")
    assert cal["version"] == 4 and cal["layer"] == 5 and cal["grader"] == dict(model="m", thinking=False)
    assert cal["default_dose"] == 0.3 and "read_layer" not in cal and cal["prefix_hash"] and cal["max_tokens"] == 4000
    assert calibration_of("m", "toy")["default_dose"] == 0.3
    d = models.calibration_dir("m", "toy")
    assert sorted(p.name for p in d.iterdir()) == ["calibration.json", "grades.json", "replies.jsonl"]
    rounds = json.loads(models.grades_path("m", "toy").read_text())["rounds"]
    assert [r["strengths"] for r in rounds] == [[0.2, 0.4, 0.6], [0.2, 0.3, 0.4, 0.5, 0.6]] and not rounds[1]["ungraded"]
    # 0.6 broke by its failed attempts alone (no reply ran away): still graded.
    assert [r["left_out"] for r in rounds] == [[], []] and "runaway" not in rows[0.6] and rows[0.6]["graded"] == 18
    assert len(models.replies_path("m", "toy").read_text().splitlines()) == 18 * 5 + 54


def _graded_prompts(server) -> list[str]:
    """Every grading prompt ``server`` (_calibration_setup's) is sent, as it is sent."""
    prompts, post = [], server.post
    server.post = lambda path, body, **kw: (prompts.append(body["messages"][0]["content"]), post(path, body, **kw))[1]
    return prompts


def test_a_dose_whose_replies_run_away_skips_the_stronger_ones_and_is_not_graded(monkeypatch):
    """Replies RUNAWAY times the plain ones' length (answered, so not failed: loops to the budget) end the first pass,
    and the second adds nothing above that dose. With one dose left the first grading is skipped (0.2 would be graded
    alone); the runaway dose never reaches the grader: no grades, 0 good, marked."""
    from metalscope.learn import calibrate as K
    server, graded = _calibration_setup(monkeypatch, lambda dose, turn: 2 if dose >= 0.3 else 1 if dose > 0 else 0)
    prompts = _graded_prompts(server)
    monkeypatch.setattr(_ChatSession, "ramble", staticmethod(lambda d: d >= 0.35))
    said, progress = [], []
    out = K.calibrate("toy", "m", server=server, log=said.append, on_progress=lambda n, of: progress.append((n, of)))
    # No first grading: the best is 0.2 (0.4 counts 0 good), so the second pass is 0.1 and 0.3 (no 0.6, 0.8).
    assert list(dict.fromkeys(d for d, _ in _ChatSession.calls)) == [0.0, 0.2, 0.4, 0.1, 0.3]
    assert out["passes"] == [[0.2, 0.4], [0.1, 0.3]] and out["default_dose"] == 0.3
    assert any(m.startswith("dose 0.4 ran ") and m.endswith("times the plain replies' length: stronger doses skipped") for m in said)
    assert any(m.startswith("first grading skipped: ") for m in said)
    rows = [json.loads(l) for l in models.replies_path("m", "toy").read_text().splitlines()]
    assert K.length_ratio(rows, 0.4) >= K.RUNAWAY > K.length_ratio(rows, 0.3) and K.broke(rows, 0.3) is None
    assert K.failed_share(rows, 0.4) == 0 and K.length_ratio(rows, 0.9) == 0
    # One grading: plain, 0.1, 0.2 and 0.3; 0.4's replies in no file, under no label.
    assert graded == [4] * 12 and not any("dose=0.4" in p or "and so on" in p for p in prompts)
    rounds = json.loads(models.grades_path("m", "toy").read_text())["rounds"]
    assert [(r["strengths"], r["left_out"]) for r in rounds] == [([0.1, 0.2, 0.3, 0.4], [0.4])]
    assert 0.4 not in rounds[0]["key"].values() and all(g["dose"] != 0.4 for g in rounds[0]["grades"])
    assert sum(m == f"dose 0.4 {K.ran_words(K.ran_away(rows, 0.4))}: not graded" for m in said) == 1
    # The progress counted the 12 grading requests made, no more: its total from the first of them is the last count.
    assert progress[-1][0] == progress[-1][1] and progress[-13][1] == progress[-1][1]
    # Marked in calibration.json: 0 good, no grades; the others as before.
    cal = json.loads(models.calibration_path("m", "toy").read_text())
    s = {x["dose"]: x for x in cal["strengths"]}
    assert s[0.4]["runaway"] == K.ran_away(rows, 0.4) == round(K.length_ratio(rows, 0.4)) >= K.RUNAWAY
    assert (s[0.4]["good"], s[0.4]["graded"], s[0.4]["coherence"], s[0.4]["attempts"]) == (0, 0, None, 18)
    assert "runaway" not in s[0.3] and (s[0.3]["good"], s[0.3]["graded"]) == (18, 18) and "runaway" not in cal["plain"]
    # Its replies read as not graded.
    steered = [t["steered"] for c in K.conversations("m", "toy", 0.4) for t in c["turns"]]
    assert all(x["grade"] is None and not x["good"] and x["why_not"] == ["not graded"] for x in steered)


def test_a_dose_that_runs_away_in_the_second_pass_is_left_out_of_the_second_grading(monkeypatch):
    """0.6 broke by failed attempts (graded), 0.5 of the second pass ran away: the first grading has every dose, the
    second all but 0.5."""
    from metalscope.learn import calibrate as K
    server, graded = _calibration_setup(monkeypatch, lambda dose, turn: 2 if dose >= 0.3 else 1 if dose > 0 else 0)
    prompts = _graded_prompts(server)
    monkeypatch.setattr(_ChatSession, "ramble", staticmethod(lambda d: d >= 0.45))
    out = K.calibrate("toy", "m", server=server, log=lambda m: None)
    assert out["passes"] == [[0.2, 0.4, 0.6], [0.3, 0.5]] and out["default_dose"] == 0.3
    assert graded == [4] * 12 + [5] * 15 and not any("dose=0.5" in p for p in prompts)
    rounds = json.loads(models.grades_path("m", "toy").read_text())["rounds"]
    assert [r["left_out"] for r in rounds] == [[], [0.5]] and any(g["dose"] == 0.6 for g in rounds[1]["grades"])
    s = {x["dose"]: x for x in out["strengths"]}
    assert s[0.5]["runaway"] >= K.RUNAWAY and s[0.5]["good"] == 0 and "runaway" not in s[0.6]


def test_a_runaway_dose_is_graded_rather_than_leave_one_dose_graded_alone(monkeypatch):
    """0.2 runs away, so 0.4 and up are skipped, the first grading too (no dose held); the second pass is 0.1 alone
    (nothing above 0.2). The final grading then holds 0.1 and 0.2: the runaway dose graded like any other, marked."""
    from metalscope.learn import calibrate as K
    server, graded = _calibration_setup(monkeypatch, lambda dose, turn: 2 if dose >= 0.2 else 1 if dose > 0 else 0)
    prompts = _graded_prompts(server)
    monkeypatch.setattr(_ChatSession, "ramble", staticmethod(lambda d: d >= 0.15))
    said = []
    out = K.calibrate("toy", "m", server=server, log=said.append)
    assert list(dict.fromkeys(d for d, _ in _ChatSession.calls)) == [0.0, 0.2, 0.1]
    assert out["passes"] == [[0.2], [0.1]] and any(m.startswith("first grading skipped: ") for m in said)
    assert graded == [3] * 9 and any("dose=0.2" in p for p in prompts)
    rounds = json.loads(models.grades_path("m", "toy").read_text())["rounds"]
    assert [(r["strengths"], r["left_out"]) for r in rounds] == [([0.1, 0.2], [])]
    # Graded, so its real numbers, and the mark that it ran away; with more good replies it is the default (ranked,
    # not gated out).
    s = {x["dose"]: x for x in out["strengths"]}
    assert s[0.2]["runaway"] >= K.RUNAWAY and (s[0.2]["good"], s[0.2]["graded"]) == (18, 18) and "runaway" not in s[0.1]
    assert out["default_dose"] == 0.2


@pytest.mark.parametrize("why", ["ran away", "grader gave nothing"])
def test_the_default_is_a_graded_dose_even_with_no_good_reply_anywhere(monkeypatch, why):
    """0.2 holds, 0.4 fails every attempt (graded); the second pass's 0.1 has no grades (it ran away and is left out,
    or it held and the grader never gave usable grades for it), 0.3 holds. No reply is good anywhere: the default is
    the lowest graded dose, not the lower ungraded one."""
    from metalscope.learn import calibrate as K
    nothing = why == "grader gave nothing"
    server, _ = _calibration_setup(monkeypatch, lambda dose, turn: (None if nothing and dose == 0.1 else 1) if dose > 0 else 0)
    monkeypatch.setattr(_ChatSession, "fail", 0.35)
    monkeypatch.setattr(_ChatSession, "ramble", staticmethod(lambda d: not nothing and 0 < d < 0.15))
    out = K.calibrate("toy", "m", server=server, log=lambda m: None)
    rounds = json.loads(models.grades_path("m", "toy").read_text())["rounds"]
    assert out["passes"] == [[0.2, 0.4], [0.1, 0.3]] and rounds[-1]["left_out"] == ([] if nothing else [0.1])
    s = {x["dose"]: x for x in out["strengths"]}
    assert s[0.1]["graded"] == 0 and ("runaway" in s[0.1]) != nothing
    assert all(x["good"] == 0 for x in out["strengths"]) and (out["default_dose"], out["good"]) == (0.2, 0)


def test_a_tie_goes_to_the_dose_that_did_not_run_away(monkeypatch):
    """0.2 holds, 0.4 runs away, then 0.1 and 0.3 too: 0.1 is graded to make two, and ties 0.2 at 9 good. The default
    is 0.2, the dose that held, though 0.1 is lower."""
    from metalscope.learn import calibrate as K
    server, _ = _calibration_setup(monkeypatch, lambda dose, turn: (2 if turn <= 3 else 1) if dose > 0 else 0)
    monkeypatch.setattr(_ChatSession, "ramble", staticmethod(lambda d: d >= 0.3 or 0 < d < 0.15))
    out = K.calibrate("toy", "m", server=server, log=lambda m: None)
    rounds = json.loads(models.grades_path("m", "toy").read_text())["rounds"]
    assert out["passes"] == [[0.2, 0.4], [0.1, 0.3]] and [r["left_out"] for r in rounds] == [[0.3, 0.4]]
    s = {x["dose"]: x for x in out["strengths"]}
    assert (s[0.1]["good"], s[0.2]["good"]) == (9, 9) and "runaway" in s[0.1] and "runaway" not in s[0.2]
    assert out["default_dose"] == 0.2


def test_runaway_and_failed_share_together_and_what_a_grading_leaves_out():
    """A dose that failed most attempts and ran long: skipped for its failures, marked as run away, left out of a
    grading; the weakest runaway doses stay in while fewer than two doses would be graded."""
    from metalscope.learn import calibrate as K
    long = "x" * 2000
    rows = [_row(a, 0.0, t) for a in K.ARCS for t in range(1, 7)]
    rows += [_row(a, d, t) for d in (0.2, 0.3) for a in K.ARCS for t in range(1, 7)]
    rows += [dict(_row(a, d, t, failed="thinking", answer=None), text=long) for d in (0.4, 0.6) for a in K.ARCS for t in range(1, 7)]
    assert K.broke(rows, 0.4) == "failed 100% of its attempts" and K.ran_away(rows, 0.4) == round(K.length_ratio(rows, 0.4)) >= K.RUNAWAY
    assert K.tally(rows, [], 0.4)["runaway"] == K.ran_away(rows, 0.4) and K.ran_away(rows, 0.3) is None
    assert K.leave_out(rows, [0.2, 0.3, 0.4, 0.6]) == [0.4, 0.6]
    assert K.leave_out(rows, [0.2, 0.4, 0.6]) == [0.6] and K.leave_out(rows, [0.4, 0.6]) == [] and K.leave_out(rows, [0.4]) == []


def test_a_calibration_is_of_the_dose_units_it_was_made_in(monkeypatch):
    """A calibration records the served copy's strength table it ran under (norms.json's made and tokens); a new
    table (`vector norms --refresh`) rescales every dose, so the calibration then reads as out of date. One made
    before calibrations recorded it counts as made in the table there is when that table is older than it."""
    import os
    import time
    from metalscope import cli, steer
    from metalscope.concepts import calibration_of
    from metalscope.learn import calibrate as K
    from .hosted_helpers import write_norms
    server, _ = _calibration_setup(monkeypatch, lambda dose, turn: 2 if dose >= 0.2 else 0)
    write_norms("m", [5])
    norms = models.norms_path("m")
    table = lambda made, tokens: norms.write_text(json.dumps(dict(json.loads(norms.read_text()), made=made, tokens=tokens)))
    table("2026-11-01T10:00:00", 300)
    logged = []
    out = K.calibrate("toy", "m", server=server, log=logged.append)
    assert out["norms"] == dict(made="2026-11-01T10:00:00", tokens=300) and calibration_of("m", "toy") is not None
    assert "warning: norms on m measured on 1 short trace (300 tokens): `metalscope vector norms m --refresh` " \
           "after a real chat" in logged
    table("2026-11-02T10:00:00", 9000)                                   # vector norms m --refresh
    assert calibration_of("m", "toy") is None
    # Unstamped: current while the table is older than the calibration, out of date once a refresh makes a newer one.
    p = models.calibration_path("m", "toy")
    p.write_text(json.dumps({k: v for k, v in json.loads(p.read_text()).items() if k != "norms"}))
    assert calibration_of("m", "toy")["default_dose"] == out["default_dose"]
    later = time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(time.time() + 120))
    monkeypatch.setattr(steer, "norm_table", lambda name, refresh=False: (table(later, 9000), dict(
        json.loads(norms.read_text()), layers={5: 10.0}, streams={}))[1])
    with pytest.MonkeyPatch.context() as mp:
        printed = []
        mp.setattr("builtins.print", lambda *a, **k: printed.append(" ".join(map(str, a))))
        cli.main(["vector", "norms", "m", "--refresh"])
    assert calibration_of("m", "toy") is None
    assert "1 chat calibration on m is out of date now (new norms): metalscope concept calibrate toy m" in printed
    os.utime(p, (time.time() + 300,) * 2)                                # written after the new table: current
    assert calibration_of("m", "toy") is not None
    # A new table during the run: part of it was in other units, so nothing is written.
    real = _ChatSession.complete

    def complete(self, *a, **k):
        if len(_ChatSession.calls) == 30:
            table("2026-11-03T10:00:00", 9000)
        return real(self, *a, **k)
    monkeypatch.setattr(_ChatSession, "complete", complete)
    _ChatSession.calls = []
    with pytest.raises(RuntimeError, match="m's norms changed during the calibration: run it again"):
        K.calibrate("toy", "m", server=server, log=lambda m: None)
    assert len(_ChatSession.calls) == 36                 # at the end of the set it changed in (plain, then 0.2)


@pytest.mark.parametrize("name", ["toy", "calm"])       # calm ships with other texts: never the shipped ones
def test_calibration_grades_the_style_of_the_models_own_texts(monkeypatch, name):
    import re
    from metalscope import config
    from metalscope.concepts.corpus import shipped_dir
    from metalscope.learn import calibrate as K
    assert (shipped_dir(name) is not None) == (name == "calm")
    server, _ = _calibration_setup(monkeypatch, lambda dose, turn: 2 if dose >= 0.3 else 0, name)
    asked, post = [], server.post
    server.post = lambda path, body, **k: asked.append(body["messages"][0]["content"]) or post(path, body, **k)
    K.calibrate(name, "m", server=server, log=lambda m: None)
    assert asked and all("The style being looked for: Talk like a toy." in a for a in asked)
    # No texts of it on the model (a definition is not texts): refused, naming where they would be.
    texts = models.concept_dir("m", name) / "concept.json"
    texts.unlink()
    (config.home() / "concepts" / name).mkdir(parents=True)
    (config.home() / "concepts" / name / "concept.json").write_text(json.dumps(dict(name=name, description="Toy.")))
    with pytest.raises(RuntimeError, match=f"^{re.escape(f'no texts of {name} on {CKPT} ({texts.parent})')}$"):
        K.calibrate(name, "m", server=server, log=lambda m: None)
    # A concept.json without the texts beside it is not texts either.
    texts.write_text(json.dumps(dict(description="Talk like a toy.")))
    (texts.parent / "pos.txt").unlink()
    with pytest.raises(RuntimeError, match=f"^{re.escape(f'no texts of {name} on {CKPT} ({texts.parent})')}$"):
        K.calibrate(name, "m", server=server, log=lambda m: None)


def test_the_second_pass_tries_either_side_of_the_best_and_decides_from_the_regrading(monkeypatch):
    from metalscope.learn import calibrate as K
    monkeypatch.setattr(_ChatSession, "fail", 2.0)
    # Good turns per arc: 0.2: 0, 0.4: 3, 0.6: 2, 0.8: 1; then 0.3: 1 and 0.5: 4 (12 of 18, the most).
    cut = {0.2: 0, 0.4: 3, 0.6: 2, 0.8: 1, 0.3: 1, 0.5: 4}
    server, graded = _calibration_setup(monkeypatch, lambda dose, turn: 2 if dose and turn <= cut[dose] else 0)
    out = K.calibrate("toy", "m", server=server, log=lambda m: None)
    assert out["passes"] == [[0.2, 0.4, 0.6, 0.8], [0.3, 0.5]]
    assert graded == [5] * 15 + [7] * 21
    assert (out["default_dose"], out["good"]) == (0.5, 12) and out["reason"] == "12/18 good @0.5"


def test_plain_conversations_are_run_once_per_context_and_reused(monkeypatch):
    from metalscope.learn import calibrate as K
    q = K.context(CKPT)
    a = K.plain_key("m", q, 4000)
    assert a == K.plain_key("m", q, 4000) and len({a, K.plain_key("m2", q, 4000), K.plain_key("m", q + "x", 4000),
                                                    K.plain_key("m", q, 2000)}) == 4
    monkeypatch.setattr(K, "ATTEMPTS", 2)
    assert K.plain_key("m", q, 4000) != a          # the retry rules are in the key too
    monkeypatch.setattr(K, "ATTEMPTS", 3)
    server, _ = _calibration_setup(monkeypatch, lambda dose, turn: 2 if dose >= 0.2 else 0)
    K.calibrate("toy", "m", server=server, log=lambda m: None)
    assert sum(1 for d, _ in _ChatSession.calls if d == 0) == 18
    assert models.plain_chats_path("m", K.plain_key("m", K.context("m"), 4000)).exists()
    # Another concept on the same served model and context: no plain request, and its replies still hold plain's.
    models.concept_dir("m", "toy2").mkdir(parents=True)
    (models.concept_dir("m", "toy2") / "concept.json").write_text(json.dumps(dict(description="Toy two.")))
    (models.concept_dir("m", "toy2") / "pos.txt").write_text("a\n")
    models.profile_path("m", "toy2").write_text("{}")
    listing = dict(steer_enabled=True, concepts=[dict(name="toy2", reader=dict(layer=5, strength=0.4))])
    server.get = lambda path: listing
    _ChatSession.calls = []
    out = K.calibrate("toy2", "m", server=server, log=lambda m: None)
    assert not any(d == 0 for d, _ in _ChatSession.calls) and out["plain"]["attempts"] == 18
    # A first pass whose best is 0.2 (a tie with 0.4: the lower): 0.1 and 0.3, then the regrading.
    assert out["passes"] == [[0.2, 0.4, 0.6], [0.1, 0.3]] and out["default_dose"] == 0.2


def test_a_cancel_leaves_the_earlier_calibration_as_it_was(monkeypatch):
    from metalscope.learn import calibrate as K
    server, _ = _calibration_setup(monkeypatch, lambda dose, turn: 2 if dose >= 0.3 else 0)
    K.calibrate("toy", "m", server=server, log=lambda m: None)
    d = models.calibration_dir("m", "toy")
    before = {p.name: p.read_bytes() for p in d.iterdir()}
    _ChatSession.calls, _ChatSession.stop_after = [], 30
    with pytest.raises(KeyboardInterrupt):
        K.calibrate("toy", "m", server=server, log=lambda m: None)
    assert {p.name: p.read_bytes() for p in d.iterdir()} == before                  # no temporary file left either
    # The job ends "stopped"; the learn job's calibration lets a cancel through (an error is the step's summary).
    from metalscope.learn import command as Cmd

    def stop(*a, **k):
        raise KeyboardInterrupt("stopped")
    monkeypatch.setattr(K, "calibrate", stop)
    st = Cmd.run_calibrate_job("toy", "m", "toy-calibrate-9")
    assert (st["outcome"], st["error"], st["steps"][0]["summary"]) == ("failed", "stopped", "stopped")
    j = learn_job("x", "d", "/nonexistent", "m", admin=types.SimpleNamespace(base_url="http://x"), job="x-stop")
    with pytest.raises(KeyboardInterrupt):
        j.run_calibration()


def test_two_runs_on_one_concept_keep_their_own_temporary_files(monkeypatch):
    from metalscope.learn import calibrate as K
    server, _ = _calibration_setup(monkeypatch, lambda dose, turn: 2 if dose >= 0.3 else 0)
    d = models.calibration_dir("m", "toy")
    d.mkdir(parents=True)
    other = d / "replies.jsonl.1-abcdef.tmp"            # another run's, on the same concept and model
    other.write_text('{"theirs": 1}\n')
    seen = []
    real = _ChatSession.complete

    def complete(self, *a, **k):
        seen.append(sorted(p.name for p in d.iterdir()))
        return real(self, *a, **k)
    monkeypatch.setattr(_ChatSession, "complete", complete)
    _ChatSession.stop_after = 3
    with pytest.raises(KeyboardInterrupt):
        K.calibrate("toy", "m", server=server, log=lambda m: None)
    mine = [n for n in seen[-1] if n != other.name]
    assert len(mine) == 1 and mine[0].startswith("replies.jsonl.") and mine[0].endswith(".tmp")
    assert sorted(p.name for p in d.iterdir()) == [other.name] and other.read_text() == '{"theirs": 1}\n'


def test_a_foreground_calibration_is_a_job_while_it_runs(monkeypatch, capsys):
    from metalscope import cli
    from metalscope.learn import calibrate as K
    during = []

    def fake(name, model, log=None, on_progress=None, **k):
        during.append(state.busy())
        log("dose 0.6: 0 of 18 attempts failed (0%)")
        cal = dict(version=4, default_dose=0.6, good=15, turns=18, layer=18)
        return dict(cal, reason=K.summary_text(cal))
    monkeypatch.setattr(K, "calibrate", fake)
    cli.main(["concept", "calibrate", "fluffy", "m", "--url", "http://127.0.0.1:1"])
    assert during == ["a job is running: calibrating fluffy (metalscope jobs)"]
    # Its stdout as before it was a job: the calibration's lines, no time in front, then the summary.
    assert capsys.readouterr().out == "dose 0.6: 0 of 18 attempts failed (0%)\n15/18 good @0.6\n"
    (st,) = state.list_jobs()
    assert (st["kind"], st["origin"], st["outcome"]) == ("calibrate", "cli", "done") and state.busy() is None

    def stop(*a, **k):                                              # Ctrl-C: the job ends, the machine is free
        during.append(state.busy())
        raise KeyboardInterrupt("stopped")
    monkeypatch.setattr(K, "calibrate", stop)
    with pytest.raises(SystemExit, match="error: stopped"):
        cli.main(["concept", "calibrate", "fluffy", "m", "--url", "http://127.0.0.1:1"])
    assert during[-1].startswith("a job is running") and state.busy() is None and capsys.readouterr().out == ""
    assert [j["outcome"] for j in state.list_jobs()] == ["done", "failed"]


def test_a_calibrate_job_writes_its_state(monkeypatch):
    from metalscope.learn import calibrate as K, command as Cmd

    def fake(name, model, log=None, on_progress=None, **k):
        on_progress(25, 51)
        log("halfway")
        cal = dict(version=4, default_dose=0.6, good=15, turns=18, layer=18)
        return dict(cal, reason=K.summary_text(cal))
    monkeypatch.setattr(K, "calibrate", fake)
    st = Cmd.run_calibrate_job("fluffy", "m", "fluffy-calibrate-1")
    assert st["outcome"] == "done" and st["kind"] == "calibrate" and st["result"]["calibration"]["default_dose"] == 0.6
    assert st["steps"][0]["status"] == "done" and st["steps"][0]["summary"] == "15/18 good @0.6"
    assert state.read_state("fluffy-calibrate-1")["log"] == ["halfway"]
    assert state.outcome_text(st) == "15/18 good @0.6"

    def boom(*a, **k):
        raise RuntimeError("HTTP 409: the model is unloaded")
    monkeypatch.setattr(K, "calibrate", boom)
    st = Cmd.run_calibrate_job("fluffy", "m", "fluffy-calibrate-2")
    assert st["outcome"] == "failed" and st["error"] == "HTTP 409: the model is unloaded" and st["steps"][0]["status"] == "failed"


def test_a_job_from_the_terminal_does_not_start_while_a_backend_switch_is_under_way(monkeypatch):
    """The switch looked for a running job before this one was there, and is about to stop the model under it. A job
    the server started is not asked: its launch held the switch lock itself."""
    from metalscope import backends
    from metalscope.learn import calibrate as K, command as Cmd
    ran = []

    def fake(*a, **k):
        ran.append(1)
        return dict(version=4, default_dose=0.6, good=15, turns=18, layer=18, reason="")
    monkeypatch.setattr(K, "calibrate", fake)
    with backends.switching():
        st = Cmd.run_calibrate_job("fluffy", "m", "fluffy-cli")
        assert st["outcome"] == "failed" and st["error"] == "a backend switch is under way: try again in a moment" and ran == []
        assert Cmd.run_calibrate_job("fluffy", "m", "fluffy-server", origin="server")["outcome"] == "done" and ran == [1]
    assert Cmd.run_calibrate_job("fluffy", "m", "fluffy-cli")["outcome"] == "done" and ran == [1, 1]


def test_a_failed_calibration_is_the_steps_summary(monkeypatch):
    from metalscope.learn import calibrate as K
    j = learn_job("x", "d", "/nonexistent", "m", admin=types.SimpleNamespace(base_url="http://x"), job="x-cal")

    def boom(*a, **k):
        k["on_progress"](3, 51)
        raise RuntimeError("HTTP 500: busy")
    monkeypatch.setattr(K, "calibrate", boom)
    assert j.run_calibration() == {"error": "HTTP 500: busy"}
    assert j.step("calibrate")["summary"] == "not calibrated: HTTP 500: busy" and j.step("calibrate")["status"] == "running"
    j._close_steps(failed=False)
    assert j.step("calibrate")["status"] == "done"
    # A run that can't be steered never calibrates: the step is skipped when the job closes.
    k = learn_job("y", "d", "/nonexistent", "m", admin=object(), job="y-cal")
    k.phase("reloading")
    k._close_steps(failed=False)
    assert k.step("calibrate")["status"] == "skipped" and k.step("reload")["status"] == "done"


def test_command_words_cannot_name_a_new_concept():
    from metalscope.learn import plan as P
    for name in ("list", "Status", "off", "calibrate"):
        with pytest.raises(ValueError, match="is a command word"):
            spawn.learn(name, "something", "m")
    for name in ("1984", "0.5", "1e3", "0x1F"):                     # steer would read them as doses
        with pytest.raises(ValueError, match="reads as a number"):
            P.check_new_name(name)
    for name in ("r2d2", "e3", "x0.5"):
        P.check_new_name(name)
    with pytest.raises(ValueError, match="name the concept"):
        spawn.calibrate("  ", "m")


def test_a_command_line_learn_ends_with_the_chat_count_in_words_and_the_next_command(capsys):
    from metalscope.learn import calibrate as K, command as Cmd
    cal = dict(version=4, default_dose=0.5, good=15, turns=18, layer=12)
    held = dict(steerable=True, reason=None, layer=12, calibration=dict(cal, reason=K.summary_text(cal)))
    assert Cmd.learn_words(held, "joyful", "Q").splitlines() == [
        "learned joyful on Q: steer layer L12",
        "in chat: 15/18 good @0.5",                                  # as `concept calibrate` prints it
        "next: metalscope steering on, then send the header X-Scope-Steer: joyful (or metalscope steer joyful)",
        "details: metalscope concept show joyful Q"]
    worse = dict(held, calibration=dict(cal, good=8, default_dose=0.2))
    assert Cmd.learn_words(worse, "joyful", "Q").splitlines()[1] == "in chat: 8/18 good @0.2"
    assert Cmd.learn_words(dict(held, calibration=dict(error="stopped")), "joyful", "Q").splitlines()[1:] == [
        "in chat: not calibrated (stopped)", "next: metalscope concept calibrate joyful Q"]
    assert Cmd.learn_words(dict(steerable=False, reason="can't be steered: no item had room to move"), "joyful", "Q").splitlines() == [
        "joyful can't be steered on Q: no item had room to move", "what was measured: metalscope concept show joyful Q"]
    # The command's end: those words, no JSON; a job that did not finish exits with its error.
    args = types.SimpleNamespace(job=None)
    done = types.SimpleNamespace(run=lambda: dict(job="j", outcome="done", error=None, result=held))
    Cmd._main(args, lambda path: done, None, copy=False, words=lambda st: Cmd.learn_words(st["result"], "joyful", "Q"))
    out = capsys.readouterr().out
    assert out.startswith("learned joyful on Q: steer layer L12\n") and "{" not in out
    failed = types.SimpleNamespace(run=lambda: dict(job="j", outcome="failed", error="the GPU run exited with code 1", result=None))
    with pytest.raises(SystemExit, match="error: the GPU run exited with code 1"):
        Cmd._main(args, lambda path: failed, None, copy=False, words=lambda st: "")
    assert capsys.readouterr().out == ""


def test_a_padded_name_on_the_command_line_is_learned_and_named_without_its_spaces(monkeypatch, capsys):
    from metalscope import cli
    held = dict(steerable=True, reason=None, layer=12, calibration=dict(error="stopped"))
    made = []

    def run(args, make, report, copy=True, words=None):
        made.append(make(None))
        print(words(dict(result=held)))
    monkeypatch.setattr(Cmd, "_main", run)
    monkeypatch.setattr(P, "pick_engine", lambda name, url=None: "ds4")
    cli.main(["concept", "learn", " toasty ", "m", "--description", "d"])
    assert made[0].name == "toasty"
    assert state.busy() == "a job is running: learning toasty (metalscope jobs)"     # made, not yet run: it holds its lock
    made[0].live.release()
    assert capsys.readouterr().out.splitlines() == ["learned toasty on m: steer layer L12",
                                                    "in chat: not calibrated (stopped)",
                                                    "next: metalscope concept calibrate toasty m"]


def test_each_served_copy_has_its_own_calibration_and_a_rewrite_voids_it():
    import os
    from metalscope.concepts import calibration_of
    models.link("Flash-oQ4e", "Flash")
    models.link("Flash-ds4", "Flash")
    prof = models.profile_path("Flash", "toy")
    prof.parent.mkdir(parents=True)
    prof.write_text("{}")
    for served, x in (("Flash-oQ4e", 0.5), ("Flash-ds4", 0.7)):
        cal = models.calibration_path(served, "toy")
        cal.parent.mkdir(parents=True)
        cal.write_text(json.dumps(dict(version=4, x=x, norms=None, profile_mtime=prof.stat().st_mtime)))
    assert (calibration_of("Flash-oQ4e", "toy")["x"], calibration_of("Flash-ds4", "toy")["x"]) == (0.5, 0.7)
    assert calibration_of("Flash", "toy") is None                 # the checkpoint's name is not a served copy with one
    assert calibration_of("Other", "toy") is None
    # An older calibration counts as none: not read, not listed.
    stale = models.calibration_path("Flash-ds4", "toy")
    stale.write_text(json.dumps(dict(version=3, x=0.7, profile_mtime=prof.stat().st_mtime)))
    assert calibration_of("Flash-ds4", "toy") is None and models.calibrated_copies("Flash", "toy") == ["Flash-oQ4e"]
    os.utime(prof, (1, 1))                                        # the profile rewritten
    assert calibration_of("Flash-oQ4e", "toy") is None
