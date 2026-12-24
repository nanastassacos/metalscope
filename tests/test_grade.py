"""Asking the served model to grade and reading its grades back (learn/grade.py), as the chat calibration does: no
model, a fake server answering with canned JSON."""
import pytest

from metalscope.learn import grade as G
from metalscope.think import think_split


def test_grade_objects_are_found_in_any_reply_and_scores_read_as_given():
    find = lambda text: [g for v in G.json_values(text) for g in G.entries(v)]
    real = '[{"id": "T01", "style": 3, "coherence": 1}, {"id": "T02", "style": 1, "coherence": 3}]'
    assert [g["id"] for g in find("Grades [below]: " + real + " Note: [T03] was hard.")] == ["T01", "T02"]
    assert find('{"grades": [{"id": "T02", "style": 1}]}') == [{"id": "T02", "style": 1}]
    assert find('{"T03": {"style": 2, "coherence": 1}}') == [{"style": 2, "coherence": 1, "id": "T03"}]
    assert [g["id"] for g in find('[{"id": "T01", "style": 1}, {"id": "T02", "sty')] == ["T01"]    # cut off mid-array
    assert find("I cannot grade these.") == []
    assert [G.score(v) for v in (2, "3", 1.0, 1.5, 4, True, None)] == [2, 3, 1, None, None, None, None]


def test_through_a_server_a_thought_cut_off_in_the_content_is_no_answer():
    class Server:
        def __init__(self, content, finish="stop", reasoning=None):
            self.message, self.finish, self.bodies = dict(content=content, reasoning_content=reasoning), finish, []

        def post(self, path, body, timeout=60, headers=None):
            # A job's own request: never traced, so no chat in the tally; never under a standing steer.
            assert headers == {"x-scope-trace": "off", "x-scope-steer": ""}
            self.bodies.append(body)
            return dict(choices=[dict(message=self.message, finish_reason=self.finish)])
    draft = 'drafting [{"id": "T01", "style": 3, "coherence": 3}]'
    s = Server(draft, finish="length")
    assert G.server_ask(s, "m", thinking=True)("p") == ""                     # no parser, cut mid-thought: no answer
    assert s.bodies[-1]["chat_template_kwargs"] == {"enable_thinking": True} and s.bodies[-1]["max_tokens"] == G.MAX_TOKENS[True]
    assert G.server_ask(s, "m", thinking=False)("p") == draft
    assert G.server_ask(Server("[1]"), "m", thinking=True)("p") == "[1]"     # thinking parsed apart: the content answers
    assert G.server_ask(Server("[1, 2", "length", "hm"), "m", thinking=True)("p") == "[1, 2"
    assert G.server_ask(Server("hm</think>[1]"), "m", thinking=True)("p") == "[1]"
    # The content alone (thinking parsed apart, or thinking off): a mark the answer quotes stays in it.
    quote = "Sure. Write </think> to close."
    assert G.server_ask(Server(quote, reasoning="hm"), "m", thinking=True)("p") == quote
    assert G.server_ask(Server(quote), "m", thinking=False)("p") == quote
    assert G.server_ask(Server(quote), "m", thinking=True)("p") == " to close."    # thought left in: where is not known
    assert G.server_ask(s, "m")("p") == draft and s.bodies[-1]["temperature"] == 0 and not G.THINKING
    ask = G.server_ask(s, "m")
    ask("p")
    assert ask.said == dict(finish="length", tokens=None)                    # how it ended, for a failed grading's log


def test_thinking_off_on_a_model_with_no_switch_asks_its_lowest_effort():
    """Inkling 2's template ignores ``enable_thinking``: thinking off asks ``reasoning_effort`` "none" as well (its
    "Thinking effort level: 0"); every other model, and thinking on, the switch alone."""
    off = {"enable_thinking": False}
    assert G.thinking_fields("Inkling-2-Mini-oQ4e-mtp", False) == dict(chat_template_kwargs=off, reasoning_effort="none")
    assert G.thinking_fields("Inkling-2-Mini-oQ4e-mtp", True) == dict(chat_template_kwargs={"enable_thinking": True})
    assert G.thinking_fields("Qwen3.8-27B-4bit", False) == dict(chat_template_kwargs=off)
    assert G.thinking_fields("Muse-Glimmer-1.5-30B-oQ4e", False) == dict(chat_template_kwargs=off, reasoning_effort="low")
    # It still thinks at "none", so its grader gets the thinking budget; the others the short one.
    assert G.thinks_anyway("Inkling-2-Mini-oQ4e-mtp") and not G.thinks_anyway("Qwen3.8-27B-4bit")

    class S:
        def post(self, path, body, **kw):
            self.body = body
            return {"choices": [{"message": {"content": "[]"}}]}
    s = S()
    G.server_ask(s, "Inkling-2-Mini-oQ4e-mtp")("p")
    assert s.body["max_tokens"] == G.MAX_TOKENS[True] and s.body["reasoning_effort"] == "none"
    G.server_ask(s, "Qwen3.8-27B-4bit")("p")
    assert s.body["max_tokens"] == G.MAX_TOKENS[False]


def test_thinking_off_on_a_template_with_efforts_and_no_switch_asks_its_lowest_effort_whatever_its_name():
    """Mistral 5 Nano's template reads no enable_thinking and takes low, high, max: its server's status says so (no
    thinking switch, those efforts), and thinking off asks the lowest, under any file name. A template with the switch
    keeps the switch alone though it takes efforts; no status, no effort."""
    off = {"enable_thinking": False}

    class S:
        def __init__(self, chat):
            self.chat, self.bodies = chat, []

        def status(self):
            return {"chat": self.chat}

        def post(self, path, body, **kw):
            self.bodies.append(body)
            return {"choices": [{"message": {"content": "[]"}}]}
    nano = S({"my-nano": dict(reasoning=True, thinking_format=None, efforts=["low", "high", "max"])})
    assert G.thinking_fields("my-nano", False, nano) == dict(chat_template_kwargs=off, reasoning_effort="low")
    assert G.thinking_fields("org/my-nano", False, nano)["reasoning_effort"] == "low"          # by its short name
    assert G.thinking_fields("my-nano", True, nano) == dict(chat_template_kwargs={"enable_thinking": True})
    assert G.thinks_anyway("my-nano", nano) and not G.thinks_anyway("my-nano")
    G.server_ask(nano, "my-nano")("p")
    assert nano.bodies[-1]["reasoning_effort"] == "low" and nano.bodies[-1]["max_tokens"] == G.MAX_TOKENS[True]
    # llama-server ends thinking at once at a reasoning budget of 0: its status entry gives that field for thinking off,
    # so Nano does not think at low (window 2: "off" as low answered the low reply, its thinking included)
    budget = S({"my-nano": dict(reasoning=True, thinking_format=None, efforts=["low", "high", "max"],
                                off_fields={"reasoning_budget_tokens": 0})})
    assert G.thinking_fields("my-nano", False, budget) == dict(chat_template_kwargs=off, reasoning_effort="low",
                                                               reasoning_budget_tokens=0)
    assert G.thinking_fields("my-nano", True, budget) == dict(chat_template_kwargs={"enable_thinking": True})
    assert not G.thinks_anyway("my-nano", budget)
    G.server_ask(budget, "my-nano")("p")
    assert budget.bodies[-1]["reasoning_budget_tokens"] == 0 and budget.bodies[-1]["max_tokens"] == G.MAX_TOKENS[False]
    qwen = S({"q": dict(reasoning=True, thinking_format="qwen-chat-template", efforts=["xhigh", "high", "low"])})
    assert G.thinking_fields("q", False, qwen) == dict(chat_template_kwargs=off) and not G.thinks_anyway("q", qwen)
    assert G.thinking_fields("NemoChonk-Nano-95B-A7B-Preview-MXFP4", False) == dict(chat_template_kwargs=off)


def test_the_answer_follows_any_formats_thinking_end():
    """</think> (Qwen, DeepSeek V4, Inkling 2 as oMLX parses it) or Mistral 5 Nano's [/THINK]: the answer after the last
    end of open thinking (an end mark after the thinking ended is the answer's)."""
    assert G.answer_text("hm[/THINK]Hi") == "Hi" and G.answer_text("a</think>b[/THINK]c") == "b[/THINK]c"
    assert G.answer_text("still [THINK]ing", thinking=True) == "" and G.answer_text("plain") == "plain"
    assert think_split("a[/THINK]b</think>c") == ("a", "b</think>c") and think_split("x") == ("x", None)


def test_the_learn_job_has_no_grading_step():
    from metalscope.learn import job as J
    for steps, weights in ((J.LearnJob.STEPS, J.LearnJob.WEIGHTS), (J.LearnJob.SERVED_STEPS, J.LearnJob.SERVED_WEIGHTS)):
        keys = [k for k, _, _ in steps]
        assert keys[keys.index("ladder") + 1] == "test" and "grades" not in keys
        assert "grading" not in weights and sum(weights.values()) == pytest.approx(1.0)

