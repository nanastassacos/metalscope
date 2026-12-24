"""Where a reply's thinking ends is one rule (config.THINK_MARKS read over the tokens' texts joined, a mark only where
it changes the state): Python's think.py and edit.ChatText here, top's draw.ts thinkEnd in test/state.test.ts, both against ``frontends/top/test/fixtures/think-marks.json``. A change to either
side's rule fails one of the two."""

import json
from pathlib import Path

import pytest

import metalscope
from metalscope import config
from metalscope.edit import ChatText
from metalscope.think import THINK_TAIL, answer_text, think_end, think_split, think_state

FIXTURE = Path(metalscope.__file__).parent / "frontends" / "top" / "test" / "fixtures" / "think-marks.json"
DATA = json.loads(FIXTURE.read_text())
CASES = DATA["cases"]


def test_the_fixture_holds_the_marks_config_has():
    assert [tuple(pair) for pair in DATA["marks"]] == list(config.THINK_MARKS)


def test_no_mark_is_inside_another():
    """The first end is the mark that ends first, in Python and in top alike; a mark inside another would end there."""
    marks = [m for pair in config.THINK_MARKS for m in pair]
    assert not [(a, b) for a in marks for b in marks if a != b and a in b]


@pytest.mark.parametrize("case", CASES, ids=[c["what"] for c in CASES])
def test_the_thinking_ends_where_the_fixture_says(case):
    toks, opens = case["tokens"], case["opens"]
    assert think_end(toks, opens) == case["end"]
    assert think_end(toks) == case["end_unknown"]          # the prompt's state not known
    answer = think_split("".join(toks), opened=opens)[1]
    assert (answer is None) == (case["end"] < 0)
    if answer is not None:
        assert answer.lstrip("\n") == case["content"]


@pytest.mark.parametrize("case", CASES, ids=[c["what"] for c in CASES])
def test_chat_text_fed_a_token_at_a_time_splits_where_the_fixture_says(case):
    """edit.ChatText, as an edit's reply streams: Muse Glimmer's marks arrive a token at a time and are held until
    they can be read whole."""
    t, out = ChatText(case["opens"]), []
    toks = case["tokens"]
    for k, s in enumerate(toks):
        out += t.feed(s, final=k == len(toks) - 1)
    got = {f: "".join(x for g, x in out if g == f) for f in ("reasoning_content", "content")}
    assert (got["reasoning_content"] or None, got["content"]) == (case["reasoning"], case["content"])


def test_the_answer_after_the_last_thinking_keeps_a_mark_it_quotes():
    """answer_text reads the last end of open thinking: a mark the answer quotes after it stays in the answer."""
    assert answer_text("hm</think>Use </think> tags") == "Use </think> tags"
    assert answer_text("a</think>b<think>c</think>d") == "d"
    # grading's server_ask: the content alone (the thinking parsed out, or none): a quoted mark stays
    assert answer_text("Sure. Write </think> to close.", opened=False) == "Sure. Write </think> to close."
    assert answer_text("Sure. Write </think> to close.") == " to close."


def test_the_prompt_tail_gives_the_state_the_reply_starts_in():
    """think_state over the prompt's last THINK_TAIL tokens (the live feed's first token event, edit.py's ChatText)."""
    assert think_state("<|im_start|>assistant\n<think>\n") is True
    assert think_state("<|im_start|>assistant\n<think>\n\n</think>\n\n") is False
    assert think_state("[/INST][THINK]") is True and think_state("<|im_start|>assistant\n") is None
    assert think_state("x", opened=True) is True and THINK_TAIL == 8
