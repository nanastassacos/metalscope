"""Where a reply's thinking opens and ends: one rule over the text (config.THINK_MARKS), for grading, an edit's reply
and the live feed; top's draw.ts thinkStep and thinkEnd are its mirror (fixtures/think-marks.json holds both to it)."""
from __future__ import annotations

from typing import Iterator, Optional

from .config import THINK_MARKS

THINK_STARTS = tuple(start for start, _ in THINK_MARKS)
THINK_ENDS = tuple(end for _, end in THINK_MARKS)
# The prompt tokens whose text gives the thinking's state where the reply starts (think_state; top's attention.ts
# THINK_TAIL): an empty think block (thinking off) or an opened one in the template's last tokens.
THINK_TAIL = 8


def _changes(text: str, opened: Optional[bool]) -> Iterator[tuple[int, int, bool]]:
    """Read along ``text``, each mark that changes the state, in order: (start, end, whether it opens). A mark counts
    where it ends (the one that ends first) and only where it changes the state: an end mark (THINK_ENDS) while
    thinking is open or not known, an opening (THINK_STARTS) while it is not open; ``opened``: the state before the
    text (True open, False closed, None not known)."""
    at = 0
    while True:
        marks = [(m, False) for m in THINK_ENDS if opened is not False] + \
                [(m, True) for m in THINK_STARTS if opened is not True]
        hits = [(i + len(m), i, opens) for m, opens in marks if (i := text.find(m, at)) >= 0]
        if not hits:
            return
        end, i, opens = min(hits)
        yield i, end, opens
        opened, at = opens, end


def think_marks(text: str, opened: Optional[bool] = None) -> list[tuple[int, int]]:
    """Where ``text``'s thinking ends, in order: each end mark's (start, end) in the text (_changes). So an answer that
    quotes a mark after its thinking ended, or with thinking off, stays answer; inside open thinking a mark typed out
    as text ends it."""
    return [(i, end) for i, end, opens in _changes(text, opened) if not opens]


def think_state(text: str, opened: Optional[bool] = None) -> Optional[bool]:
    """The thinking's state after ``text`` (_changes): True open, False ended or closed, None not known (no mark)."""
    changes = list(_changes(text, opened))
    return changes[-1][2] if changes else opened


def think_split(text: str, last: bool = False, opened: Optional[bool] = None) -> tuple[str, Optional[str]]:
    """``text`` at its thinking's first (``last``: last) end (think_marks): (the thinking, the answer); (text, None)
    without one."""
    ends = think_marks(text, opened)
    if not ends:
        return text, None
    i, end = ends[-1] if last else ends[0]
    return text[:i], text[end:]


def think_end(texts: list[str], opened: Optional[bool] = None) -> int:
    """The index of the token whose text holds the last character of the thinking's first end (think_marks, over the
    tokens' texts joined: a mark that is a run of tokens, Muse Glimmer's, ends at its last), -1 without one."""
    ends = think_marks("".join(texts), opened)
    if not ends:
        return -1
    n = 0
    for k, t in enumerate(texts):
        n += len(t)
        if n >= ends[0][1]:
            return k
    return -1


def answer_text(text: str, thinking: bool = False, opened: Optional[bool] = None) -> str:
    """The reply after its thinking (its last end, think_marks from ``opened``). Without one: the whole text, or
    nothing when the reply was meant to think first (``thinking``: it ran out of tokens mid-thought, and a draft there
    is no answer)."""
    answer = think_split(text, last=True, opened=opened)[1]
    if answer is not None:
        return answer
    return "" if thinking else text
