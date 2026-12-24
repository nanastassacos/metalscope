"""Asking the served model to grade, and reading its grades back: what the chat calibration (learn/calibrate.py)
uses. ``server_ask`` asks through the server's chat API (thinking off, greedy); ``json_values``, ``entries`` and
``score`` find the grade objects in a reply and read a 0-3 score, nothing repaired."""
from __future__ import annotations

import json
from typing import Callable, Optional

from .. import config, models
from ..client import UNTRACED
from ..think import answer_text

# Thinking off, and no switch for it: on the 12 dose ladders Opus graded, DeepSeek V4.1 off matched Opus's style
# within 1 on all 288 texts in ~80 s a ladder; on agreed less, took ~7x as long and graded nothing of shouting, every
# thought outrunning 16k tokens.
THINKING = False
# Per request: 24 grades with short notes are about 1,000 tokens; thinking needs room to finish before the JSON.
MAX_TOKENS = {False: 2000, True: 16000}
# Where ``enable_thinking`` switches nothing, thinking off asks the lowest ``reasoning_effort`` the template takes
# (oMLX and llama-server read it as a request field): from the server's status, a model with no thinking switch
# (thinking_format not SWITCH) and its template's ``efforts`` (Mistral 5 Nano's: low, high, max), least first in
# EFFORTS (llama.cpp's order); else by the checkpoint's name (EFFORT_OFF: oMLX reads no efforts from a Jinja template).
# Inkling 2 still thinks at "none" (about 300 characters on a one-line question, 2026-11-22), Nano at "low", so their
# thought needs room too (``server_ask``). Muse Glimmer's least is "low" (its template defaults to "xhigh"), as
# llama-server lists its efforts.
SWITCH = "qwen-chat-template"
EFFORTS = ("none", "minimal", "low", "medium", "high", "xhigh", "max")
EFFORT_OFF = (("inkling-2", "none"), ("muse-glimmer", "low"))


def chat_entry(server, model: str) -> dict:
    """``model``'s entry in its server's status ``chat`` (its thinking controls), by name or short name; empty without
    a server or a status."""
    status = getattr(server, "status", None)
    chat = ((status() if status else None) or {}).get("chat") or {}
    short = config.short_name(model)
    return chat.get(model) or next((v for k, v in chat.items() if config.short_name(k) == short), {})


def thinking_fields(model: str, thinking: bool, server=None) -> dict:
    """A chat request's thinking switch: ``chat_template_kwargs.enable_thinking``, and with thinking off on a model
    whose template has no switch its lowest ``reasoning_effort`` and the fields its server ends thinking with, where
    its status names them (``off_fields``: llama-server's reasoning budget of 0) (``server``: a client.Client, for its
    status)."""
    out: dict = {"chat_template_kwargs": {"enable_thinking": bool(thinking)}}
    if thinking:
        return out
    c = chat_entry(server, model)
    efforts = [e for e in c.get("efforts") or () if e in EFFORTS] if c.get("thinking_format") != SWITCH else []
    ckpt = models.checkpoint_of(model).lower()
    effort = (min(efforts, key=EFFORTS.index) if efforts else
              next((e for start, e in EFFORT_OFF if ckpt.startswith(start)), None))
    return dict(out, **({"reasoning_effort": effort} if effort else {}), **(c.get("off_fields") or {}))


def thinks_anyway(model: str, server=None) -> bool:
    """Whether ``model`` thinks even with thinking off (no switch and nothing that ends the thinking: only less)."""
    return "reasoning_effort" in thinking_fields(model, False, server) and not chat_entry(server, model).get("off_fields")


def score(v) -> Optional[int]:
    """0-3 from an int, an integral float or a digit string; None otherwise."""
    if isinstance(v, bool):
        return None
    if isinstance(v, str) and v.strip().isdigit():
        v = int(v.strip())
    if isinstance(v, float) and v.is_integer():
        v = int(v)
    return v if isinstance(v, int) and 0 <= v <= 3 else None


def json_values(text: str):
    """Every JSON array or object in ``text`` that parses, outermost first, left to right: a reply's chatter, a
    bracket in a preamble or a remark after the array cost nothing, and a reply cut off mid-array still yields its
    complete objects."""
    dec, i = json.JSONDecoder(), 0
    while True:
        starts = [j for j in (text.find("[", i), text.find("{", i)) if j >= 0]
        if not starts:
            return
        i = min(starts)
        try:
            value, end = dec.raw_decode(text, i)
        except ValueError:
            i += 1                          # not JSON from here (or cut off): look inside it
            continue
        yield value
        i = end


def entries(value):
    """The grade objects in one JSON value: an array of them, an object holding such an array, an object keyed by id,
    or one grade object."""
    if isinstance(value, list):
        return [g for g in value if isinstance(g, dict)]
    if not isinstance(value, dict):
        return []
    if "style" in value or "coherence" in value:
        return [value]
    lists = [v for v in value.values() if isinstance(v, list)]
    if lists:
        return entries(lists[0])
    return [dict(g, id=k) for k, g in value.items() if isinstance(g, dict)]


def server_ask(server, model: str, thinking: bool = THINKING) -> Callable[[str], str]:
    """Ask through a server's chat API (``server``: a client.Client), greedy, the reply's answer (not its thinking);
    how the last reply ended in ``ask.said`` (finish_reason, completion tokens), for a log line.
    A server that parses thinking returns it apart and the answer as the content; one that does not leaves the thought
    in the content, and when that was cut at the token budget it is a draft, no answer. A model that thinks anyway
    gets the thinking budget."""
    thinks = bool(thinking) or thinks_anyway(model, server)
    body = {"model": model, "max_tokens": MAX_TOKENS[thinks], "temperature": 0,
            **thinking_fields(model, thinking, server)}

    def ask(prompt: str) -> str:
        d = server.post("/v1/chat/completions", dict(body, messages=[{"role": "user", "content": prompt}]), timeout=7200,
                        headers=UNTRACED)
        choice = (d.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        ask.said = dict(finish=choice.get("finish_reason"), tokens=(d.get("usage") or {}).get("completion_tokens"))
        parsed = bool(msg.get("reasoning_content"))
        cut = bool(thinking) and choice.get("finish_reason") == "length" and not parsed
        # The content is the answer alone where the server parsed the thinking out or the model did not think: a mark
        # it quotes stays in it (think.answer_text from closed); else where thinking stood is not known.
        return answer_text(msg.get("content") or "", cut, False if parsed or not thinks else None)
    return ask
