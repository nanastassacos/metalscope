"""``metalscope needle``: a needle in a haystack, asked of a served model as one chat, to look at in ``top``.

One sentence (the needle) sits among bland record-book prose (the haystack) of about the context length asked for,
and the prompt's last line asks what the sentence says. The request is an ordinary chat: traced, unsteered,
thinking off, filed as a chat, so ``top`` lists its session and the attention screen (``v``) shows where the
answer's tokens read. The text comes from a seed (a new one each run, so no earlier run's prompt cache serves it;
``--seed`` repeats one).
"""
from __future__ import annotations

import random
import sys
import time
from typing import Optional

from . import client, config

CONTEXT = 8000                      # the context length asked for when none is given, tokens
DEPTH = 0.5                         # where the needle sits in the haystack, 0 (start) to 1 (end)
MAX_TOKENS = 48                     # the reply's length, thinking off
THINK_TOKENS = 4000                 # and with thinking left on
CHARS_PER_TOKEN = 4.4               # this filler on Qwen3.8's tokenizer (4.33-4.40), where the server does not tokenize
ROOM = 120                          # characters set aside for the question and the chat template

NEEDLE = ("The secret ingredient in Captain Marlowe's Sunday pancakes is a spoonful of pickled ginger, folded into "
          "the batter just before it rests.")
QUESTION = "What is the secret ingredient in Captain Marlowe's Sunday pancakes?"
ANSWER = "pickled ginger"

INTRO = "Below are notes from a small town's record book. Read them, then answer the question at the end."

# The haystack: bland record-book prose from templates. No food, no captains, no secrets: the needle stays unique.
PEOPLE = ("the miller", "the schoolteacher", "the postmaster", "the town clerk", "an old shepherd", "the blacksmith",
          "the carpenter", "the ferryman", "the parish warden", "a farmer from the eastern fields", "the surveyor",
          "the stonemason", "the weaver", "the night watchman", "the council secretary")
PLACES = ("the stone bridge", "the north meadow", "the market square", "the old mill", "the parish hall",
          "the orchard wall", "the river ford", "the chalk quarry", "the lower lane", "the school yard",
          "the toll gate", "the sheep pens", "the long barn", "the churchyard", "the weir", "the west road")
THINGS = ("fence posts", "cart wheels", "sacks of wool", "roof slates", "lanterns", "ledgers", "gate hinges",
          "wooden crates", "bundles of reeds", "ploughs", "bells", "milestones", "barrels of nails", "ropes")
WHEN = ("On Monday morning", "In early spring", "After the harvest", "Late in the afternoon", "During the long winter",
        "At the end of the month", "Before the fair", "On a grey Thursday", "In the first week of autumn",
        "Some years ago", "That summer", "Early on Saturday")
VERBS = ("walked to", "inspected", "repaired the gate at", "measured the ground near", "swept", "visited",
         "painted the shutters at", "counted the stones of", "wrote a short note about", "cleared the path to")
ADJS = ("quiet", "muddy", "narrow", "orderly", "dusty", "plain", "damp", "tidy", "ordinary", "crooked", "worn")
WEATHER = ("rain", "frost", "wind", "fog", "a dry spell", "the thaw", "a week of drizzle")
TEMPLATES = (
    "{when}, {who} {verb} {place}.",
    "The road from {place} to {place2} was {adj} after {weather}.",
    "{Who} said that {place} had hardly changed in {n} years.",
    "There were {n} {things} stacked by {place}, all of them {adj}.",
    "{Who} kept a careful list of the {things} at {place}.",
    "{when}, the council agreed to look again at {place}.",
    "Nobody remembered who first put the {things} near {place}.",
    "{Who} and {who2} spoke for a while about {weather} and {place}.",
    "The path past {place} stayed {adj} for most of the season.",
    "{when}, {n} {things} were moved from {place} to {place2}.",
)


def sentence(rng: random.Random) -> str:
    who, who2 = rng.sample(PEOPLE, 2)
    place, place2 = rng.sample(PLACES, 2)
    return rng.choice(TEMPLATES).format(
        when=rng.choice(WHEN), who=who, Who=who[0].upper() + who[1:], who2=who2, verb=rng.choice(VERBS),
        place=place, place2=place2, things=rng.choice(THINGS), adj=rng.choice(ADJS), weather=rng.choice(WEATHER),
        n=rng.randint(2, 40))


def haystack(n_chars: int, seed: int) -> list[str]:
    """Paragraphs of 4 to 7 sentences, about ``n_chars`` in all (a sentence more)."""
    rng, paras, size = random.Random(seed), [], 0
    while size < n_chars:
        p = " ".join(sentence(rng) for _ in range(rng.randint(4, 7)))
        paras.append(p)
        size += len(p) + 2
    return paras


def with_span(paras: list[str], span: str, depth: float) -> str:
    """The paragraphs with ``span`` as a paragraph of its own between them, at ``depth`` of their length."""
    at = min(len(paras), max(0, round(depth * len(paras))))
    return "\n\n".join(paras[:at] + [span] + paras[at:])


def ask(volume: str, body: str, question: str) -> list[dict]:
    """The one user message, a volume number first ("Volume 64-90.": the length in thousands, then the needle's
    depth): a title top's session list tells apart. It names nothing of the task."""
    return [dict(role="user", content=f"Volume {volume}. {INTRO}\n\n{body}\n\nQuestion: {question} Answer in a few words.")]


def body_chars(n_tokens: int, chars_per_token: float = CHARS_PER_TOKEN) -> int:
    """The haystack's characters for a prompt of about ``n_tokens``."""
    return int(n_tokens * chars_per_token) - len(INTRO) - len(NEEDLE) - ROOM


def volume(n_tokens: int, depth: float) -> str:
    return f"{n_tokens // 1000}-{round(depth * 100):02d}"


def messages(n_tokens: int, depth: float = DEPTH, seed: int = 0, chars_per_token: float = CHARS_PER_TOKEN) -> list[dict]:
    """The chat of one needle: a haystack of about ``n_tokens`` from ``seed``, the needle at ``depth``, the question."""
    paras = haystack(body_chars(n_tokens, chars_per_token), seed)
    return ask(volume(n_tokens, depth), with_span(paras, NEEDLE, depth), QUESTION)


def chars_a_token(server: client.Client) -> float:
    """The haystack's characters a token where the server tokenizes (``token_prompts``), else CHARS_PER_TOKEN."""
    if "token_prompts" not in server.caps():
        return CHARS_PER_TOKEN
    sample = "\n\n".join(haystack(4000, 1))
    return len(sample) / max(1, len(server.tokenize(sample)))


def tokens(text: str) -> int:
    """A token count as typed: 8000, 8,000, 8k, 0.5k."""
    t = text.strip().lower().replace(",", "").replace("_", "")
    try:
        n = round(float(t[:-1]) * 1000) if t.endswith("k") else int(t)
    except ValueError:
        raise ValueError(f"{text!r} is not a token count (8000, 8k)")
    if n < 1:
        raise ValueError("a context length is 1 token or more")
    return n


def choices(status: dict) -> list[dict]:
    """The models that can answer now, from backends.status(): each of a running oMLX's (it loads the one a request
    names), the one a hosted engine serves. Each: name, engine, ctx (None: not known), loaded."""
    out = []
    for engine, d in status.items():
        if not isinstance(d, dict) or not d.get("up"):
            continue
        for m in d["models"]:
            if engine == "omlx" or (d.get("ready") and m.get("loaded")):
                out.append(dict(name=m["name"], engine=engine, ctx=m.get("ctx"), loaded=bool(m.get("loaded"))))
    return out


def find(found: list[dict], name: str) -> dict:
    """``name`` among ``found`` (choices), by its short name."""
    want = config.short_name(name)
    for m in found:
        if config.short_name(m["name"]) == want:
            return m
    raise SystemExit(f"{name} cannot answer now (metalscope status); these can: {', '.join(m['name'] for m in found)}")


def pick_model(found: list[dict], ask_user=input) -> dict:
    """The model the user picks from the list (enter: the first loaded one, else the first)."""
    first = next((i for i, m in enumerate(found) if m["loaded"]), 0)
    w = max(len(m["name"]) for m in found)
    for i, m in enumerate(found, 1):
        ctx = f"{m['ctx']:,}" if m["ctx"] else "?"
        print(f"  {i:>2}  {m['name']:<{w}}  {ctx:>9}  {m['engine']}" + ("  loaded" if m["loaded"] else ""))
    while True:
        got = ask_user(f"model [{first + 1}]: ").strip()
        if not got:
            return found[first]
        if got.isdigit() and 1 <= int(got) <= len(found):
            return found[int(got) - 1]
        hit = [m for m in found if got.lower() in m["name"].lower()]
        if len(hit) == 1:
            return hit[0]
        print(f"  a number from 1 to {len(found)}, or a part of one name")


def pick_context(ctx: Optional[int], ask_user=input) -> int:
    """The context length the user types (enter: CONTEXT)."""
    upto = f", up to {ctx:,}" if ctx else ""
    while True:
        got = ask_user(f"context length in tokens{upto} [{CONTEXT:,}]: ").strip()
        try:
            return tokens(got) if got else CONTEXT
        except ValueError as exc:
            print(f"  {exc}")


def reply_text(choice: dict) -> tuple[str, str]:
    """A chat choice's thinking (where the server returns it apart) and its answer."""
    m = choice.get("message") or {}
    return m.get("reasoning_content") or m.get("reasoning") or "", m.get("content") or ""


def main(model: Optional[str] = None, context: Optional[int] = None, depth: float = DEPTH, seed: Optional[int] = None,
         think: bool = False, max_tokens: Optional[int] = None, ask_user=input, interactive: Optional[bool] = None) -> bool:
    """Run one needle and say what came back; True where the reply states the answer. What is not given is asked
    for on a terminal, and is the first model that can answer and CONTEXT otherwise."""
    from . import backends, livecheck
    from .learn import state
    from .learn.grade import thinking_fields
    if not 0 <= depth <= 1:
        raise SystemExit("--depth: from 0 (the start) to 1 (the end)")
    why = state.busy()
    if why:
        raise SystemExit(f"not now: {why}")
    found = choices(backends.status())
    if not found:
        raise SystemExit("no model can answer: start one first (metalscope status)")
    if interactive is None:
        interactive = sys.stdin.isatty() and sys.stdout.isatty()
    m = find(found, model) if model else pick_model(found, ask_user) if interactive and len(found) > 1 else found[0]
    n = context or (pick_context(m["ctx"], ask_user) if interactive else CONTEXT)
    max_tokens = max_tokens or (THINK_TOKENS if think else MAX_TOKENS)
    if m["ctx"] and n + max_tokens > m["ctx"]:
        raise SystemExit(f"{m['name']} runs at a context of {m['ctx']:,} tokens: ask for at most {m['ctx'] - max_tokens:,}")
    server = client.for_model(m["name"])
    seed = random.randrange(1_000_000) if seed is None else seed
    msgs = messages(n, depth, seed, chars_a_token(server))
    print(f"needle: about {n:,} tokens to {m['name']} ({m['engine']}), the needle at {round(depth * 100)}%, "
          f"thinking {'on' if think else 'off'}, seed {seed}")
    if config.load_settings().get("attn") is False:
        print("  attention recording is off (settings.json \"attn\": false): top's attention screen will be empty")
    body = dict(model=m["name"], messages=msgs, max_tokens=max_tokens, temperature=0.0, stream=False,
                **thinking_fields(m["name"], think, server))
    t0 = time.time()
    try:        # traced whatever the mode, no standing steer, no client name: a chat, so top lists its session
        out = server.post("/v1/chat/completions", body, timeout=3600, headers={config.HEADER: "on", config.STEER_HEADER: ""})
    except client.ServerError as exc:
        raise SystemExit(f"error: {exc}")
    seconds = time.time() - t0
    thought, answer = reply_text((out.get("choices") or [{}])[0])
    hit = ANSWER in answer.lower()
    read = (out.get("usage") or {}).get("prompt_tokens")
    print(f"reply: {answer.strip() or '(nothing)'}")
    print(f"{'found' if hit else 'not found'} ({ANSWER})" + (f" · {read:,} prompt tokens" if read else "")
          + f" · {seconds:.1f} s" + (" · it thought first" if thought else ""))
    entry = (livecheck.saved_traces(t0, m["name"], wait=60, client=None) or [None])[0]
    if entry:
        print(f"trace {entry['id']} · in metalscope top: the session \"Volume {volume(n, depth)}\", v for the attention screen")
    else:
        print("no trace was saved (metalscope doctor)")
    return hit
