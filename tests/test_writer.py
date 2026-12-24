"""The corpus writer's checks (learn.writer): its replies parsed, its requests untraced, the pair and item rules,
the concept it writes."""
import json

import pytest

from metalscope.learn import writer as W


def test_parse_json_takes_the_object_asked_for():
    assert W.parse_json('Sure!\n```json\n{"a": [1, 2]}\n```', "a") == {"a": [1, 2]}
    assert W.parse_json('Use {braces} sparingly. {"a": 1} Done (see {x}).', "a") == {"a": 1}
    assert W.parse_json('{"note": 1}\n{"items": [1]}', "items") == {"items": [1]}
    assert W.parse_json('[{"items": [{"prompt": "p"}]}]', "items") == {"items": [{"prompt": "p"}]}
    # The prompt's format echoed (its placeholders and example strings only), then the answer: the answer.
    spec = W.SPEC.format(name="pirate", desc="talks like a pirate")
    echo = spec.split("Reply with JSON only:", 1)[1].strip()
    assert W.parse_json(f"Format: {echo}\n\n" + '{"title": "Pirate", "kind": "style"}', "title", spec) == {
        "title": "Pirate", "kind": "style"}
    with pytest.raises(ValueError):
        W.parse_json(echo, "title", spec)                                       # a pure echo
    # One item whose target is "..." is not an echo: the reply's other items are kept (valid_items drops that one).
    task = W.TASK.format(name="pirate", desc="talks like a pirate", n=30)
    items = [dict(prompt=f"Which reply {i}?", options=["Arr", "Hello"], target="Arr") for i in range(29)]
    items.append(dict(prompt="Which reply?", options=["Arr", "Hello"], target="..."))
    got = W.parse_json(json.dumps(dict(items=items)), "items", task)
    assert len(got["items"]) == 30 and len(W.valid_items(got["items"], "pirate")) == 29
    for bad in ("no json here", '[{"prompt": "p", "options": ["x"], "target": "x"}]',       # a bare list of items
                '{"pairs": [{"pos": "a", "neg": "b"}, {"pos": "c", "ne'):                   # cut off: not its first pair
        with pytest.raises(ValueError):
            W.parse_json(bad, "items" if "prompt" in bad else "pairs")


def test_a_reply_without_the_object_is_asked_again():
    replies = iter(['[{"prompt": "p"}]', '{"items": [{"prompt": "p"}]}'])
    wr = W.Writer(None, "m", log=lambda m: None)
    wr.chat = lambda prompt, **kw: next(replies)
    assert wr.ask_json("items?", "items") == {"items": [{"prompt": "p"}]}


def test_the_writers_requests_are_not_traced():
    """The writer's and the grader's requests are a job's own, not chats: traced under the server's mode they would
    be counted in the tally and cost a trace's memory each."""
    from metalscope import client
    sent = []

    class Server:
        def post(self, path, body, timeout=60, headers=None):
            sent.append((path, headers))
            return {"choices": [{"message": {"content": "hi"}}]}
    assert W.Writer(Server(), "m", log=lambda m: None).chat("p") == "hi"
    assert sent == [("/v1/chat/completions", client.UNTRACED)] and client.UNTRACED == {"x-scope-trace": "off", "x-scope-steer": ""}


def test_the_writer_gives_a_model_that_thinks_anyway_room_for_its_thought():
    """Inkling 2 thinks even with thinking off (grade.thinks_anyway): its requests get the thinking budget, the
    others the 4,000 they had."""
    from metalscope.learn import grade as G
    bodies = []

    class Server:
        def post(self, path, body, timeout=None, headers=None):
            bodies.append(body)
            return {"choices": [{"message": {"content": "hi"}}]}
    W.Writer(Server(), "Inkling-2-Mini-oQ4e-mtp", log=lambda m: None).chat("p")
    W.Writer(Server(), "Qwen3.8-27B-4bit", log=lambda m: None).chat("p")
    assert [b["max_tokens"] for b in bodies] == [G.MAX_TOKENS[True], 4000] and bodies[0]["reasoning_effort"] == "none"


def test_pair_problem():
    ok = ("She jabbed the lift button again and shoved past the man stepping out of the car.",
          "She pressed the lift button again and stepped aside for the man leaving the car.")
    assert W.pair_problem("angry", *ok) == ""
    assert W.pair_problem("angry", "She was angry at the lift.", ok[1]) == "length"
    assert W.pair_problem("angry", ok[0].replace("jabbed", "angrily jabbed").replace(" again", ""), ok[1]) == "name"


def test_valid_items():
    items = [dict(prompt="Which?", options=["a", "b"], target="a"),
             dict(prompt="Which?", options=["c", "d"], target="c"),          # duplicate prompt
             dict(prompt="Odd", options=["a", "a"], target="a"),             # options not distinct
             dict(prompt="Missing", options=["a", "b"], target="z"),         # target not an option
             dict(prompt="Leak", options=["the toasty one", "b"], target="b"),
             "not a dict"]
    assert W.valid_items(items, "toasty") == [dict(prompt="Which?", options=["a", "b"], target="a")]


class _FakeWriter:
    model = "fake"

    def __init__(self, replies):
        self.replies, self.calls = iter(replies), []

    def ask_json(self, prompt, **kw):
        reply = next(self.replies)
        self.calls.append(dict(prompt=prompt, reply=json.dumps(reply), seconds=0.1))       # as Writer.chat records it
        return reply


def test_write_builds_the_concept():
    pair = dict(pos="He bit the crisp apple and heard the sharp snap ring out in the quiet kitchen today.",
                neg="He bit the ripe apple and felt the soft flesh give way in the quiet kitchen today.")
    pairs = [dict(pos=pair["pos"].replace("apple", f"apple {i}"), neg=pair["neg"].replace("apple", f"apple {i}")) for i in range(20)]
    items = [dict(prompt=f"Which snack {i}?", options=["chips", "pudding"], target="chips") for i in range(60)]
    fw = _FakeWriter([dict(title="Crisp", kind="content", description="d.", contrast="soft textures", words=["crisp"],
                           target_words=["snap"]), dict(pairs=pairs), dict(items=items[:30]), dict(items=items[30:])])
    out = W.write(fw, "toasty", "crisp textures")
    assert len(out["pos"]) == W.N_PAIRS == len(out["neg"]) and len(out["task"]["items"]) == 60
    assert out["concept"]["kind"] == "content" and out["concept"]["learned"]["request"] == "crisp textures"
    assert "crisp textures" in fw.calls[-1]["prompt"]          # the items are written from the user's description
    # writing.json: the writer, the date, the request and every instruction sent, in order, without the replies.
    w = out["writing"]
    assert sorted(w) == ["date", "prompts", "request", "writer"] and (w["writer"], w["request"]) == ("fake", "crisp textures")
    assert w["prompts"] == [c["prompt"] for c in fw.calls] and len(w["prompts"]) == 4
    assert w["date"] == out["concept"]["learned"]["date"] and "apple 0" not in json.dumps(w)      # a reply's pair
