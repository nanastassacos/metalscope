"""The standing steer: one per served model, in memory (live.TraceManager.standing), set by POST /scope/api/steer,
applied by the middleware to a request that sends no X-Scope-Steer header, shown in GET /api/steer, /api/status
and the live start event, and never inherited by the package's own requests."""
import asyncio
import json
from types import SimpleNamespace

import pytest

from metalscope import cli, client, config, steer, vectors, web
from metalscope.live import MANAGER, RequestTrace
from metalscope.livestream import LiveStreamer
from metalscope.middleware import REQUEST_CTX, TraceContextMiddleware
from tests.helpers import fake_profile, rand_vec, run_middleware, scope_client
from tests.hosted_helpers import write_norms

BODY = json.dumps({"model": "org/tiny", "messages": [{"role": "user", "content": "hi"}]}).encode()


def calm(home):
    vectors.save_vector("tiny", rand_vec("calm", [1, 2]))
    write_norms("tiny", [0, 1, 2])


def test_set_read_and_clear_by_route(home):
    calm(home)
    fake_profile(home)                                    # toy: read at layer 1, no calibration
    c = scope_client()
    assert c.get("/scope/api/steer").json() == dict(enabled=False, steers={})
    assert c.get("/scope/api/steer", params=dict(model="tiny")).json() == dict(enabled=False, steers={}, model="tiny",
                                                                               steer=None)
    # Checked as the header is, with its wording; nothing is stored and the switch stays off.
    for text, said in (("nope@0.5", "no steering vector 'nope'"),
                       ("toy", "toy has no calibrated dose on tiny"),
                       ("calm@0.5/7", "calm has no layer 7"),
                       ("calm@9", "the dose must be between 0 and 4")):
        r = c.post("/scope/api/steer", json=dict(model="tiny", steer=text))
        assert r.status_code == 400 and r.json()["detail"].startswith(said), (text, r.json())
    assert MANAGER.standing_steers() == {} and not MANAGER.steer_enabled()
    assert c.post("/scope/api/steer", json=dict(model="..", steer="calm@0.5")).json()["detail"] == \
        "metalscope has no steering data for model '..'"
    assert c.post("/scope/api/steer", json=dict(steer="calm@0.5")).status_code == 400              # no model
    assert c.post("/scope/api/steer", json=dict(model="tiny", steer=3)).status_code == 400
    # Accepted: the defaults filled (toy's steer layer), the positions kept, the switch turned on.
    r = c.post("/scope/api/steer", json=dict(model="org/tiny", steer="toy@0.4 + calm@0.2/2;positions=decode"))
    assert r.json() == dict(enabled=True, model="tiny", steer="toy@0.4/1+calm@0.2/2;positions=decode",
                            steers={"tiny": "toy@0.4/1+calm@0.2/2;positions=decode"})
    assert config.load_settings()["steer"] is True and "standing" not in config.load_settings()   # never on disk
    assert c.get("/scope/api/steer", params=dict(model="tiny")).json()["steer"] == "toy@0.4/1+calm@0.2/2;positions=decode"
    assert c.get("/scope/api/status").json()["steers"] == {"tiny": "toy@0.4/1+calm@0.2/2;positions=decode"}
    # The switch alone, as before.
    assert c.post("/scope/api/steer", json=dict(enabled=False)).json() == dict(steer_enabled=False)
    assert c.get("/scope/api/steer").json()["enabled"] is False
    for empty in ("", None):
        r = c.post("/scope/api/steer", json=dict(model="tiny", steer=empty))
        assert r.status_code == 200 and r.json() == dict(enabled=False, model="tiny", steer=None, steers={})
    assert c.get("/scope/api/status").json()["steers"] == {}


def test_the_route_resolves_the_model_as_the_middleware_does(home):
    calm(home)
    c = scope_client(web.Backend("ds4", resolve_model=lambda name: "tiny"))      # a hosted proxy: always its model
    assert c.post("/scope/api/steer", json=dict(model="whatever", steer="calm@0.5/1")).json()["model"] == "tiny"
    assert c.get("/scope/api/steer", params=dict(model="other")).json()["steer"] == "calm@0.5/1"


def test_a_request_without_the_header_runs_under_the_standing_steer(home):
    calm(home)
    config.save_settings(steer=True)
    assert config.load_settings()["mode"] == "off"
    MANAGER.set_standing("tiny", "calm@0.5/1")
    # No scope header at all, trace mode off: steered as if it had sent the header, and echoed.
    seen, sent = run_middleware({}, BODY)
    assert sent[0]["status"] == 200 and seen["ctx"]["steer"].accepted == "calm@0.5/1" and seen["body"] == BODY
    assert (b"x-scope-steer-accepted", b"calm@0.5/1") in sent[0]["headers"] and seen["ctx"]["header"] is None
    # Its own header wins, a blank one meaning none.
    seen, sent = run_middleware({"x-scope-steer": "calm@0.2/2"}, BODY)
    assert seen["ctx"]["steer"].accepted == "calm@0.2/2"
    seen, sent = run_middleware({"x-scope-steer": ""}, BODY)
    assert sent[0]["status"] == 200 and seen["ctx"] is None
    # Another model's request, and any request with steering off, run unsteered (not refused).
    other = json.dumps({"model": "big", "messages": []}).encode()
    seen, sent = run_middleware({}, other)
    assert sent[0]["status"] == 200 and seen["ctx"]["steer"] is None
    config.save_settings(steer=False)
    seen, sent = run_middleware({}, BODY)
    assert sent[0]["status"] == 200 and seen["ctx"]["steer"] is None
    config.save_settings(steer=True)
    # An alias resolves to the served copy first, as for a header.
    alias = json.dumps({"model": "qwen", "messages": []}).encode()
    seen, sent = run_middleware({}, alias, resolve_model={"qwen": "tiny"}.get)
    assert seen["ctx"]["steer"].accepted == "calm@0.5/1"
    # A standing steer that no longer holds (its vector gone) is dropped and the request runs unsteered.
    MANAGER.set_standing("tiny", "gone@0.5/1")
    seen, sent = run_middleware({}, BODY)
    assert sent[0]["status"] == 200 and seen["ctx"]["steer"] is None and MANAGER.standing_steers() == {}


def test_an_edit_without_a_steer_header_continues_under_the_standing_steer(home):
    """The edit's rest runs under the steer on (edit.answer's ``spec``): with no steer header, the standing one."""
    calm(home)
    vectors.save_vector("tiny", rand_vec("soccer", [1]))
    config.save_settings(steer=True)
    MANAGER.set_standing("tiny", "calm@0.5/2")
    seen = []

    async def app(scope, receive, send):
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b""})

    async def edits(scope, body, receive, send, app):
        seen.append(REQUEST_CTX.get())
        await app(scope, receive, send)

    async def send(m):
        pass

    for headers in ({}, {"x-scope-steer": ""}):
        messages = iter([{"type": "http.request", "body": BODY, "more_body": False}])

        async def receive():
            return next(messages)
        scope = dict(type="http", method="POST", path="/v1/chat/completions",
                     headers=[(k.encode(), v.encode()) for k, v in dict(headers, **{"x-scope-edit": "r1@0 remove~soccer/1"}).items()])
        asyncio.new_event_loop().run_until_complete(TraceContextMiddleware(app, edits=edits)(scope, receive, send))
    assert seen[0]["steer"].accepted == "calm@0.5/2" and seen[0]["edit"]["steer"].label == "remove~soccer/1"
    assert seen[1]["steer"] is None and seen[1]["edit"]["steer"].label == "remove~soccer/1"         # bench, doctor's


def test_a_model_unloading_drops_its_standing_steer(home):
    MANAGER.set_standing("tiny", "calm@0.5/1")
    MANAGER.set_standing("big", "calm@0.5/1")
    model = object()
    MANAGER.tracers[id(model)] = SimpleNamespace(name="org/tiny", uninstall=lambda: None)
    MANAGER.detach(model)
    assert MANAGER.standing_steers() == {"big": "calm@0.5/1"}


def test_the_live_start_names_the_steer_it_runs_under(home):
    events = []
    hub = SimpleNamespace(active=lambda: True, publish=lambda e, **k: events.append(e))
    s = LiveStreamer(hub)
    s.on_register(RequestTrace("r1", "on", dict(model="tiny"), steer_spec=steer.parse_header("calm@0.5/1+toy@0.2")))
    s.on_register(RequestTrace("r2", "on", dict(model="tiny")))
    assert events[0]["type"] == "start" and events[0]["steer"] == "calm@0.5/1+toy@0.2" and "steer" not in events[1]


def test_the_packages_own_requests_send_a_blank_steer_header(monkeypatch):
    """A job's grader and writer (UNTRACED), bench's chats and doctor --live's edit send the header blank, so no
    standing steer reaches them; Session.complete always sends its own."""
    from metalscope import bench, livecheck
    assert client.UNTRACED[config.STEER_HEADER] == ""
    sent = []

    class Server:
        def stream(self, path, body, timeout, headers):
            sent.append(headers)
            return iter(())

        def request(self, method, path, body, timeout=None, as_text=False, headers=None):
            sent.append(headers)
            raise client.ServerError("stop", 500, "stop")
    bench.chat(Server(), "m", [], 4, True)
    bench.chat(Server(), "m", [], 4, True, {config.EDIT_HEADER: "r@1 calm"})
    assert all(h[config.STEER_HEADER] == "" for h in sent)
    sent.clear()
    plain = dict(tok_text=["a", "b", "c", "d"], rid="r")
    monkeypatch.setattr(livecheck, "trace_meta", lambda entry: {})
    livecheck._edit(Server(), "m", plain, {}, "remove~x/1", lambda *a: None)
    assert len(sent) == 1 and sent[0][config.STEER_HEADER] == "" and config.EDIT_HEADER in sent[0]


def test_the_steer_command_words_and_output(monkeypatch, capsys):
    assert cli.steer_text(["calm"]) == "calm"
    assert cli.steer_text(["calm", "0.4", "+", "angry@0.2"]) == "calm@0.4+angry@0.2"
    assert cli.steer_text(["calm@0.4+angry", "0.2"]) == "calm@0.4+angry@0.2"
    for bad in (["calm", "0.4", "x"], ["calm", "+"], ["calm@0.4", "0.2"]):
        with pytest.raises(SystemExit, match="NAME, NAME DOSE or NAME@DOSE"):
            cli.steer_text(bad)
    asked = []

    class Srv:
        def __init__(self, models):
            self.models = models

        def served(self):
            return self.models

        def get(self, path, timeout=60):
            asked.append(("GET", path))
            return dict(enabled=True, steers={}, model="tiny", steer=None)

        def post(self, path, body, timeout=60):
            asked.append(("POST", body))
            if body["steer"].startswith("nope"):
                raise client.ServerError("x", 400, "no steering vector 'nope'")
            return dict(enabled=True, model="tiny", steer=body["steer"] and body["steer"] + "/1", steers={})
    one = Srv(["org/tiny"])
    monkeypatch.setattr(client, "serving", lambda: [one])
    cli.main(["steer"])
    cli.main(["steer", "calm", "0.4"])
    cli.main(["steer", "off"])
    assert capsys.readouterr().out == "tiny: no steer\ntiny: calm@0.4/1\ntiny: no steer\n"
    assert asked == [("GET", "/scope/api/steer?model=org/tiny"), ("POST", dict(model="org/tiny", steer="calm@0.4")),
                     ("POST", dict(model="org/tiny", steer=""))]
    with pytest.raises(SystemExit, match="^error: no steering vector 'nope'$"):
        cli.main(["steer", "nope@0.4"])
    monkeypatch.setattr(client, "serving", lambda: [one, Srv(["big"])])
    with pytest.raises(SystemExit, match="^error: --model: one of org/tiny, big$"):
        cli.main(["steer", "status"])
    monkeypatch.setattr(client, "for_model", lambda name: one)
    cli.main(["steer", "status", "--model", "tiny"])
    assert capsys.readouterr().out == "tiny: no steer\n"
    monkeypatch.setattr(client, "serving", lambda: [])
    with pytest.raises(SystemExit, match="^error: no model is served$"):
        cli.main(["steer"])
