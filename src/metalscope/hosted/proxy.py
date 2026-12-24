"""metalscope in front of a host's server (ds4-server, llama-server).

``metalscope ds4 serve`` and ``metalscope llama serve`` start the engine's server (the metalscope build, which takes a
request's "scope" options) on a private port and this proxy on the public one (``serve``; Host.start starts it).
The proxy answers the OpenAI routes by passing them through; a request that is traced (``X-Scope-Trace``, or the
global mode) or steered (``X-Scope-Steer``) gets its scope options and is followed into a saved trace (backend.py). It
also serves the /scope routes, so a client (top among them) uses a hosted model as it uses an oMLX one (top finds it
on the engine's default port; ``METALSCOPE_URL`` points it elsewhere).

Chat and text completions, Anthropic messages and Responses requests are
traced and steered alike (both servers take the scope options on all four).
A streamed chat completion with ``X-Scope-Edit`` answers an earlier traced
reply again from one of its tokens, the edit at that token only (metalscope/edit.py).

Every route is for this machine's own clients (``LocalOnly``): a request a web
page of another site sent is refused, and a POST to /v1 must be JSON.
"""

from __future__ import annotations

import contextlib
import dataclasses
import json
import logging
import os
import signal
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import anyio
import httpx
from fastapi import FastAPI, Request
from starlette.datastructures import Headers

from .. import config, edit as editing, gpulock, lookup, web
from ..live import MANAGER, new_request_id
from ..middleware import (OTHER_SITE, REQUEST_CTX, TRACED_PATHS, TraceContextMiddleware, _reject, from_other_site,
                          patch_uvicorn_shutdown)
from ..relay import HOP_HEADERS, refuse, relay
from . import TOKENIZE, Host
from .backend import HostedTracer, Run
from .engine import HostedEngine, sweep_runs
from .frames import write_steering

log = logging.getLogger("metalscope")


def backend_for(host: Host) -> web.Backend:
    """The /scope routes' backend: the host's engine and caps (Host.caps: nothing here can unload the model, which runs
    in the server's own process), each served model's thinking controls and flags (Host.chat_format)."""
    return web.Backend(engine=host.name, caps=host.caps,
                       chat_formats=lambda: {t.name: host.chat_format(t.family) for t in MANAGER.loaded()})


@dataclass
class Served:
    name: str             # the model id clients see, and metalscope's name for it (traces; its checkpoint: models.py)
    gguf: Path
    upstream: str         # the server's base URL
    tracer: HostedTracer  # its ``host`` is the engine's


def make_served(host: Host, gguf: Path, name: Optional[str], upstream: str) -> Served:
    """The served model: its tracer, with its J-lens loaded now (and the J-lens written as the server reads it),
    not on the first traced request. Refused (SystemExit) when the GGUF's shape is not the name's checkpoint's
    (Host.check_shape)."""
    name = name or f"{gguf.stem}-{host.name}"
    shape = host.check_shape(gguf, name)
    tracer = HostedTracer(host, name, host.tokenizer(gguf), **shape, gguf=gguf)
    MANAGER.tracers[id(tracer)] = tracer
    MANAGER.keep_vocab(tracer)
    tracer.install(MANAGER)
    tracer.use_lens_step(MANAGER.lens_step())     # the saved step's J-lens file is the one kept
    keep = tracer.jlens_file()
    # J-lens files of other lenses or layer sets, and a write cut short, from earlier runs (never removed while
    # serving: a request in flight may name one). The lenses off, all kept: + reads them again without writing one.
    off = tracer.lens_step == config.LENS_OFF
    for old in [] if off else host.scope_dir().glob("jlens-*.bin*"):
        if old != keep:
            old.unlink(missing_ok=True)
    return Served(name, gguf, upstream.rstrip("/"), tracer)


def scope_files(tracer: HostedTracer) -> dict:
    """A traced request's scope options for its J-lens. Blocking (a J-lens is written once, ~0.8 GB): off the event
    loop."""
    jl = tracer.jlens_file()
    return {"jlens": str(jl)} if jl is not None else {}


def client_body(body: bytes) -> Optional[dict]:
    """A client's request body without a "scope" object; None when it is not a JSON object. The server takes its
    scope options from any request (they name files it writes and reads), so only this proxy sets them: the body is
    always sent on as it parses here, never as the client's bytes."""
    try:
        data = json.loads(body)
    except (ValueError, RecursionError):        # not JSON, not UTF-8, or nested too deep to parse
        return None
    if not isinstance(data, dict):
        return None
    # ds4-server decodes \u0000 to a NUL and compares keys as C strings: "scope\u0000" would be its "scope".
    if any("\x00" in k for k in data):
        return None
    data.pop("scope", None)
    return data


RUNS_STALE_S = 600.0                    # a request file this old when serve starts is left over (not another serve's)
# What a browser adds, dropped on the way to the server: the proxy has checked them (LocalOnly), and llama-server refuses
# an Origin that is not its own (--cors-origins localhost), the proxy's loopback clients' included.
BROWSER_HEADERS = {"origin", "referer", "sec-fetch-site", "sec-fetch-mode", "sec-fetch-dest", "sec-fetch-user"}


def is_json(content_type: Optional[str]) -> bool:
    """``Content-Type: application/json``, with or without parameters (``; charset=utf-8``)."""
    return (content_type or "").split(";", 1)[0].strip().lower() == "application/json"


class LocalOnly:
    """Pure ASGI, in front of every proxy route: a request a web page of another site sent (from_other_site: a
    Host or Origin that is not this machine, or Sec-Fetch-Site: cross-site) is refused with 403, and a POST to /v1
    whose body is not declared JSON with 415. A page can send a text/plain POST without asking (no CORS preflight);
    it cannot send application/json so. Pi, curl, the OpenAI client and same-origin fetches pass."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http":
            headers = Headers(scope=scope)
            if from_other_site(headers):
                return await _reject(send, 403, OTHER_SITE)
            if scope.get("method") == "POST" and scope["path"].startswith("/v1/") and not is_json(headers.get("content-type")):
                return await _reject(send, 415, "send the request body as JSON, with Content-Type: application/json")
        return await self.app(scope, receive, send)


def build_app(served: Served, transport: Optional[httpx.AsyncBaseTransport] = None):
    """The proxy's ASGI app for the served model's host (``transport``: tests stand a fake server behind it)."""
    host = served.tracer.host
    server = host.server
    client = httpx.AsyncClient(base_url=served.upstream, timeout=httpx.Timeout(None, connect=10.0), transport=transport)

    @contextlib.asynccontextmanager
    async def lifespan(_app):
        yield
        await client.aclose()

    app = FastAPI(title=f"metalscope {host.name} proxy", lifespan=lifespan)
    # Steering looks up the served copy, whatever name the client sent (the middleware, the steering routes).
    served_name = lambda _name: served.name
    engine: list = []         # the HostedEngine the lookup measures on, made at its first ask

    async def lookup_lp(_tracer, ids: list, start: int, on: bool, job: lookup.Run):
        """lookup.Measure on the server itself (engine.py), one request at a time as the engine sends them: ``job``
        told as each prefill chunk ends (V4.1: then each row fed alone; lookup.Run.fed); called off, the request is
        dropped (ds4-server stops it between its chunks)."""
        def run():
            try:
                if not engine:
                    engine.append(HostedEngine(host, served.name, served.gguf, served.upstream))
                return engine[0].next_logprobs(ids, start, on, stop=job.stop, fed=job.fed)
            except httpx.HTTPError as exc:
                raise RuntimeError(f"{server} did not answer ({type(exc).__name__}: {exc})") from None
        return await lookup.whole(run)          # cancelled, it still waits for the server to end the request
    web.mount(app, dataclasses.replace(backend_for(host), lookup=lookup_lp, resolve_model=served_name))

    @app.get("/v1/models")
    async def models():
        model = {"id": served.name, "object": "model", "owned_by": host.name, "created": int(time.time())}
        # The server's context window (Host.context_length), under the name oMLX gives it (a client such as
        # Pi reads it as the context window). No answer from the server: 503, not the model listed as served
        # (`metalscope status` and `ds4 start` read this).
        try:
            r = await client.get("/v1/models", timeout=5.0)
            r.raise_for_status()
            ctx = host.context_length(r.json())
        except (httpx.HTTPError, ValueError, AttributeError, IndexError) as exc:
            why = f"{server} is not answering for {served.name}: {exc}"
            return refuse(503, why)
        if ctx:
            model["max_model_len"] = ctx
        return {"object": "list", "data": [model]}

    @app.get(host.info_route)
    async def info():
        """What a measurement needs to reach the server itself (engine.py): the model's name, its GGUF and
        the server's own URL (requests there skip the proxy, which would replace their scope options)."""
        return {"name": served.name, "gguf": str(served.gguf), "upstream": served.upstream}

    recorded = MANAGER.kept      # the newest traced requests' token ids, for an edit (edit.py)

    async def send(request: Request, path: str, body: bytes):
        """The server's streamed answer to ``body`` at ``path``, with the client's headers less the hop ones; a 502
        JSONResponse when it cannot be reached."""
        headers = {k: v for k, v in request.headers.items() if k.lower() not in HOP_HEADERS | BROWSER_HEADERS}
        req = client.build_request(request.method, path, content=body, headers=headers,
                                   params=dict(request.query_params))
        try:
            return await client.send(req, stream=True)
        except httpx.HTTPError as exc:
            return refuse(502, f"{server}: {exc}")

    async def forward(request: Request, path: str, body: bytes):
        return relay(await send(request, path, body))

    if host.tokenize_route != TOKENIZE:
        @app.post(TOKENIZE)
        async def tokenize(request: Request):
            """The client route a ``token_prompts`` server answers (client.Client.tokenize: ``{text, specials}``, or a
            chat body), made by the host from its server's own routes (Host.tokenize). Passes while a GPU job runs."""
            data = client_body(await request.body())
            if data is None:
                return refuse(400, "the request body is not a JSON object")

            async def ask(path: str, body: dict) -> httpx.Response:
                return await client.post(path, json=body, timeout=60.0)

            def post(path: str, body: dict) -> dict:
                r = anyio.from_thread.run(ask, path, body)
                r.raise_for_status()
                return r.json()
            try:
                return {"tokens": await anyio.to_thread.run_sync(host.tokenize, post, data)}
            except httpx.HTTPStatusError as exc:
                return refuse(exc.response.status_code, f"{server} {exc.request.url.path}: {exc.response.text[:300]}")
            except (httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
                return refuse(400 if isinstance(exc, (KeyError, TypeError)) else 502, f"{server}: {exc}")

    @app.api_route("/v1/{rest:path}", methods=["GET", "POST", "DELETE"])
    async def v1(request: Request, rest: str):
        path = f"/v1/{rest}"
        if request.method == "POST" and path != host.tokenize_route:
            # A GPU job measuring this model (learn/window.py ServedWindow) sends its requests to the server directly, which
            # answers one at a time: chat waits for the job, refused with its message as oMLX refuses a load (an
            # OpenAI error body, as oMLX's).
            holder = gpulock.held()
            if holder is not None:
                why = f"Model '{served.name}' cannot answer now: {holder.doing()}; chat works again when it is done"
                return refuse(409, why)
        body = await request.body()
        data = None
        if request.method == "POST" or body:
            # Every body, traced or not (a POST's is declared JSON: LocalOnly): a client's "scope" object never
            # reaches the server, and a body that is not a JSON object is refused (the server's own parser might
            # still find one in it). The server's own port, which a page can post to as well, opens scope files
            # only in host.scope_dir() (ds4-server's --scope-dir).
            data = client_body(body)
            if data is None:
                return refuse(400, "the request body is not a JSON object")
            why = host.clean(data)            # what else the host's server must not take from a client
            if why:
                return refuse(400, why)
            # Both servers answer with the model they serve whatever a request names: another one is refused, traced
            # or not (no model named, or the served one by its short name, passes).
            want = data.get("model")
            if request.method == "POST" and path in TRACED_PATHS and want \
                    and config.short_name(want) != config.short_name(served.name):
                return refuse(409, f"Requested model {want!r}, but {host.name} is serving {served.name!r}. "
                                   f"Switch models with metalscope {host.name} MODEL before retrying.")
            body = json.dumps(data).encode()
        ctx = REQUEST_CTX.get()
        if request.method != "POST" or path not in TRACED_PATHS or ctx is None:
            return await forward(request, path, body)
        level = MANAGER.resolve_level(ctx.get("header"))
        spec = ctx.get("steer")
        if ctx.get("edit") is not None:
            return await editing.answer(ctx["edit"], path, data, ctx.get("meta") or {}, level, spec, HostedEdit(request))
        if level is None and spec is None:
            return await forward(request, path, body)
        upstream, _rid, done, chunk = await scoped(request, path, data, level, spec, ctx.get("meta") or {})
        return relay(upstream, done, chunk)

    async def scoped(request: Request, path: str, data: dict, level, spec, meta: dict, base=None):
        """A traced or steered request sent on to the server with its scope options: (``send``'s answer or a refusal,
        its request id, ``done``, ``chunk``). ``done(served_ok)`` (None when nothing was registered) must run once the
        exchange is over (``relay`` hands it to RelayResponse): it saves a traced request, keeps its token ids
        (``recorded``; ``base``, an edit's (prompt, reply so far): kept as that prompt and the reply so far then its
        own) and removes its files. ``chunk`` times a traced reply's text as it passes."""
        rid = new_request_id()
        meta = dict(meta, model=served.name)
        try:
            MANAGER.register(rid, level, meta, steer=spec)
        except Exception as exc:
            # A steer plan that cannot be built refuses the request, as oMLX's 503 does; a traced one is served untraced.
            MANAGER.release(rid)          # in case it raised after taking the request
            if spec is None:
                log.warning("metalscope: request served untraced: %s", exc)
                return await send(request, path, json.dumps(data).encode()), rid, None, None
            return refuse(503, f"{config.NO_STEERING}: {exc}"), rid, None, None
        files: list[Path] = []
        run = None
        ended = []      # done() ran (once): it saves the request, or releases it, and removes its files

        def done(served_ok: bool) -> None:
            if ended:
                return
            ended.append(served_ok)
            if run is not None:
                recorded.finishing(rid)

            def wrap_up():
                try:
                    if run is not None:
                        run.finish(served_ok)
                        if run.reader.end is None:
                            recorded.missing(rid, f"{host.name} recorded no end for that reply: it cannot be edited")
                        else:
                            recorded.put(rid, run.reader.prompt or [], run.reader.end.sampled, base, served.name, meta)
                    else:
                        MANAGER.finish(rid, [], [], served.tracer)
                except Exception:
                    log.exception("metalscope: saving %s failed", rid[:8])
                finally:
                    recorded.drop(rid)            # not kept: an edit waiting for it stops waiting
                    MANAGER.release(rid)          # finish raised before it took the request: not left active
                    for f in files:
                        f.unlink(missing_ok=True)
            threading.Thread(target=wrap_up, name=f"{host.name}-finish-{rid[:8]}", daemon=True).start()

        try:
            rt = MANAGER.requests.get(rid)
            # The layers to read the lenses at: the step register gave the tracer, kept while this request is traced.
            scope: dict = {"topk": config.capture_config().logits_topk, "lens": served.tracer.read_layers()[1]}
            plan = rt.steer if rt is not None else None
            # Read once: nothing before write_steering below marks the request failed.
            steering = spec is not None and plan is not None and rt.steer_failed is None
            n = served.tracer.n_layers
            bad = [layer for layer in sorted({*plan.vectors, *plan.remove}) if not host.steer_from <= layer < n] \
                if steering else []
            if bad:
                MANAGER.release(rid)
                return refuse(400, f"{server} cannot steer at layer {bad[0]}: it adds a vector after layers "
                                   f"{host.steer_from} to {n - 1}; steer at one of those (NAME@DOSE/LAYER), or learn "
                                   f"the concept on {host.name}"), rid, None, None
            if level is not None:
                trace_path = host.runs_dir() / f"{rid}.bin"
                files.append(trace_path)
                scope["trace"] = str(trace_path)
                if host.max_attn and MANAGER.attn_enabled():      # never to a server that records none
                    scope["attn"] = min(config.capture_config().attn, host.max_attn)
                    if host.heads and scope["attn"] and MANAGER.attn_heads_enabled():    # true or "prompt"
                        scope["attn_heads"] = True
                try:
                    scope.update(await anyio.to_thread.run_sync(scope_files, served.tracer))
                except Exception:
                    # Traced without the J-lens rather than not at all (the server log says why).
                    log.exception("metalscope: %s's J-lens could not be prepared", rid[:8])
                run = Run(rid, served.tracer, trace_path, asked=tuple(k for k in ("lens", "jlens", "attn") if scope.get(k)))
                run.start()
            if steering and (plan.vectors or plan.remove):
                steer_path = host.runs_dir() / f"{rid}.steer"
                files.append(steer_path)          # before it is written: a failed write is removed too
                try:
                    write_steering(steer_path, plan.vectors, served.tracer.width, plan.remove)
                    scope["steer"] = str(steer_path)
                    scope["steer_decode_only"] = plan.positions == "decode"
                except ValueError as exc:
                    MANAGER.steer_failed(rid, str(exc))
            # A traced reply's decode speed: timed by its pieces of text as they pass (TraceManager.note_chunk).
            chunk = (lambda c: MANAGER.note_chunk(rid, c)) if level is not None else None
            return await send(request, path, json.dumps(dict(data, scope=scope)).encode()), rid, done, chunk
        except BaseException:
            # Failed or cancelled before the server answered (a step above raised, the client left): nothing to save,
            # and the request must not stay active.
            if not ended:
                ended.append(False)
                if run is not None:
                    run.stop()
                MANAGER.release(rid)
                for f in files:
                    f.unlink(missing_ok=True)
            raise

    class HostedEdit:
        """The server for an edit (edit.answer): its completions are ``scoped`` ones, prompts of token ids as given."""
        name, model, tokenizer = host.name, served.name, served.tracer.tokenizer
        stop_in_reply = True          # the recorded reply ends with its stop token (END_)

        def __init__(self, request: Request):
            self.request = request

        async def complete(self, body: dict, level, spec, meta: dict, base):
            if body.get("stream") and host.stream_bytes:    # greedy: top_k 1, the bytes' candidates sorted are one
                body = dict(body, **host.stream_bytes, **({"top_k": 1} if body.get("temperature") == 0 else {}))
            return await scoped(self.request, "/v1/completions", body, level, spec, meta, base=base)

        async def budget(self) -> Optional[int]:
            """The server's own max_tokens (Host.max_completion_tokens)."""
            try:
                r = await client.get("/v1/models", timeout=5.0)
                return host.max_completion_tokens(r.json())
            except (httpx.HTTPError, ValueError, KeyError, IndexError, TypeError):
                return None

        async def kept_bytes(self, kept: list, rest) -> bytes:
            """The kept tokens' bytes: the server streams the rest's as bytes too, so a character split at the join
            is decoded whole."""
            return self.tokenizer.decode_bytes(kept)

    # A page of another site is refused first.
    return LocalOnly(TraceContextMiddleware(app, resolve_model=served_name, edits="edit_at" in host.caps))


# ---------------------------------------------------------------- launching and watching

def launch(cmd: list[str], cwd: Path, log_path: Path, env: Optional[dict] = None) -> subprocess.Popen:
    """The server, in a session of its own, its output appended to ``log_path`` (moved aside past config.LOG_LIMIT)
    after a line naming the command."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    out = open(config.rotated_log(log_path), "ab")
    out.write(f"\n==== {time.strftime('%Y-%m-%d %H:%M:%S')} {' '.join(cmd)}\n".encode())
    out.flush()
    return subprocess.Popen(cmd, cwd=cwd, stdout=out, stderr=subprocess.STDOUT, start_new_session=True, env=env)


def wait_ready(host: Host, url: str, proc: subprocess.Popen, timeout: float) -> None:
    """Until the server at ``url`` answers as metalscope's build (Host.ready: SystemExit when it answers unpatched)."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        if proc.poll() is not None:
            raise SystemExit(f"{host.server} exited with {proc.returncode} while loading (see its log)")
        try:
            if host.ready(url):
                return
        except httpx.HTTPError:
            pass
        time.sleep(1.0)
    raise SystemExit(f"{host.server} did not answer within {timeout:.0f}s")


def run(host: Host, served: Served, port: int, proc: subprocess.Popen, stopping: threading.Event,
        log_path: Path) -> Optional[int]:
    """The proxy on ``port`` until it is stopped, watching the host's server: the server's exit code when it exited
    meanwhile (a crash, killed: the proxy stops too, so nothing reports the model as served), else None. ``stopping``
    set: the caller stopped the server itself."""
    import uvicorn
    exited = []
    patch_uvicorn_shutdown()
    server = uvicorn.Server(uvicorn.Config(build_app(served), host="127.0.0.1", port=port, log_level="warning"))

    def watch():
        code = proc.wait()
        if not stopping.is_set() and not server.should_exit:
            exited.append(code)
            log.error("metalscope: %s exited with %s; stopping (see %s)", host.server, code, log_path)
            server.handle_exit(signal.SIGTERM, None)
    threading.Thread(target=watch, name=f"{host.server}-watch", daemon=True).start()
    try:
        server.run()
    except KeyboardInterrupt:
        # uvicorn raises the SIGTERM the watch's handle_exit gave it again once it has shut down (serve's handler:
        # KeyboardInterrupt): the server's exit, not a stop
        if not exited:
            raise
    return exited[0] if exited else None


# ---------------------------------------------------------------- serving

def serve(host: Host, gguf: Path, name: Optional[str], port: int, build_dir: Path, server_port: int,
          extra: list[str]) -> None:
    """``metalscope <engine> serve``: the host's server from the build in ``build_dir`` (Host.start) on
    ``server_port`` and this proxy on ``port``, in the foreground, until Ctrl-C or SIGTERM (`<engine> stop`) or until
    the server exits; one model at a time (backends.free_for: the other engines' models stopped or unloaded first,
    then the GPU lock held until the server answers)."""
    from .. import backends
    d = build_dir.expanduser().resolve()
    host.check_options(extra, gguf.expanduser())
    # Before the model loads (minutes): a taken port would otherwise be found only once it had.
    backends.require_free_ports({port: f"the {host.name} proxy (--port)",
                                 server_port: f"{host.server} (--{host.name}-port)"})
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    gguf = gguf.expanduser().resolve()
    upstream = f"http://127.0.0.1:{server_port}"
    served = make_served(host, gguf, name, upstream)
    # Request files an earlier serve left behind (it was killed, or the server wrote after the request's files went).
    sweep_runs(host.runs_dir(), stale_s=RUNS_STALE_S)
    ctx = backends.strip_ctx(extra, host.name)[1] or backends.DEFAULT_CTX
    log_path = host.home() / f"{host.server}.log"
    stopping = threading.Event()      # serve itself stops the server (Ctrl-C, `stop`, the proxy failed)
    proc: Optional[subprocess.Popen] = None

    def stop(*_):
        stopping.set()
        if proc is not None and proc.poll() is None:
            os.killpg(proc.pid, signal.SIGTERM)
            try:
                proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
    exited = None                     # the server's exit code, when it exited while the proxy served
    signal.signal(signal.SIGTERM, signal.default_int_handler)  # SIGTERM as Ctrl-C: the finally below runs
    lock = backends.free_for(host.name, served.name, log.info)  # the others' models freed; held until it answers
    try:
        backends.write_serving(host.name, served.name, ctx)
        proc = host.start(d, gguf, server_port, extra, log_path)
        # Its pid recorded: `stop` stops this server, never another one on the machine.
        backends.write_serving(host.name, served.name, ctx, server=proc.pid)
        log.info("metalscope: %s pid %d loading %s (log %s)", host.server, proc.pid, gguf.name, log_path)
        wait_ready(host, upstream, proc, host.load_timeout)
        backends.register(host.name, served.name, gguf, extra)    # loaded: these options work, `status` lists it
        lock.release()                # loaded: oMLX may load again (its own memory check now sees this model's)
        log.info("metalscope: serving %s on http://127.0.0.1:%d (%s on %d)", served.name, port, host.server, server_port)
        # The server gone (a crash, killed): the proxy stops too, so `metalscope <engine> MODEL` starts it again.
        exited = run(host, served, port, proc, stopping, log_path)
    finally:
        stop()
        lock.release(clean=proc is None or proc.poll() is not None)   # still running (killed, not reaped): memory not back
        backends.clear_serving(host.name)
    if exited is not None:
        raise SystemExit(f"{host.server} exited with {exited} while serving {served.name} (see {log_path})")
