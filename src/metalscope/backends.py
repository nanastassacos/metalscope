"""The backends as one thing to start, stop and list: oMLX (its app's server, which loads a model when a request names
it) and the hosted engines, ds4 and llama.cpp (each engine's server behind metalscope's proxy, `<engine> serve`, run in
the background; hosted/). One model fits at a time on a 128 GB Mac and no server knows of another's memory (oMLX
refuses a load, HTTP 507, while ds4 holds its model), so starting one backend's model frees the others' first.

A hosted engine's models are the GGUF files it has served (`<engine>/models.json`: each name's file and server
options, written by `<engine> serve`) and the servable ones in its GGUF folders (`METALSCOPE_<ENGINE>_GGUF`, its
build's `gguf/`). A model runs at its own maximum context unless told otherwise (`--ctx`): what the GGUF says (Qwen3.8
Flash Next 262,144, DeepSeek V4.1 1,048,576; ds4 plans 89.3 and 93.9 GiB for them). oMLX's models are what its
/v1/models lists, kept (`omlx/models.json`) for when oMLX is not running. `status()` is every backend, for
`metalscope status`."""

from __future__ import annotations

import contextlib
import fcntl
import http.client
import json
import os
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Callable, Optional

from . import client, config
from .models import tested
from .omlx import admin as omlx_admin

Log = Callable[[str], None]
CHAT_MODEL_SKIP = ("markitdown", "embed", "rerank", "whisper", "tts")   # oMLX entries that are not chat models
DEFAULT_CTX = 32768                                                   # a server's context when a GGUF names none
SERVE_EXTRA = ("fastapi", "uvicorn", "httpx", "tokenizers")           # what `<engine> serve` imports (its extra)
LOADING = "loading"                                                   # the GPU lock's holder while one loads: "ds4 loading NAME"


def hosted() -> tuple[str, ...]:
    """The engines behind metalscope's proxy (hosted.hosts()), in the order status lists them."""
    from .hosted import hosts
    return tuple(hosts())


def _host(engine: str):
    from .hosted import host
    return host(engine)


def _write_json(path: Path, value) -> None:
    # A unique temp file per write: `<engine> start` and the serve it spawns both write serving.json.
    config.atomic_write(path, json.dumps(value, indent=1))


def _alive(pid) -> bool:
    try:
        os.kill(int(pid), 0)
        return True
    except (OSError, ValueError, TypeError):
        return False


def _pgrep(*args: str) -> list[int]:
    try:
        out = subprocess.run(["pgrep", *args], capture_output=True, text=True).stdout
    except OSError:
        return []
    return [int(p) for p in out.split() if p.isdigit() and int(p) != os.getpid()]


def _command(pid) -> str:
    try:
        return subprocess.run(["ps", "-o", "command=", "-p", str(int(pid))], capture_output=True, text=True).stdout.strip()
    except (OSError, ValueError, TypeError):
        return ""


def is_serve(command: str, engine: str) -> bool:
    """An `<engine> serve` process's command line: Python (or the metalscope script) running metalscope's serve for
    ``engine``; not a shell, editor or monitor whose command line merely holds those words."""
    words = command.split()
    exe = Path(words[0]).name.lower() if words else ""          # a framework Python shows as .../MacOS/Python
    return bool(words) and (exe.startswith("python") or exe == "metalscope") \
        and f"{engine} serve" in command and "metalscope" in command


def _is_server(engine: str, pid) -> bool:
    words = _command(pid).split()
    return bool(words) and Path(words[0]).name == _host(engine).server


def _serving_path(engine: str) -> Path:
    """The record of what our serve of ``engine`` runs (record_serving)."""
    return _host(engine).home() / "serving.json"


def _servers(engine: str) -> list[int]:
    """metalscope's servers of ``engine``: the one our serve started (serving.json names it), while that pid still runs
    that server, and any run from metalscope's own build (serve starts it by that absolute path: one started by hand
    from it, or left running when serve was killed, has no pid recorded). Never another one on the machine (another
    build's)."""
    pid = config.read_json(_serving_path(engine), {}).get("server")
    ours = [pid] if _alive(pid) and _is_server(engine, pid) else []
    return ours + [p for p in servers_from(engine, _host(engine).build.build_dir()) if p not in ours]


def servers_from(engine: str, d: Path) -> list[int]:
    """The servers of ``engine`` running the build in ``d`` (started by its absolute path, as serve starts it)."""
    exe = str(_host(engine).build.exe(d.expanduser().resolve()))
    return [p for p in _pgrep("-x", _host(engine).server) if _command(p).split()[:1] == [exe]]


def other_servers(engine: str) -> list[int]:
    """Servers of ``engine`` metalscope did not start (or no longer knows of): `stop` leaves them alone and says so."""
    ours = set(_servers(engine))
    return [p for p in _pgrep("-x", _host(engine).server) if p not in ours]


def require_extra(engine: str) -> None:
    """SystemExit with the install line unless the engine's extra's packages are here (`<engine> serve` imports
    them): checked before anything is stopped or unloaded, so a plain install never frees oMLX's model only to fail at
    the import."""
    import importlib.util
    missing = [m for m in SERVE_EXTRA if importlib.util.find_spec(m) is None]
    if missing:
        raise SystemExit(f"{engine} needs metalscope's [{engine}] extra (missing {', '.join(missing)}): "
                         f'uv tool install --reinstall "metalscope[{engine}]"')


def port_taken(port: int) -> bool:
    """Something listens on 127.0.0.1:``port`` (a bind there fails, as the server's own would)."""
    import socket
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)    # as uvicorn: a closed connection's TIME_WAIT is no holder
        try:
            s.bind(("127.0.0.1", port))
        except OSError:
            return True
    return False


def port_holder(port: int) -> str:
    """What listens on ``port``, as "NAME (pid N)" (lsof), or "" when that cannot be found."""
    try:
        out = subprocess.run(["lsof", "-nP", f"-iTCP:{port}", "-sTCP:LISTEN", "-Fpc"], capture_output=True, text=True,
                             timeout=5).stdout
    except (OSError, subprocess.TimeoutExpired):
        return ""
    fields = {line[0]: line[1:] for line in out.splitlines() if line[:1] in ("p", "c")}
    return f"{fields['c']} (pid {fields['p']})" if "c" in fields and "p" in fields else ""


def require_free_ports(ports: dict) -> None:
    """SystemExit naming the first of ``ports`` ({port: what needs it}) that is taken, and what holds it: checked
    before a model loads (80-94 GB, minutes), not after."""
    for port, who in ports.items():
        if port_taken(port):
            holder = port_holder(port)
            raise SystemExit(f"port {port} is taken" + (f" by {holder}" if holder else "") + f"; {who} needs it")


@contextlib.contextmanager
def switching(log: Log = print, wait: bool = True):
    """One backend switch at a time, across processes (two terminals): deciding what runs, stopping the
    others, and starting the new one, so two models never load at once. A hosted engine's load is held by the GPU lock
    instead (`free_for`): its serve is in serving.json (and found by is_serve) from the moment it starts. Each step
    that stops or starts something checks `gpu_free` first. A job's start holds it too (``wait`` False: ValueError
    while a switch is under way), so no job starts between a switch's check and what it stops."""
    path = config.home() / "backends.lock"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a+") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            if not wait:
                raise ValueError("a backend switch is under way: try again in a moment") from None
            log("waiting for another backend switch to finish")
            fcntl.flock(f, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


def _loading(holder) -> bool:
    """The GPU lock held by a hosted engine's own load (free_for), from its serve that runs."""
    return any(holder.what.startswith(f"{e} {LOADING}") and holder.pid in _serve_pids(e) for e in hosted())


def gpu_free(act: str = "switch backends") -> None:
    """Whether the served model may be taken away now: refused (SystemExit with its message: "cannot ``act`` now")
    while any job runs (a calibration talks to the served model and holds no lock; a learn job between its GPU
    steps does the same) or a GPU job holds the GPU lock (gpulock.py): it measures the served model, or its own copy
    in the memory a switch would use. Checked inside ``switching``, right before a step that stops or starts
    something (a switch that changes nothing goes ahead). A hosted engine's own load (`free_for`) is no refusal: a
    switch stops it. A job's own window unloads and reloads through the admin API, never through here."""
    from . import gpulock
    from .learn import state
    job = state.running()
    if job:
        raise SystemExit(f"cannot {act} now: {state.running_text(job)}; wait for it or stop it: "
                         f"metalscope jobs cancel {job['job']}")
    holder = gpulock.held()
    if holder is not None and not _loading(holder):
        raise SystemExit(f"cannot {act} now: {holder.doing()}; try again when it is done")


def stop_others(engine: Optional[str], log: Log = print) -> None:
    """Every hosted engine but ``engine`` stopped (each waits for its server's memory): one model at a time."""
    for other in hosted():
        if other != engine:
            _stop(other, log)


def free_for(engine: str, name: str, log: Log = print):
    """Room for ``engine``'s model, the one path for `<engine> serve` (by hand or from `start`): refused while that
    engine runs another serve, the other hosted engines stopped, then the GPU lock taken and oMLX's models unloaded
    under it. Returned held: serve releases it once its server answers or has stopped, so meanwhile oMLX refuses a
    load (omlx/patches.py patch_engine_pool) that its own memory check might pass while the weights page in."""
    from . import gpulock
    others = [p for p in _serve_pids(engine) + _servers(engine) if p != os.getpid()]
    if others:
        raise SystemExit(f"{engine} already runs (pid {others[0]}): metalscope {engine} stop")
    gpu_free(f"serve {name}")                     # it unloads oMLX's model, which a job may be talking to
    stop_others(engine, log)
    try:
        lock = gpulock.GpuLock(gpulock.Holder(f"{engine} {LOADING} {name}")).acquire()
    except gpulock.LockBusy as exc:
        raise SystemExit(str(exc))
    try:
        free_omlx(log)
    except BaseException:
        lock.release()
        raise
    return lock


def memory_free() -> Optional[int]:
    """The system's free-memory percentage as macOS's memory_pressure reports it."""
    try:
        out = subprocess.run(["memory_pressure"], capture_output=True, text=True, timeout=10).stdout
        return int(out.rsplit("percentage:", 1)[1].strip().rstrip("%"))
    except (OSError, IndexError, ValueError, subprocess.TimeoutExpired):
        return None


# ---------------------------------------------------------------- a hosted engine's models

def gguf_info(path: Path, engine: str) -> Optional[dict]:
    """A GGUF's architecture, its family and its maximum context (its header only: a few ms however large the file);
    None when it is not a file ``engine``'s capture covers (Host.families)."""
    from .hosted.vocab import read_gguf_meta
    families = _host(engine).families
    try:
        meta = read_gguf_meta(path)
    except (OSError, ValueError, KeyError):
        return None
    arch = meta.get("general.architecture")
    if arch not in families or _host(engine).unservable(path):
        return None
    ctx = meta.get(f"{arch}.context_length") or meta.get(f"{arch}.max_position_embeddings")
    return dict(arch=arch, family=families[arch], ctx=int(ctx) if ctx else None)


def strip_ctx(args: list[str], engine: str) -> tuple[list[str], Optional[int]]:
    """The server options without the context size, and that size (the model's own is the default, not a remembered
    one): ``engine``'s options for it (Host.ctx_options), spaced or with =."""
    opts = _host(engine).ctx_options
    out, ctx, i = [], None, 0
    while i < len(args):
        a = args[i]
        if a in opts and i + 1 < len(args):
            ctx, i = int(args[i + 1]), i + 2
            continue
        if a.split("=", 1)[0] in opts and "=" in a:
            ctx = int(a.split("=", 1)[1])
        else:
            out.append(a)
        i += 1
    return out, ctx


def register(engine: str, name: str, gguf: Path, args: list[str]) -> None:
    """Remember a model of ``engine``: its name, file and server options, and that it was served last (serve calls
    this once its server answers, so options that fail to load are not kept, nor a model that never loaded; `status`
    lists it from now on)."""
    path = _host(engine).home() / "models.json"
    reg = config.read_json(path, {})
    entry = dict(gguf=str(Path(gguf).expanduser().resolve()), args=strip_ctx(args, engine)[0])
    if reg.get(name) != entry:
        reg[name] = entry
        _write_json(path, reg)
    _write_json(_host(engine).home() / "last.json", dict(name=name))


def gguf_dirs(engine: str) -> list[Path]:
    env = config.env(f"{engine.upper()}_GGUF") or ""
    return [Path(p).expanduser() for p in env.split(os.pathsep) if p] + [_host(engine).build.build_dir() / "gguf"]


def models(engine: str) -> list[dict]:
    """Every model of ``engine``: the remembered ones whose file is there, then the servable GGUFs in its GGUF folders
    not remembered yet (named as serve names them, the file name and -<engine>). Each: name, gguf, args, ctx, arch."""
    host = _host(engine)
    out, seen = [], set()
    for name, e in config.read_json(_host(engine).home() / "models.json", {}).items():
        gguf = Path(e.get("gguf", ""))
        info = gguf_info(gguf, engine) if gguf.is_file() else None
        if info:
            out.append(dict(name=name, gguf=str(gguf), args=list(e.get("args") or []), **info))
            seen.add(str(gguf))
    for d in gguf_dirs(engine):
        for gguf in sorted(d.glob("*.gguf")) if d.is_dir() else []:
            gguf = gguf.resolve()
            if str(gguf) in seen:
                continue
            info = gguf_info(gguf, engine)
            if info:
                out.append(dict(name=f"{gguf.stem}-{engine}", gguf=str(gguf), args=host.default_args(info["arch"], gguf),
                                **info))
                seen.add(str(gguf))
    return out


def model(engine: str, spec: str, name: Optional[str] = None) -> dict:
    """A model of ``engine`` by its name, or by a GGUF file's path (named `name`, else as serve names it)."""
    have = models(engine)
    hit = next((m for m in have if m["name"] == spec), None)
    if hit:
        return hit
    path = Path(spec).expanduser()
    if path.suffix == ".gguf" or path.is_file():
        if not path.is_file():
            raise SystemExit(f"{path}: no such file")
        path = path.resolve()
        info = gguf_info(path, engine)
        if not info:
            raise SystemExit(_host(engine).unservable(path) or
                             f"{path.name}: not a model metalscope's {engine} tracing covers ({_host(engine).covers})")
        known = next((m for m in have if m["gguf"] == str(path) and (name is None or m["name"] == name)), None)
        return known or dict(name=name or f"{path.stem}-{engine}", gguf=str(path),
                             args=_host(engine).default_args(info["arch"], path), **info)
    names = ", ".join(m["name"] for m in have) or "none yet (a GGUF file's path serves one)"
    raise SystemExit(f"no {engine} model {spec!r}; {engine}'s models: {names}")


# ---------------------------------------------------------------- a hosted engine's server

def write_serving(engine: str, name: str, ctx: Optional[int], pid: Optional[int] = None,
                  server: Optional[int] = None) -> None:
    """`<engine> serve` running: which process serves what (`stop` and `status` read it; gone when serve exits).
    Written by `start` as it spawns serve (pid: serve's) and again by serve itself, then with the server it started
    (server: its pid, the one `stop` stops)."""
    rec = dict(pid=pid or os.getpid(), name=name, ctx=ctx)
    if server is not None:
        rec["server"] = server
    _write_json(_serving_path(engine), rec)


def clear_serving(engine: str) -> None:
    path = _serving_path(engine)
    if config.read_json(path, {}).get("pid") == os.getpid():
        path.unlink(missing_ok=True)


def _serve_pids(engine: str) -> list[int]:
    """`<engine> serve` processes: the recorded one (while that pid still runs serve: a stale record's pid may be
    another process's by now), and any other running one (started by hand while another serve held the record)."""
    st = config.read_json(_serving_path(engine), {})
    pids = [st["pid"]] if _alive(st.get("pid")) and is_serve(_command(st["pid"]), engine) else []
    return pids + [p for p in _pgrep("-f", f"{engine} serve") if p not in pids and is_serve(_command(p), engine)]


def _proxy_models(url: str) -> Optional[list[dict]]:
    try:   # the standard library: a plain install (no serve extra) has no httpx
        with urllib.request.urlopen(f"{url}/v1/models", timeout=2.0) as r:
            return json.loads(r.read()).get("data", [])
    except (OSError, ValueError, http.client.HTTPException):   # URLError, HTTPError (not 200), timeouts; not HTTP
        return None


def serving(engine: str) -> Optional[dict]:
    """What ``engine`` serves now: name, ctx, ready (the proxy answers; it opens once the model is loaded); None when no
    `<engine> serve` runs."""
    pids = _serve_pids(engine)
    if not pids:
        return None
    st = config.read_json(_serving_path(engine), {})
    st = st if st.get("pid") in pids else {}
    data = _proxy_models(_host(engine).url())
    if data:
        m = data[0]
        return dict(pid=pids[0], name=m.get("id"), ctx=m.get("max_model_len"), ready=True)
    return dict(pid=pids[0], name=st.get("name"), ctx=st.get("ctx"), ready=False)


def stop(engine: str, log: Log = print, timeout: float = 90.0) -> bool:
    """Stop `<engine> serve` (it stops its server) and wait until the server has exited and its memory is free;
    False when nothing was running."""
    with switching(log):
        return _stop(engine, log, timeout)


def _signal(pids, sig) -> None:
    for pid in pids:
        with contextlib.suppress(OSError):
            os.kill(pid, sig)


def _stop(engine: str, log: Log = print, timeout: float = 90.0) -> bool:
    pids = _serve_pids(engine)
    servers = _servers(engine)                        # read now: serve removes its record as it exits

    def running() -> list[int]:
        return [p for p in servers if _alive(p) and _is_server(engine, p)]
    if not pids and not servers:
        _serving_path(engine).unlink(missing_ok=True)      # a stale record
        return False
    gpu_free()
    _signal(pids, signal.SIGINT)
    end = time.monotonic() + timeout
    while time.monotonic() < end and (any(_alive(p) for p in pids) or running()):
        if not any(_alive(p) for p in pids):          # serve gone (killed), its server left behind
            _signal(running(), signal.SIGTERM)
        time.sleep(0.5)
    left = running()
    _signal(left, signal.SIGKILL)
    end = time.monotonic() + 15                       # its memory is free once it has exited
    while left and running() and time.monotonic() < end:
        time.sleep(0.2)
    _serving_path(engine).unlink(missing_ok=True)
    log(f"{engine} stopped" + (f" ({_host(engine).server} killed)" if left else ""))
    return True


def _log_tail(engine: str, name: str, n: int = 6, said=None) -> str:
    """A log's last ``n`` lines. With ``said``: when the last line it matches is not among them (ds4-server prints
    its whole usage text after a bad option), that line first, then the last 3."""
    try:
        lines = (_host(engine).home() / name).read_text(errors="replace").splitlines()
    except OSError:
        return ""
    tail = lines[-n:]
    own = [x for x in lines if said and said.match(x)]
    if own and own[-1] not in tail:
        tail = [own[-1], *lines[-3:]]
    return "\n".join("  " + x for x in tail)


def _why_stopped(engine: str, since: Optional[float] = None) -> str:
    """The server's last lines (a failed load; its own error first, ``_log_tail``) when it ran since ``since``, then
    serve's own (a GGUF refused, oMLX not freed, a port taken): the reason last, where a caller keeps the last lines."""
    host = _host(engine)
    log_name = f"{host.server}.log"
    path = _host(engine).home() / log_name
    try:
        ran = since is None or path.stat().st_mtime >= since
    except OSError:
        ran = False
    return (f"{host.server} ({path}):\n{_log_tail(engine, log_name, said=host.said)}\n" if ran else "") + \
        f"`{engine} serve` ({_host(engine).home() / 'serve.log'}):\n{_log_tail(engine, 'serve.log')}"


def start(engine: str, spec: Optional[str] = None, name: Optional[str] = None, ctx: Optional[int] = None,
          args: Optional[list[str]] = None, wait: bool = True, log: Log = print) -> dict:
    """Serve a model of ``engine`` in the background: a different model of it and the other hosted engines stopped,
    then `<engine> serve` started (it unloads oMLX's models first: free_for) at the model's own maximum context (or
    `ctx`); with `wait`, until it answers, else until it loads. No `spec`: the model it serves or last served, else
    its only one. Refused before anything is stopped or unloaded when the engine's extra is missing, an option is
    refused (Host.check_options) or the GGUF is not its checkpoint's shape (Host.check_shape), and before the other
    engines are stopped when the proxy's or the server's port is taken. Serving it already, the other hosted engines
    are stopped all the same (a record left by one whose pid was reused is removed: `status` reads it)."""
    host = _host(engine)
    require_extra(engine)
    if spec is None:
        cur = serving(engine)
        last = config.read_json(_host(engine).home() / "last.json", {}).get("name")
        have = models(engine)
        spec = (cur or {}).get("name") or last or (have[0]["name"] if len(have) == 1 else None)
        if spec is None:
            raise SystemExit("which model? " + (", ".join(m["name"] for m in have) or
                                                f"none yet: metalscope {engine} PATH.gguf serves one"))
    try:
        m = model(engine, spec, name)
    except SystemExit:
        # A model on its first load is remembered only once it has loaded (register): the one loading is that name.
        cur = serving(engine)
        if not (cur and cur["name"] == spec and args is None and ctx in (None, cur["ctx"])):
            raise
        m = dict(name=spec, args=[], ctx=cur["ctx"])
    changed = False                               # other server options than the model runs with: a restart
    if args is not None:
        new, given = strip_ctx(args, engine)
        changed, m["args"] = new != m["args"], new
        ctx = ctx or given
    host.check_options(m["args"], Path(m["gguf"]) if m.get("gguf") else None)
    asked = ctx                                   # a context asked for; else whatever the model runs at is right
    ctx = ctx or m["ctx"] or DEFAULT_CTX          # the model's maximum
    with switching(log):
        cur = serving(engine)
        same = cur and cur["name"] == m["name"] and not changed and (asked is None or cur["ctx"] in (None, asked))
        if not same and "gguf" not in m:
            raise SystemExit(f"{engine} stopped while loading {m['name']} for the first time: give its GGUF path")
        if same:
            stop_others(engine, log)
        else:
            host.build.refuse_stale()             # before anything is stopped: serve would only exit while loading
            host.check_shape(Path(m["gguf"]), m["name"])
            gpu_free()
            _stop(engine, log)                    # its ports are ours until it has stopped (a killed serve's server too)
            require_free_ports({host.port: f"metalscope's {engine} proxy",
                                host.server_port: host.server})
            stop_others(engine, log)
            cmd = [sys.executable, "-m", "metalscope.cli", engine, "serve", m["gguf"], "--name", m["name"],
                   "--", *m["args"], host.ctx_options[0], str(ctx)]
            _host(engine).home().mkdir(parents=True, exist_ok=True)
            with open(config.rotated_log(_host(engine).home() / "serve.log"), "ab") as out:
                out.write(f"\n==== {time.strftime('%Y-%m-%d %H:%M:%S')} {' '.join(cmd)}\n".encode())
                out.flush()
                proc = subprocess.Popen(cmd, stdout=out, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                        start_new_session=True)
            write_serving(engine, m["name"], ctx, pid=proc.pid)
            log(f"{engine} loading {m['name']} at {ctx:,} context (log {_host(engine).home() / (host.server + '.log')})")
    try:
        if same:
            log(f"{engine} already serves {m['name']}" + ("" if cur["ready"] else " (loading)"))
            if wait and not cur["ready"]:
                _wait(engine, m["name"], None, log)
            return dict(m, ctx=cur["ctx"] or ctx)
        _wait(engine, m["name"], proc, log, loading=not wait)
        return dict(m, ctx=ctx)
    except KeyboardInterrupt:           # serve runs in its own session: only the wait stops
        log(f"{engine} goes on loading {m['name']} in the background (metalscope {engine} stop stops it)")
        raise


def _wait(engine: str, name: str, proc: Optional[subprocess.Popen], log: Log, timeout: Optional[float] = None,
          loading: bool = False) -> None:
    """Until ``engine`` answers; with ``loading``, until its server is loading (oMLX freed: serve records its pid
    then)."""
    host = _host(engine)
    timeout = host.load_timeout if timeout is None else timeout
    t0, since = time.monotonic(), (time.time() if proc is not None else None)
    said = t0
    while time.monotonic() - t0 < timeout:
        if loading and config.read_json(_serving_path(engine), {}).get("server"):
            return
        data = _proxy_models(host.url())
        if data and data[0].get("id") == name:
            log(f"{engine} serves {name} on {host.url()} ({time.monotonic() - t0:.0f} s)")
            return
        if (proc is not None and proc.poll() is not None) or (proc is None and not _serve_pids(engine)):
            raise SystemExit(f"{engine} stopped while loading {name}; the logs end:\n{_why_stopped(engine, since)}")
        if time.monotonic() - said >= 20:
            log(f"  loading {name}… {time.monotonic() - t0:.0f} s")
            said = time.monotonic()
        time.sleep(1.0)
    raise SystemExit(f"{engine} did not answer within {timeout:.0f} s; the logs end:\n{_why_stopped(engine, since)}")


# ---------------------------------------------------------------- oMLX

def _admin():
    return omlx_admin.Admin()


def _omlx_cache() -> Path:
    """oMLX's chat models as last listed (omlx_models), for when it is not running."""
    return config.home() / "omlx" / "models.json"


def free_omlx(log: Log = print) -> None:
    """Unload oMLX's loaded models (above a gigabyte: a document converter can stay) so another server's model fits."""
    a = _admin()
    if not a.listening():
        return
    try:
        if any(m.get("is_loading") for m in a.admin_models()):     # oMLX refuses to unload a model mid-load
            log("waiting for oMLX's load to finish before unloading it")
            if not omlx_admin.wait_no_loading(a, log=log):
                raise SystemExit("oMLX is still loading a model; try again once it has loaded")
        loaded = [m["id"] for m in a.admin_models()
                  if (m.get("loaded") or m.get("is_loading")) and (m.get("estimated_size") or 0) > 1 << 30]
        for mid in loaded:
            omlx_admin.unload(a, mid, log=log)
    except omlx_admin.ServerError as exc:
        raise SystemExit(f"could not free oMLX's memory ({exc}); unload its model first (metalscope omlx unload ID)")


def omlx_start(model: Optional[str] = None, log: Log = print) -> None:
    """Start oMLX's server if it is not running; with a model, the hosted engines stopped first (their memory) and the
    model loaded."""
    with switching(log):
        try:
            _omlx_start(model, log)
        except omlx_admin.ServerError as exc:
            raise SystemExit(f"oMLX: {exc}")


def _omlx_start(model: Optional[str], log: Log) -> None:
    # oMLX is started (no model loads) and asked for ``model`` before a hosted engine is stopped: a name it does not
    # have never frees that engine's model. The list from when it last ran (chat models only, maybe old) only says why it starts.
    a = _admin()
    up = a.answering()
    if model and not up:
        last = [m["name"] for m in config.read_json(_omlx_cache(), [])]
        if last and model not in last:
            log(f"{model} was not among oMLX's models when it last ran; starting oMLX to look")
    if not up:
        if not omlx_admin.OMLX_CLI.exists():
            raise SystemExit(f"{omlx_admin.OMLX_CLI} not found: open oMLX.app once")
        gpu_free()
        log("starting oMLX")
        omlx_admin.cli_start(omlx_admin.OMLX_CLI, "--timeout", "120")
        if not a.wait(up=True, timeout=120):
            raise SystemExit(f"oMLX did not answer at {a.base_url}")
        log(f"oMLX answering at {a.base_url}")
    else:
        log(f"oMLX running at {a.base_url}")
    if model:
        try:
            state = {m["id"]: m for m in a.admin_models()}
        except omlx_admin.ServerError as exc:
            raise SystemExit(str(exc))
        if model not in state:
            raise SystemExit(f"oMLX has no model {model!r} (its models: {', '.join(state)})")
        stop_others(None, log)
        if state[model].get("loaded"):
            log(f"{model} already loaded")
        else:
            gpu_free()
            omlx_admin.load(a, model, log=log)


OMLX_STOP_GRACE = 10.0     # seconds `omlx stop` is given before the port's process is sent SIGTERM


def omlx_stop(log: Log = print) -> bool:
    """Stop oMLX's server (the app's `omlx stop`); False when it was not running. As ``stop``: one at a time with a
    switch, refused under a GPU job. With oMLX's menu-bar app not running, `omlx stop` says "stopped" and leaves the
    server up (0.8.4, 0.8.5): the local port's process is then sent SIGTERM."""
    with switching(log):
        a = _admin()
        if not a.listening():
            return False
        gpu_free("stop oMLX")
        subprocess.run([str(omlx_admin.OMLX_CLI), "stop", "--timeout", "60"], capture_output=True, timeout=90)
        pid = None if a.wait(up=False, timeout=OMLX_STOP_GRACE) else omlx_admin.server_pid(a.base_url)
        if pid and "omlx" in Path(_command(pid).split(" ")[0]).name.lower():   # never another server on the port
            log(f"`omlx stop` left it running; sending SIGTERM to pid {pid}")
            _signal([int(pid)], signal.SIGTERM)
        if not a.wait(up=False, timeout=60):
            raise SystemExit(f"oMLX still answering at {a.base_url}")
    log("oMLX stopped")
    return True


def omlx_models() -> dict:
    """oMLX's chat models (name, ctx, loaded, thinking controls; tested: metalscope was run on its family, as
    metalscope's status says, else (oMLX running without our hook, or chat_formats returning {}) by the admin API's
    config_model_type; edit: oMLX takes top's one-token edit for it, as the status says; family: that
    config_model_type; each left out where not known) as it lists them now, or as last seen when it is not running
    (up False)."""
    cache = _omlx_cache()
    a = _admin()
    up = a.listening()
    try:
        data = a.v1_models(timeout=3) if up else None
    except omlx_admin.ServerError:
        data = None
    if data is None:
        return dict(up=up, url=a.base_url, models=config.read_json(cache, []), tracing=None)
    try:
        admin = {m["id"]: m for m in a.admin_models()}
    except omlx_admin.ServerError:
        admin = {}
    trace = a.trace_status() or {}
    chat = trace.get("chat") or {}

    def flags(mid: str) -> dict:
        c = chat.get(mid) or {}
        out = {k: c[k] for k in ("tested", "edit") if k in c}
        family = admin.get(mid, {}).get("config_model_type")
        if family:
            out["family"] = family
        if "tested" not in out and mid in admin:
            out["tested"] = tested("omlx", family)
        return out
    models = [dict(name=m["id"], ctx=m.get("max_model_len"), loaded=bool(admin.get(m["id"], {}).get("loaded")),
                   reasoning=bool((chat.get(m["id"]) or {}).get("reasoning")),
                   thinking_format=(chat.get(m["id"]) or {}).get("thinking_format"),
                   **{k: v for k, v in (chat.get(m["id"]) or {}).items() if k == "efforts"}, **flags(m["id"]))
              for m in data if not any(s in m["id"].lower() for s in CHAT_MODEL_SKIP)]
    _write_json(cache, [dict(x, loaded=False) for x in models])
    return dict(up=True, url=a.base_url, models=models, tracing=trace.get("mode"))


def require_served(name: str) -> None:
    """ValueError (client.not_served) unless a backend can answer for ``name`` now: oMLX running and listing it (it
    loads a model it lists when a request names it), or a hosted engine's proxy serving it. ``concept learn`` and
    ``calibrate`` check this first; otherwise they would fall back to oMLX and fail later with a less clear error."""
    want = config.short_name(name)
    omlx = omlx_models()
    if omlx["up"] and want in (config.short_name(m["name"]) for m in omlx["models"]):
        return
    for engine in hosted():
        cur = serving(engine)
        if cur and cur.get("name") and config.short_name(cur["name"]) == want:
            return
    raise ValueError(client.not_served(name))


def model_lines(engines: Optional[tuple] = None) -> list[str]:
    """A table of the models each backend has, nothing loaded (doctor, the end of an install), a heading then a row
    per model: tested here or not (models.TESTED), its J-lens (yes, off, no), whether a trace holds its experts and
    its engram, the concepts learned for it, the word edit (its server takes it and its J-lens is on), whether a trace holds
    its attention (`?`: not known: an oMLX family outside models.OMLX_READINGS, or an older oMLX that said nothing).
    oMLX's models as it lists them, or as last seen. ``engines``: omlx and hosted names (default every one).
    Information only: whatever goes wrong is one line, never an error."""
    try:
        from . import jlens, models as checkpoints

        def reads(engine: str, family) -> dict:
            if engine == "omlx":
                got = checkpoints.OMLX_READINGS.get(family)
                return {k: None if got is None else k in got for k in ("experts", "engram", "attention")}
            h = _host(engine)
            return dict(experts=family in h.routing, engram=family in h.lookup, attention=bool(h.max_attn))
        engines = ("omlx", *hosted()) if engines is None else engines
        have = [("oMLX", dict(m, **reads("omlx", m.get("family")))) for m in omlx_models()["models"]] if "omlx" in engines else []
        for engine in (e for e in hosted() if e in engines):
            have += [(engine, dict(name=m["name"], **_host(engine).chat_format(m["family"]), **reads(engine, m["family"])))
                     for m in models(engine)]
        word = lambda v: "?" if v is None else "yes" if v else "no"
        rows = [("backend", "model", "tested", "J-lens", "experts", "engram", "concepts", "word edit",
                 "attention")] if have else []
        for engine, m in have:
            lens = "yes" if jlens.find_for(m["name"]) else "off" if jlens.pick_jlens(m["name"]) else "no"
            rows.append((engine, m["name"], word(m.get("tested")), lens, word(m["experts"]), word(m["engram"]),
                         str(len(checkpoints.profile_paths(m["name"]))), word(m.get("edit")) if lens == "yes" else "no", word(m["attention"])))
        wide = [max(len(r[i]) for r in rows) for i in range(len(rows[0]))] if rows else []
        return ["  ".join(c.ljust(w) for c, w in zip(r, wide)).rstrip() for r in rows]
    except Exception as exc:
        return [f"the models could not be listed: {type(exc).__name__}: {exc}"]


def hosted_status(engine: str) -> dict:
    """One hosted engine for status: running or not, its models (with the context each runs at), what is loaded."""
    host = _host(engine)
    cur = serving(engine)
    return dict(up=cur is not None, ready=bool(cur and cur["ready"]), url=host.url(),
                serving=cur["name"] if cur else None,
                orphaned=[] if cur else _servers(engine),        # its serve gone (killed), the model still in memory
                models=[dict(name=m["name"], ctx=(cur["ctx"] if cur and cur["name"] == m["name"] and cur["ctx"] else m["ctx"]),
                             gguf=m["gguf"], args=m["args"], loaded=bool(cur and cur["name"] == m["name"]),
                             **host.chat_format(m["family"]))
                        for m in models(engine)])


def status() -> dict:
    """Every backend: running or not, each one's models (with the context each runs at) and what is loaded; memory."""
    return dict(omlx=omlx_models(), **{e: hosted_status(e) for e in hosted()}, memory_free=memory_free(),
                mode=config.load_settings()["mode"])
