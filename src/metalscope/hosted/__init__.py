"""metalscope for a model an engine serves in its own process, patched to record and steer (ds4, llama.cpp).

The engine's patch writes a request's capture file and reads its steering file (docs/capture-format.md); this package
reads those files into the same traces, live stream and measurements as the oMLX integration, for any engine that
writes them. What differs between engines is a ``Host`` (``ds4/host.py``, ``llama/host.py``) and its ``Build``
(``ds4/build.py``, ``llama/build.py``):

    frames.py   the capture file the engine writes, and the files it reads (steering, J-lens)
    vocab.py    a GGUF's metadata, vocabulary and output-head rows
    backend.py  the served model's tracer and J-lens; following a request's capture into TraceManager (live.py)
    proxy.py    the engine behind a proxy that also serves /scope (`<engine> serve`); launching it and watching it
    engine.py   measurements on the served model (engines.Engine)
    build.py    `<engine> install`: the engine at the commit its patch applies to, patched and built

Every file a request's scope names is in the host's ``scope_dir()``: its server opens no scope file outside it (a page
could post a scope to its port and name any path).
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path
from typing import Callable, Optional

from .. import config
from .build import Build

TOKENIZE = "/v1/scope/tokenize"    # the route a client tokenizes at on a token_prompts server (client.Client.tokenize)


class Host:
    """An engine behind metalscope's proxy: what the shared code asks of it. One instance per engine (``hosts()``)."""

    name: str = ""                    # the engine: status's engine, a trace's adapter, Engine.kind, learn's --engine
    server: str = ""                  # its server process, as messages name it
    info_route: str = ""              # the proxy's route naming the served model, its GGUF and the server's URL
    tokenize_route: str = ""          # the server's tokenize route: a POST to it passes while a GPU job runs
    caps: frozenset = frozenset()     # web.Backend caps beyond tracing and steering
    chat: dict = {}                   # the thinking controls of every model it serves (chat_format)
    efforts: tuple = ()               # the served model's chat template's reasoning efforts (read when it is ready)
    routing: dict = {}                # family -> the routing rule its router follows (routing.py names): meta.routing
    lookup: dict = {}                 # family -> its n-gram lookup (lookup.Kind)
    jlens: frozenset = frozenset()    # the families whose J-lens the server reads
    max_lens: int = 0                 # lens layers a request may name, each lens
    max_ids: int = 0                  # logit ids a request may name (LIDS)
    max_attn: int = 0                 # attention sources a layer a request may ask for (scope attn); 0: none recorded
    heads: bool = False               # with it, each head's weight on those sources (scope attn_heads)
    last_layer_read: bool = True      # the capture holds the last layer's output (its norms, RSUM)
    steer_from: int = 0               # the first layer whose output a steer can be added to
    stream_bytes: dict = {}           # fields a streamed completion asks for to carry its bytes (edit.token_bytes)
    short_sums: str = ""              # why the server may sum fewer than a prompt's rows at a layer (Engine.residuals)
    timed_jobs: bool = True           # a job's time left is shown: its phases' weights (SERVED_WEIGHTS) measured here
    # Building and launching it (cli.py's `<name>` commands; backends.py; proxy.serve)
    build: Build                      # its build (``<name>/build.py``'s BUILD): install, the server it runs, its pin
    serve_example: str = ""           # server options serve's help shows (after --)
    port: int = 0                     # its proxy's default port (url())
    server_port: int = 0              # its server's default port, behind the proxy
    families: dict = {}               # GGUF architecture -> family (the capture file's names; models.TESTED)
    covers: str = ""                  # those models, as a refusal names them
    ctx_options: tuple = ()           # its server's context-size options; the first is the one metalscope passes
    load_timeout: float = 600.0       # s its server may take to load a model
    said: Optional[re.Pattern] = None  # its server's own lines in its log (an option refused), shown first when it stops

    def url(self) -> str:
        """The proxy's default URL."""
        return f"http://127.0.0.1:{self.port}"

    def command(self, d: Path, gguf: Path, port: int, extra: list[str]) -> tuple[list[str], Optional[dict]]:
        """What starts its server from the build in ``d``, serving ``gguf`` on ``port`` with ``extra`` (the options
        passed on): the command, and its environment (None: this process's)."""
        raise NotImplementedError

    def start(self, d: Path, gguf: Path, port: int, extra: list[str], log_path: Path) -> subprocess.Popen:
        """Its server started (``command``) in ``d``, its output appended to ``log_path`` (proxy.launch)."""
        from .proxy import launch
        cmd, env = self.command(d, gguf, port, extra)
        return launch(cmd, d, log_path, env)

    def unservable(self, gguf: Path) -> Optional[str]:
        """Why its server cannot load ``gguf`` though the architecture is one it covers (not listed, refused); None."""
        return None

    def default_args(self, arch: str, gguf: Path) -> list[str]:
        """Server options a model needs when it was never served with its own."""
        return []

    def check_options(self, args: list[str], gguf: Optional[Path] = None) -> None:
        """SystemExit naming an option the server must not run with under metalscope (serving ``gguf``, when known), and
        why; checked before anything is stopped or loaded."""

    def clean(self, body: dict) -> Optional[str]:
        """A client's request body (its ``scope`` already removed: proxy.client_body) with what else the server must not
        take from a client removed, in place; why it is refused (400), or None."""
        return None

    def home(self) -> Path:
        """``~/.metalscope/<name>``: its logs, records and caches."""
        return config.home() / self.name

    def scope_dir(self) -> Path:
        """The one directory the server opens a request's scope files in: the proxy's request files (``runs/``), a
        measurement's (``engine/``) and the J-lens as the server reads it. Private (0700): traces hold the prompts and
        replies."""
        d = self.home() / "scope"
        d.mkdir(mode=0o700, parents=True, exist_ok=True)
        if d.stat().st_mode & 0o777 != 0o700:
            d.chmod(0o700)
        return d

    def runs_dir(self) -> Path:
        """The proxy's request files (capture, steering), in the scope directory."""
        d = self.scope_dir() / "runs"
        d.mkdir(parents=True, exist_ok=True)
        return d

    def shape(self, gguf: Path) -> dict:
        """What metalscope needs of a model's shape, from its GGUF: family, n_layer (traced layers), n_hc, n_embd, k,
        n_expert."""
        raise NotImplementedError

    def check_shape(self, gguf: Path, name: str) -> dict:
        """The GGUF's shape (``shape``); SystemExit when it is not the checkpoint's of ``name`` (models.check_shape):
        its vectors and lens would not fit."""
        from .. import models
        shape = self.shape(gguf)
        try:
            models.check_shape(name, models.shape_of(shape["n_layer"], shape["n_hc"], shape["n_embd"]))
        except models.ShapeMismatch as exc:
            raise SystemExit(str(exc)) from None
        return shape

    def tokenizer(self, gguf: Path):
        """The GGUF's vocabulary (decoding), cached under ``home()``."""
        from .vocab import tokenizer_for
        return tokenizer_for(gguf, self.home())

    def tokenize(self, post: Callable[[str, dict], dict], body: dict) -> list[int]:
        """``{"text", "specials"}`` or a chat body (``messages``, ``thinking``) as the server's tokenizer reads it,
        through ``post(path, body) -> JSON``."""
        raise NotImplementedError

    def ready(self, url: str) -> bool:
        """The server at ``url`` answers and is metalscope's build (SystemExit, saying what to do, when it answers
        unpatched: a steered reply would come back unsteered with a 200); False while it loads."""
        raise NotImplementedError

    def context_length(self, models: dict) -> Optional[int]:
        """The context window, from the server's GET /v1/models."""
        raise NotImplementedError

    def max_completion_tokens(self, models: dict) -> Optional[int]:
        """The server's own max_tokens, from its GET /v1/models."""
        raise NotImplementedError

    def unembed(self, gguf: Path, ids: list[int]):
        """The tokens' output-head rows [n, width] (float32) and the final norm's gain or None (ModelTracer.unembed's
        pair), for the word edit."""
        raise ValueError(f"the output head's rows are not read on {self.name}: no word edit there")

    def chat_format(self, family: str) -> dict:
        """A served model's entry in /scope/api/status ``chat``: the thinking controls, whether metalscope was run on
        its family on this engine (models.TESTED), the edit (``edit_at``), and its template's reasoning efforts when
        it takes any (``efforts``: a request's ``reasoning_effort`` is sent as one)."""
        from ..models import tested
        return dict(self.chat, tested=tested(self.name, family), edit="edit_at" in self.caps,
                    **({"efforts": list(self.efforts)} if self.efforts else {}))


def hosts() -> dict[str, Host]:
    """Every engine metalscope runs behind its proxy, by name (status lists them in this order)."""
    from ..ds4.host import HOST as ds4
    from ..llama.host import HOST as llama
    return {ds4.name: ds4, llama.name: llama}


def host(name: str) -> Host:
    try:
        return hosts()[name]
    except KeyError:
        raise ValueError(f"no engine {name!r} (metalscope's: {', '.join(hosts())})") from None
