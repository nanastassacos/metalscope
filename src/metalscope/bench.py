"""``metalscope bench``: how fast the model one backend serves now is, traced and not.

Chat requests as a client sends them (streamed, under the client ``bench``, each saying whether to trace it: the header
overrides the global mode, which bench leaves alone), one prompt at temperature 0 capped at ``max_tokens``: the
writing speed untraced, then traced with the lenses off and at each lens size (small, medium, large: how many layers
the lenses read), then watched at the default size (the live feed held open as ``metalscope top`` holds it on its
board, then on its attention screen: ``WATCH``, read while the replies are timed; ``top``: every row so
instead); on oMLX and ds4, at the default size, settings ``attn_heads`` off, on (``HEADS``: and "prompt", the prompt
rows too, when asked: oMLX), off again, each also timed reading fresh prompts of each ``contexts`` length (a nonce
first: nothing from the prompt cache), with each trace's size and save time; top's one-token edit, timed to its new
token and to its end (``edit_at``); the engram inspection of a short reply after conversations of several lengths
(``lookup``); and, on oMLX, the server's memory while a fresh prompt of each length is read and answered, untraced and
traced (``memory``; ``only_memory``: these alone). Writing speed is the gaps between streamed tokens over the time from
the first piece of text to the last, so reading the prompt is left out. The Mac slows itself under sustained load, so
each measurement starts after a rest (``rest``), tracing off is measured again after watched and heads off again after heads on. Best effort: it refuses a
server tracing a request when it starts, but other requests meanwhile skew the numbers. ``attn_heads`` is off outside
its rows. It puts back the lens size and ``attn_heads``, also on an error, ctrl+c or SIGTERM. ``plan`` says what a run
would do, sending nothing.
"""

from __future__ import annotations

import contextlib
import json
import platform
import random
import signal
import socket
import statistics
import threading
import time
import urllib.parse
import uuid
from pathlib import Path
from typing import Optional

from . import client, config, livecheck, proc, store
from .learn.state import on_sigterm

CLIENT = "bench"
PROMPT = ("Write a long, detailed story about a lighthouse keeper who finds a message in a bottle. Describe the "
          "island, the weather, the keeper's routine and every person in the story. At least 1500 words.")
MAX_TOKENS = 300
REPEATS = 3
REST = 60                   # seconds idle before each measurement: the Mac slows itself under sustained load
CONTEXTS = (1000, 4000, 16000)
SHORT_REPLY = 32            # the reply the engram inspection reads after each conversation
MEM_REPLY = 128             # the reply written while memory is sampled
MEM_EVERY = 0.25            # seconds between memory samples
BAR = 16                    # the writing speed's bars at the fastest: a row stays under 80 columns
TEXT = ("content", "reasoning_content", "reasoning")
BOARD = "experts=true&lens=true&writes=true"
WATCH = {"board": BOARD, "attention screen": BOARD + "&attn=true"}     # top's asks of the live feed (state.ts liveUrl)
TOP = {name.split()[0]: name for name in WATCH}     # --top: board, attention
ASK_AGAIN = "ask again"     # oMLX's 409 when it gave back expert slots during the reading (omlx/patches.py): once more
# --heads: the settings attn_heads the heads rows try, between heads off and heads off again (oMLX and ds4; "prompt"
# oMLX's: ds4 records no prompt row's attention but the last, so its "prompt" is "on").
HEADS = {"off": (), "on": (True,), "prompt": (True, "prompt")}
HEAD_NAMES = {False: "heads off", True: "heads on", "prompt": "heads on, prompt too"}
DECODE_GUESS, PREFILL_GUESS = 60, 1500      # plan: tokens a second assumed (decode: when no saved trace says)
NOUNS = ("river stone lamp window garden letter harbor bridge candle market valley engine orchard tower ladder "
         "ribbon kettle compass meadow forest island anchor lantern violin pebble harvest canyon").split()
VERBS = "carried painted followed counted repaired measured noticed watched gathered folded opened traded".split()
ADJS = "quiet old narrow bright heavy distant careful yellow broken patient silver early wooden".split()


def chat(server: client.Client, model: str, messages: list, max_tokens: int, traced: bool,
         headers: Optional[dict] = None) -> dict:
    """One streamed chat completion: when its pieces of text came (seconds after sending), its token counts."""
    body = dict(model=model, messages=messages, max_tokens=max_tokens, temperature=0.0, stream=True,
                stream_options=dict(include_usage=True))
    # A blank steer header: no standing steer (web.py POST /api/steer) applies to the timed replies.
    hdr = {config.HEADER: "on" if traced else "off", config.CLIENT_HEADER: CLIENT, config.STEER_HEADER: "",
           **(headers or {})}
    times, usage, finish, t = [], {}, None, 0.0
    for t, ev in server.stream("/v1/chat/completions", body, timeout=3600, headers=hdr):
        if ev.get("error"):
            err = ev["error"]
            err = err.get("message", err) if isinstance(err, dict) else err
            raise client.ServerError(f"the reply failed: {err}", None, str(err))
        usage = ev.get("usage") or usage
        for c in ev.get("choices") or []:
            if any(v for k, v in (c.get("delta") or {}).items() if k in TEXT):
                times.append(round(t, 4))
            finish = c.get("finish_reason") or finish
    return dict(seconds=round(t, 4), first_s=times[0] if times else None, last_s=times[-1] if times else None,
                pieces=len(times), tokens=usage.get("completion_tokens"), prompt_tokens=usage.get("prompt_tokens"),
                finish=finish)


@contextlib.contextmanager
def watching(server: client.Client, asks: str):
    """The live feed of every client held open as ``top`` holds it (``asks``: WATCH's) and read in a thread as it
    comes; yields a dict whose ``events`` counts the events sent. Closed at once on leaving: the server drops it."""
    r = server._open("GET", f"/scope/api/live?{asks}", None, 600, None)
    got, connected = dict(events=0), threading.Event()

    def read() -> None:
        try:
            for raw in r:
                connected.set()
                got["events"] += raw.startswith(b"data:")
        except client.BROKEN:
            pass
        connected.set()
    reader = threading.Thread(target=read, daemon=True)
    reader.start()
    connected.wait(10)        # the server subscribes it before its first line
    try:
        yield got
    finally:
        with contextlib.suppress(AttributeError, OSError):
            r.fp.raw._sock.shutdown(socket.SHUT_RDWR)      # wakes the reader
        reader.join(5)
        r.close()


def tps(run: dict) -> Optional[float]:
    """A timed run's writing speed (store.tps over its streamed pieces: store.streamed_gaps)."""
    n = store.streamed_gaps(run.get("tokens") or run.get("pieces") or 0, run.get("finish") == "length")
    return store.tps(n, run.get("first_s") or 0, run.get("last_s") or 0)


def median(xs: list, digits: int = 1) -> Optional[float]:
    xs = [x for x in xs if x is not None]
    return round(statistics.median(xs), digits) if xs else None


def filler(n_chars: int, seed: int = 0) -> str:
    """Deterministic notes to fill a conversation, ``n_chars`` long or a sentence more."""
    rng, out, size, i = random.Random(seed), [], 0, 0
    while size < n_chars:
        i += 1
        s = (f"Note {i}: the {rng.choice(ADJS)} {rng.choice(NOUNS)} {rng.choice(VERBS)} the {rng.choice(ADJS)} "
             f"{rng.choice(NOUNS)} near the {rng.choice(NOUNS)}, and the {rng.choice(NOUNS)} was {rng.choice(ADJS)}.")
        out.append(s)
        size += len(s) + 1
    return " ".join(out)


def conversation(n_chars: int, turn: int = 2000, nonce: str = "") -> list[dict]:
    """A conversation of ``n_chars`` of notes in turns of ``turn``, then a question with a short answer; ``nonce``
    first: no prefix of it in the prompt cache."""
    text, msgs = filler(n_chars), []
    for i in range(0, len(text), turn):
        msgs += [dict(role="user", content="More notes:\n" + text[i:i + turn]), dict(role="assistant", content="Noted.")]
    if nonce and msgs:
        msgs[0]["content"] = f"Session {nonce}. " + msgs[0]["content"]
    return msgs + [dict(role="user", content="Which object did the last note mention first? Answer in a few words.")]


def chars_a_token(server: client.Client) -> float:
    """The filler's characters a token where the server tokenizes (``token_prompts``), else 4."""
    if "token_prompts" not in server.caps():
        return 4.0
    sample = filler(4000, seed=1)
    return len(sample) / max(1, len(server.tokenize(sample)))


def saved_in(entry: dict, meta: dict) -> Optional[float]:
    """Seconds the server's writer took to save a trace: from taking it (meta ``finished``) to its meta.json, the
    save's last file, written."""
    try:
        return round((Path(entry["path"]) / "meta.json").stat().st_mtime - meta["finished"], 3)
    except (KeyError, TypeError, OSError):
        return None


HEADS_KEPT = {False: "none", True: "reply rows", "prompt": "prompt rows"}


def heads_engine(engine: Optional[str]) -> bool:
    """The engine records each head's weight (settings attn_heads): oMLX, and a hosted engine whose Host says so."""
    from .hosted import hosts
    return engine == "omlx" or (engine in hosts() and hosts()[engine].heads)


def heads_kept(r: dict, heads=True) -> str:
    """Where a traced reply's heads' block starts (meta attn_hw_from, prompt_len, read_from): "none"; "reply rows"
    (from the prompt's last row: attn_heads true); "prompt rows" (inside the prompt read: "prompt", from its first
    row read or, where only its last rows are scored or the cap leaves the reply room, later); "row N" else. A prompt
    the cache served up to its last row starts the block there under either setting: the one asked (``heads``)."""
    hf, pl, rf = r.get("heads_from"), r.get("prompt_len"), r.get("read_from")
    if hf is None:
        return "none"
    if pl is None or hf >= pl - 1:
        return "prompt rows" if heads == "prompt" and hf == rf else "reply rows"
    return "prompt rows" if rf is None or hf >= rf else f"row {hf}"


def bookkeeping(server: client.Client) -> Optional[tuple]:
    """The server's traced steps so far and its own seconds on them (status ``traced_steps``, ``bookkeeping_s``: the
    capture's graphs, their submission, the filing); None from a server without them."""
    st = server.status(fresh=True) or {}
    return (st["traced_steps"], st["bookkeeping_s"]) if "bookkeeping_s" in st and "traced_steps" in st else None


def set_heads(v) -> None:
    """Settings ``attn_heads`` set to ``v`` (None: unset): the server reads it at its next traced request with none
    in flight."""
    if v is None:
        config.save_settings("attn_heads")
    else:
        config.save_settings(attn_heads=v)


def put_back_heads(was, log) -> dict:
    """Settings ``attn_heads`` put back to ``was`` (None: unset), tried once more if ctrl+c cuts it short."""
    why = None
    for _ in range(2):
        try:
            set_heads(was)
            return dict(attn_heads=was)
        except KeyboardInterrupt:
            why = "interrupted"
        except (OSError, ValueError) as exc:
            why = str(exc)
            break
    shown = "unset" if was is None else json.dumps(was)
    log("  " + config.mark("warn", f"could not put attn_heads back to {shown} ({why}): set it in {config.settings_path()}"))
    return dict(attn_heads=f"not put back to {shown} ({why})")


def order(steps: list, heads: str = "on", only_heads: bool = False, rounds: int = 1,
          top: Optional[str] = None) -> list[dict]:
    """The writing-speed measurements in order, each with the lens step it is read at (``set``; ``steps``: the
    server's sizes): untraced, traced with the lenses off and at each size, watched at the default size, then at the
    default size attn_heads off, each of ``heads``' (HEADS), off again (``rounds`` times: off, on, off, on, ..., off,
    each row numbered); untraced again. ``only_heads``: the heads'. ``top``: every row is watched, so no watched rows."""
    d = steps[config.LENS_STEP_DEFAULT] if len(steps) > config.LENS_STEP_DEFAULT else dict(name="off", n=0)
    at = lambda **kw: dict(traced=True, step=d.get("name"), layers=d.get("n"), set=config.LENS_STEP_DEFAULT, **kw)
    out = [] if only_heads else (
        [dict(traced=False, step=None), dict(traced=True, step="off", layers=0, set=config.LENS_OFF)]
        + [dict(traced=True, step=s.get("name"), layers=s.get("n"), layer_ids=s.get("layers"), set=k)
           for k, s in enumerate(steps)]
        + [at(watched=w) for w in WATCH if not top])
    if HEADS[heads] and rounds == 1:
        out += [at(heads=False), *(at(heads=h) for h in HEADS[heads]), at(heads=False, again=True)]
    elif HEADS[heads]:
        for k in range(1, rounds + 1):
            out += [at(heads=False, round=k), *(at(heads=h, round=k) for h in HEADS[heads])]
        out.append(at(heads=False, round=rounds + 1))
    return out if only_heads else out + [dict(traced=False, step=None, again=True)]


def label(r: dict) -> str:
    """A writing-speed row's name in the log, the table and the plan."""
    at = f" ({r['step']})"
    if "heads" in r:
        return HEAD_NAMES[r["heads"]] + (", again" if r.get("again") else "") + (f" #{r['round']}" if r.get("round") else "") + at
    if not r["traced"]:
        return "tracing off, again" if r.get("again") else "tracing off"
    if r.get("watched"):
        return f"watched, {r['watched']}{at}"
    if r["step"] == "off":
        return "tracing on, lenses off"
    return f"tracing on, {r['layers']} layers read{at}" if r.get("layers") is not None else f"tracing on, {r['step']}"


def attached(n: int) -> str:
    """The line saying ``n`` front ends followed the live feed before the run (status ``watchers``)."""
    return f"  {n} front end{'s' * (n != 1)} attached: every traced row watched"


def machine() -> str:
    def sysctl(key: str) -> str:
        return (proc.run_out(["sysctl", "-n", key], timeout=proc.TOOL_TIMEOUT) or "").strip()
    mem = sysctl("hw.memsize")
    return ", ".join(x for x in (sysctl("machdep.cpu.brand_string") or platform.machine(),
                                 f"{int(mem) // 2**30} GB" if mem.isdigit() else "",
                                 f"macOS {platform.mac_ver()[0]}" if platform.mac_ver()[0] else "") if x)


def pick(backend: Optional[str], model: Optional[str] = None) -> tuple[client.Client, str]:
    """The server to measure and the model on it (``model``, else the first it serves)."""
    found = [c for c in client.serving() if backend in (None, (c.status() or {}).get("engine"))]
    if model:
        found = [c for c in found if config.short_name(model) in map(config.short_name, c.served())]
    if not found:
        raise SystemExit(f"no {backend or 'backend'} serves {model or 'a model'}: start one first (metalscope status)")
    if len(found) > 1:
        from .hosted import hosts
        raise SystemExit(f"more than one backend serves a model: pick one with --backend {', '.join(['omlx', *hosts()])}")
    return found[0], config.short_name(model or found[0].served()[0])


def run(server: client.Client, res: dict, repeats: int = REPEATS, contexts=CONTEXTS, max_tokens: int = MAX_TOKENS,
        log=print, model: Optional[str] = None, rest: float = REST, heads: str = "on", only_heads: bool = False,
        rounds: int = 1, prompts: bool = True, top: Optional[str] = None, only_memory: bool = False) -> dict:
    """The measurements into ``res`` (kept as far as they got on an error), each after ``rest`` seconds idle; the
    lens step and settings ``attn_heads`` put back. ``heads``: a HEADS key; ``only_heads``: the heads rows alone;
    ``rounds``: of heads off and on; ``prompts``: the heads rows also time reading prompts (else decode alone);
    ``top``: a TOP key, every row of writing watched so (the memory rows are not); ``only_memory``: the memory rows
    alone."""
    st = server.status(fresh=True) or {}
    if st.get("active"):
        raise SystemExit(f"{st.get('engine')} at {server.url} is tracing {st['active']} request(s): bench needs it "
                         "idle; try again when they are done")
    settings = config.load_settings()
    if heads == "prompt" and st.get("engine") != "omlx":
        heads = "on"
    na = (None if not HEADS[heads] else f"per-head attention is oMLX's and ds4's, not {st.get('engine')}'s"
          if not heads_engine(st.get("engine")) else "attention is off (settings attn false)"
          if settings.get("attn", True) is False else None)
    if only_heads and (na or not HEADS[heads]):
        raise SystemExit(f"--heads-only: nothing to measure ({na or '--heads off'})")
    reader = None if only_heads else memory_reader(st.get("engine"))
    if only_memory and reader is None:
        raise SystemExit(f"--memory-only: nothing to measure (oMLX's count only, not {st.get('engine')}'s)")
    if (HEADS[heads] and not na) or settings.get("attn_heads"):     # bench will write attn_heads: the file must take it
        try:
            config.check_settings(settings)
        except ValueError as exc:
            raise SystemExit(f"{config.settings_path()}: {exc}; fix it first (bench changed nothing)") from None
    pause = lambda: rest and time.sleep(rest)
    if rest:
        log(config.paint(f"  each measurement after {rest:g} s idle", "2"))
    model = config.short_name(model or server.served()[0])
    q = urllib.parse.quote(model)
    lens = server.get(f"/scope/api/lens/layers?model={q}")
    res.update(model=model, engine=st.get("engine"), url=server.url, machine=machine(), caps=server.caps(),
               when=time.strftime("%Y-%m-%d %H:%M"), prompt=PROMPT, max_tokens=max_tokens, repeats=repeats,
               rest=rest, was=dict(lens_step=lens.get("at"), attn_heads=settings.get("attn_heads")), speed=[],
               rounds=rounds)
    if na:
        res["heads_na"] = na
    if top and not only_memory:                  # the memory rows are never watched
        res["top"] = top
    if st.get("watchers"):                       # before bench's own (watching)
        res["watchers"] = st["watchers"]
        log(attached(st["watchers"]))
    set_step = lambda k: server.post("/scope/api/lens/layers", dict(step=k, model=model))
    changed = dict(step=None, heads=False)       # the lens step bench set last; whether it set attn_heads
    ratio: list = []                             # chars_a_token's, once a heads row reads a prompt

    def put_step(k: int) -> None:
        if k != changed["step"]:
            changed["step"] = k                  # before the post: a ctrl+c inside it still puts the step back
            set_step(k)

    def put_heads(v) -> None:
        changed["heads"] = True
        set_heads(v)
    try:
        ask = [dict(role="user", content=PROMPT)]
        if settings.get("attn_heads"):
            put_heads(False)                     # off outside its own rows: the others as without it

        def timed(traced: bool, messages: list = ask, n: int = max_tokens) -> dict:
            """One reply; traced, its trace waited for (its save must not overlap the next reply) and read: its
            size, the save's time, the prompt rows the prompt cache gave (read_from), the heads' block's first row."""
            t = time.time()
            r = chat(server, model, messages, n, traced)
            if traced:
                entry = (livecheck.saved_traces(t, model, client=CLIENT) or [{}])[0]
                meta = livecheck.trace_meta(entry) if entry else {}
                r.update(trace=entry.get("id"), lens_step=entry.get("lens_step"), server_tps=entry.get("decode_tps"),
                         bytes=entry.get("bytes"), save_s=saved_in(entry, meta), read_from=meta.get("read_from"),
                         heads_from=meta.get(store.HEADS_FROM), prompt_len=meta.get("prompt_len"))
            return r

        def prefill(n: int) -> dict:
            """``repeats`` fresh prompts of ~``n`` tokens, each timed to its first piece of text: the prompt's
            reading (a nonce first: none of it from the prompt cache)."""
            if not ratio:
                ratio.append(chars_a_token(server))
            out = dict(target=n, runs=[])
            for _ in range(repeats):
                try:
                    r = timed(True, conversation(int(n * ratio[0]), nonce=uuid.uuid4().hex[:12]), SHORT_REPLY)
                except client.ServerError as exc:
                    out["na"] = f"refused: {exc.detail or exc}"
                    break
                p, s = r.get("prompt_tokens"), r.get("first_s")
                r["prefill_tps"] = round(p / s, 1) if p and s else None
                out["runs"].append(r)
            runs = out["runs"]
            out.update(tps=median([r["prefill_tps"] for r in runs]),
                       prompt_tokens=median([r["prompt_tokens"] for r in runs], 0),
                       bytes=median([r.get("bytes") for r in runs], 0), save_s=median([r.get("save_s") for r in runs], 3),
                       cached=max([r.get("read_from") or 0 for r in runs], default=0))
            return out

        def speed(row: dict) -> None:
            if "set" in row:
                put_step(row.pop("set"))
            if "heads" in row:
                put_heads(row["heads"])
            log(config.paint(f"  writing, {label(row)} ...", "2"))
            res["speed"].append(row)              # kept as far as it got
            row["runs"] = []
            screen = row.get("watched") or TOP.get(top)
            with watching(server, WATCH[screen]) if screen else contextlib.nullcontext() as feed:
                measure(row)
            if feed:
                row["events"] = feed["events"]

        def measure(row: dict) -> None:
            traced = row["traced"]
            pause()
            row["warmup"] = timed(traced)
            b0 = bookkeeping(server) if traced else None
            for _ in range(repeats):
                r = timed(traced)
                r["tps"] = tps(r)
                row["runs"].append(r)
            b1 = bookkeeping(server) if b0 else None
            row["tps"] = median([r["tps"] for r in row["runs"]])
            if traced:
                row.update(bytes=median([r.get("bytes") for r in row["runs"]], 0),
                           save_s=median([r.get("save_s") for r in row["runs"]], 3))
            if b0 and b1 and b1[0] > b0[0]:       # the server's own time a traced step over the timed replies
                row["bookkeeping_ms"] = round(1000 * (b1[1] - b0[1]) / (b1[0] - b0[0]), 3)
            other = {r.get("lens_step") for r in row["runs"] if traced} - {row["step"]}
            if other:                             # a reply read at another step than asked: flagged, not hidden
                row["read_at"] = sorted(other, key=str)
            if "heads" in row:
                row["prefill"] = [prefill(n) for n in contexts] if prompts else []
                runs = row["runs"] + [r for p in row["prefill"] for r in p.get("runs") or []]
                wrong = sorted({heads_kept(r, row["heads"]) for r in runs} - {HEADS_KEPT[row["heads"]]})
                if wrong:                         # replies whose heads' block is not as asked: flagged
                    row["heads_kept"] = wrong

        for row in [] if only_memory else order(lens.get("steps") or [], "off" if na else heads, only_heads, rounds, top):
            speed(row)
        if not only_heads and not only_memory:
            res["edit"] = edit(server, model, ask, max_tokens, lens, log, pause)
            res["lookup"] = lookup(server, model, contexts, log, pause) if contexts else dict(skipped=True)
        if not only_heads:
            put_step(config.LENS_STEP_DEFAULT)
            memory(server, model, contexts, log, pause, reader, res.setdefault("memory", {}))   # kept as far as it got
    finally:
        put = put_back_heads(res["was"]["attn_heads"], log) if changed["heads"] else {}
        step = changed["step"] is not None
        res["restored"] = dict(livecheck.restore(set_step, res["was"]["lens_step"], log) if step else {}, **put)
    return res


def edit(server: client.Client, model: str, ask: list, max_tokens: int, lens: dict, log, pause=lambda: None) -> dict:
    """top's one-token edit of a fresh traced reply, halfway through it, with doctor --live's steer: a word
    removed over the server's edit band (``lens`` /scope/api/lens/layers' edit_band, there with a J-lens) where a word
    vector is or can be made, else the model's concept."""
    if "edit_at" not in server.caps():
        return dict(na="this server has no word edit (no edit_at)")
    concepts = server.get(f"/scope/api/concepts?model={urllib.parse.quote(model)}")
    if not concepts.get("steer_enabled"):
        return dict(na="steering is off (metalscope steering on)")
    notes: list = []
    words = livecheck.word_vectors(server, model, lambda good, text, feature=None: notes.append(text), "edit_band" in lens)
    steer = livecheck.edit_steer(livecheck.pick_concept(concepts), words, lens.get("edit_band"))
    if steer is None:
        return dict(na="; ".join(notes + ["no word vector or concept to edit with"]))
    log(config.paint("  word edit ...", "2"))
    pause()
    t = time.time()
    orig = chat(server, model, ask, max_tokens, True)
    entry = (livecheck.saved_traces(t, model, client=CLIENT) or [None])[0]
    rid = livecheck.trace_meta(entry).get("request_id") if entry else None
    if not rid or not orig.get("tokens"):
        return dict(na="the reply to edit was not saved", reply=orig)
    at = orig["tokens"] // 2
    out = dict(at=at, of=orig["tokens"], steer=steer, reply=orig, notes=notes)
    try:
        r = chat(server, model, ask, max_tokens, True, {config.EDIT_HEADER: f"{rid}@{at} {steer}"})
    except client.ServerError as exc:
        return dict(out, na=exc.detail or str(exc))
    return dict(out, first_s=r["first_s"], end_s=r["seconds"], written=(r["tokens"] or 0) - at, run=r)


def memory_reader(engine: Optional[str]):
    """How ``engine``'s memory is read (a call giving bytes), None where bench has no reading: oMLX's own count
    (omlx.admin.Admin.memory: the oMLX process's footprint, what its memory guard acts on). ds4 and llama.cpp have no
    count of their own, and a process's footprint does not see llama.cpp's Metal buffers."""
    if engine != "omlx":
        return None
    from .omlx import admin
    adm = admin.Admin()
    return lambda: adm.memory()[0]


@contextlib.contextmanager
def sampling(now, every: float = MEM_EVERY):
    """``now()`` read every ``every`` seconds in a thread while the block runs: yields the samples, [(time.time(),
    value)], a failed reading left out. The largest sample is a lower bound on the true peak."""
    got, stop = [], threading.Event()

    def read() -> None:
        while not stop.is_set():
            with contextlib.suppress(Exception):
                got.append((time.time(), now()))
            stop.wait(every)
    th = threading.Thread(target=read, daemon=True)
    th.start()
    try:
        yield got
    finally:
        stop.set()
        th.join(15)


def memory(server: client.Client, model: str, contexts, log, pause=lambda: None, now=None, out=None) -> dict:
    """The server's memory (``now``: memory_reader's) while one fresh prompt of each length is read and up to
    MEM_REPLY tokens are written: the short prompt and each of ``contexts`` (tokens; a nonce first: nothing from the
    prompt cache), untraced then traced at the lens size set. Into ``out``, a row at a time: the count idle before it
    (after the rest), the largest sample until the first piece of text (``read``), from it to the reply's end
    (``write``) and, traced, while its trace is saved (``save``), in GB (None: no sample in that window); why the
    reply ended (``finish``). Its own replies: sampling asks the server 4 times a second, so no timed reply is sampled.
    A refused length is noted, its largest sample until then kept as ``read``."""
    out = {} if out is None else out
    if now is None:
        out["na"] = "no memory reading on this engine (oMLX's own count only)"
        return out
    try:
        now()
    except Exception as exc:            # the admin API not answering, or oMLX's guard off: nothing sent for it
        out["na"] = f"no memory reading: {exc}"
        return out
    ratio, rows = chars_a_token(server), []
    out.update(rows=rows, reply=MEM_REPLY, every=MEM_EVERY)
    gb = lambda b: None if b is None else round(b / (1 << 30), 2)        # noqa: E731
    # A reply first: what the step before left (Qwen4's engram inspection: 16 GB) goes with a request, not a rest.
    with contextlib.suppress(client.ServerError):
        chat(server, model, [dict(role="user", content=PROMPT)], SHORT_REPLY, False)
    for n in (0, *contexts):
        for traced in (False, True):
            log(config.paint(f"  memory, {'traced' if traced else 'tracing off'}, "
                             + (f"{n:,} tokens ..." if n else "the short prompt ..."), "2"))
            row = dict(target=n, traced=traced)
            rows.append(row)
            msgs = (conversation(int(n * ratio), nonce=uuid.uuid4().hex[:12]) if n else
                    [dict(role="user", content=f"{uuid.uuid4().hex[:12]} {PROMPT}")])
            pause()
            got, r, t, end = [], {}, 0.0, float("inf")
            try:
                row["idle"] = gb(now())
                t = time.time()
                with sampling(now) as got:
                    r = chat(server, model, msgs, MEM_REPLY, traced)
                    end = time.time()
                    if traced:                  # its save must not overlap the next reply: waited for, its own figure
                        livecheck.saved_traces(t, model, client=CLIENT)
            except client.ServerError as exc:
                row["na"] = f"refused: {exc.detail or exc}"
            except Exception as exc:        # the admin API not answering: no reading, the run goes on
                row["na"] = f"no reading: {exc}"
            first = t + r["first_s"] if r.get("first_s") is not None else end
            peak = lambda a, b: gb(max((v for s, v in got if a <= s < b), default=None))     # noqa: E731
            row["read"] = peak(0, first)
            if "na" in row:
                continue
            row.update(prompt_tokens=r.get("prompt_tokens"), tokens=r.get("tokens"), finish=r.get("finish"),
                       first_s=r.get("first_s"), samples=len(got), write=peak(first, end), tps=tps(r))
            if traced:
                row["save"] = peak(end, float("inf"))
    return out


def lookup(server: client.Client, model: str, contexts, log, pause=lambda: None) -> dict:
    """The engram inspection of a short reply after a conversation of each length in ``contexts`` (tokens): its time,
    the conversation's real length; a length the server refuses is noted, not fatal."""
    if "lookup" not in server.caps():
        return dict(na="no engram on this model here")
    ratio = chars_a_token(server)       # then from each real count
    rows = []
    for n in contexts:
        log(config.paint(f"  engram inspection after {n:,} tokens ...", "2"))
        msgs = conversation(int(n * ratio))
        row = dict(target=n, chars=sum(len(m["content"]) for m in msgs))
        rows.append(row)
        pause()
        t = time.time()
        try:
            r = chat(server, model, msgs, SHORT_REPLY, True)
        except client.ServerError as exc:
            row["na"] = f"refused: {exc.detail or exc}"
            continue
        row.update(reply=r, prompt_tokens=r["prompt_tokens"])
        if r["prompt_tokens"]:
            ratio = row["chars"] / r["prompt_tokens"]
        entry = (livecheck.saved_traces(t, model, client=CLIENT) or [None])[0]
        if entry is None:
            row["na"] = "the reply was not saved"
            continue
        row["prompt_tokens"] = row["prompt_tokens"] or livecheck.trace_meta(entry).get("prompt_len")
        for again in (False, True):
            t = time.time()
            try:
                got = server.post("/scope/api/lookup", dict(trace=entry["id"]), timeout=3600)
            except client.ServerError as exc:
                why = exc.detail or str(exc)
                if again or exc.status != 409 or ASK_AGAIN not in why:
                    row["na"] = why
                    break
                row["retried"] = why
                continue
            row.update(seconds=round(time.time() - t, 2), trace=entry["id"], read=len(got.get("ids") or []))
            break
    return dict(rows=rows)


def _num(x, fmt="{:.1f}") -> str:
    return "?" if x is None else fmt.format(x)


def bar(x: float, top: float) -> str:
    """``x`` as a bar BAR characters long at ``top``, in eighths of a character."""
    n = round(x / top * BAR * 8)
    return "█" * (n // 8) + " ▏▎▍▌▋▊▉"[n % 8].strip()


def _k(n: int) -> str:
    return f"{n / 1000:g}k" if n >= 1000 else str(n)


def heads_table(res: dict) -> list[str]:
    """The heads rows side by side: tokens a second writing (with the server's own ms a traced step where it says:
    ``bk``) and reading a prompt of each length, then MB and seconds to save a reply's trace and the longest
    prompt's; under a heads-on row its change from heads off (the mean of the off rows on either side of it); over
    several rounds, each setting's mean change and its standard deviation."""
    rows = [r for r in res.get("speed") or [] if "heads" in r]
    if not rows:
        return [config.paint("Per-head attention", "1"), f"  n/a: {res['heads_na']}", ""] if res.get("heads_na") else []
    sizes = [p["target"] for p in rows[0].get("prefill") or []]
    bk = any(r.get("bookkeeping_ms") is not None for r in rows)
    fmts = ["{:.1f}"] + ["{:.2f}"] * bk + ["{:.0f}"] * len(sizes) + ["{:.1f}", "{:.2f}"] * (2 if sizes else 1)
    mb = lambda b: None if b is None else b / 1e6

    def cells(r: dict) -> list:
        pf = r.get("prefill") or []
        longest = [mb(pf[-1].get("bytes")), pf[-1].get("save_s")] if pf else []
        return [r.get("tps"), *([r.get("bookkeeping_ms")] if bk else []), *(p.get("tps") for p in pf),
                mb(r.get("bytes")), r.get("save_s"), *longest]
    mean = lambda xs: statistics.mean(v) if (v := [x for x in xs if x is not None]) else None
    pct = lambda x, b: None if x is None or not b else (x / b - 1) * 100
    sign = lambda p: "" if p is None else f"{p:+.1f}%" if abs(p) < 99.95 else f"{p:+.0f}%"
    line = lambda name, xs: f"  {name:<21}" + "".join(f" {x:>6}" for x in xs)
    out = [config.paint(f"Per-head attention at {rows[0]['step']} (median of {res.get('repeats')})", "1"),
           config.paint("  tokens/s writing" + (" (bk: the server's ms a step)" if bk else "")
                        + (", then reading a prompt of each length" if sizes else "") + ";", "2"),
           config.paint("  MB and seconds to save a reply's trace" + (f", then a {_k(sizes[-1])} prompt's" if sizes else ""), "2"),
           line("", ["decode", *(["bk"] if bk else []), *map(_k, sizes), "MB", "s", *(("MB", "s") if sizes else ())])]
    costs: dict = {}                    # each heads setting's changes, a round each
    for k, r in enumerate(rows):
        c = cells(r)
        out.append(line(label(r).rsplit(" (", 1)[0], [_num(x, f) for x, f in zip(c, fmts)]))
        if r["heads"]:
            near = [cells(o) for o in (next((o for o in rows[k::-1] if o["heads"] is False), None),
                                       next((o for o in rows[k:] if o["heads"] is False), None)) if o is not None]
            got = [pct(x, mean(col)) for x, col in zip(c, zip(*near))] if near else [None] * len(c)
            costs.setdefault(r["heads"], []).append(got)
            out.append(config.paint(line("  against heads off", [sign(p) for p in got]), "2"))
    for h, got in costs.items():
        if len(got) > 1:
            cols = list(zip(*got))
            sd = lambda xs: statistics.stdev(v) if len(v := [x for x in xs if x is not None]) > 1 else None
            out += [line(f"{'heads on' if h is True else 'prompt too'}, mean of {len(got)}",[sign(m) for m in map(mean, cols)]),
                    config.paint(line("  ± sd", ["" if s is None else f"{s:.1f}" for s in map(sd, cols)]), "2")]
    for r in rows:
        for p in r.get("prefill") or []:
            if p.get("na") or p.get("cached"):
                why = p.get("na") or f"{p['cached']:,} prompt rows from the cache, not read"
                out.append(f"  {label(r)}, {_k(p['target'])}: {why}")
    return out + [""]


def table(res: dict) -> list[str]:
    """The results as a plain table for anyone: the writing speeds with a bar each, and the change from the first
    untraced one."""
    head = lambda text, unit: config.paint(f"{text:<46}{unit:>9}", "1")
    out = [config.paint(" · ".join(str(res.get(k)) for k in ("model", "engine", "machine", "when")), "1"), ""] if "model" in res else []
    rows = res.get("speed") or []
    if rows:
        out.append(head(f"Writing speed ({res.get('max_tokens')} tokens, median of {res.get('repeats')})", "tokens/s"))
        if res.get("top"):
            out.append(config.paint(f"  top attached: {TOP[res['top']]}", "2"))
        if res.get("watchers"):
            out.append(attached(res["watchers"]))
        top = max((r["tps"] for r in rows if r.get("tps")), default=None)
        off = next((r.get("tps") for r in rows if not r["traced"]), None)
        for r in rows:
            note = (f"  read at {', '.join(map(str, r['read_at']))}, not {r['step']}" if r.get("read_at")
                    else "  the live feed sent nothing" if r["traced"] and r.get("events") == 0
                    else f"  heads on {', '.join(r['heads_kept'])}, not as asked" if r.get("heads_kept") else "")
            v = r.get("tps")
            b = bar(v, top) if v else ""
            pct = f"{(v / off - 1) * 100:+.0f}%" if (r["traced"] or r.get("again")) and v and off else ""
            out.append(f"  {label(r):<44}{_num(v):>9}  {config.paint(b, '36')}{' ' * (BAR - len(b) + 6 - len(pct))}"
                       f"{config.paint(pct, '2')}{note}")
        out.append("")
    out += heads_table(res)
    ed = res.get("edit")
    if ed is not None:
        out.append(head(f"Word edit (token {ed['at']} of {ed['of']})" if "of" in ed else "Word edit",
                        "seconds"))
        if ed.get("na"):
            out.append(f"  n/a: {ed['na']}")
        else:
            out.append(f"  {'until the new word appears':<44}{_num(ed.get('first_s'), '{:.2f}'):>9}")
            out.append(f"  {'until the reply is finished':<44}{_num(ed.get('end_s'), '{:.2f}'):>9}")
        out.append("")
    lk = res.get("lookup")
    if lk is not None and not lk.get("skipped"):
        out.append(head("Engram inspection (the conversation read twice)", "seconds"))
        if lk.get("na"):
            out.append(f"  n/a: {lk['na']}")
        for r in lk.get("rows") or []:
            real = f"{r['prompt_tokens']:,}" if r.get("prompt_tokens") else f"~{r['target']:,}"
            name = f"after {real} tokens of conversation"
            out.append(f"  {name:<44}" + (f"  n/a: {r['na']}" if r.get("na") else f"{_num(r.get('seconds')):>9}"))
        out.append("")
    mem = res.get("memory") or {}
    if mem.get("rows"):
        out.append(config.paint(f"{'Memory, GB (oMLX’s count; one fresh prompt each)':<46}{'idle':>9}{'reading':>9}{'writing':>9}", "1"))
        for r in mem.get("rows") or []:
            real = f"{r['prompt_tokens']:,}" if r.get("prompt_tokens") else f"~{r['target']:,}"
            name = f"{'traced' if r['traced'] else 'tracing off'}, {real} tokens"
            out.append(f"  {name:<44}" + (f"  n/a: {r['na']}" if r.get("na") else
                                         "".join(f"{_num(r.get(k), '{:.2f}'):>9}" for k in ("idle", "read", "write"))))
        out.append("")
    if res.get("error"):
        out.append(f"stopped early: {res['error']}")
    out = [line.rstrip() for line in out]
    return out[:-1] if out and out[-1] == "" else out


def plan(backend: Optional[str] = None, model: Optional[str] = None, repeats: int = REPEATS, contexts=CONTEXTS,
         max_tokens: int = MAX_TOKENS, rest: float = REST, heads: str = "on", only_heads: bool = False,
         json_path: Optional[str] = None, rounds: int = 1, prompts: bool = True, top: Optional[str] = None,
         only_memory: bool = False) -> list[str]:
    """What a run with these arguments would do and about how long it takes, from them, the settings and the saved
    traces' speeds alone: nothing is sent to a server."""
    settings = config.load_settings()
    heads = "off" if only_memory else heads
    hs = heads if (backend is None or heads_engine(backend)) and settings.get("attn", True) is not False else "off"
    hs = "on" if hs == "prompt" and backend not in (None, "omlx") else hs
    rows = [] if only_memory else order([dict(name=n) for n in config.LENS_SIZES], hs, only_heads, rounds, top)
    read = contexts if prompts and not only_memory else []          # the heads rows' prompts
    short = config.short_name(model) if model else None
    seen = [e["decode_tps"] for e in store.read_index()
            if short and e.get("decode_tps") and config.short_name(e.get("model") or "") == short][:20]
    dec = median(seen) or DECODE_GUESS
    reply = lambda n, prompt=0: prompt / PREFILL_GUESS + n / dec + 1        # + 1 s: its trace saved and found
    lengths = ", ".join(f"{n:,}" for n in contexts)
    out = [config.paint(f"bench plan, nothing sent · {model or 'the served model'} · {backend or 'the one backend serving a model'}", "1")]
    if rows:
        out.append(f"  each row: {rest:g} s idle, 1 warm-up, {repeats} timed replies of {max_tokens} tokens to one prompt (from the cache after the first: decode only)")
        if top:
            out.append(f"  top attached: {TOP[top]}" + ("" if only_heads else " (not in the word edit, engram inspection or memory)"))
    if HEADS[hs] and read:
        out.append(f"  heads rows also time reading {repeats} fresh prompts (a nonce first: none from the cache) of ~{lengths} tokens")
    elif HEADS[hs]:
        out.append("  heads rows time writing alone (no prompts read)")
    if HEADS[heads] and not HEADS[hs]:
        out.append("  no heads rows: per-head attention is oMLX's and ds4's, with settings attn on")
    elif HEADS[heads] and backend is None:
        out.append("  heads rows on oMLX and ds4 only (another engine skips them)")
    if only_heads and not HEADS[hs]:
        return out + ["  --heads-only: nothing to measure"]
    mem = backend in (None, "omlx")
    if only_memory and not mem:
        return out + ["  --memory-only: nothing to measure (oMLX's count only)"]
    secs = 0.0
    for k, r in enumerate(rows, 1):
        secs += rest + (1 + repeats) * reply(max_tokens) + ("heads" in r) * sum(repeats * reply(SHORT_REPLY, n) for n in read)
        out.append(f"  {k:>3}  {label(r)}" + (" + prompts read" if "heads" in r and read else ""))
    if not only_heads:
        k = len(rows) + 1
        if not only_memory:
            secs += rest + 2 * reply(max_tokens) + sum(rest + reply(SHORT_REPLY, n) + 2 * n / PREFILL_GUESS for n in contexts)
            out.append(f"  {k:>3}  word edit (a traced reply, then again edited halfway)")
            if contexts:
                out.append(f"  {k + 1:>3}  engram inspection after {lengths} tokens of conversation")
            k += 1 + bool(contexts)
        secs += mem * (reply(SHORT_REPLY) + sum(2 * (rest + reply(MEM_REPLY, n)) for n in (0, *contexts)))
        if mem:
            out.append(f"  {k:>3}  memory (oMLX's count) reading and answering a short prompt"
                       + (f" and ~{lengths} tokens" if contexts else "") + ", tracing off and on")
    was = settings.get("attn_heads")
    out += [f"  settings attn_heads: off outside its rows, put back to {'unset' if was is None else json.dumps(was)} at "
            "the end; the lens size put back (also on an error, ctrl+c or SIGTERM)",
            f"  about {secs / 60:.0f} min: writing at {dec:g} tokens/s ("
            + (f"the median of the model's last {len(seen)} saved traces" if seen else "assumed")
            + ")" + (f", prompts read at {PREFILL_GUESS:,} tokens/s (assumed)" if read or not only_heads else ""),
            f"  results: the table at the end{f'; every repeat in {json_path}' if json_path else ' (--json FILE: every repeat)'}"]
    return out


def main(backend: Optional[str] = None, repeats: Optional[int] = None, contexts=None, max_tokens: Optional[int] = None,
         json_path: Optional[str] = None, model: Optional[str] = None, rest: Optional[float] = None,
         overnight: bool = False, heads: str = "on", only_heads: bool = False, plan_only: bool = False,
         rounds: int = 1, prompts: bool = True, top: Optional[str] = None, only_memory: bool = False) -> None:
    """None: the defaults; ``contexts`` empty: no engram inspection and no prompts read in the heads rows;
    ``overnight``: the run marked as made overnight with the machine not in use (docs/measurements.md says so);
    ``heads``: a HEADS key, ``only_heads``: the heads rows alone, ``rounds`` of them, ``prompts``: reading prompts
    (else writing alone); ``plan_only``: the plan printed, nothing sent; ``top``: a TOP key, every row watched so;
    ``only_memory``: the memory rows alone."""
    repeats, max_tokens, rest = repeats or REPEATS, max_tokens or MAX_TOKENS, REST if rest is None else rest
    contexts = CONTEXTS if contexts is None else contexts
    rounds = rounds or 1
    if plan_only:
        print("\n".join(plan(backend=backend, model=model, repeats=repeats, contexts=contexts, max_tokens=max_tokens,
                             rest=rest, heads=heads, only_heads=only_heads, json_path=json_path, rounds=rounds,
                             prompts=prompts, top=top, only_memory=only_memory)))
        return
    server, model = pick(backend, model)
    res: dict = {}
    log = lambda s: print(s, flush=True)
    served = server.served()
    log(f"bench · {model} · {(server.status() or {}).get('engine')} · {server.url}"
        + (f" (of the {len(served)} models it serves; --model picks another)" if len(served) > 1 else ""))
    signal.signal(signal.SIGTERM, on_sigterm)     # a kill unwinds as ctrl+c does: the settings put back
    try:
        run(server, res, repeats=repeats, contexts=contexts, max_tokens=max_tokens, log=log, model=model, rest=rest,
            heads=heads, only_heads=only_heads, rounds=rounds, prompts=prompts, top=top,
            only_memory=only_memory)
    except KeyboardInterrupt as exc:
        res["error"] = f"stopped ({str(exc) or 'ctrl+c'})"
    except client.ServerError as exc:
        res["error"] = str(exc)
    finally:
        if overnight and res:
            res["overnight"] = True
        if json_path and res:
            config.atomic_write(json_path, json.dumps(res, indent=1))
    if isinstance((res.get("restored") or {}).get("lens_step"), int):       # else restore said what was not
        log(config.paint(f"put back: lens {config.lens_name(res['restored']['lens_step'])}", "2"))
    if "attn_heads" in (res.get("restored") or {}) and not str(res["restored"]["attn_heads"]).startswith("not put"):
        was = res["restored"]["attn_heads"]
        log(config.paint(f"put back: attn_heads {'unset' if was is None else json.dumps(was)}", "2"))
    print()
    print("\n".join(table(res)))
    if res.get("error"):
        raise SystemExit(1)
