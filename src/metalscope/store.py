"""Traces on disk: one directory per request.

    <dir>/meta.json     tokens (the fed ones; last_token: the reply's last, never fed), decoded token strings, prompt
                        length, model, config; read_from: the first position the request fed (0 unless it reused an
                        earlier request's prompt prefix); capped: the tokens kept when the trace reached its cap
                        (live.TRACE_MAX_BYTES)
    <dir>/arrays.npz    "<kind>/<layer>" -> array with the token axis concatenated
                        across steps (prefill contributes T_prompt, decode 1 each); rows before
                        read_from are empty (-1 / NaN). The heads' block (attn_hw) is kept from its
                        first row with heads (meta attn_hw_from; 0 when absent) to its last, uncompressed;
                        readers pad it with NaN (Trace.rows, read_rows)

Plots read these and never touch the model.
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import shutil
import struct
import tempfile
import threading
import time
import zipfile
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, NamedTuple, Optional

import numpy as np

from . import config

# read_index's last parse: (the index file's path, inode, size, mtime) -> its entries. Every trace route and the
# strength table read the index; with thousands of entries, parsing it and checking each folder on every call was
# the slow part, so it is done again only when the file changed (a save appends, a prune rewrites it).
_parsed: tuple = (None, [])


def read_index() -> list[dict]:
    """Saved traces (index.jsonl entries whose directory existed when the index last changed), newest first.

    Entries store absolute paths. A folder deleted by hand stays listed until the index changes again."""
    global _parsed
    path = config.index_path()
    try:
        st = path.stat()
    except OSError:
        return []
    key = (str(path), st.st_ino, st.st_size, st.st_mtime_ns)
    if _parsed[0] != key:
        try:
            lines = path.read_text().splitlines()
        except OSError:
            return []
        out = [e for e in map(read_entry, lines) if e and e.get("id") and e.get("path") and Path(e["path"]).exists()]
        _parsed = (key, sorted(out, key=lambda e: e.get("time", 0), reverse=True))
    return [dict(e) for e in _parsed[1]]       # copies: a caller's change never reaches the next one


def folder_bytes(path) -> int:
    """The bytes of the files under ``path`` (0 when it is gone)."""
    total, stack = 0, [str(path)]
    while stack:
        try:
            with os.scandir(stack.pop()) as it:
                for d in it:
                    try:
                        if d.is_dir(follow_symlinks=False):
                            stack.append(d.path)
                        elif d.is_file(follow_symlinks=False):
                            total += d.stat(follow_symlinks=False).st_size
                    except OSError:
                        pass
        except OSError:
            pass
    return total


def steer_text(st: dict, key: str) -> str:
    """A saved reply's steer (meta["steer"]) as text: its ``key`` (label; accepted, with layers), FAILED or PARTIAL."""
    marks = (" FAILED" if st.get("failed") else "") + (" PARTIAL" if st.get("partial") else "")
    return f"{st.get(key) or st.get('label')}{marks}"


def expert_shares(ids, probs) -> np.ndarray:
    """Each routed expert's share of its layer's routed mix, 0-255 (the live feed's ``expert_w``, the saved routing's
    ``w``): the router probabilities as a trace stores them (float16, live.HALF), NaN, negative and unrecorded (id < 0)
    0, over their sum, rounded. Live and saved give the same bytes. [..., k] uint8."""
    w = np.nan_to_num(np.asarray(probs, np.float32).astype(np.float16).astype(np.float32))
    w = np.where(np.asarray(ids) < 0, 0, np.clip(w, 0, None))
    return np.rint(255 * w / np.maximum(w.sum(-1, keepdims=True), 1e-9)).astype(np.uint8)


def routed(ids, probs) -> tuple[np.ndarray, np.ndarray]:
    """Routing as top is sent it, live (livestream._routing) and saved (layout.reply_routing): the expert ids and their
    shares (expert_shares), both 0 where nothing was recorded (id < 0). A layer with routing has a share above 0, so
    one whose shares are all 0 has none."""
    ids = np.asarray(ids)
    return np.where(ids < 0, 0, ids), expert_shares(ids, probs)


def tps(n: int, t0: float, t1: float, least: int = 1) -> Optional[float]:
    """Writing speed, tokens a second (a trace's decode_tps, bench's tps): ``n`` tokens written between clock readings
    t0 and t1, to 0.1; None with fewer than ``least`` (at least 1) or no time between. The clock is what the engine
    gives: streamed (bench, a hosted engine's proxy), the first and last pieces of reply text and ``n`` their gaps
    (streamed_gaps); oMLX's decode forwards, as filed (live.TraceManager.decode_speed)."""
    return round(n / (t1 - t0), 1) if n >= max(1, least) and t1 > t0 else None


def streamed_gaps(tokens: int, cut: bool) -> int:
    """The tokens a streamed reply of ``tokens`` writes after its first piece of text: a reply that stopped streams all
    but its stop token, one ``cut`` at max_tokens all of them; the first streamed starts the clock."""
    return tokens - (1 if cut else 2)


def index_entry(path: Path, meta: dict) -> dict:
    """A saved trace's index line, from its folder and its meta.json's fields (what Trace.save writes there): what a
    save appends, and what retention.prune adopts for a folder no line names."""
    st, started = meta.get("steer"), meta.get("started")
    try:
        with zipfile.ZipFile(path / "arrays.npz") as z:
            names = z.namelist()
    except (OSError, zipfile.BadZipFile):
        names = []
    experts = any(n.startswith("router_ids/") for n in names)       # whether it routed (the expert tally)
    # Whether its live events can be rebuilt (livestream.replay): the read-outs saved, and the last token (never fed).
    replay = "logit_ids/-1.npy" in names and meta.get("last_token") is not None
    return dict(id=path.name, rid=meta.get("request_id"), path=str(path),
                time=started if isinstance(started, (int, float)) else (path / "meta.json").stat().st_mtime,
                model=meta.get("model"), engine=meta.get("engine"), level=meta.get("level"),
                conversation=meta.get("conversation"), turn=meta.get("turn"), client=meta.get("client"),
                title=meta.get("title"),
                prompt_tokens=meta.get("prompt_len"), generated_tokens=meta.get("generated_tokens"),
                steer=steer_text(st, "label") if isinstance(st, dict) else None,
                lens_step=meta.get("lens_step"), lens_layers=meta.get("lens_layers"),
                decode_tps=meta.get("decode_tps"), experts=experts,
                replay=replay, bytes=folder_bytes(path))       # the running total against the budget reads it


def named(entries: list[dict]) -> set[tuple[str, ...]]:
    """The ``(<day>, <trace id>)`` folders the index ``entries`` name, wherever their paths say the data home is."""
    return {Path(e["path"]).parts[-2:] for e in entries if isinstance(e.get("path"), str)}


def append_index(*entries: dict, new_only: bool = False) -> list[dict]:
    """Add saved traces' lines to the index, under its lock; ``new_only``: only those whose folder no line names yet
    (``named``, read under the lock). The lines added."""
    path = config.index_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    with config.file_lock(config.home() / "index.lock"), open(path, "a+b") as f:
        if new_only:
            f.seek(0)
            have = named([e for e in map(read_entry, f.read().decode(errors="replace").splitlines()) if e])
            entries = tuple(e for e in entries if Path(e["path"]).parts[-2:] not in have)
        if f.seek(0, os.SEEK_END):
            f.seek(-1, os.SEEK_END)
            if f.read(1) != b"\n":
                f.write(b"\n")             # a line cut short by a crash: this one starts on its own
        f.write(b"".join(json.dumps(e).encode() + b"\n" for e in entries))
    return list(entries)


def rewrite_index(keep: Callable[[list[dict]], Optional[list[dict]]]) -> None:
    """Replace the index with ``keep(entries)``, atomically (a temp file renamed over it) and under the lock.

    ``keep`` gets every complete entry and returns the ones to write (None: leave the file as it is); it runs under
    the lock, so an append waits for it."""
    path = config.index_path()
    with config.file_lock(config.home() / "index.lock"):
        try:
            old = open(path, "rb")
        except FileNotFoundError:
            return
        with old:
            entries = [e for e in map(read_entry, old.read().decode(errors="replace").splitlines()) if e]
            kept = keep(entries)
            if kept is None:
                return
            text = "".join(json.dumps(e) + "\n" for e in kept)
            fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
            try:
                with os.fdopen(fd, "w") as f:
                    f.write(text)
                os.chmod(tmp, os.fstat(old.fileno()).st_mode & 0o777)
                os.replace(tmp, path)
            except BaseException:
                with contextlib.suppress(OSError):
                    os.unlink(tmp)
                raise


def write_npz(path: Path, parts) -> None:
    """``parts`` (name, array) pairs into an npz at ``path``, through a temp file and a rename (a reader sees the old
    file or the new one); written one at a time, so a caller can make each array only when it is its turn. zlib level
    1: about twice numpy's default speed for a few percent more disk, so a long trace's save ends while top waits
    for it. The heads' block (HEADS) is stored uncompressed: its weights barely deflate (513 MB to 470 in 7.8 s), and
    a reader takes a range of its rows straight off the file (read_rows, Trace.rows)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as f, zipfile.ZipFile(f, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as zf:
            for name, a in parts:
                member = name + ".npy"
                if name.startswith(HEADS + "/"):
                    member = zipfile.ZipInfo(member, time.localtime()[:6])
                    member.compress_type = zipfile.ZIP_STORED
                with zf.open(member, "w", force_zip64=True) as m:
                    np.lib.format.write_array(m, np.asanyarray(a), allow_pickle=False)
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise


HEADS = "attn_hw"           # the heads' block: kept from meta HEADS_FROM on, uncompressed (write_npz)
HEADS_FROM = "attn_hw_from"
HEADS_TO = "attn_hw_to"     # where the trace cap dropped the heads (live.TraceManager._over_cap): none from that row on


def heads_from(meta: dict) -> int:
    """The row a trace's heads' block starts at (meta HEADS_FROM; a trace saved before kept it whole: 0)."""
    return int(meta.get(HEADS_FROM) or 0)


def padded(a, first: int, lo: int, hi: int) -> np.ndarray:
    """Rows lo..hi-1 of a record kept from row ``first`` on (``a``: its rows kept, or a _Stored, read for those rows
    alone), NaN (ids -1) outside them: a view where they cover the range."""
    if isinstance(a, _Stored):
        a0 = max(lo, first) - first
        a, first = a.rows(a0, max(a0, min(hi, first + a.shape[0]) - first)), first + a0
    if first <= lo and hi <= first + len(a):
        return a[lo - first:hi - first]
    out = np.full((max(0, hi - lo), *a.shape[1:]), -1 if np.issubdtype(a.dtype, np.integer) else np.nan, a.dtype)
    a0, a1 = max(lo, first), min(hi, first + len(a))
    if a1 > a0:
        out[a0 - lo:a1 - lo] = a[a0 - first:a1 - first]
    return out


class _Stored(NamedTuple):
    """An npz member written uncompressed: its file, where its array's bytes start there, its shape and dtype."""
    npz: str
    offset: int
    shape: tuple
    dtype: np.dtype
    stamp: Optional[tuple] = None      # the file's (inode, size, mtime_ns) when its header was read

    def rows(self, a: int, b: int) -> np.ndarray:
        """Rows a..b-1 (within its shape), read off the file alone: read-only. OSError when the file opened is not the
        one its header was read from (a trace saved again since: its offset is another's)."""
        size = int(np.prod(self.shape[1:], dtype=np.int64)) * self.dtype.itemsize
        with open(self.npz, "rb") as f:
            if self.stamp is not None and _stamp(os.fstat(f.fileno())) != self.stamp:
                raise OSError(f"{self.npz} was saved again since it was opened")
            f.seek(self.offset + a * size)
            data = f.read(max(0, b - a) * size)
        return np.frombuffer(data, self.dtype).reshape(-1, *self.shape[1:])


def _stamp(st: os.stat_result) -> tuple:
    return st.st_ino, st.st_size, st.st_mtime_ns


def _stored(npz, info: zipfile.ZipInfo) -> Optional[_Stored]:
    """Member ``info`` of ``npz`` as a _Stored, or None: deflated, or not a C-ordered array of numbers."""
    if info.compress_type != zipfile.ZIP_STORED:
        return None
    with open(npz, "rb") as f:
        stamp = _stamp(os.fstat(f.fileno()))
        f.seek(info.header_offset)
        head = f.read(30)                                 # the local header; its name and extra field follow
        if len(head) < 30 or head[:4] != b"PK\x03\x04":
            return None
        f.seek(info.header_offset + 30 + sum(struct.unpack("<HH", head[26:30])))
        version = np.lib.format.read_magic(f)
        read = {(1, 0): np.lib.format.read_array_header_1_0, (2, 0): np.lib.format.read_array_header_2_0}.get(version)
        if read is None:
            return None
        shape, fortran, dtype = read(f)
        return None if fortran or dtype.hasobject or not shape else _Stored(str(npz), f.tell(), shape, dtype, stamp)


# read_rows' records of the last ROWS_KEPT traces it read, inflated whole: (arrays.npz's path, inode, size, mtime) ->
# (a lock, {key: array, a _Stored, or None (not asked yet)}), oldest first. A deflated record cannot be sought in (a
# row range inflates it from its start), so top's 128-row asks down a 100k prompt each inflated ~all of it again;
# kept, once (~0.2 GB of attention a 100k-token trace). One stored uncompressed (the heads' block) is read by its rows
# at each ask, never kept. A re-saved trace is another key.
ROWS_KEPT = 2
_rows: OrderedDict = OrderedDict()
_rows_lock = threading.Lock()


def read_rows(path: str | Path, want: Callable[[str], bool], lo: int, hi: int,
              first: Optional[dict] = None) -> dict[str, np.ndarray]:
    """Rows lo..hi-1 (fewer past the last) of the records ``want(key)`` picks ("<kind>/<layer>") in trace ``path``'s
    arrays.npz, read-only: each deflated record read whole once and kept (``_rows``), one stored uncompressed read for
    those rows alone. ``first``: kind -> the row its record is kept from (the heads' block: heads_from), NaN outside
    its rows."""
    first = first or {}
    npz = Path(path) / "arrays.npz"
    st = npz.stat()
    key = (str(npz), st.st_ino, st.st_size, st.st_mtime_ns)
    with _rows_lock:
        lock, arrays = _rows.pop(key, None) or (threading.Lock(), {})
        _rows[key] = lock, arrays
        while len(_rows) > ROWS_KEPT:
            _rows.popitem(last=False)
    with lock:                          # one thread inflates a trace's record, the others wait for it
        if not arrays or any(a is None and want(k) for k, a in arrays.items()):
            with zipfile.ZipFile(npz) as z:
                for info in z.infolist():
                    name = info.filename
                    k = name[:-4] if name.endswith(".npy") else name
                    if arrays.get(k) is None and want(k):
                        a = _stored(npz, info)
                        if a is None:
                            with z.open(info) as f:
                                a = np.lib.format.read_array(f, allow_pickle=False)
                            a.flags.writeable = False
                        arrays[k] = a
                    else:
                        arrays.setdefault(k, None)
        got = {k: a for k, a in arrays.items() if a is not None and want(k)}
    kind = lambda k: k.rsplit("/", 1)[0]                                                 # noqa: E731
    n = max((a.shape[0] for k, a in got.items() if kind(k) not in first), default=None)
    if n is None:                       # a kept block alone: to its last row
        n = max((first[kind(k)] + a.shape[0] for k, a in got.items()), default=0)
    hi = max(lo, min(hi, n))
    return {k: padded(a, first.get(kind(k), 0), lo, hi) for k, a in got.items()}


# meta_fields' parses: meta.json's path -> ((mtime, size), its fields), the last METAS_KEPT read, oldest first, their
# token arrays METAS_BYTES at most in all (a 64k-token reply's are 256 KB; ds4's 415k, 1.7 MB).
METAS_KEPT = 256
METAS_BYTES = 64 << 20
_metas: OrderedDict = OrderedDict()
_metas_lock = threading.Lock()


# A trace's meta ``attn_entropy``: which entropy its attention records hold. 2: every one of the keys' weights
# renormalised to 1 (a sink left out). A trace saved without it holds the entropy of the weights as the softmax gave
# them: the same on a model without sinks; on one with (V4.1) not the keys' (old_entropy).
ENTROPY = 2


def old_entropy(meta: dict, mass: bool = False) -> bool:
    """Whether attention entropies are not known to be the keys' renormalised ones: on a model with sinks (DeepSeek
    V4.1, by its name or its routing rule), neither marked (meta ``attn_entropy``) nor recorded with each layer's mass
    (``mass``: attn_mass, flag 512, which only a build renormalising them records). Its reads are sent null: unknown
    (livestream.unread). A trace is marked where this is False with its rows' mass (live.py)."""
    if meta.get("attn_entropy") is not None or mass:
        return False
    return ("deepseek" in str(meta.get("model") or "").lower()
            or (meta.get("routing") or {}).get("rule") == "deepseek_v4")


def meta_fields(folder, tokens: bool = True) -> Optional[dict]:
    """What the routes over a conversation's traces read of a saved trace's meta.json (lookup.placed, lookup.lenders,
    /api/traces/{id}/attn): ``tokens`` (its fed ids, int32; left out when not asked for), ``prompt_len``,
    ``read_from``, ``tokens_cut``, ``attn_layers``, ``old_entropy`` (livestream's), ``steer`` (its ``accepted``,
    ``layers``, ``positions``, ``failed``, ``partial``; None unsteered), ``heads_from`` and ``heads_to`` (where the
    trace cap stopped the heads: meta attn_hw_to, else meta capped with heads kept; None);
    parsed once a version of the file (a long reply's is MBs). None: unreadable, or no token ids."""
    path = Path(folder) / "meta.json"
    try:
        st = path.stat()
    except OSError:
        return None
    stamp = (st.st_mtime_ns, st.st_size)
    with _metas_lock:
        got = _metas.get(str(path))
        if got is not None and got[0] == stamp and (not tokens or "tokens" in got[1]):
            _metas.move_to_end(str(path))
            return got[1]
    try:
        m = json.loads(path.read_text())
        s = m.get("steer")
        ids = m["tokens"]
        fields = dict(prompt_len=int(m["prompt_len"]),
                      read_from=int(m.get("read_from") or 0), tokens_cut=m.get("tokens_cut"),
                      attn_layers=m.get("attn_layers"), heads_from=heads_from(m), old_entropy=old_entropy(m),
                      heads_to=m.get(HEADS_TO) if m.get(HEADS_TO) is not None
                      else m.get("capped") if m.get(HEADS_FROM) is not None else None,
                      steer={k: s.get(k) for k in ("accepted", "layers", "positions", "failed", "partial")}
                      if isinstance(s, dict) else None)
        if tokens:
            fields["tokens"] = np.asarray(ids, np.int32)
            fields["tokens"].flags.writeable = False
    except (OSError, ValueError, KeyError, TypeError, OverflowError):
        return None
    with _metas_lock:
        _metas[str(path)] = stamp, fields
        _metas.move_to_end(str(path))
        held = sum(f["tokens"].nbytes for _, f in _metas.values() if "tokens" in f)
        while len(_metas) > 1 and (len(_metas) > METAS_KEPT or held > METAS_BYTES):
            _, (_, old) = _metas.popitem(last=False)
            held -= old["tokens"].nbytes if "tokens" in old else 0
    return fields


NORM_TRACES = 20          # traces the strength table is measured on (steer.norm_table)


def norm_picks(entries: list[dict], model: str, n: int = NORM_TRACES) -> list[dict]:
    """The traces served copy ``model``'s strength table is measured on (steer.norm_table), which retention never
    removes: the first ``n`` of ``entries`` (newest first) that are unsteered and of that served copy."""
    short = config.short_name(model)
    return [e for e in entries if not e.get("steer") and config.short_name(e.get("model")) == short][:n]


PART = ".part"      # Trace.save writes trace folder NAME as .NAME.part, then renames it


PI_CLIENT = re.compile(r"pi-[0-9a-f]+")     # a client of 0.1.x's Pi extension, whose saved chats stay chats


def is_automated(client: str | None) -> bool:
    """A session's client is an automated run (calibrate-NAME, ladder-*, bench, live-check, pi-edit-check ...), not a
    chat: anything but a ``pi-<hex>`` session of Pi's old extension (PI_CLIENT) or no client at all."""
    return bool(client) and not PI_CLIENT.fullmatch(client)


def engine_lookup() -> Callable[[dict], str]:
    """The engine of a saved reply's index line, for a pass over the index: its ``engine``; a line from before that was
    saved, the hosted engine whose models.json names its model (backends.register) or whose name ends it (``-ds4``:
    proxy.make_served's default), else oMLX."""
    from .hosted import hosts
    engines = hosts()
    named = {m: name for name, h in engines.items() for m in config.read_json(h.home() / "models.json", None) or {}}

    def of(model: str) -> str:
        return named.get(model) or next((n for n in engines if model.endswith(f"-{n}")), "omlx")
    return lambda e: e.get("engine") or of(config.short_name(e.get("model")))


SESSION_LIVE_S = 15 * 60     # a session is live while one of its replies runs or one started this recently


def sessions(entries: list[dict], now: float, running=frozenset(), loaded=None) -> list[dict]:
    """The chats among saved traces ``entries`` (read_index's, newest first), one a session (client + conversation),
    automated runs' left out (is_automated), newest first: ``id`` (its conversation), ``client``, ``title`` (its oldest
    saved reply's user message, as the index cut it), ``first`` and ``last`` (start times), ``turns`` (those saved),
    ``replies``, ``written`` (tokens), ``context`` (the newest's prompt tokens), ``model``, ``live`` (a reply running:
    its (client, conversation) in ``running``, or one started within SESSION_LIVE_S of ``now``) and ``trace`` (its
    newest reply whose events can be rebuilt, of a model in ``loaded``'s short names when given; None: none). The index
    alone."""
    out: dict[tuple, dict] = {}
    for e in entries:
        key = (e.get("client"), e.get("conversation"))
        if not key[1] or is_automated(key[0]):
            continue
        t = e.get("time") or 0
        s = out.get(key)
        if s is None:
            s = out[key] = dict(id=key[1], client=key[0], title="", first=t, last=t, turns=set(), replies=0, written=0,
                                context=e.get("prompt_tokens"), model=e.get("model"), live=False, trace=None)
        s["first"], s["title"] = t, e.get("title") or s["title"]      # newest first: the oldest's, in the end
        s["turns"].add(e.get("turn"))
        s["replies"] += 1
        s["written"] += e.get("generated_tokens") or 0
        if s["trace"] is None and e.get("replay") and (loaded is None or config.short_name(e.get("model")) in loaded):
            s["trace"] = e["id"]
    for key, s in out.items():
        s["turns"] = len(s["turns"])
        s["live"] = key in running or now - s["last"] < SESSION_LIVE_S
    return sorted(out.values(), key=lambda s: s["last"], reverse=True)


def read_entry(line: str):
    try:
        e = json.loads(line)
    except ValueError:
        return None                      # a line cut short by a crash mid-append
    return e if isinstance(e, dict) else None


@dataclass
class Trace:
    arrays: dict[str, np.ndarray]
    tokens: list[int]
    token_text: list[str]
    prompt_len: int
    meta: dict[str, Any] = field(default_factory=dict)

    # -- access ----------------------------------------------------------
    @property
    def read_from(self) -> int:
        """The first position this request read: the rows before it (a prompt prefix an earlier request read, whose
        state ds4 reused) have their tokens but no records (-1 / NaN). 0 when not recorded."""
        return int(self.meta.get("read_from") or 0)

    def kinds(self) -> set[str]:
        return {k.split("/")[0] for k in self.arrays}

    def layers(self, kind: str) -> list[int]:
        return sorted(int(k.split("/")[1]) for k in self.arrays if k.startswith(kind + "/"))

    def get(self, kind: str, layer: int = -1) -> np.ndarray:
        """A record's every row (the heads' block's padded: rows)."""
        key = f"{kind}/{layer}"
        return self.rows(key, 0, len(self.tokens)) if kind == HEADS else self.arrays[key]

    def rows(self, key: str, lo: int, hi: int) -> np.ndarray:
        """Rows lo..hi-1 of record ``key`` ("<kind>/<layer>"; fewer past the last). The heads' block: NaN outside the
        rows it keeps (heads_from on), those alone read off an opened trace's file (Trace.opened)."""
        if not key.startswith(HEADS + "/"):
            return self.arrays[key][lo:hi]
        z = getattr(self.arrays, "zip", None)          # an opened trace's npz: np.load's lazy mapping
        s = _stored(z.filename, z.getinfo(key + ".npy")) if z is not None and z.filename else None
        return padded(self.arrays[key] if s is None else s, heads_from(self.meta), lo,
                      max(lo, min(hi, len(self.tokens))))

    # -- io --------------------------------------------------------------
    def save(self, path: str | Path) -> Path:
        """Written into a dot folder beside ``path`` (PART) and renamed into place once whole: a folder under
        its own name is always complete, and a save cut short leaves only the dot folder (retention.prune removes
        old ones)."""
        path = Path(path)
        part = path.parent / f".{path.name}{PART}"
        part.mkdir(parents=True, exist_ok=True)
        try:
            write_npz(part / "arrays.npz", self.arrays.items())
            meta = dict(self.meta, tokens=self.tokens, token_text=self.token_text,
                        prompt_len=self.prompt_len)
            (part / "meta.json").write_text(json.dumps(meta, indent=1))
            if path.is_dir() and not path.is_symlink():
                shutil.rmtree(path)             # the same name saved again: the newer save replaces it
            os.rename(part, path)
        except BaseException:
            shutil.rmtree(part, ignore_errors=True)
            raise
        return path

    @classmethod
    def load(cls, path: str | Path) -> "Trace":
        path = Path(path)
        meta = json.loads((path / "meta.json").read_text())
        with np.load(path / "arrays.npz") as z:
            arrays = {k: z[k] for k in z.files}
        return cls(arrays, meta.pop("tokens"), meta.pop("token_text"),
                   meta.pop("prompt_len"), meta)

    @classmethod
    @contextlib.contextmanager
    def opened(cls, path: str | Path):
        """The trace with its arrays read as they are asked for, each one at each ask (the npz's lazy mapping), while
        the context lasts: a reader of a few kinds and rows (livestream.replay) holds no more of a long trace."""
        path = Path(path)
        meta = json.loads((path / "meta.json").read_text())
        with np.load(path / "arrays.npz") as z:
            yield cls(z, meta.pop("tokens"), meta.pop("token_text"), meta.pop("prompt_len"), meta)
