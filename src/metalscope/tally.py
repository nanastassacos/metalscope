"""The expert tally: per checkpoint, how often each expert takes each token, counted from the traced chats, and the
scores top's expert pages rank by.

One rule counts everything (``strongest``): a token counts for an expert when the expert is among that token's K_TOP
largest shares of its routed mix (store.expert_shares, of the 10 it mixes; ties in the router's order) and above 0: a
token with fewer than K_TOP shares above 0 counts for those. top's reply count (expert.ts) is the same rule on the same
bytes. Per checkpoint (the served copies of one pool: their expert ids agree), at
``models/<checkpoint>/experts-tally.npz`` under the data home, per MoE layer (its place among the MoE layers, as the
live stream orders them):

    k<l>, c<l>    expert x token id counts, sparse: keys expert << 20 | token id (sorted, stored as differences)
    q<l>, d<l>    expert x expert co-fire counts in one token's K_TOP, sparse: keys a << 32 | b with a < b
    rows          the token positions counted per layer
    seen          the prompt-prefix hashes counted (sorted): a prompt's prefix already counted is not counted again
    ids           the trace ids counted: nothing is counted twice, by the live update or a rebuild
    E, N          experts a layer; token positions counted
    us, uh, un    router weight (``usage``) over the reply tokens of the traces counted: per layer and expert the
                  summed weights (each token's divided by their sum, so a layer's add up to the tokens routed there,
                  what an expert's share is over: top's lights.ts Usage) and the tokens that chose it; the tokens summed

Each saved chat grows it (``Updater``: after the save, from a thread of its own, while no request runs): its reply
and the prompt tokens not already counted (the longest prefix of its tokens that an earlier counted trace had, and
the rows its engine did not read, ``read_from``). Automated runs, steered replies (steering changes the routing) and
models without routing are left out. A file lock orders the writers (oMLX and the hosted engines' proxies are
separate processes); the file is replaced atomically, so a reader sees the old one or the new one. A failure logs
once and skips.

The tally is derived from the user's chats (token counts carry names and project words): it lives only in the data
home, never in the repo, a package or a concept pack; ``metalscope experts tally --clear`` deletes it, and the
traces saved before it stay uncounted (``experts-tally.cleared``) until ``--rebuild`` counts every saved trace again.
No token text is stored: the routes decode ids with the model's own tokenizer.

Scores: an expert's token mix P~(t|e) = (c + a P(t)) / (n_e + a),
shrunk toward the background P(t) by ``a = floor_of(N)`` pseudo-tokens; its score the KL divergence from the
background; experts under the same floor are not ranked. ``all``: the background is the layer's own mix. ``session``
(one conversation's replies: its client and conversation id): the background is each
expert's own usual mix in the stored tally (the session's counts taken out of it), so a session's experts rank by
what is unusual for them; with no stored tally, the session's own layer mix. Tokens rank by smoothed lift
(c + 2) / (n_e P + 2).

A session's router weight (``usage``, top's ROUTING SPREAD AND USAGE): per MoE layer and expert, each reply token's
weights divided by their sum, summed over its saved replies, each reply read once, steered ones included. Over all
chats, the stored tally's (us .. un): the replies of the traces it counts, so steered replies and automated runs are
left out there.
"""

from __future__ import annotations

import contextlib
import functools
import json
import logging
import queue
import threading
import time
import zipfile
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from . import config, models
from .store import expert_shares, is_automated, read_index, write_npz

log = logging.getLogger("metalscope")

K_TOP = 3                 # a token counts for its K_TOP strongest experts (strongest)
SHIFT = 20                # token ids below 2**20 (a key is expert << SHIFT | token)
FILE = "experts-tally.npz"
CLEARED = "experts-tally.cleared"   # {"time": t}: catch_up leaves out the traces from before the last --clear
VERSION = 2               # 2: strongest keeps a row's experts above 0 among its K_TOP (1: all K_TOP or none)
LIFT_PRIOR = 2.0          # the smoothed lift's pseudo-count, on observed and expected alike
MIN_COUNT = {"all": 3, "session": 2}   # a token listed for an expert: at least this many of it
COMPACT_ROWS = 300_000    # an Acc compacts past this many rows uncompacted (48 bytes a row: 14 MB)
SESSION_FRESH = 16        # a session's newest replies kept apart until the stored tally holds them (session)
_B_INV = np.uint64(pow(1000003, -1, 2 ** 64))


def tally_path(model: str) -> Path:
    return models.model_dir(model) / FILE


def counted(entry: dict) -> bool:
    """A saved trace the tally counts: routed, not steered, not an automated run."""
    return bool(entry.get("experts")) and not entry.get("steer") and not is_automated(entry.get("client"))


def strongest(ids: np.ndarray, shares: np.ndarray, k: int = K_TOP) -> tuple[np.ndarray, np.ndarray]:
    """Each row's k strongest experts ([n, min(k, its experts)] ids): its shares (store.expert_shares) largest first,
    ties in the router's order, -1 where a share is 0 (none lost: fewer than k above 0 count for those); and whether
    the row counts ([n] bool): one of them above 0. Top's lights.ts strongest."""
    top = np.argsort(-shares.astype(np.int16), axis=1, kind="stable")[:, :k]
    on = np.take_along_axis(shares, top, 1) > 0
    return np.where(on, np.take_along_axis(ids, top, 1), -1), on.any(1)


def floor_of(n: float, E: int, k: int = K_TOP) -> float:
    """The shrinkage and the evidence floor for ``n`` tokens: a quarter of an expert's mean load (k n / E), at least 10.
    It counts K_TOP experts a token though a row whose shares round to 0 past its first one or two keeps fewer
    (strongest): the floor is then a little high (a little more shrinkage and evidence asked; the counts themselves
    exact), left so."""
    return max(k * n / max(E, 1) / 4, 10.0)


# -- counting ---------------------------------------------------------------------------------------------------------


def prefix_hashes(tok: np.ndarray) -> np.ndarray:
    """A hash of every prefix of ``tok`` (uint64, position-weighted sums): equal prefixes hash equal."""
    n = len(tok)
    if not n:
        return np.zeros(0, np.uint64)
    with np.errstate(over="ignore"):
        pw = np.full(n, _B_INV, np.uint64)
        pw[0] = 1
        pw = np.cumprod(pw, dtype=np.uint64)
        return np.cumsum(np.asarray(tok, np.uint64) * pw + np.uint64(1), dtype=np.uint64)


def _seen_prefix(g: np.ndarray, seen: np.ndarray) -> int:
    """The longest prefix whose hash is in ``seen`` (sorted): prefixes nest, so a binary search."""
    def has(i):
        j = np.searchsorted(seen, g[i])
        return j < len(seen) and seen[j] == g[i]
    lo, hi = 0, len(g)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if has(mid - 1):
            lo = mid
        else:
            hi = mid - 1
    return lo


def _merge(a: tuple, b: tuple, sign: int = 1) -> tuple:
    """Two sparse count tables (sorted keys, counts) added (``sign`` -1: ``b`` taken off, never below 0)."""
    k = np.concatenate([a[0], b[0]])
    c = np.concatenate([a[1], sign * np.asarray(b[1], np.int64)])
    if not len(k):
        return k.astype(np.uint64), c.astype(np.int64)
    u, inv = np.unique(k, return_inverse=True)
    s = np.bincount(inv, weights=c).astype(np.int64)
    keep = s > 0
    return u[keep], s[keep]


_EMPTY = (np.zeros(0, np.uint64), np.zeros(0, np.int64))


class Acc:
    """Counts gathered in memory (a rebuild, one trace, a session), per layer, compacted as they grow."""

    def __init__(self):
        self.E = 0
        self.N = 0
        self.rows: list[int] = []
        self.ids: list[str] = []
        self.seen = np.zeros(0, np.uint64)
        self._k: list[list] = []
        self._q: list[list] = []
        self._kd: list[tuple] = []
        self._qd: list[tuple] = []
        self._pending = 0
        self.use = Usage()

    @property
    def L(self) -> int:
        return len(self.rows)

    def add_chat(self, path: Path, trace_id: str) -> bool:
        """``add_trace``, and its reply's router weight into ``use`` (``reply_usage``: the arrays read twice)."""
        got = reply_usage(path)
        if got is None or not self.add_trace(path, trace_id):
            return False
        self.use.add(*got)
        return True

    def _grow(self, L: int):
        while len(self.rows) < L:
            self.rows.append(0)
            self._k.append([])
            self._q.append([])
            self._kd.append(_EMPTY)
            self._qd.append(_EMPTY)

    def add_trace(self, path: Path, trace_id: str, reply_only: bool = False) -> bool:
        """One saved trace's tokens not already counted (``seen``; ``reply_only``: its reply alone): every MoE layer's
        K_TOP of each. False when it has no routing. Raises when its files do not read."""
        meta = json.loads((path / "meta.json").read_text())
        tok = np.asarray(meta["tokens"], np.int64)
        P, n = int(meta["prompt_len"]), len(tok)
        g = None if reply_only else prefix_hashes(tok)
        start = P if reply_only else max(min(_seen_prefix(g, self.seen), P), int(meta.get("read_from") or 0))
        with np.load(path / "arrays.npz") as z:
            layers = sorted(int(k.split("/")[1]) for k in z.files if k.startswith("router_ids/"))
            if not layers:
                return False
            self._grow(len(layers))
            E = int(meta.get("num_experts") or 0)
            for li, l in enumerate(layers):
                ids = z[f"router_ids/{l}"]
                T = ids.shape[0]
                off = n - T                                   # records are right-aligned to the tokens
                pos = np.arange(max(start, off, 0), n)
                rec = pos - off
                ids = ids[rec].astype(np.int64)
                w = z[f"router_probs/{l}"][rec] if f"router_probs/{l}" in z.files else np.ones(ids.shape, np.float32)
                sel, ok = strongest(ids, expert_shares(ids, w))
                ok &= tok[pos] < (1 << SHIFT)
                sel, tk = sel[ok], tok[pos][ok]
                if len(sel):
                    E = max(E, int(sel.max()) + 1)
                on = sel >= 0                                 # strongest's -1: a share of 0, not counted
                self._k[li].append((sel << SHIFT | tk[:, None])[on].astype(np.uint64))
                s = np.sort(sel, 1)
                pairs = [(s[:, a], s[:, b]) for a in range(s.shape[1]) for b in range(a + 1, s.shape[1])]
                self._q[li].append(np.concatenate([(a << 32 | b)[a >= 0] for a, b in pairs]).astype(np.uint64)
                                   if pairs else np.zeros(0, np.uint64))
                self.rows[li] += int(ok.sum())
                self._pending += len(sel)
                if self._pending > COMPACT_ROWS:              # a layer at a time: a long trace's keys never all at once
                    self.compact()
        self.E = max(self.E, E)
        self.N += max(0, n - start)
        if not reply_only:                                   # a session's replies never read it
            # 8 bytes a token position counted (the tally's N): 80 MB at 10M tokens. Not capped: a prefix dropped
            # from it would be counted again when a later chat repeats it.
            self.seen = np.union1d(self.seen, g)
        self.ids.append(trace_id)
        return True

    def compact(self):
        for li in range(self.L):
            for raw, done in ((self._k, self._kd), (self._q, self._qd)):
                if raw[li]:
                    u, c = np.unique(np.concatenate(raw[li]), return_counts=True)
                    done[li] = _merge(done[li], (u, c))
                    raw[li] = []
        self._pending = 0

    def layer(self, li: int) -> tuple:
        self.compact()
        return self._kd[li]

    def cofire(self, li: int) -> tuple:
        """Co-fire keys a << 32 | b (a < b) and counts."""
        self.compact()
        return self._qd[li]


# -- the stored file --------------------------------------------------------------------------------------------------


class Stored:
    """A tally file, read a layer at a time."""

    def __init__(self, path: Path):
        self.path = path
        self._z = np.load(path)
        if int(self._z["version"]) != VERSION:
            raise ValueError(f"{path.name}: version {int(self._z['version'])}, not {VERSION}")
        self.E, self.N = int(self._z["E"]), int(self._z["N"])
        self.rows = self._z["rows"].astype(np.int64)
        self.L = len(self.rows)

    @functools.cached_property
    def ids(self) -> set:
        return set(self._z["ids"].tolist())

    @property
    def seen(self) -> np.ndarray:
        return np.cumsum(self._z["seen"], dtype=np.uint64)

    def layer(self, li: int) -> tuple:
        return np.cumsum(self._z[f"k{li}"], dtype=np.uint64), self._z[f"c{li}"].astype(np.int64)

    def cofire(self, li: int) -> tuple:
        return np.cumsum(self._z[f"q{li}"], dtype=np.uint64), self._z[f"d{li}"].astype(np.int64)

    @functools.cached_property
    def use(self) -> "Usage":
        """The router weight over the counted replies."""
        return Usage(self._z["us"].astype(np.float64), self._z["uh"].astype(np.int64), int(self._z["un"]))


def _diff(k: np.ndarray) -> np.ndarray:
    return np.diff(k, prepend=np.uint64(0)).astype(np.uint64) if len(k) else k.astype(np.uint64)


def _save(path: Path, acc: Acc, old: Optional[Stored]) -> None:
    """``acc`` added to ``old`` (None: the file is ``acc`` alone), written to ``path``."""
    E = max(acc.E, old.E if old else 0)
    L = max(acc.L, old.L if old else 0)
    rows = np.zeros(L, np.int64)
    rows[:acc.L] += acc.rows
    if old:
        rows[:old.L] += old.rows
    use = Usage()
    for x in (old, acc):                                     # the old first: a rebuild sums in the live updates' order
        if x is not None:
            use.add(x.use.sum, x.use.hits, x.use.n)

    def parts():
        yield "version", np.array(VERSION)
        yield "E", np.array(E)
        yield "N", np.array(acc.N + (old.N if old else 0))
        yield "rows", rows
        yield "ids", np.array(sorted(set(acc.ids) | (old.ids if old else set())), dtype=str)
        yield "seen", _diff(np.union1d(acc.seen, old.seen) if old else acc.seen)
        yield "us", use.sum
        yield "uh", use.hits
        yield "un", np.array(use.n)
        for li in range(L):
            k = acc.layer(li) if li < acc.L else _EMPTY
            if old and li < old.L:
                k = _merge(old.layer(li), k)
            yield f"k{li}", _diff(k[0])
            yield f"c{li}", k[1].astype(np.uint32)
            q = acc.cofire(li) if li < acc.L else _EMPTY
            if old and li < old.L:
                ok, oc = old.cofire(li)
                q = _merge((ok, oc), q)
            yield f"q{li}", _diff(q[0])
            yield f"d{li}", q[1].astype(np.uint32)
    write_npz(path, parts())


def _stored_or_none(path: Path) -> Optional[Stored]:
    try:
        return Stored(path) if path.exists() else None
    except (OSError, ValueError, KeyError, zipfile.BadZipFile):
        log.warning("metalscope: %s does not read; it is counted afresh", path)
        return None


def add(entry: dict) -> bool:
    """Count one saved trace (an index entry) into its checkpoint's tally, unless it is not ``counted`` or already
    counted. True when it was added."""
    if not counted(entry) or not entry.get("model"):
        return False
    path = tally_path(entry["model"])
    with config.file_lock(path.with_suffix(".lock")):
        old = _stored_or_none(path)
        if old is not None and entry["id"] in old.ids or not _after(entry, cleared_at(entry["model"])):
            return False                  # counted, or from before a clear (still queued by a server's catch_up)
        acc = Acc()
        if old is not None:
            acc.seen = old.seen
        if not acc.add_chat(Path(entry["path"]), entry["id"]) or (old is not None and acc.L != old.L):
            return False
        _save(path, acc, old)
    return True


def rebuild(model: str) -> dict:
    """The checkpoint's tally counted afresh from its saved traces, oldest first (``counted`` ones only). Its size."""
    ckpt, of = models.checkpoint_of(model), models.checkpoint_lookup()
    entries = [e for e in reversed(read_index()) if counted(e) and of(e.get("model")) == ckpt]
    path = tally_path(model)
    with config.file_lock(path.with_suffix(".lock")):
        (path.parent / CLEARED).unlink(missing_ok=True)
        acc = Acc()
        for e in entries:
            try:
                acc.add_chat(Path(e["path"]), e["id"])
            except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile) as exc:
                log.warning("metalscope: %s not counted: %s", e["id"], exc)
        if acc.ids:
            _save(path, acc, None)
        elif path.exists():
            path.unlink()
    return size(model)


def _clear(path: Path) -> bool:
    """The tally at ``path`` deleted with its lock and any temp file, and its folder when that leaves it empty; nothing
    made where there is none. Whether there was one."""
    tmps = lambda: list(path.parent.glob(f".{path.name}.*.tmp")) if path.parent.is_dir() else []
    lock, had = path.with_suffix(".lock"), path.exists()
    if not had and not lock.exists() and not tmps():
        return False
    with config.file_lock(path.with_suffix(".lock")):
        for x in [path, *tmps()]:
            with contextlib.suppress(OSError):
                x.unlink()
    for x in (lock, path.parent):
        with contextlib.suppress(OSError):
            x.unlink() if x is lock else x.rmdir()
    return had


def clear(model: str) -> bool:
    """The checkpoint's tally deleted; while saved traces it would count remain, the time is kept (CLEARED) so that
    neither the next server's catch_up nor a running one's queue counts them back. No folder made where there was
    none. Whether there was a tally."""
    d = models.model_dir(model)
    kept, had = d.is_dir(), _clear(tally_path(model))
    ckpt, of = models.checkpoint_of(model), models.checkpoint_lookup()
    if kept and any(counted(e) and of(e.get("model")) == ckpt for e in read_index()):
        _mark(d, time.time())
    return had


def _mark(d: Path, t: float) -> None:
    d.mkdir(parents=True, exist_ok=True)
    (d / CLEARED).write_text(json.dumps(dict(time=t)))


def _cleared(d: Path) -> float:
    try:
        return float(json.loads((d / CLEARED).read_text())["time"])
    except (OSError, ValueError, KeyError, TypeError):
        return 0.0


def cleared_at(model: str) -> float:
    """When the checkpoint's tally was last cleared (0: never, or rebuilt since)."""
    return _cleared(models.model_dir(model))


def _after(entry: dict, since: float) -> bool:
    """A trace the last clear (at ``since``, 0: none) leaves countable: saved after it."""
    return not since or entry.get("time", 0) > since


def move(served: str, checkpoint: str) -> bool:
    """``model link``: a served name's own tally (counted while it was a checkpoint of its own) added into
    ``checkpoint``'s, then deleted; its clear, if later than ``checkpoint``'s, kept as ``checkpoint``'s (the copy's
    old traces stay uncounted; so do ``checkpoint``'s own from before it, not yet counted). Whether there was one."""
    src, dst = (models.models_dir() / n / FILE for n in (served, checkpoint))
    if _cleared(src.parent) > _cleared(dst.parent):
        _mark(dst.parent, _cleared(src.parent))
    (src.parent / CLEARED).unlink(missing_ok=True)
    if not src.exists():
        return False
    with config.file_lock(dst.with_suffix(".lock")), config.file_lock(src.with_suffix(".lock")):
        mine, old = _stored_or_none(src), _stored_or_none(dst)
        if mine is not None and (old is None or old.L == mine.L):
            _save(dst, mine, old)
    return _clear(src)


def size(model: str) -> dict:
    """The tally's tokens, traces and bytes (all 0 without one)."""
    path = tally_path(model)
    st = _stored_or_none(path)
    if st is None:
        return dict(checkpoint=models.checkpoint_of(model), tokens=0, traces=0, bytes=0, path=str(path))
    return dict(checkpoint=models.checkpoint_of(model), tokens=st.N, traces=len(st.ids), bytes=path.stat().st_size,
                path=str(path))


class Updater:
    """Counts each saved trace into the tally from a thread of its own, while ``busy()`` is false. The server's busy
    check (live.py) sees traced and steered requests only: an update may run beside an untraced chat (measured: a
    2.3 ms gap in its stream). The first failure is logged in full, later ones in one line; none reaches the save."""

    IDLE_WAIT = 0.5

    def __init__(self, busy: Callable[[], bool] = lambda: False):
        self.busy = busy
        self._q: queue.Queue = queue.Queue()
        self._thread: Optional[threading.Thread] = None
        self._failed = False
        self._lock = threading.Lock()

    def submit(self, entry: dict) -> None:
        try:
            if not counted(entry):
                return
            catch_up(entry["model"], self)
            self._q.put(dict(entry))
            with self._lock:
                if self._thread is None:
                    self._thread = threading.Thread(target=self._run, name="metalscope-tally", daemon=True)
                    self._thread.start()
        except Exception:
            log.exception("metalscope: the expert tally skipped %s", entry.get("id"))

    def _run(self):
        while True:
            try:
                entry = self._q.get(timeout=5)
            except queue.Empty:
                with self._lock:                  # a submit from now on starts another thread
                    if self._q.empty():
                        self._thread = None
                        return
                continue
            while self.busy():
                time.sleep(self.IDLE_WAIT)
            try:
                add(entry)
            except Exception:
                if not self._failed:
                    log.exception("metalscope: the expert tally skipped %s", entry.get("id"))
                else:
                    log.warning("metalscope: the expert tally skipped %s", entry.get("id"))
                self._failed = True
            finally:
                self._q.task_done()

    def drain(self, timeout: float = 10.0) -> None:
        """Wait until every entry queued is counted or skipped (tests); not for the thread's idle exit."""
        end = time.time() + timeout
        while time.time() < end and self._q.unfinished_tasks:
            time.sleep(0.01)


UPDATER: Optional[Updater] = None   # the server's (live.py): catch_up queues on it
CATCH_UP = 200
_CAUGHT: set = set()


def catch_up(model: str, on: Optional[Updater] = None) -> None:
    """Once per checkpoint and data home in this process (its first tally read or update): the newest CATCH_UP saved
    traces the tally would count but has not, from after its last --clear, queued on ``on`` (the server's UPDATER),
    oldest first. ``--rebuild`` counts all."""
    key, on = (str(config.home()), models.checkpoint_of(model)), on or UPDATER
    if on is None or key in _CAUGHT:
        return
    _CAUGHT.add(key)
    st, of = stored(model), models.checkpoint_lookup()
    have, since = st.ids if st else set(), cleared_at(model)
    todo = [e for e in read_index() if counted(e) and e["id"] not in have and of(e.get("model")) == key[1]
            and _after(e, since)][:CATCH_UP]
    for e in reversed(todo):
        on.submit(e)


# -- scoring ----------------------------------------------------------------------------------------------------------


@dataclass
class Layer:
    """One layer of one source, scored: its counts (expert, token, count per entry), the score and n per expert, each
    entry's lift, the co-fire matrix, and the ranking."""
    source: str
    E: int
    N: int
    traces: int
    e: np.ndarray
    t: np.ndarray
    c: np.ndarray
    score: np.ndarray
    ne: np.ndarray
    lift: np.ndarray
    co: np.ndarray
    against: Optional[str] = None
    order: list = field(default_factory=list)
    _tops: dict = field(default_factory=dict)

    @property
    def mean_load(self) -> float:
        return K_TOP * self.N / max(self.E, 1)

    def tops(self, x: int, n: int = 10) -> list[tuple[int, float, int]]:
        """Expert ``x``'s tokens by lift (at least MIN_COUNT of each): (token id, lift, count)."""
        if not self._tops:
            idx = np.where(self.c >= MIN_COUNT[self.source])[0]
            idx = idx[np.lexsort((-self.lift[idx], self.e[idx]))]
            ue, first = np.unique(self.e[idx], return_index=True)
            ends = list(first[1:]) + [len(idx)]
            self._tops = {int(a): idx[f:g] for a, f, g in zip(ue, first, ends)}
        return [(int(self.t[i]), float(self.lift[i]), int(self.c[i])) for i in self._tops.get(x, [])[:n]]

    def overlaps(self, x: int) -> list[tuple[int, float, int]]:
        """Same-layer partners of ``x`` by co-fire lift (observed over expected), at least ``min_co`` co-fires:
        (expert, lift, co-fires)."""
        if not (0 <= x < self.E) or self.ne[x] <= 0:
            return []
        row = self.co[x]
        min_co = max(3, int(np.ceil(self.mean_load / 100)))
        b = np.where((row >= min_co) & (self.ne > 0))[0]
        b = b[b != x]
        lift = row[b] * self.N / (self.ne[x] * self.ne[b])
        o = np.lexsort((b, -row[b], -lift))
        return [(int(b[i]), float(lift[i]), int(row[b[i]])) for i in o]



def _score(e, c, E, bg, a):
    ne = np.bincount(e, weights=c, minlength=E)
    p = (c + a * bg) / (ne[e] + a)
    kl = np.bincount(e, weights=p * np.log(p / bg), minlength=E)
    cov = np.bincount(e, weights=bg, minlength=E)
    rest = a * (1 - cov) / (ne + a)
    kl += np.where(rest > 0, rest * np.log(a / (ne + a)), 0)
    kl = np.where(ne >= a, kl, np.nan)
    lift = (c + LIFT_PRIOR) / (ne[e] * bg + LIFT_PRIOR)
    return kl, ne, lift


def _split(k: np.ndarray):
    return (k >> np.uint64(SHIFT)).astype(np.int64), (k & np.uint64((1 << SHIFT) - 1)).astype(np.int64)


def _co_matrix(E: int, keys: np.ndarray, counts: np.ndarray) -> np.ndarray:
    M = np.zeros((E, E), np.int64)
    a, b = (keys >> np.uint64(32)).astype(np.int64), (keys & np.uint64(0xFFFFFFFF)).astype(np.int64)
    ok = (a < E) & (b < E)
    M[a[ok], b[ok]] = counts[ok]
    return M + M.T


def _layer(source, E, N, traces, kc, co, bg_of, a, against=None) -> Layer:
    k, c = kc
    e, t = _split(k)
    c = c.astype(np.float64)
    bg = bg_of(e, t, c)
    score, ne, lift = _score(e, c, E, bg, a) if len(c) else (np.full(E, np.nan), np.zeros(E), np.zeros(0))
    order = [int(x) for x in np.argsort(-np.nan_to_num(score, nan=-np.inf), kind="stable") if not np.isnan(score[x])]
    return Layer(source, E, N, traces, e, t, c, score, ne, lift, _co_matrix(E, *co), against, order)


def _mix(e, t, c):
    """The layer's own token mix P(t), per entry."""
    if not len(t):
        return np.zeros(0)
    pt = np.bincount(t, weights=c)
    return pt[t] / pt.sum()


def score_all(st: Stored, li: int) -> Layer:
    """Layer ``li`` of the stored tally, each expert against the layer's mix."""
    N = int(st.rows[li]) if li < st.L else 0
    return _layer("all", st.E, N, len(st.ids), st.layer(li), st.cofire(li), _mix, floor_of(N, st.E))


def _sum(parts: list) -> tuple:
    """Sparse count tables added."""
    if not parts:
        return _EMPTY
    u, inv = np.unique(np.concatenate([k for k, _ in parts]), return_inverse=True)
    return u, np.bincount(inv, weights=np.concatenate([c for _, c in parts]).astype(np.float64)).astype(np.int64)


def _joined(accs: list) -> Acc:
    """One Acc with the counts of ``accs`` (None skipped), none of them changed."""
    out = Acc()
    for x in filter(None, accs):
        out._grow(x.L)
        out.E, out.N = max(out.E, x.E), out.N + x.N
        for li in range(x.L):
            out.rows[li] += x.rows[li]
            out._kd[li], out._qd[li] = _merge(out._kd[li], x.layer(li)), _merge(out._qd[li], x.cofire(li))
    return out


@dataclass
class Session:
    """One session's replies of a checkpoint (``mine``), each counted once: the ones the stored tally holds merged in
    one Acc (``held``, their ids ``held_ids``: what the reference takes out of the tally), the newest others a reply
    each (``fresh``, trace id -> its counts), older others merged (``apart``, ids ``apart_ids``: never taken out), and
    every trace id read (``read``, those that did not read included). Kept a reply each, the counts grew with every
    reply of a long session; merged, they grow with the (expert, token) pairs it meets."""
    held: Optional[Acc] = None
    fresh: dict = field(default_factory=dict)
    read: set = field(default_factory=set)
    apart: Optional[Acc] = None
    held_ids: set = field(default_factory=set)
    apart_ids: set = field(default_factory=set)

    @property
    def parts(self) -> list:
        return [a for a in (self.held, self.apart, *self.fresh.values()) if a is not None]


def _reference(held: Optional[Acc], li: int, st: Stored) -> tuple:
    """The stored tally's layer ``li`` without the session's replies it holds (``held``): keys, counts, tokens."""
    x = held if held is not None and li < held.L else None
    rk, rc = _merge(st.layer(li), x.layer(li) if x else _EMPTY, -1)
    return rk, rc, max(int(st.rows[li]) - (x.rows[li] if x else 0), 1)


def score_session(s: Session, li: int, st: Optional[Stored]) -> Layer:
    """Layer ``li`` of a session's replies (``session``), each expert against its own usual mix in the stored tally
    ``st`` with the session's replies it holds taken out (one not yet tallied is not); without one, against the
    session's own layer mix (``against`` "session")."""
    mine = [a for a in s.parts if li < a.L]
    N, E = sum(a.rows[li] for a in mine), max([a.E for a in mine] + [st.E if st else 0])
    kc, co = _sum([a.layer(li) for a in mine]), _sum([a.cofire(li) for a in mine])
    a = floor_of(N, E)
    if st is None or li >= st.L:
        return _layer("session", E, N, len(s.read), kc, co, _mix, a, "session")
    rk, rc, n_ref = _reference(s.held, li, st)
    re_, rt = _split(rk)
    g = floor_of(n_ref, E)

    def own(e, t, c):
        V = int(max(rt.max() if len(rt) else 0, t.max() if len(t) else 0)) + 1
        tf = np.bincount(rt, weights=rc, minlength=V)
        vocab = len(np.union1d(np.unique(rt), np.unique(t)))
        pbg = (tf + 0.5) / (tf.sum() + 0.5 * vocab)
        nre = np.bincount(re_, weights=rc, minlength=E)
        k = (e.astype(np.uint64) << np.uint64(SHIFT)) | t.astype(np.uint64)
        j = np.clip(np.searchsorted(rk, k), 0, max(len(rk) - 1, 0))
        cref = np.where(rk[j] == k, rc[j], 0.0) if len(rk) else np.zeros(len(k))
        return (cref + g * pbg[t]) / (nre[e] + g)
    return _layer("session", E, N, len(s.read), kc, co, own, a, "tally")


# -- what the routes read ---------------------------------------------------------------------------------------------

_STORED: "OrderedDict[tuple, Stored]" = OrderedDict()
_SCORED: "OrderedDict[tuple, Layer]" = OrderedDict()
_SESSIONS: "OrderedDict[tuple, Session]" = OrderedDict()
_CACHE_LOCK = threading.Lock()
_SESSION_LOCK = threading.Lock()


def _keep(d: OrderedDict, key, make, n: int):
    with _CACHE_LOCK:
        if key in d:
            d.move_to_end(key)
            return d[key]
    v = make()
    with _CACHE_LOCK:
        d[key] = v
        while len(d) > n:
            d.popitem(last=False)
    return v


def stored(model: str) -> Optional[Stored]:
    """The model's checkpoint's tally as it is on disk now (None without one), kept while the file is unchanged."""
    path = tally_path(model)
    try:
        s = path.stat()
    except OSError:
        return None
    return _keep(_STORED, (str(path), s.st_ino, s.st_mtime_ns, s.st_size), lambda: _stored_or_none(path), 2)


def mine(e: dict, client: Optional[str], conversation: Optional[str]) -> bool:
    """A saved trace of the session: of ``client`` and ``conversation``."""
    return e.get("client") == client and e.get("conversation") == conversation


def session(model: str, client: Optional[str], st: Optional[Stored] = None,
            conversation: Optional[str] = None) -> Session:
    """One session's saved traces of the model's checkpoint (``counted`` ones, ``mine``), each reply counted in memory
    once, new ones added on each call; those the stored tally ``st`` holds merged into ``held``, all but the newest
    SESSION_FRESH of the others into ``apart``. A copy to score: a merge makes a new Acc, never changes one a copy
    has. When the tally no longer holds a reply in ``held`` (a clear, a rebuild, a pruned trace) or now holds one in
    ``apart`` (the catch-up counted it), the session is counted again, so the tally's replies are always the ones
    taken out."""
    key = (str(config.home()), models.checkpoint_of(model), client, conversation)
    have = st.ids if st is not None else set()
    of = models.checkpoint_lookup()
    with _SESSION_LOCK:                                                   # one request adds a trace at a time
        s = _keep(_SESSIONS, key, Session, 4)
        if st is not None and (s.held_ids - have or s.apart_ids & have):
            s = Session()
            with _CACHE_LOCK:
                _SESSIONS[key] = s
        for e in reversed(read_index()):
            if not mine(e, client, conversation) or not counted(e) or e["id"] in s.read or of(e.get("model")) != key[1]:
                continue
            s.read.add(e["id"])                                           # not asked again, read or not
            acc = Acc()
            try:
                if acc.add_trace(Path(e["path"]), e["id"], reply_only=True):
                    acc.compact()
                    s.fresh[e["id"]] = acc
            except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile) as exc:
                log.warning("metalscope: %s not in the session's tally: %s", e["id"], exc)
        done = [i for i in s.fresh if i in have]
        old = [i for i in s.fresh if i not in have][:max(0, len(s.fresh) - len(done) - SESSION_FRESH)]
        for ids, acc, merged in ((done, "held", s.held_ids), (old, "apart", s.apart_ids)):
            if ids:
                setattr(s, acc, _joined([getattr(s, acc), *(s.fresh.pop(i) for i in ids)]))
                merged.update(ids)
        return Session(s.held, dict(s.fresh), set(s.read), s.apart, set(s.held_ids), set(s.apart_ids))


def layer_view(model: str, li: int, client: Optional[str] = None,
               conversation: Optional[str] = None) -> Optional[Layer]:
    """Layer ``li`` scored: ``all`` (the stored tally) without ``conversation``, else that session (``mine``: of
    ``client`` and ``conversation``). None when there is nothing to score (no tally, an empty session)."""
    if li < 0:
        raise ValueError("layer must be 0 or more")
    catch_up(model)
    st = stored(model)
    if conversation:
        s = session(model, client, st, conversation)
        L = max([a.L for a in s.parts], default=0)
        if not L:
            return None
        if li >= L:
            raise ValueError(f"layer must be 0 to {L - 1}")
        key = ("session", str(config.home()), models.checkpoint_of(model), client, conversation, li, len(s.read),
               tuple(s.fresh), len(s.held_ids), st.path if st else None, len(st.ids) if st else 0, st.N if st else 0)
        return _keep(_SCORED, key, lambda: score_session(s, li, st), 4)
    if st is None:
        return None
    if li >= st.L:
        raise ValueError(f"layer must be 0 to {st.L - 1}")
    return _keep(_SCORED, ("all", str(st.path), st.N, len(st.ids), li), lambda: score_all(st, li), 4)


# -- a session's router weight ----------------------------------------------------------------------------------------


@dataclass
class Usage:
    """A session's router weight (``usage``): per MoE layer and expert, the weights summed (``sum``) and the tokens
    that chose it (``hits``), over ``n`` reply tokens of the traces ``ids``; ``read``: every trace id read, those
    without routing included."""
    sum: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)))
    hits: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), np.int64))
    n: int = 0
    ids: list = field(default_factory=list)
    read: set = field(default_factory=set)

    def add(self, s: np.ndarray, h: np.ndarray, n: int, trace_id: Optional[str] = None) -> None:
        L, E = max(self.sum.shape[0], s.shape[0]), max(self.sum.shape[1], s.shape[1])
        if (L, E) != self.sum.shape:
            self.sum, self.hits = (np.pad(x, ((0, L - x.shape[0]), (0, E - x.shape[1]))) for x in (self.sum, self.hits))
        self.sum[:s.shape[0], :s.shape[1]] += s
        self.hits[:h.shape[0], :h.shape[1]] += h
        self.n += n
        if trace_id is not None:
            self.ids.append(trace_id)


def reply_usage(path: Path) -> Optional[tuple]:
    """One saved trace's reply tokens' router weight, as top sums a live reply's (lights.ts Usage): per MoE layer, each
    token's shares (store.expert_shares) divided by their sum, summed per expert, and each expert's hits (a share above
    0); and the reply tokens with routing at some layer. None without routing."""
    meta = json.loads((path / "meta.json").read_text())
    P, n = int(meta["prompt_len"]), len(meta["tokens"])
    rows, routed = [], np.zeros(n, bool)
    with np.load(path / "arrays.npz") as z:
        for l in sorted(int(k.split("/")[1]) for k in z.files if k.startswith("router_ids/")):
            ids = z[f"router_ids/{l}"]
            off = n - ids.shape[0]                                    # records are right-aligned to the tokens
            rec = np.arange(max(P, off, 0), n) - off
            ids = ids[rec].astype(np.int64)
            w = z[f"router_probs/{l}"][rec] if f"router_probs/{l}" in z.files else np.ones(ids.shape, np.float32)
            w = expert_shares(ids, w).astype(np.float64)
            tot = w.sum(1, keepdims=True)
            routed[rec + off] |= tot[:, 0] > 0
            rows.append((ids, np.divide(w, tot, out=np.zeros_like(w), where=tot > 0)))
    if not rows:
        return None
    E = max([int(meta.get("num_experts") or 0)] + [int(ids.max()) + 1 for ids, _ in rows if ids.size])
    s, h = np.zeros((len(rows), E)), np.zeros((len(rows), E), np.int64)
    for li, (ids, share) in enumerate(rows):
        on = share > 0
        s[li] = np.bincount(ids[on], weights=share[on], minlength=E)
        h[li] = np.bincount(ids[on], minlength=E)
    return s, h, int(routed.sum())


_USAGES: "OrderedDict[tuple, Usage]" = OrderedDict()


def usage(model: str, conversation: str, client: Optional[str] = None) -> Usage:
    """The session's (``mine``: ``client`` and ``conversation``) router weight over its saved replies of the model's
    checkpoint that routed, steered ones included (they are the session's), automated runs left out: each trace read
    once and kept summed, new ones added on each call; counted afresh when one counted is gone (pruned). A copy."""
    key = (str(config.home()), models.checkpoint_of(model), client, conversation)
    of = models.checkpoint_lookup()
    entries = [e for e in read_index() if mine(e, client, conversation) and e.get("experts")
               and not is_automated(e.get("client")) and of(e.get("model")) == key[1]]
    with _SESSION_LOCK:
        u = _keep(_USAGES, key, Usage, 4)
        if set(u.ids) - {e["id"] for e in entries}:
            u = Usage()
            with _CACHE_LOCK:
                _USAGES[key] = u
        for e in reversed(entries):                                       # oldest first
            if e["id"] in u.read:
                continue
            u.read.add(e["id"])                                           # not asked again, read or not
            try:
                got = reply_usage(Path(e["path"]))
            except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile) as exc:
                log.warning("metalscope: %s not in the session's usage: %s", e["id"], exc)
                continue
            if got is not None:
                u.add(*got, e["id"])
        return Usage(u.sum.copy(), u.hits.copy(), u.n, list(u.ids), set(u.read))
