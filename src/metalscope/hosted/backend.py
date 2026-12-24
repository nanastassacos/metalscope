"""Traces and steering for a model an engine serves (a ``Host``: ds4, llama.cpp), through the same TraceManager
the oMLX integration uses.

The engine records each forward pass of a traced request into a file (frames.py);
``Run`` follows that file while the request is served and files every forward
as a step (``TraceManager.file_host_step``), so the live stream, the saved
trace and every route work as they do on oMLX. ``HostedTracer`` stands in for the
loaded-model object the manager, the live stream and the routes read.

A row a trace holds nothing for (one the head did not read, a layer the engine does not) is empty: ids -1, NaN, as on
oMLX. What each engine records, and on which rows: docs/capture-format.md ("Values not read").

A traced request reuses the prompt prefix the server already read, as an untraced one does, when it was read under
the same steering: it records the rows it feeds, from the first new prompt token on. Its trace holds the whole
prompt's tokens; the rows before ``meta.read_from`` are empty.

The J-lens is a file the server loads once (frames.write_jlens, ``jlens_file``), the checkpoint's (models.py): a hosted
model linked to the checkpoint oMLX serves too (``metalscope model link``) reads the same vectors, profiles and J-lens.
"""

from __future__ import annotations

import hashlib
import logging
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np

from .. import config, jlens, lookup
from ..jlens import lens_steps
from ..live import MANAGER, Tracer
from . import Host
from .frames import END_WAIT_S, Rewind, ScopeReader, Step, write_jlens

log = logging.getLogger("metalscope")

POLL_S = 0.02


class _Routing:
    def __init__(self, meta: dict):
        self._meta = meta
        self.num_experts = meta["num_experts"]

    @property
    def k(self) -> int:
        return self._meta["k"]

    def fit(self, k: int) -> None:
        """The k a capture's header says (the server's, which an --override-kv can make other than the GGUF's)."""
        self._meta["k"] = k

    def meta(self) -> dict:
        return dict(self._meta)


class HostedTracer(Tracer):
    """What TraceManager, the live stream and the web routes read of a loaded
    model (live.Tracer), for one model the ``host`` serves. No hooks to install: the engine records. ``lens``
    is loaded as ModelTracer loads it (the J-lens the model's name claims)."""

    def __init__(self, host: Host, name: str, tokenizer, family: str, n_layer: int, n_hc: int, n_embd: int,
                 k: int, n_expert: int, gguf: Optional[Path] = None, moe_layers: Optional[list] = None):
        self.host, self.adapter_name, self.engine = host, host.name, host.name
        # the layers that route (the shape's moe_layers: Mistral 5 Nano's 28 of 40); every layer when not given
        self.moe_layers = list(range(n_layer)) if moe_layers is None else list(moe_layers)
        self.name, self.tokenizer, self.family, self.gguf = name, tokenizer, family, gguf
        self.n_layers, self.hc_count, self.n_embd = n_layer, n_hc, n_embd
        routing = dict(host.routing.get(family, dict(rule=family, shared=0)), k=k, exact=True, num_experts=n_expert)
        self.routing = _Routing(routing)
        self.lock = threading.Lock()
        self.lens: Optional[jlens.LensSetup] = None
        self.lens_step = config.LENS_STEP_DEFAULT      # the step a request is sent to read the lenses at (read_layers)
        self._loaded = False

    @property
    def width(self) -> int:
        """A steering vector's width: the whole residual row (every stream)."""
        return self.hc_count * self.n_embd

    @property
    def lookup(self) -> bool:
        """The model's n-gram lookup (the host's: Qwen3.8's PLE, V4.1's Engram on ds4), which the patch can leave
        out (lookup.py)."""
        return self.lookup_kind is not None

    @property
    def lookup_kind(self) -> Optional[lookup.Kind]:
        return self.host.lookup.get(self.family)

    def install(self, manager) -> None:
        """Load the J-lens once (TraceManager.register calls this for every traced request)."""
        if self._loaded:
            return
        with self.lock:
            if self._loaded:
                return
            self.lens = self._load_lens()
            self._loaded = True

    def uninstall(self) -> None:
        pass

    def unembed(self, ids: list[int]):
        """The tokens' output-head rows and the final norm's gain, as the host reads them from the GGUF:
        ModelTracer.unembed's pair."""
        if self.gguf is None:
            raise ValueError(f"{self.name} has no GGUF to read the output head from")
        return self.host.unembed(self.gguf, ids)

    def _load_lens(self) -> Optional[jlens.LensSetup]:
        """The J-lens the model's name claims (jlens.find_for), when every layer is as wide as the model (write_jlens
        refuses any other), with its file's mtime as read (``jlens_file``). Only for the families whose J-lens the
        host's server reads (Host.jlens: on ds4 Qwen3.8, not V4.1; on llama.cpp every family)."""
        if self.family not in self.host.jlens or self.gguf is None:
            return None
        path = jlens.find_for(self.name)
        if path is None:
            return None
        try:
            stamp = (path / "lens.safetensors").stat().st_mtime      # before the read: a lens replaced meanwhile is newer
            lens = jlens.load(path, mlx=False)
            shape = next((tuple(J.shape) for J in lens.jacobians.values() if tuple(J.shape) != (self.n_embd, self.width)), None)
            if shape is not None:
                log.warning("metalscope: %s's J-lens %s is %s, not (%d, %d): not read", self.name, path.name, shape,
                            self.n_embd, self.width)
                return None
            setup = jlens.LensSetup(lens, name=path.name, stamp=stamp)
        except Exception:
            log.exception("metalscope: could not load a Jacobian lens for %s", self.name)
            return None
        log.info("metalscope: Jacobian lens for %s: %s (%d layers)", self.name, path.name, len(lens.layers))
        return setup

    def use_lens_step(self, step: int) -> None:
        """Send the next requests to read the lenses at ``step``'s layers (ModelTracer.use_lens_step)."""
        self.lens_step = step

    def lens_steps(self) -> list[tuple[list[int], list[int]]]:
        """The layers each lens step reads on this model (ModelTracer.lens_steps); none where the host's server reads
        no lens (max_lens 0), so LENS lists no step."""
        return lens_steps(self.lens, self.n_layers) if self.host.max_lens else []

    def read_layers(self) -> tuple[list[int], list[int]]:
        """The layers the J-lens and the logit lens read at the step in use: what a request asks the engine for, the
        deepest ``host.max_lens`` of each (the engine refuses more; the sizes read at most 25 today,
        config.LENS_LARGE_MAX and the last: kept should they grow); none with the lenses off (no lens rows read,
        jlens_file None)."""
        if self.lens_step == config.LENS_OFF or not self.host.max_lens:
            return [], []
        jl, logit = self.lens_steps()[self.lens_step]
        if not self.host.last_layer_read:
            # a J-lens reads its layer's residual, which the capture holds below the last only (the logit lens reads
            # the last as the output)
            jl = [layer for layer in jl if layer < self.n_layers - 1]
        n = self.host.max_lens
        return jl[-n:], logit[-n:]

    def refresh_lens(self):
        """Read the model's lens again (jlens use switched it); the next traced request reads the new one."""
        fresh = self._load_lens()
        with self.lock:
            self.lens = fresh
            self._loaded = True
        return fresh

    # -- what a request sends the engine -----------------------------------------
    def jlens_file(self) -> Optional[Path]:
        """The model's J-lens as the engine reads it (frames.write_jlens): the layers the trace reads (read_layers),
        written once per lens and layer set in the host's scope directory (Flash Next: ~53 MB a layer, ~0.8 GB for 15; at most
        one a lens step; make_served removes the others); None without a J-lens."""
        with self.lock:                  # the lens and its layers as one (refresh_lens swaps the lens)
            setup, layers = self.lens, self.read_layers()[0]
            if setup is None or not layers:
                return None
            # Named by the lens as it was read, not the file as it is now: one replaced since (jlens pull) is written
            # once it is read again (refresh_lens), never under the new file's name.
            key = hashlib.sha1(f"{setup.name}:{setup.stamp}:{layers}".encode()).hexdigest()[:12]
            out = self.host.scope_dir() / f"jlens-{setup.name}-{key}.bin"
            if not out.exists():
                out.parent.mkdir(parents=True, exist_ok=True)
                # The arrays as loaded: write_jlens converts and writes one layer at a time (47 at once: ~2.5 GB).
                write_jlens(out, {l: setup.lens.jacobians[l] for l in layers}, self.width, self.n_embd)
                log.info("metalscope: wrote %s's J-lens for %s (%s)", self.name, self.host.name, out)
        return out


@dataclass
class Run:
    """One traced request: follows the engine's capture file and files each forward."""
    request_id: str
    tracer: HostedTracer
    path: Path
    manager: Any = None   # the TraceManager (default live.MANAGER)
    asked: tuple = ()     # what the request's scope asked for of "lens", "jlens", "attn"
    reader: Optional[ScopeReader] = None
    next_pos: int = 0
    step: int = 0
    prompt_noted: bool = False

    def __post_init__(self):
        self.manager = self.manager or MANAGER
        self.reader = ScopeReader(self.path, self.tracer.host.name)
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._failed: Optional[str] = None      # reading the capture raised (why): nothing more is read
        self._attn: dict = {}     # asked for attention: each row that chose a reply token, by position: whether it had it

    # -- following the file ---------------------------------------------------
    def start(self) -> None:
        self._thread = threading.Thread(target=self._follow, name=f"{self.tracer.host.name}-trace-{self.request_id[:8]}",
                                        daemon=True)
        self._thread.start()

    def stop(self) -> None:
        """The request never reached the server: stop following its file (nothing is saved)."""
        self._stop.set()

    def _follow(self) -> None:
        while not self._stop.is_set():
            self.pump()
            if self.reader.end is not None:
                return
            self._stop.wait(POLL_S)

    def finish(self, served: bool) -> None:
        """The HTTP exchange is over: wait for the engine's END record (it follows the
        response), file what is left and save the trace."""
        # A cancelled request (the client left) still gets the END record once the server notices.
        deadline = time.time() + (END_WAIT_S if served else 10.0)
        while self.reader.end is None and self._failed is None and time.time() < deadline:
            if self._thread is None or not self._thread.is_alive():
                self.pump()     # no follower (never started, or it returned): read here
            time.sleep(POLL_S)
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)
        self.pump()
        prompt = self.reader.prompt or []
        sampled = self.reader.end.sampled if self.reader.end is not None else []
        rt = self.manager.requests.get(self.request_id)
        end = self.reader.end
        if end is None or end.stopped is not None:
            # Saved as partial, with why: its last forwards (and without an end record the reply's tokens) are missing.
            who = self.tracer.host.name
            why = (f"reading {who}'s trace failed: {self._failed}" if self._failed else
                   f"{who} wrote no end record" if end is None else f"{who}'s trace stopped: {end.stopped}")
            log.warning("metalscope: %s for %s; saving what it recorded as partial", why, self.request_id[:8])
            if rt is not None and why not in rt.partial:
                rt.partial.append(why)
        h = self.reader.header
        for kind, got, name in (("lens", h and h.lens, "logit lens"), ("jlens", self.reader.jlens, "J-lens")):
            if h is not None and kind in self.asked and not got and rt is not None:
                # the server traced the reply without it (its log says why: a head it cannot repeat, a J-lens file
                # that is not one for this model)
                rt.partial.append(f"{self.tracer.host.server} read no {name} (its log says why)")
        gap = self._attn_gap(len(prompt))
        if gap and rt is not None:
            rt.partial.append(gap)
        k, server = self.tracer.routing.k, self.tracer.host.server
        if h is not None and h.k != k:
            if h.k:       # the server routes another k than the GGUF says (an --override-kv): its header wins
                log.warning("metalscope: %s routes %d experts a token, its GGUF %d: traces say %d", server, h.k, k, h.k)
                self.tracer.routing.fit(h.k)
            elif rt is not None:
                rt.partial.append(f"{server} read no expert routing (its log says why)")
        if rt is not None and self.reader.inserted:
            # The server put text in the reply that the model did not sample (a tool error after an invalid tool call): the
            # reply holds it, as fed; these are its (position, tokens).
            rt.meta["inserted"] = [list(map(int, x)) for x in self.reader.inserted]
        self.manager.finish(self.request_id, prompt, sampled, self.tracer)

    def _attn_gap(self, P: int) -> Optional[str]:
        """What the reply lacks of the attention it asked for (the server stopped recording it: its log says why): none
        of it, or none after a reply token. Only reply rows past the prompt's last count as lacking it: a prompt sweep's
        last row records none on V4.1."""
        last = max((p for p, has in self._attn.items() if has), default=-1)
        if not any(p >= P and p > last and not has for p, has in self._attn.items()):
            return None
        server = self.tracer.host.server
        return (f"{server} recorded attention up to reply token {last - P + 2} only (its log says why)" if last >= 0 else
                f"{server} recorded no attention (its log says why)")

    def pump(self) -> None:
        if self._failed is not None:      # read once to its error (logged then), not again
            return
        try:
            for st in self.reader.poll():
                self._file(st)
        except Exception as exc:
            log.exception("metalscope: reading %s's capture for %s failed", self.tracer.host.name, self.request_id[:8])
            self._failed = f"{type(exc).__name__}: {exc}"[:200]
            self._stop.set()

    # -- one forward ----------------------------------------------------------
    def _file(self, st) -> None:
        if isinstance(st, Rewind):        # rows from st.pos on are fed again: those replace them
            self.next_pos = min(self.next_pos, st.pos)
            self._attn = {p: has for p, has in self._attn.items() if p < st.pos}
            return
        P = len(self.reader.prompt) if self.reader.prompt is not None else 0
        if P and not self.prompt_noted:
            self.manager.note_prompt(self.request_id, P, prompt=self.reader.prompt, attn="attn" in self.asked,
                                     tracer=self.tracer)     # the prompt event: only with attention to place on it
            self.prompt_noted = True
        # A forward replayed over positions already filed: keep only its new rows.
        a = max(0, self.next_pos - st.pos0)
        if a >= st.T:
            return
        # A step of its own for the prompt's last token, and for every row of a
        # forward the head read whole (a decode step, an MTP verify's kept rows:
        # reply tokens one after another): the live stream takes a multi-row step
        # as prefill (LiveStreamer._process). Other forwards (prompt chunks, a
        # suffix the server appends mid-reply) stay one step.
        if P and st.pos0 <= P - 1 < st.pos0 + st.T:
            own = P - 1 - st.pos0
        else:
            own = 0 if st.R == st.T else st.T
        cuts = sorted({a, *range(max(own, a), st.T), st.T})
        for lo, hi in zip(cuts, cuts[1:]):
            # filed by position: after a rewind, the rows fed again overwrite the ones they replace
            self.manager.file_host_step(self.tracer, self.request_id, self.step, self._records(st, lo, hi),
                                        pos=st.pos0 + lo)
            self.step += 1
        self.next_pos = st.pos0 + st.T

    def _records(self, st: Step, lo: int, hi: int) -> list:
        """Rows lo..hi of a forward as close_step's records: a batch axis of one,
        per-layer kinds stacked [L, 1, T, ...]; rows the head did not read (all
        but the forward's last R) empty; router records at the layers that route (tracer.moe_layers; the capture's -1 /
        NaN at the others, not filed), none when the file reads no routing (0 experts a token: a dense model, or a
        server that could not read it). The head's read-outs and attention (livestream.HEAD_KINDS) only
        for a slice with a row that chose a reply token (the prompt's last on): a prompt chunk's rows are filled in
        when the trace is assembled (live.assemble), never kept."""
        T, L, h = hi - lo, self.tracer.n_layers, self.reader.header
        layers = list(range(L))
        K = h.topk
        # Head row r is forward row st.T - st.R + r; the ones in this slice, as (slice row, r); those from the
        # prompt's last row on chose reply tokens.
        read = [(i - lo, i - (st.T - st.R)) for i in range(max(lo, st.T - st.R), hi)]
        P = len(self.reader.prompt) if self.reader.prompt is not None else 0
        chose = [(t, r) for t, r in read if st.pos0 + lo + t >= P - 1]

        def tail(fill, shape, dtype, value, rows, stacked=0):
            """``value``'s rows (``value[r]`` for each (t, r) of ``rows``) at slice rows ``t``, the others ``fill``:
            [1, T, *shape], or over ``stacked`` layers [stacked, 1, T, *shape] (``value`` [R, stacked, *shape])."""
            a = np.full(((stacked,) if stacked else ()) + (1, T, *shape), fill, dtype=dtype)
            if value is not None:
                for t, r in rows:
                    a[(slice(None),) * bool(stacked) + (0, t)] = value[r]
            return a
        recs = [("input_ids", -1, st.tokens[None, lo:hi].astype(np.int32), None)]
        if h.k:     # 0 experts a token: no router records, so no routing meta
            moe = self.tracer.moe_layers
            recs += [("router_ids", -1, st.experts[moe, None, lo:hi], moe),
                     ("router_probs", -1, st.weights[moe, None, lo:hi], moe)]
        recs += [
            ("hc_stream_norm", -1, st.stream_norm[:, None, lo:hi], layers),
            ("resid_write_norm", -1, st.write_norm[:, None, lo:hi], layers),
        ]
        recs.append(("resid_norm", -1, tail(np.nan, (), np.float32, st.resid_norm, read, L), layers))
        if chose:
            recs += [
                ("logit_ids", -1, tail(-1, (K,), np.int32, st.out_ids, chose), None),
                ("logit_logp", -1, tail(np.nan, (K,), np.float32, st.out_logp, chose), None),
                ("logit_entropy", -1, tail(np.nan, (), np.float32, st.out_entropy, chose), None),
            ]
            for kind, names, ids, logp in (("lens", h.lens, st.lens_ids, st.lens_logp),
                                           ("jlens", self.reader.jlens, st.jlens_ids, st.jlens_logp)):
                for j, layer in enumerate(names):
                    recs += [
                        (f"{kind}_ids", layer, tail(-1, (K,), np.int32, None if ids is None else ids[:, j], chose), None),
                        (f"{kind}_logp", layer, tail(-np.inf, (K,), np.float32, None if logp is None else logp[:, j],
                                                     chose), None),
                    ]
        a = st.attn
        # the forward's last a.NR head rows (every kept row of an MTP verify) among those, as (slice row, attention row)
        rows = [] if a is None else [(t, r - (st.R - a.NR)) for t, r in chose if r >= st.R - a.NR]
        if "attn" in self.asked:
            got = {t for t, _ in rows}
            self._attn.update((st.pos0 + lo + t, t in got) for t, _ in chose)
        if rows:
            na, A, C = len(a.layers), a.src.shape[-1], a.src_all.shape[-1]
            # the weights float16, as oMLX's (livestream.HALF_KINDS): the live events read what the trace keeps
            recs += [("attn_src", -1, tail(-1, (A,), np.int32, a.src, rows, na), a.layers),
                     ("attn_w", -1, tail(np.nan, (A,), np.float16, a.w, rows, na), a.layers),
                     ("attn_ent", -1, tail(np.nan, (), np.float32, a.ent, rows, na), a.layers),
                     ("attn_all_src", -1, tail(-1, (C,), np.int32, a.src_all, rows), None),
                     ("attn_all_w", -1, tail(np.nan, (C,), np.float16, a.w_all, rows), None),
                     ("attn_all_ent", -1, tail(np.nan, (), np.float32, a.ent_all, rows), None)]
            if a.mass is not None:      # where the heads have sinks: each layer row's weight on its keys
                recs.append(("attn_mass", -1, tail(np.nan, (), np.float32, a.mass, rows, na), a.layers))
            if a.hmass is not None:     # ... and each head's, with the heads: [nh, 1, T, H]
                recs.append(("attn_hmass", -1, tail(np.nan, a.hmass.shape[2:], np.float16, a.hmass, rows,
                                                    len(a.hw_layers)), a.hw_layers))
            if a.hw is not None:        # scope attn_heads: each head's weight at attn_src, [nh, 1, T, H, A]
                recs.append(("attn_hw", -1, tail(np.nan, a.hw.shape[2:], np.float16, a.hw, rows, len(a.hw_layers)),
                             a.hw_layers))
        return recs

