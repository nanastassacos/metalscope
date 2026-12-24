"""The hooks on one loaded model (ModelTracer): steering, the capture of traced rows and the step closer. The layers
each lens step reads are jlens.lens_steps. live.TraceManager owns the tracers and the requests they record; what it
reads of a tracer, on every engine, is live.Tracer."""

from __future__ import annotations

import dataclasses
import functools
import logging
import threading
from typing import Optional

import mlx.core as mx

from . import adapters, config, jlens, models
from .jlens import lens_steps
from .adapters import install as install_adapter
from .adapters.generic import d_model, text_model
from .capture import BATCH_MAX_TOKENS, CaptureSession
from .hooks import add_hook
from .live import TraceManager, Tracer
from .lookup import Kind
from .mtp import mtp_decode, packed_rows, window_starts
from .steer import SteerSession

log = logging.getLogger("metalscope")


class ModelTracer(Tracer):
    """Hooks for one loaded model: the steering session, the capture session that records traced rows, and the
    closer that ends each step."""

    def __init__(self, model, name: str, tokenizer):
        self.model, self.name, self.tokenizer = model, name, tokenizer
        self.steer: Optional[SteerSession] = None
        self.capture: Optional[CaptureSession] = None
        self.closer: Optional[CaptureSession] = None
        self.n_layers: Optional[int] = None
        self.adapter_name: Optional[str] = None
        self.lens: Optional[jlens.LensSetup] = None
        self.lock = threading.Lock()
        self.hc_count = 1
        self.install_error: Optional[str] = None   # why install failed (raised until a reload or a settings change)
        self.lens_step = config.LENS_STEP_DEFAULT   # the step the capture config reads the lenses at (use_lens_step)
        self.phase = "decode"   # the forward under way's (rows_for): its decode speed counts decode forwards alone
        self.fresh: list = []   # (a request's parts list, index) its last step filed, still MLX (TraceManager._host)

    @property
    def installed(self) -> bool:
        return self.closer is not None      # hooked last

    @property
    def routing(self):
        """The capture session's routing rule (set by the adapter), or None."""
        return self.capture.routing if self.capture is not None else None

    @property
    def moe_layers(self) -> list[int]:
        return sorted(self.routing.blocks) if self.routing is not None else []

    @functools.cached_property
    def lookup(self) -> bool:
        """The model adds an n-gram lookup to its residual (Flash Next's PLE, a decoder layer's ``ple``): lookup.py."""
        try:
            return any("ple" in layer for layer in text_model(self.model).layers)
        except Exception:
            return False

    @property
    def mtp(self) -> bool:
        """MTP speculative decode: the live stream reads its forwards as windows (mtp.py). Read live: oMLX gives a
        DSpark or DFlash model its drafter after the engine has started, and can take it away."""
        return mtp_decode(self.model)

    @functools.cached_property
    def lens_columns(self):
        """(layer, its lens Jacobian's width) -> the columns of that Jacobian a steer writes (adapters.lens_columns;
        Inkling 2: the running sum's), or None: every column (also when no adapter reads the model)."""
        try:
            return adapters.lens_columns(self.model)
        except Exception:
            return None

    def edit_band(self) -> tuple[int, int]:
        """The layers top's word edit removes over (adapters.edit_band: the workspace band, or Inkling 2's)."""
        return adapters.edit_band(self.model, self.layer_count())

    def layer_count(self) -> int:
        """The layers a trace records (the adapter's count; Inkling 2: its layer visits), before the hooks say. On a
        model no adapter reads, RuntimeError: why the hooks could not be (or cannot be) installed, as ``install``."""
        if self.n_layers:
            return self.n_layers
        if self.install_error is not None:
            raise RuntimeError(self.install_error)
        try:
            return adapters.layer_count(self.model)
        except ValueError as exc:
            raise RuntimeError(self._why(exc)) from None

    def _why(self, exc: Exception) -> str:
        return f"hooks could not be installed on {self.name}: {type(exc).__name__}: {exc}"

    @property
    def lookup_kind(self):
        """Flash Next's PLE: bigrams and trigrams, every row read in its chunks (lookup.Kind's defaults)."""
        return Kind()

    def install(self, manager: "TraceManager") -> None:
        """Every hook, or (when one fails) none: a half-installed tracer would look installed to every later request
        and serve them without a step closer, their traces never filed. A failure is kept and raised again at once
        until the model loads again (a new tracer) or the settings change: a model metalscope cannot hook would
        otherwise retry the whole install, its lens load included, on every request. Only the reason is kept and a new
        exception raised each time (re-raising one object grows its traceback, and keeps every request's frames)."""
        with self.lock:
            if self.installed:
                return
            if self.install_error is not None:
                raise RuntimeError(self.install_error)
            try:
                self._install(manager)
            except Exception as exc:
                self._close_all()
                self.install_error = self._why(exc)
                log.exception("metalscope: %s; its requests are served untraced and steered ones refused until it "
                              "loads again or the settings change", self.install_error)
                raise RuntimeError(self.install_error) from None

    def _install(self, manager: "TraceManager") -> None:
        self.lens = self._load_lens()
        # Steering hooks go on first: hooks run in install order and each
        # sees the previous one's replacement, so the capture sessions
        # below record the steered residual (steer.py).
        # Each session is kept before it hooks in, so a failed install closes whatever hooks it had added.
        self.steer = SteerSession(manager.steer_failed)
        self.steer.install(self.model)
        failed = lambda exc: manager.capture_failed(self, exc)
        session = self.capture = CaptureSession(self._capture_config())
        session.on_error = failed
        session.set_rows([])
        self.adapter_name = install_adapter(session, self.model)
        self.hc_count, self.n_layers = session.hc_count, session.n_layers
        self._record_shape()
        manager.keep_vocab(self)                        # saved once the shape is recorded
        # Last hook on the top-level module: every forward ends a step.
        closer = self.closer = CaptureSession(config.capture_config())
        closer.on_error = failed
        def close(_m, args, kwargs, _out):
            # A traced forward is filed at its first position (a prompt may start past a prefix served from oMLX's
            # cache), its cache's offset: a batch cache's is an MLX array, and reading it waits on the GPU. So it is
            # read for a prefill forward, an MTP window and a request's first forward or any after one left unfiled;
            # a plain decode step starts where the last one ended (pos_end).
            ids = args[0] if args else kwargs.get("input_ids", kwargs.get("inputs"))
            tokens = starts = None
            mtp, owners = self.mtp, self.capture.owners if self.capture is not None else None
            if owners and isinstance(ids, mx.array) and ids.ndim == 2:
                tokens = int(ids.shape[1])
                if mtp or self.phase != "decode" or not manager.positions_known(owners):
                    starts = window_starts(kwargs.get("cache"), tokens, int(ids.shape[0]))
            manager.close_step(self, starts, tokens, mtp)
        def before(_m, args, kwargs, _out):
            # What a decode forward's rows are, before its layers run: the batch's the capture selects from, or others
            # (then nothing of it is recorded); and a long one, whether it is a verify window (oMLX's verify forwards
            # alone ask for the hidden states; a history read again does not) and from which row on it chooses reply
            # tokens. Its cache's offset is read for a long one only: the last forward's work is done by then.
            ids = args[0] if args else kwargs.get("input_ids", kwargs.get("inputs"))
            s = self.capture
            if s is None:
                return
            s.reply_row, s.skip = None, False
            if self.phase != "decode" or not s.owners or not isinstance(ids, mx.array) or ids.ndim != 2:
                return
            B, T = ids.shape
            if packed_rows() or (s.batch is not None and B != s.batch):
                s.skip = True
                manager.lose_forward(s.owners, "a decode forward ran several requests' rows packed in one sequence, "
                                     "unrecorded" if packed_rows() else "a decode forward ran other rows than the "
                                     "batch's, unrecorded")
            elif T > BATCH_MAX_TOKENS and kwargs.get("return_hidden"):
                s.reply_row = manager.reply_row(s.owners, window_starts(kwargs.get("cache"), 0, B), s.rows, T)
        closer.on_close(add_hook(self.model, before, failed, before=True))
        closer.hook(self.model, close)
        log.info("metalscope: hooks installed on %s (%s adapter%s)", self.name, self.adapter_name,
                 ", MTP decode" if self.mtp else "")

    def _record_shape(self) -> None:
        """The served model's shape on its checkpoint's record (models.check_shape: written the first time only), at
        each load's hook install: top's link offer needs it. One of another shape is logged and served as it is,
        the record left alone (ds4's proxy refuses to start on one; a chat model here stays up). Never raises."""
        try:
            shape = models.shape_of(self.n_layers, self.hc_count, d_model(text_model(self.model)))
            models.check_shape(self.name, shape)
        except models.ShapeMismatch as exc:
            log.warning("metalscope: %s; served as it is, its checkpoint's vectors and lens may not fit", exc)
        except Exception:
            log.exception("metalscope: could not record the shape of %s", self.name)

    def _load_lens(self) -> Optional["jlens.LensSetup"]:
        try:
            setup = jlens.setup_for(self.name)
        except Exception:
            log.exception("metalscope: could not load a Jacobian lens for %s", self.name)
            return None
        if setup is not None:
            log.info("metalscope: Jacobian lens for %s (%d layers)", self.name, len(setup.lens.layers))
        return setup

    def unembed(self, ids: list[int]):
        """The tokens' output-head rows [n, d] and the final norm's gain (or None), for a word's lens direction
        (vectors.from_lens; adapters.unembed: Inkling 2's own); HostedTracer reads them from the GGUF."""
        return adapters.unembed(self.model, ids)

    # What the lens sets in a capture config (_capture_config), all swapped together by refresh_lens and use_lens_step.
    LENS_CONFIG_FIELDS = ("jlens", "jlens_topk", "jlens_layers", "logit_lens_layers", "logit_lens_topk")

    def refresh_lens(self) -> Optional["jlens.LensSetup"]:
        """Read the model's lens again (``jlens use`` switched it: another J-lens, or the logit lens) and give it to
        the capture session from its next forward, no reload. The session's config is replaced whole, so a forward
        under way finishes on the old lens; a trace in flight has the old lens's records up to the switch. Before
        the hooks are installed this does nothing: ``install`` reads the lens."""
        if not self.installed:
            return self.lens
        fresh = self._load_lens()
        with self.lock:
            self.lens = fresh
            self._relens()
        return fresh

    def use_lens_step(self, step: int) -> None:
        """Read the lenses at ``step``'s layers (lens_steps) from the next forward, as refresh_lens swaps the lens."""
        if step == self.lens_step:
            return
        with self.lock:
            self.lens_step = step
            self._relens()

    def use_attn(self, on: bool, heads=False) -> None:
        """Record the attention (where the adapter reads it) from the next forward, or not (the settings' ``attn``), and
        with it each head's weight on the sources kept (``attn_heads``: True, "prompt" or False): its hooks go on or
        off with it (CaptureSession.sync_attn)."""
        with self.lock:
            if self.capture is not None:
                attn = config.capture_config().attn if on else 0
                self.capture.config = dataclasses.replace(self.capture.config, attn=attn, attn_heads=on and heads)
                self.capture.sync_attn()

    def records_attn(self) -> bool:
        """The next forward records attention (the setting on, and an adapter that reads it at some layer)."""
        return self.capture is not None and bool(self.capture.attn_layers) and self.capture.config.attn > 0

    def _relens(self) -> None:
        if self.capture is not None:
            cfg = self._capture_config()
            self.capture.config = dataclasses.replace(self.capture.config,
                                                      **{k: getattr(cfg, k) for k in self.LENS_CONFIG_FIELDS})

    def lens_steps(self) -> list[tuple[list[int], list[int]]]:
        """The layers each lens step reads on this model (lens_steps)."""
        return lens_steps(self.lens, self.layer_count())

    def read_layers(self) -> tuple[list[int], list[int]]:
        """The layers the J-lens and the logit lens read at the step in use (none with the lenses off)."""
        return ([], []) if self.lens_step == config.LENS_OFF else self.lens_steps()[self.lens_step]

    def _capture_config(self):
        cfg = config.capture_config()
        jl, cfg.logit_lens_layers = self.read_layers()
        if self.lens is not None:
            # Both lenses: the J-lens beside the logit lens (its J = I case), so top can show either for any
            # reply; all the reads of a step share one LM-head call (capture._lens_reads).
            cfg.jlens, cfg.jlens_topk, cfg.jlens_layers = self.lens.lens.jacobians, 10, jl
        return cfg

    def uninstall(self) -> None:
        with self.lock:
            self._close_all()

    def _close_all(self) -> None:
        """Remove every hook (a failed install's too) and forget the sessions."""
        for s in (self.steer, self.capture, self.closer):
            if s is not None:
                try:
                    s.close()
                except Exception:
                    log.exception("metalscope: closing a hook")
        self.steer = self.capture = self.closer = None
