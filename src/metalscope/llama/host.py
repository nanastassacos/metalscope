"""llama.cpp as a host of metalscope's shared proxy, capture reader and engine (hosted/): its families, its routes, the
options and request fields refused, how its server is started (`llama serve`: llama-server on a private port, one slot
and no prompt cache, METALSCOPE_SCOPE_DIR in its environment; the proxy on the public one) and its server's answers."""

from __future__ import annotations

import logging
import os
import uuid
from pathlib import Path
from typing import Optional

from .. import config
from ..ds4 import host as ds4
from ..hosted import Host
from ..hosted.vocab import read_gguf_meta
from .build import BUILD

log = logging.getLogger("metalscope")

# The GGUF architectures metalscope's llama-server capture covers, and the family each is (the capture file's names,
# its header's family 1, 3, 4, 5 and 6; models.TESTED; ms-scope.cpp MS_ARCHS, which also names the final norm the lenses
# read through). Steering needs build_cvec, which these have (qwen4exp's adds to its 4 streams, n_hc x n_embd wide;
# nemochonk's is the patch's, on its 3 streams the same way).
# Qwen3.8 Flash Next is ds4's qwen4: the same GGUF schema, the same family and capture on both engines. Qwen4 35B A3B
# is the same architecture (qwen4exp: 40 layers, 4 streams of 2048, 8 of 256 experts, its n-gram lookup at layer 1).
# Mistral 5 Nano (nemochonk): 40 layers (its MTP layer left out), 3 streams of 3072, 10 of 512 experts on its MoE layers.
# Muse Glimmer 1.5 (muse-glimmer): 52 dense layers on one stream, three sliding window layers to one full.
ARCHS = {"qwen35": ("qwen35", "Qwen3.5"), "qwen35moe": ("qwen35moe", "Qwen3.6"),
         "qwen4exp": ("qwen4", "Qwen3.8 Flash Next and Qwen4"), "nemochonk": ("nemochonk", "Mistral 5 Nano"),
         "muse-glimmer": ("muse_glimmer", "Muse Glimmer 1.5")}
FAMILIES = {arch: family for arch, (family, _) in ARCHS.items()}
COVERS = ", ".join(name.replace(" and ", ", ") for _, name in ARCHS.values())
# The routing rule each MoE family's router follows (routing.py names), for the trace's meta.routing: Qwen3.6's is
# softmax over the experts, top k, renormalised (build_moe_ffn), with one shared expert beside them; qwen4exp's (Flash
# Next's k 10 of 512, Qwen4 35B's 8 of 256: the header's k) as ds4 reads it; nemochonk's (its own name: routing.py has
# no such rule, and nothing recomputes it) sigmoid scores plus a selection bias, top k, renormalised and scaled (the
# weights sum to 3.16), one shared expert, its router reading the layer's input (the shortcut MoE). llama-server
# records the experts and weights its own graph picked, so each is exact.
ROUTING = {"qwen35moe": dict(rule="qwen3_5_moe", shared=1), "qwen4": ds4.ROUTING["qwen4"],
           "nemochonk": dict(rule="nemochonk", shared=1)}
# Each family's n-gram lookup, which ms-scope leaves out with scope lookup false (llama_set_ple_off): qwen4exp's PLE
# (Flash Next's, Qwen4 35B's), read as on ds4 (its prompt rows in batches, each an output for scope next_lp)
LOOKUP = {"qwen4": ds4.LOOKUP["qwen4"]}
# The families whose thinking llama-server's reasoning budget of 0 was measured to end (chat_of): Mistral 5 Nano's
# (ministral_3: [THINK], [/THINK]). Not Muse Glimmer's: llama.cpp's own muse-glimmer parser gives the budget no thinking
# tags, so it does nothing there; nor a model whose GGUF is not known.
BUDGET_OFF = {"nemochonk"}
MAX_IDS = 256        # logit ids per request (ms-scope.cpp MS_MAX_IDS)
MAX_LENS = 64        # layers each lens reads per request (ms-scope.cpp MS_MAX_LENS)
MAX_ATTN = 64        # attention sources a layer per request (ms-scope.cpp MS_MAX_ATTN)

# llama-server options metalscope does not run it with, each with why (one line); also with _ for - (llama.cpp reads
# --cache_ram as --cache-ram; it takes no --OPTION=VALUE).
_SPEC = "speculative decoding turns on the layer inputs a trace reads, and a rejected draft would be recorded as sampled"
_SOURCE = "metalscope serves the GGUF it is given (-m), and records its shape"
_MMPROJ = "images are not traced yet: metalscope runs llama-server without a multimodal projector (--no-mmproj)"
REFUSED = {
    ("-np", "--parallel"): "metalscope runs one slot (-np 1): the rule against reusing a prompt read under other "
                           "steering knows the slot",
    ("-cram", "--cache-ram"): "metalscope turns the prompt cache off (--cache-ram 0): a prompt read under one steer "
                              "would come back under another",
    ("-kvu", "--kv-unified"): "one slot needs no unified KV buffer, and metalscope runs one",
    ("--slot-save-path",): "a restored slot holds a prompt read under steering metalscope does not know",
    ("--context-shift",): "a context shift moves rows the trace has already recorded",
    ("--spec-type", "--spec-default", "-md", "--spec-draft-model", "--model-draft", "-hfd", "-hfrd", "--spec-draft-hf",
     "--hf-repo-draft", "--fim-qwen-7b-spec", "--fim-qwen-14b-spec"): _SPEC,
    ("--control-vector", "--control-vector-scaled", "--control-vector-layer-range"):
        "metalscope's steering sets the control vector itself and turns it off after each steered request",
    ("-bs", "--backend-sampling"): "sampling on the GPU skips the logits the trace reads its top 10 from",
    ("-hf", "-hfr", "--hf-repo", "-hff", "--hf-file", "-mu", "--model-url", "-dr", "--docker-repo"): _SOURCE,
    ("-mm", "--mmproj", "-mmu", "--mmproj-url", "--mmproj-auto"): _MMPROJ,
    ("--sleep-idle-seconds",): "asleep, llama-server frees the model and loads it again on waking: the capture is "
                               "not checked across that",
}
# Passed first, so an option given wins: a logical batch of 512 rows (the default ubatch's). The layer inputs' host
# buffer is width x batch x 4 bytes a layer, kept for the server's life (pinned on CUDA): at the default 2048, 0.4 GB
# on the 2B and about 2.7 GB for a 64-layer model 5120 wide. A -ub given without a -b gets a -b as large (first()). On
# a model that routes, a decode must be one ubatch (the routing is read from the last one): a -b without a -ub gets a
# -ub as large (first(); a larger ubatch, so a larger compute buffer), and a -b above the -ub is refused
# (check_options).
FIRST = ["-b", "512"]
# Passed last, after the options given: the model, this machine only, one slot, no prompt cache, no projector, and
# no web page of another site (llama-server answers every origin by default; "localhost" lets only its own pages in,
# and there are none: no web UI, no slots page).
LAST = ["--host", "127.0.0.1", "-np", "1", "--cache-ram", "0", "--no-mmproj", "--cors-origins", "localhost",
        "--no-webui", "--no-slots"]
# llama-server's environment holds no option: llama.cpp reads every option from LLAMA_ARG_* too, and these.
ENV_PREFIX = "LLAMA_ARG_"
ENV_DROPPED = ("LLAMA_SERVER_SLOTS_DEBUG",)
# llama.cpp applies these before the command line; the user's one is moved aside by XDG_CONFIG_HOME, the system's
# cannot be (ready() checks what it can, but not the control vector, so it is refused).
SYSTEM_CONFIG = Path("/etc/llama.cpp/config.ini")
# Request fields no client may set (top level and in extra_params, which llama-server merges into the body on
# /v1/messages and /v1/responses): scope (only the proxy sets it), backend_sampling (sampling on the GPU, past the
# logits the capture reads).
DROPPED = ("scope", "backend_sampling")


# A Flash Next GGUF llama.cpp's converter made has it; ds4's own file does not, and llama.cpp's reader refuses that file
_ROPE_SECTIONS = "qwen4exp.rope.dimension_sections"


def unservable(path: Path, meta: Optional[dict] = None) -> Optional[str]:
    """Why llama-server cannot load ``path`` though metalscope covers its architecture: ds4's own Flash Next GGUF;
    None."""
    m = meta if meta is not None else read_gguf_meta(path, (_ROPE_SECTIONS,))
    if m.get("general.architecture") == "qwen4exp" and _ROPE_SECTIONS not in m:
        return (f"{Path(path).name} is ds4's Flash Next GGUF (it has no {_ROPE_SECTIONS}), which llama.cpp does not "
                f"load: serve it with metalscope ds4, or give llama a GGUF made by llama.cpp's converter")
    return None


def model_shape(path: Path) -> dict:
    """What metalscope needs of a llama.cpp model's shape, from its GGUF: family (FAMILIES), traced layers (the MTP
    layers left out, as llama.cpp's n_layer), streams (Flash Next's 4: ds4's reading of the same schema; Nano's 3),
    width; experts a token (k, a family that routes: ROUTING; else 0) and a layer; and where not every layer routes,
    ``moe_layers``, those that do (Nano: the layers whose expert_feed_forward_length is not 0). A capture's header
    says the k the server routes with (an --override-kv can change it): it wins."""
    m = read_gguf_meta(path, (_ROPE_SECTIONS, *(f"{a}.{key}" for a in FAMILIES
                                                 for key in ("expert_used_count", "expert_feed_forward_length"))))
    arch = m.get("general.architecture")
    if arch not in FAMILIES:
        raise ValueError(f"{Path(path).name}: architecture {arch!r}; metalscope's llama.cpp tracing covers "
                         + ", ".join(f"{name} ({a})" for a, (_, name) in ARCHS.items()))
    why = unservable(path, m)
    if why:
        raise ValueError(why)
    if arch == "qwen4exp":
        return ds4.model_shape(path)
    routes = FAMILIES[arch] in ROUTING
    if routes and f"{arch}.expert_used_count" not in m:
        raise ValueError(f"{Path(path).name}: a {arch} GGUF without {arch}.expert_used_count")
    if routes and isinstance(m[f"{arch}.expert_used_count"], list):
        raise ValueError(f"{Path(path).name}: {arch}.expert_used_count is a list (one per layer); metalscope reads "
                         f"one number, the experts every routing layer uses")
    n_layer = int(m[f"{arch}.block_count"]) - int(m.get(f"{arch}.nextn_predict_layers", 0))
    shape = dict(family=FAMILIES[arch], n_layer=n_layer, n_hc=int(m.get(f"{arch}.hyper_connection.count", 1)),
                 n_embd=int(m[f"{arch}.embedding_length"]), k=int(m[f"{arch}.expert_used_count"]) if routes else 0,
                 n_expert=int(m.get(f"{arch}.expert_count", 0)))
    ff = m.get(f"{arch}.expert_feed_forward_length")
    if routes and isinstance(ff, list) and not all(ff[:n_layer]):
        shape["moe_layers"] = [l for l, f in enumerate(ff[:n_layer]) if f]
    return shape


def refused(args: list[str]) -> Optional[str]:
    """The first option in ``args`` metalscope does not run llama-server with, as its one line; None."""
    for a in args:
        opt = a.replace("_", "-") if a.startswith("--") else a
        for opts, why in REFUSED.items():
            if opt in opts:
                return f"llama-server {opt} is refused: {why}"
    return None


def batches(args: list[str]) -> dict:
    """The batch (``b``) and ubatch (``ub``) sizes ``args`` give, as given (llama.cpp keeps an option's last value)."""
    got = {}
    for i, a in enumerate(args):
        key = {"-b": "b", "--batch-size": "b", "-ub": "ub", "--ubatch-size": "ub"}.get(a.replace("_", "-"))
        if key:
            got[key] = args[i + 1] if i + 1 < len(args) else None
    return got


def first(args: list[str], gguf: Path) -> list[str]:
    """The options passed before ``args``: FIRST; for a -ub without a -b, a -b as large (llama.cpp caps the ubatch at
    the batch); for a -b without a -ub on a model that routes, a -ub as large (a decode one ubatch, its rows the
    batch's)."""
    got = batches(args)
    if got.get("ub") and "b" not in got:
        return ["-b", got["ub"]]
    if got.get("b") and "ub" not in got and model_shape(gguf)["k"]:
        return ["-ub", got["b"]]
    return FIRST


def efforts_of(props: dict) -> tuple:
    """The served chat template's reasoning efforts (/props)."""
    return tuple((props.get("chat_template_caps") or {}).get("reasoning_effort_levels") or ())


def chat_of(props: dict, family: Optional[str] = None) -> dict:
    """The served model's thinking controls (/props): the thinking switch where the template reads one
    (omlx.backend.chat_format's rule). Mistral 5 Nano's reads none and thinks at its efforts (low, high, max: no off;
    "none" is dropped by llama-server and the template then defaults to high); its thinking off is llama-server's own
    reasoning budget of 0 (``off_fields``; --reasoning-budget: "0 for immediate end"), which ends the thinking as soon
    as it opens, on a chat format with thinking tags (Nano's ministral_3: [THINK], [/THINK]). A family not in
    BUDGET_OFF (Muse Glimmer; an unknown one) has none: its thinking has no off, only its lowest effort
    (grade.thinks_anyway)."""
    switch = "enable_thinking" in (props.get("chat_template") or "")
    budget = not switch and efforts_of(props) and family in BUDGET_OFF
    return dict(reasoning=True, thinking_format="qwen-chat-template" if switch else None,
                **({"off_fields": {"reasoning_budget_tokens": 0}} if budget else {}))


class LlamaHost(Host):
    """llama-server (llama.cpp with metalscope.patch, METALSCOPE_SCOPE_DIR in its environment): a request's scope
    object makes it record and steer.

    Its proxy's capabilities: a completion's prompt of token ids is fed as given (the proxy makes them with
    llama-server's /apply-template and /tokenize); a GPU job measures the served model itself (hosted/engine.py), while
    chat is refused: concept learn reads layers 0 to n-2 (the last layer's output is not read) and steers at layers 1
    up (the control vector has no layer 0). The logit lens and the J-lens are read in llama-server, through the model's
    own final norm and head, on every family (a J-lens from `jlens pull` or a linked MLX checkpoint; it is fitted on
    MLX). A MoE model's trace holds its expert routing (ROUTING), every layer of every reply row and the prompt's
    rows at every layer but the last (which runs on the head's rows only: -1 / NaN). The edit (edit_at) as on ds4: a
    word vector from the GGUF's head (unembed), its removal projected out in the control vector, decode-only from the
    prompt's last row; its streamed rest asks for its tokens' bytes (stream_bytes: llama-server replaces a character
    split between the kept tokens and the rest). The thinking switch is
    chat_template_kwargs.enable_thinking; with llama-server's default --reasoning-format the thinking comes back as
    reasoning_content."""

    name = "llama"
    server = "llama-server"
    info_route = "/scope/api/llama"
    tokenize_route = "/tokenize"
    caps = frozenset({"token_prompts", "measure_served", "edit_at"})
    chat = dict(reasoning=True, thinking_format="qwen-chat-template")
    routing = ROUTING
    lookup = LOOKUP
    jlens = frozenset(FAMILIES.values())
    max_lens = MAX_LENS
    max_ids = MAX_IDS
    max_attn = MAX_ATTN
    last_layer_read = False
    steer_from = 1
    # each chunk's bytes, in its logprobs; the thinking marks and tool call openers in the text though control tokens
    # (config.PRESERVED_TOKENS)
    stream_bytes = {"n_probs": 1, "post_sampling_probs": True, "preserved_tokens": config.PRESERVED_TOKENS}
    timed_jobs = False
    build = BUILD
    serve_example = "-- -c 32768 -ngl 99"
    port = 8011
    server_port = 8012
    families = FAMILIES
    covers = COVERS
    ctx_options = ("-c", "--ctx-size")

    gguf: Optional[Path] = None       # the model start passed (-m): ready() checks llama-server serves it

    def command(self, d: Path, gguf: Path, port: int, extra: list[str]) -> tuple[list[str], Optional[dict]]:
        """llama-server from its build: metalscope's defaults (first()), the options passed on, then metalscope's own
        (LAST), so they win (llama.cpp keeps an option's last value). Its environment holds no option (env) and opens
        a request's scope files only in metalscope's scope directory."""
        self.check_options(extra, gguf)
        self.gguf = gguf
        env = self.env(dict(os.environ))
        for k in sorted(set(os.environ) - set(env)):
            log.warning("metalscope: %s left out of llama-server's environment (options go after --)", k)
        return [str(self.build.exe(d)), *first(extra, gguf), *extra, "-m", str(gguf), "--port", str(port), *LAST], env

    def scope_dir(self) -> Path:
        """Resolved: llama-server takes a scope's paths only absolute (and compares them resolved)."""
        return super().scope_dir().resolve()

    def env(self, environ: dict) -> dict:
        """llama-server's environment: ``environ`` without any option (LLAMA_ARG_*, ENV_DROPPED), the user's llama.cpp
        config file moved aside (XDG_CONFIG_HOME, an empty folder of metalscope's), the scope directory set."""
        env = {k: v for k, v in environ.items() if not k.startswith(ENV_PREFIX) and k not in ENV_DROPPED}
        config_home = self.home() / "config"
        config_home.mkdir(parents=True, exist_ok=True)
        env.update(XDG_CONFIG_HOME=str(config_home), METALSCOPE_SCOPE_DIR=str(self.scope_dir()))
        return env

    def shape(self, gguf: Path) -> dict:
        return model_shape(gguf)

    def family_of(self, gguf) -> Optional[str]:
        """The family of the GGUF at ``gguf`` (model_shape's); None where it is not given or not read."""
        try:
            return self.shape(Path(gguf))["family"] if gguf else None
        except (OSError, ValueError, KeyError):
            return None

    def unservable(self, gguf: Path) -> Optional[str]:
        return unservable(gguf)

    def check_options(self, args: list[str], gguf: Optional[Path] = None) -> None:
        why = refused(args)
        if why:
            raise SystemExit(why)
        got = batches(args)
        try:
            b, ub = int(got["b"]), int(got["ub"])
        except (KeyError, TypeError, ValueError):     # one of them, or none (first() matches it), or not a number
            b = ub = 0
        if b > ub and gguf is not None and model_shape(gguf)["k"]:
            raise SystemExit(f"llama-server -b {b} above -ub {ub} is refused: a trace reads a decode's expert routing "
                             f"from its last ubatch, so a decode must be one (-b at most -ub; a -b alone gets a -ub as "
                             f"large)")
        if SYSTEM_CONFIG.exists():
            raise SystemExit(f"{SYSTEM_CONFIG} sets llama-server options metalscope cannot check (a control vector "
                             "among them): move it aside to serve with metalscope")

    def clean(self, body: dict) -> Optional[str]:
        extra = body.get("extra_params")
        # n above 1 needs a slot each: llama-server itself refuses it with one (400).
        for d in (body, extra if isinstance(extra, dict) else {}):
            for k in DROPPED:
                d.pop(k, None)
        prompt = body.get("prompt")
        # Several prompts (llama-server: an array with no number in it) would share one scope: one trace file.
        if isinstance(prompt, list) and len(prompt) > 1 and not any(
                isinstance(x, (int, float)) and not isinstance(x, bool) for x in prompt):
            return f"{len(prompt)} prompts in one request: metalscope's llama-server traces one prompt a request"
        return None

    def tokenize(self, post, body: dict) -> list[int]:
        """Text by /tokenize (special tokens' text read as those tokens with ``specials``); a chat body rendered by
        /apply-template (``thinking``: chat_template_kwargs.enable_thinking, else the template's default), then
        tokenized as llama-server tokenizes a chat prompt (its special tokens, BOS where the model has one)."""
        if "messages" in body:
            ask: dict = {"messages": body["messages"]}
            if body.get("thinking") is not None:
                ask["chat_template_kwargs"] = {"enable_thinking": bool(body["thinking"])}
            text, specials, add = post("/apply-template", ask)["prompt"], True, True
        else:
            text, specials, add = body["text"], bool(body.get("specials")), False
        got = post("/tokenize", {"content": text, "add_special": add, "parse_special": specials})["tokens"]
        return [int(t) for t in got]

    def ready(self, url: str) -> bool:
        """Loaded (/health), then as metalscope started it (/props: a config file or a GGUF's sidecar can set what the
        command line did not): one slot, no speculative decoding, no backend sampling, no projector, the model it was
        given; and metalscope's build reading this scope directory: a one-token request with a scope writes its
        capture file. Without the patch or METALSCOPE_SCOPE_DIR the server serves a scoped request as any other (a
        steered reply would come back unsteered with a 200). Its chat template's reasoning efforts kept (efforts)."""
        import httpx
        if httpx.get(f"{url}/health", timeout=2.0).status_code != 200:
            return False
        props = httpx.get(f"{url}/props", timeout=10.0).json()
        self.efforts = efforts_of(props)
        self.chat = chat_of(props, self.family_of(self.gguf or props.get("model_path")))
        params = (props.get("default_generation_settings") or {}).get("params") or {}
        spec = params.get("speculative.types", "none")
        modal = [k for k, on in (props.get("modalities") or {}).items() if on]
        wrong = [f"it runs {props.get('total_slots')} slots, not 1" if props.get("total_slots") != 1 else None,
                 f"it decodes speculatively ({spec}: a draft model or an MTP head it found); {_SPEC}"
                 if spec not in ("none", "") else None,
                 "it samples on the GPU (backend sampling)" if params.get("backend_sampling") else None,
                 f"it reads {' and '.join(modal)} (a projector): {_MMPROJ}" if modal else None,
                 f"it serves {props.get('model_path')}, not {self.gguf}"
                 if self.gguf is not None and props.get("model_path") != str(self.gguf) else None]
        wrong = [w for w in wrong if w]
        if wrong:
            raise SystemExit(f"llama-server is not as metalscope started it: {'; '.join(wrong)}")
        probe = self.runs_dir() / f"ready-{uuid.uuid4().hex}.bin"
        try:
            r = httpx.post(f"{url}/completion", json=dict(prompt="Hi", n_predict=1, temperature=0,
                                                         scope=dict(trace=str(probe))), timeout=60.0)
            ok = r.status_code == 200 and probe.exists()
        finally:
            probe.unlink(missing_ok=True)
        if ok:
            return True
        raise SystemExit("this llama-server takes no scope requests (not metalscope's build, or started without "
                         "METALSCOPE_SCOPE_DIR): run `metalscope llama install`, then start again")

    def context_length(self, models: dict) -> Optional[int]:
        """llama-server's -c (its slot's context)."""
        return ((models.get("data") or [{}])[0].get("meta") or {}).get("n_ctx")

    def max_completion_tokens(self, models: dict) -> Optional[int]:
        return None          # llama-server's -n is not listed (it stops at the context's end: no context shift)

    def unembed(self, gguf: Path, ids: list[int]):
        """The tokens' output-head rows from the GGUF, as llama.cpp loads the head (output.weight, else the tied
        token_embd.weight; a split GGUF's from the split that holds it), and the final norm's gain: output_norm.weight
        as stored (the head multiplies by it; Qwen3.5's converter stored 1 + w); none on Flash Next, whose head reads
        the mixer's output directly (as Ds4Host.unembed). Refused where the lens graph refuses the head
        (ms_head_ready): a bias, a Hadamard-folded head, and here a head with scales (they act inside its matmul; a tied
        head's too, though llama.cpp scales no token_embd: stricter than needed); a head of a type the reader cannot
        dequantise is refused by name (hosted/vocab.gguf_rows)."""
        from ..hosted.vocab import gguf_rows, gguf_tensors
        meta, table = gguf_tensors(gguf)
        head = "output.weight" if "output.weight" in table else "token_embd.weight"
        stem = head.removesuffix(".weight")
        folded = head in (meta.get("prism.hadamard.weight_names") or ()) or (
            head == "token_embd.weight" and meta.get("prism.hadamard.tied_output"))
        why = ("the output head or final norm has a bias" if {"output.bias", "output_norm.bias"} & table.keys() else
               "the output head is Hadamard-folded" if folded else
               "the output head has scales" if {f"{stem}.scale", f"{stem}.input_scale"} & table.keys() else None)
        if why:
            raise ValueError(f"{Path(gguf).name}: {why}: no word vector read from it")
        rows = gguf_rows(gguf, head, ids)
        if FAMILIES.get(meta.get("general.architecture")) == "qwen4":
            return rows, None
        return rows, gguf_rows(gguf, "output_norm.weight", [0])[0]


HOST = LlamaHost()
