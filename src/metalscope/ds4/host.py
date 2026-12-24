"""ds4 as a host of metalscope's shared proxy, capture reader and engine (hosted/): its families, its routes, how its
server is started (`ds4 serve`: ds4-server on a private port, the proxy on the public one) and its server's answers."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Optional

from .. import lookup
from ..hosted import TOKENIZE, Host
from ..hosted.vocab import read_gguf_meta
from .build import BUILD

# The routing rule each ds4 family's router follows (routing.py names), for the trace's meta.routing: what
# router_ids / router_probs mean.
ROUTING = {"qwen4": dict(rule="qwen3_5_moe", shared=1), "deepseek41": dict(rule="deepseek_v4", shared=1)}
# Each family's n-gram lookup, which the patch can leave out (scope lookup false; lookup.Kind). Qwen3.8's PLE:
# bigrams and trigrams, read in the prefill. V4.1's Engram: 2- to 4-grams at layers 1 and 14; its sweep reads no row's
# output head, so ds4 feeds the reply's rows one at a time (0.05-0.06 s a row in the probe of 2026-11-19, M5 Max, disk
# streaming; 0.07 with the head read on each), and under disk streaming a prompt under 256 rows, or a remainder under
# 1,024 after a prefill chunk, too (ds41_prefill_count); its conversation read about 0.01 s a token (35 s at 3,500).
LOOKUP = {"qwen4": lookup.Kind(), "deepseek41": lookup.Kind(ngram=4, row_s=0.07, alone=1023, pace=0.01)}
MAX_LENS = 64        # the layers ds4 reads each lens at, at most (the patch's DS4_SCOPE_MAX_LENS)
MAX_IDS = 256        # logit ids ds4 reads per request (the patch's DS4_SCOPE_MAX_IDS)
MAX_ATTN = 64        # attention sources a layer per request (the patch's DS4_SCOPE_MAX_ATTN)

# The GGUF architectures metalscope's ds4 capture covers, and the family each is (the capture file's names; models.TESTED).
FAMILIES = {"qwen4exp": "qwen4", "deepseek41": "deepseek41"}


def model_shape(path: Path) -> dict:
    """What metalscope needs of a ds4 model's shape, from its GGUF: family
    (FAMILIES), traced layers, streams, width, k, experts."""
    m = read_gguf_meta(path)
    arch = m.get("general.architecture")
    if arch == "qwen4exp":
        return dict(family=FAMILIES[arch], n_layer=int(m["qwen4exp.block_count"]) - int(m.get("qwen4exp.nextn_predict_layers", 0)),
                    n_hc=int(m["qwen4exp.hyper_connection.count"]), n_embd=int(m["qwen4exp.embedding_length"]),
                    k=int(m["qwen4exp.expert_used_count"]), n_expert=int(m["qwen4exp.expert_count"]))
    if arch == "deepseek41":
        return dict(family=FAMILIES[arch], n_layer=int(m["deepseek41.num_hidden_layers"]), n_hc=int(m["deepseek41.hc_mult"]),
                    n_embd=int(m["deepseek41.hidden_size"]), k=int(m["deepseek41.num_experts_per_tok"]),
                    n_expert=int(m["deepseek41.n_routed_experts"]))
    raise ValueError(f"{Path(path).name}: architecture {arch!r}; metalscope's ds4 tracing covers Qwen3.8 "
                     f"(qwen4exp) and DeepSeek V4.1 (deepseek41)")


def _ram() -> int:
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (OSError, ValueError):
        return 128 << 30


class Ds4Host(Host):
    """ds4-server (antirez/ds4 with metalscope.patch): a request's scope options make it record and steer.

    Its proxy's capabilities: a completion's prompt of token ids is fed as given (POST /v1/scope/tokenize makes them);
    a GPU job measures the served model itself (hosted/engine.py), while chat is refused; a reply is answered again
    from one token (the edit); a saved reply is read again without the n-gram lookup (lookup.py). Every model's
    thinking switch is ds4-server's chat_template_kwargs.enable_thinking."""

    name = "ds4"
    server = "ds4-server"
    info_route = "/scope/api/ds4"
    tokenize_route = TOKENIZE
    caps = frozenset({"token_prompts", "measure_served", "edit_at"})
    chat = dict(reasoning=True, thinking_format="qwen-chat-template")
    routing = ROUTING
    lookup = LOOKUP
    jlens = frozenset({"qwen4"})          # ds4 reads no J-lens on V4.1
    max_lens = MAX_LENS
    max_ids = MAX_IDS
    max_attn = MAX_ATTN
    heads = True                          # on the rows with attention (from the prompt's last): "prompt" adds none
    short_sums = "(V4.1 runs layers 20-39 on a prompt's last rows only from 512 tokens, 2,541 with SSD streaming)"
    build = BUILD
    serve_example = "-- --ctx 32768 --ssd-streaming"
    port = 8009
    server_port = 8010
    families = FAMILIES
    covers = "Qwen3.8 Flash Next, DeepSeek V4.1"
    ctx_options = ("--ctx", "-c")
    load_timeout = 1800.0                 # V4.1's first load reads 340 GiB
    # ds4-server's own messages, after its log's timestamp: "1120 03:14:15 ds4-server: unknown option: --x".
    said = re.compile(r"^(?:\d{4} \d\d:\d\d:\d\d )?ds4-server: ")

    def command(self, d: Path, gguf: Path, port: int, extra: list[str]) -> tuple[list[str], Optional[dict]]:
        """ds4-server (started in its checkout: it reads metal/*.metal relative to the working directory), serving the
        model the proxy names, listening on this machine only, where the proxy looks for it, and opening a request's
        scope files only in metalscope's scope directory."""
        # Metalscope's last: ds4-server keeps an option's last value, and has no key, so a --host among the options
        # passed on would open it to other machines, a --port would leave the proxy waiting at ``port`` and a -m would
        # load another model than the one the proxy answers for.
        return [str(self.build.exe(d)), *extra, "-m", str(gguf), "--host", "127.0.0.1", "--port", str(port),
                "--scope-dir", str(self.scope_dir().resolve())], None

    def shape(self, gguf: Path) -> dict:
        return model_shape(gguf)

    def default_args(self, arch: str, gguf: Path) -> list[str]:
        """Qwen3.8's MTP head (faster decoding); V4.1 streams its experts from the SSD when the file is larger than the
        machine can hold (341 GiB on 128 GB)."""
        if arch == "qwen4exp":
            return ["--mtp"]
        if arch == "deepseek41" and gguf.stat().st_size > 0.6 * _ram():
            return ["--ssd-streaming"]
        return []

    def tokenize(self, post, body: dict) -> list[int]:
        return [int(t) for t in post(self.tokenize_route, body)["tokens"]]

    def ready(self, url: str) -> bool:
        """It answers, and answers metalscope's tokenize route: a ds4-server without --scope-dir (or without the patch)
        serves a scoped request as any other."""
        import httpx
        if httpx.get(f"{url}/v1/models", timeout=2.0).status_code != 200:
            return False
        if httpx.post(f"{url}{self.tokenize_route}", json={"text": ""}, timeout=10.0).status_code == 200:
            return True
        raise SystemExit("this ds4-server takes no scope requests (no --scope-dir, or not metalscope's "
                         "build): run `metalscope ds4 install`, then start again")

    def context_length(self, models: dict) -> Optional[int]:
        """ds4-server's --ctx."""
        return (models.get("data") or [{}])[0].get("context_length")

    def max_completion_tokens(self, models: dict) -> Optional[int]:
        return models["data"][0]["top_provider"]["max_completion_tokens"]

    def unembed(self, gguf: Path, ids: list[int]):
        """The tokens' output-head rows from the GGUF and no final norm gain (Flash Next's head reads the mixer output
        directly, as jlens.norm_gain finds on the MLX model)."""
        from ..hosted.vocab import gguf_rows
        return gguf_rows(gguf, "output.weight", ids), None


HOST = Ds4Host()
