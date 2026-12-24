# Backends

Installing metalscope in detail, what works on each model, the backends, where each model's data lives, and updating the engines.

## Install in detail

```bash
uv tool install metalscope
metalscope omlx install                 # the oMLX backend: hook into oMLX.app (then metalscope omlx restart)
metalscope doctor                       # check every piece

# the ds4 backend: its proxy's dependencies, then ds4 itself, fetched at the commit the patch is for and built
uv tool install --reinstall "metalscope[ds4]"
metalscope ds4 install

# the llama.cpp backend: the same for llama-server (git and cmake)
uv tool install --reinstall "metalscope[llama]"
metalscope llama install

# concept pull from Hugging Face (huggingface_hub)
uv tool install --reinstall "metalscope[share]"
```

An extra is added by installing the tool again with it; name every extra you want each time (`metalscope[ds4,share]`).

`omlx install` writes a `sitecustomize.py`, a link to the package and `installed.json` into
`~/.local/share/metalscope/omlx/`. oMLX's Python runs the file at start, found through `PYTHONPATH`, which only an oMLX
that metalscope opened has; it does nothing outside oMLX.app, and oMLX.app itself is never modified, so the hook
survives oMLX updates. Started from the Dock or at login it runs untraced
until `metalscope omlx restart`, which quits such an app and opens it again. `ds4 install` builds under `~/.local/share/metalscope/ds4/`
(`METALSCOPE_DS4_DIR` elsewhere). Data (traces, lenses, vectors, concepts, settings) lives in `~/.metalscope`
(`METALSCOPE_HOME` elsewhere); what belongs to a model is kept by checkpoint ([Checkpoints](#checkpoints)).

**Who can reach it.** metalscope is meant for a single-user Mac. Its API (`/scope`) and its request headers answer
only this machine's own clients, never a web page of another site; on oMLX with an API key set, the API also needs
that key, as oMLX's own does (`top` and the command line send it). The ds4 and llama.cpp proxies have no
key. The data home is private to your account (0700): traces hold your prompts and replies. See
[SECURITY.md](../SECURITY.md) to report a vulnerability.

**Upgrade and uninstall.**

```bash
uv tool upgrade metalscope        # upgrade: then point the hook at the new package
metalscope omlx install
metalscope omlx restart

metalscope uninstall              # uninstall: back to stock engines, then the tool
uv tool uninstall metalscope
```

`metalscope uninstall` stops the ds4 and llama.cpp servers metalscope started, removes the oMLX hook (its file, its
link and manifest, an earlier metalscope's `.pth`, `~/.local/share/metalscope/run/`) and restarts a running oMLX without it; a piece already gone is
skipped. It also removes a Pi extension an earlier metalscope installed (each `pi list` entry ending in
`metalscope/frontends/pi`, and its `~/.metalscope/cli.json` and `pi.json`). Run it first: once the tool is gone,
nothing removes the hook. (A hook left behind stays silent.) `ds4 stop`, `llama stop`, `omlx uninstall` then
`omlx restart`, and `pi remove PATH` do the same piece by piece.
Left behind on purpose: your data in `~/.metalscope`, and the ds4 and llama.cpp builds in
`~/.local/share/metalscope/ds4` (with its models: hundreds of GB if you downloaded any) and
`~/.local/share/metalscope/llama`.

## What works on each model

What works on each, from `metalscope doctor --live` run on every one. `metalscope doctor` lists, for each model
you have: tested, J-lens, experts, engram, concepts, word edit and attention.

| | Qwen3.5 2B, oMLX | Qwen3.8 27B, oMLX | Qwen3.6 35B, oMLX | Flash Next, oMLX | Qwen4 35B, oMLX | Flash Next, ds4 | Flash Next, llama* | Qwen4 35B, llama | DeepSeek V4.1 Flash, ds4 | Inkling 2 Mini, oMLX | Mistral 5 Nano, oMLX | Mistral 5 Nano, llama | Muse Glimmer 1.5, oMLX | Muse Glimmer 1.5, llama |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A reply traced token by token | yes | yes | yes | yes | yes | yes | yes | yes | yes | yes | yes | yes | yes | yes |
| How sure the model was at each token | yes | yes | yes | yes | yes | yes | yes | yes | yes | yes | yes | yes | yes | yes |
| Logit lens | yes | yes | yes | yes | yes | yes | yes | yes | yes | yes | yes | yes | yes | yes |
| Jacobian lens (J-lens) | yes | no (none fitted) | yes | yes | yes (fitted with `jlens learn`; none ships) | yes | yes | yes (one fitted on oMLX, by `model link`; none ships) | no | yes (fitted with `jlens learn`; none ships) | no (none fitted) | no (none fitted) | no (none fitted) | no (none fitted) |
| More or fewer layers read | yes | yes | yes | yes | yes | yes | yes | yes | yes | yes | yes | yes | yes | yes |
| The experts each token used | no experts | no experts | yes | yes | yes | yes | yes | yes (the expert tally not checked live) | yes | yes | yes (at the 20 recurrent layers not on most reply rows, [oMLX](#omlx)) | yes | no experts | no experts |
| Attention | yes | yes | yes | yes | yes | yes | yes | yes | yes (reply tokens only) | no | yes (its 8 attention layers) | yes (its 8 attention layers) | yes | yes |
| Residual stream views | spikes, largest | spikes, largest | spikes, largest | spikes and largest, each (hc) and (layers) | spikes and largest, each (hc) and (layers) | spikes and largest, each (hc) and (layers) | spikes and largest, each (hc) and (layers) | spikes and largest, each (hc) and (layers) | spikes and largest, each (hc) and (layers) | spikes (raw contribution), spikes (reads) | spikes and largest, each (hc) and (layers) | spikes and largest, each (hc) and (layers) | spikes, largest | spikes, largest |
| Engram inspection | no engram | no engram | no engram | yes | yes | yes | yes | yes | yes (disk streaming only) | no engram | no engram | no engram | no engram | no engram |
| Steering with a concept | yes | yes | yes | yes | yes (pirate calibrated in chat on oQ8e: 0.3 at layer 16) | yes | yes | yes (oMLX's concepts by `model link`; angry at 0.3, layer 8 applied, not calibrated here) | yes | yes | not measured | not measured (a steered request completes) | not measured (a steer changes the reply) | not measured (a steer changes the reply) |
| Word edit (experimental) | yes | no (needs the J-lens) | yes | yes | yes (with the oQ6e lens) | yes | yes | yes (with oMLX's lens) | no (needs the J-lens) | yes (with a fitted J-lens) | no (needs the J-lens) | no (needs the J-lens) | no (needs the J-lens) | no (needs the J-lens; its Q4_K head is not read) |

\* With a GGUF made by llama.cpp's converter (ggml-org's IQ4_NL); ds4's Flash Next file is refused.

The word edit is refused on oMLX for models oMLX reads through its own output parser (DeepSeek V4/V4.1
among them); the board then hides its key. Expert routing is recorded with each model family's own rule
(`routing.py`); an MoE family outside those is recorded approximately and marked so.

Measured: [Inkling 2](#inkling-2), [what it costs](measurements.md#writing-speed), [the jobs](#the-jobs).

## oMLX

```bash
metalscope omlx MODEL                     # start oMLX if it is not running and load MODEL (ds4 stopped first)
metalscope omlx status                    # listening?, served/loaded models, tracing mode
metalscope omlx restart --model ID        # via the admin API (~/.omlx/bin/omlx when it cannot), then load ID
metalscope omlx load ID                   # / unload ID
metalscope omlx settings ID mtp_enabled=true mtp_adaptive_max_depth=4
```

These use the API key in `~/.omlx/settings.json`, never printed. Chat with any client through oMLX as usual;
with tracing on, each reply is saved as a trace, and `metalscope top` follows it as it is written. A single request
can opt in or out with the header `X-Scope-Trace: on | off`, whatever the global mode (`X-Scope-Trace-Client` names the client, `X-Scope-Steer` steers it).

With tracing off nothing is recorded and no hooks are installed. With it on, a trace keeps residual and stream norms
and expert routing at every layer; the top 10 next tokens and the lens readings (the logit lens, and the J-lens
while it is on) go to the live feed. A prompt reads the lenses on its last 64 rows only. What it costs is the [bench table](measurements.md#writing-speed). A traced request
reuses oMLX's prefix cache as any request does (when oMLX keeps one: its SSD cache or a hot cache): its trace
starts where its prefill began (meta `read_from`), the reused rows empty. A steered request reuses none and stores none (oMLX's own `bypass_prefix_cache`).
metalscope is checked with MTP decoding. oMLX's DFlash drafter, which replaces MTP, is not: a trace made under it is
unchecked. With it oMLX 0.8.9 can run several requests' rows packed in one sequence: metalscope records nothing of such a
forward (its rows name no request) and marks each trace partial; a steered request's reply is still served, its steer
stops there and is marked failed.

Qwen4 35B A3B (`mlx-community/Qwen4-35B-A3B-oQ8e-mtp`, 62 GB; oQ4e and oQ6e-mtp measured too) needs
Trust Remote Code for that model alone: its tokenizer and chat rendering are Python shipped with the checkpoint
(`metalscope omlx settings Qwen4-35B-A3B-oQ8e-mtp trust_remote_code=true`). Read the checkpoint's `*.py` files first.
metalscope's GPU jobs (`concept learn`, `jlens learn`) run that Python too only when oMLX's admin API has Trust
Remote Code on for the very path the job loads. Its thinking switch is
`enable_thinking`. Text only: images are not checked on it. With MTP on, tracing costs about what it costs with
MTP off, so run it with MTP on (`mtp_enabled=true`). Its J-lens was
fitted by `metalscope jlens learn NAME --windows 12` on oQ4e (held-out hit@10 0.360 against the logit lens's 0.279;
7-9 min a window, peak 72 GB) and on oQ6e-mtp (0.364; peak 85.5 GB). The served models share one checkpoint
home, its concepts and lenses (it keeps the name of the first one loaded, here oQ4e): link a new served model to it
before its first load (`metalscope model link Qwen4-35B-A3B-oQ8e-mtp Qwen4-35B-A3B-oQ4e`).

Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp`, 54 GB; served on oMLX 0.8.7 and 0.8.9, MTP on) is read as on llama.cpp:
its 3 streams, each layer's write less what the stream keeps of itself, the residual as the head's mix of the
streams, the logit lens through its own head read, routing at its 28 MoE layers (the experts the router returned) and
attention at its 8 attention layers under the indexer's selection. Not recorded: attention at the 32 recurrent
layers (they have none to read), the MTP head's drafts, and routing at the 20 recurrent MoE layers on rows oMLX
runs inside a compiled block, where no hook sees the router. By oMLX's source: 0.8.7 compiles MTP verify windows of 2 to 4 rows
(most reply rows with MTP on; with MTP off every row has its routing); 0.8.9 compiles windows of up to 16 rows and one-token
steps, so with MTP on or off nearly every reply row lacks it there, unless the experts are offloaded. The prompt's rows and
the 8 attention layers have theirs on both. Its template's own "off" only lowers the effort, so with thinking off it
thinks briefly: metalscope's own requests (grading, the concept writer) ask for that and leave room for the thought;
top sends no thinking controls. oMLX's thinking budget of 0 is not used: it writes the close tag alone after the
prompt, and Nano garbles after it. Steering was checked on a
tiny model of its classes only: its effect on Nano is not measured, and it has no J-lens.

Muse Glimmer 1.5 (`Muse-Glimmer-1.5-30B-oQ4e`, 19 GB; served on oMLX 0.8.7 and 0.8.9, no MTP head) is read as on llama.cpp: one stream,
the logit lens through the head's scale and soft-cap, and attention at all 52 layers: the 13 full layers over every
key, the 39 window layers over the 2,048 keys of their sliding window (sources as positions), the layers' mean row
from the full layers alone. A traced reply is the untraced one bit for bit (checked to 7,912 prompt tokens). The
last layer's lens gives the model's top token on every row and its top 10 on 98% (two of oMLX's head kernels round
differently). Its template has no switch for thinking: thinking off sends `reasoning_effort: low`. While a reply
streams, top shows its thinking as answer (its marks are special tokens the feed does not send); the saved reply
splits them. Reading a long prompt traced takes 8 to 10 GB over an untraced read (31 to 32 GB against 22 GB from
30,000 to 100,000 tokens, attention on). No J-lens, no
concepts; a steer changes its reply, its effect is not measured.

## MTP models

Models that oMLX loads with Lightning MTP (multi-token prediction; e.g.
`Jundot/Qwen3.8-Flash-Next-oQ4e-mtp` with `mtp_enabled` in its model settings)
are traced on their own path (`mtp.py`): records are filed by position, so a rejected draft's are overwritten by
the tokens actually emitted. The MTP head's own drafts are not recorded, and its forward is not steered: every
emitted token is checked against the steered model's verify forward. On Qwen4 (row-exact verify; oQ4e and oQ6e)
greedy replies, the word edit's too, were the same tokens as with MTP off; oMLX's fast verify routes (Qwen3.5
family) can diverge. Tracing reads every row of a verify window, rejected drafts too, so it takes a slightly larger
share of the speed than with MTP off (-30% at 20 layers against -28% on Qwen4). A reply that copies its context is
verified in long windows on oMLX 0.8.9 (up to 512 rows on Qwen4, 32 on Muse Glimmer with a drafter; 16 on 0.8.7): each
row is read as any other. Up to 16 rows a window's values are those of one token at a time, bit for bit; past 16 oMLX
uses kernels that round differently, and the model amplifies it (Qwen4 35B, a copied passage: residual norms 0.6% apart
at the median, one row at one layer up to twice; the lens's first pick the same in 84% of reads; the output's top
token the same on every row). The trace shows what was computed: against the engine's own values read without
metalscope, a long window's records are bit-equal. When a request joins others that decode with MTP, oMLX feeds each reply's last token on its
own first: recorded and steered as any other. When it gives MTP up in the middle of a reply it may read the prompt
and the reply so far again; the rows it reads in long chunks keep no attention, the prompt's too, and no lens but
the last 64 rows', and the trace is marked partial. Known gap: DeepSeek V4.1 and ERNIE 5.5 verify each request's
rows on their own and do not say which run; with three or more at once in windows of mixed widths, a forward of some of
them is not recorded: each trace is marked partial, a steered request's steer failed. On a 128 GB Mac Flash Next needs oMLX's
expert offload on (`moe_expert_offload_resident_fraction` 0.75 here); without it oMLX rejects every prompt.

## The ds4 backend

[ds4](https://github.com/antirez/ds4) (antirez; C and Metal) serves Qwen3.8
Flash Next, Qwen4 35B A3B and DeepSeek V4.1 Flash from GGUF files, V4.1 with SSD streaming on
a 128 GB Mac. metalscope works with it the way it works with oMLX: traces, the
live feed, `top` and steering. ds4 records the trace itself (its metalscope patch,
`src/metalscope/ds4/metalscope.patch` here, on top of ds4 9954874): the readings are taken inside each forward's
own GPU work, and the steer is applied there too. `metalscope ds4 serve` starts ds4-server behind a proxy that turns
those readings into traces:

```bash
uv tool install --reinstall "metalscope[ds4]"   # once: the extra
metalscope ds4 install                       # once: ds4 at 9954874 with the patch, built
~/.local/share/metalscope/ds4/download_model.sh qwen38-q4k        # a model (ds4's own script; qwen4-35b-q4k for Qwen4 35B, ds41f-q2 for V4.1)
metalscope model link Qwen3.8-Flash-Next-ds4-q4k Qwen3.8-Flash-Next-oQ4e-mtp   # once: the checkpoint oMLX's served model is, its data and J-lens
metalscope ds4 ~/.local/share/metalscope/ds4/gguf/Qwen3.8-Flash-Next-Q4.gguf --name Qwen3.8-Flash-Next-ds4-q4k
metalscope ds4 stop                          # or: metalscope omlx MODEL (ds4 stopped, MODEL loaded)
```

Serving a model:

- `metalscope ds4 MODEL` serves a model in the background and returns once it answers (`--no-wait`: once it is
  loading). oMLX's loaded models are unloaded first (one fits at a time) and a different ds4 model is stopped.
  `metalscope ds4 serve GGUF` is the same in the foreground (Ctrl-C stops it).
- MODEL is a name ds4 served before (`metalscope status` lists them) or a GGUF file (named `--name`, else the file
  name and -ds4); options after `--` go to ds4-server and are kept for the model. Besides `ds4 install`'s `gguf/`,
  ds4 lists the GGUFs in the folders named in `METALSCOPE_DS4_GGUF`.
- The model runs at its own maximum context (Qwen3.8 Flash Next 262,144, V4.1 1,048,576; `--ctx N` for less). The
  proxy's `/v1/models` reports `--ctx` as `max_model_len`, a client's context window for the model.
- The global mode (`metalscope on`) and the request headers apply as on oMLX. On ds4 the lenses and the top 10 are
  read on reply tokens and a prompt chunk's last token only.
- Qwen4 35B A3B (ds4's own GGUF, `qwen4-35b-q4k`): traced, routed (8 of 256) and steered as Flash Next is, with or
  without `--mtp`. ds4 gives it a presence penalty of 1.5 by default when it is not thinking, and a trace holds the
  model's own output, before the penalty: the token ds4 emits is then not always the trace's top one (4 of 160 in
  one greedy reply; none with `presence_penalty: 0` in the request). It has no J-lens or learned concept on ds4.
- DeepSeek V4.1 Flash (the 1214 Q2 file, `ds41f-q2`; serve it with `-- --ssd-streaming` on 128 GB): 22 tok/s, 19 with `top` watching; ds4 holds about 74 GB at the full context, so oMLX is best stopped (`metalscope omlx stop`: with no model loaded it kept 35 GB here). The 1214 file is another checkpoint than 1017: a J-lens or concepts learned on 1017 are not its own.
- V4.1 runs layers 20-39 on a prompt's last rows only from 512 prompt tokens (2,541 with SSD streaming), traced or
  not: the trace leaves its other prompt rows empty there, and a concept text that long is not measured.
- ds4-server's log is `~/.metalscope/ds4/ds4-server.log`.

Ports and who can reach them:

- `--port` (8009) is the proxy, `--ds4-port` (8010) ds4-server's own. A `--host`, `--port` or `-m` after `--` has no
  effect: metalscope's own come last.
- ds4-server's own port listens on localhost and takes metalscope's capture options (files it writes and reads)
  from any request, so never expose it. The proxy drops a client's, and ds4-server opens those files only inside
  `~/.metalscope/ds4/scope/` (its `--scope-dir`, which `ds4 serve` passes; started without one it refuses them).
- The proxy answers only this machine's own clients: a request a web page of another site sent is refused (403),
  and a POST to `/v1` must say `Content-Type: application/json` (415 otherwise; curl needs the `-H`).

ds4's download script reported a checksum failure for the 1017 V4.1 Q2 file even when the download was complete; the 1214 file was fetched here with `hf download` (SHA-256 72090daa…).

Sharing a model's data with oMLX's served model:

- `metalscope model link Qwen3.8-Flash-Next-ds4-q4k CKPT` makes the ds4 model serve CKPT, the checkpoint oMLX's
  `Qwen3.8-Flash-Next-oQ4e-mtp` is: `metalscope model show Qwen3.8-Flash-Next-oQ4e-mtp` names it, and on a fresh
  install it is that name itself ([Checkpoints](#checkpoints)).
- Link before learning anything on the ds4 name: a name with data of its own (concepts, a lens) is refused.
- The ds4 model then reads the same steering vectors, concept texts, profiles and J-lens, with nothing copied. Its
  norms and calibrations are its own: trace a few unsteered replies on ds4 before steering there, and
  `concept calibrate` there for its calibrated doses.
- The proxy checks the GGUF's shape against the checkpoint's when it starts; restart it after a link.
- `concept learn` works on ds4: it measures the model ds4 serves while the proxy refuses chat. `jlens learn`
  needs oMLX, as it loads its own MLX copy of the model.

## The llama.cpp backend

llama.cpp's `llama-server` serves Qwen3.5 (`qwen35`), Qwen3.6 (`qwen35moe`), Qwen3.8 Flash Next and Qwen4 35B A3B
(both `qwen4exp`), Mistral 5 Nano (`nemochonk`) and Muse Glimmer 1.5 (`muse-glimmer`) GGUFs
behind the same proxy as ds4:
traces, the live feed and steering. Its patch (`src/metalscope/llama/metalscope.patch`, on llama.cpp 3ea58b1, build b13448) reads
each layer's input through llama.cpp's own API and steers with its control vector. The logit lens and the J-lens (one
from `jlens pull` or a checkpoint linked with `metalscope model link`) are read in llama-server through the model's own
final norm and head: on the 2B they match MLX's. `concept learn` measures the model it serves, as on ds4: on the 2B
its vector matches MLX's. On Qwen3.6 a trace holds each layer's expert routing, read from the decode's own graph: on
the 35B the capture equals a reference program's bit for bit. The word edit works as on ds4, on a Mac only (the
word vector is made with MLX). Flash Next is traced on its 4 streams, as on ds4, its lenses read through its head
mixer, steered on every stream, and its n-gram lookup inspected; Qwen4 35B A3B, the same architecture, the same way.
metalscope steers them a direction a stream; the patched llama-server, run by hand, also takes a stock
`--control-vector` (the model's width, added to every stream as upstream's). The Qwen3.6 35B was checked on llama.cpp
918fe46, not on the current pin (3ea58b1). Mistral 5 Nano is read on its 3 streams the same way (family 5), its
lenses through its head read, its experts (10 of 512) on its 28 MoE layers, and steered a direction a stream; upstream's
nemochonk takes no stock `--control-vector`. On it the capture equals a reference program's within float noise, the
routing is the router's (each row's experts whole, weights summing to 3.16), a traced reply equals the untraced one
(prompts of 28, 3,000 and 8,300 tokens), attention is recorded at its 8 attention layers only, and the logit lens equals
its head read outside llama.cpp within 6.3e-5 nats. A steered request completes; steering's effect on it is not
measured, and it has no J-lens. Its 40 blocks are the model card's 72 sublayers (each block an attention or recurrent
sublayer, most with an FFN after it); its raw layer contributions are what a block added. Where llama.cpp attends to
Flash Next's and Qwen4's selected cells by row lists (CPU-only, CUDA, Vulkan and SYCL builds), their attention is not recorded. Metal keeps the mask: on both
models llama-server logs "Flash Attention over K/V rows not supported, set to disabled", and their captures equal the
previous pin's bit for bit. Muse Glimmer 1.5 (family 6, dense, one stream) needs no hook in its llama.cpp model file:
its lenses read through its final norm, head, logit scale and softcap, as its graph does, and equal its output at the
last layer; attention is recorded at all 52 layers, the 39 sliding window layers' sources inside their 2,048-token
window; it is steered as Qwen3.5.

```bash
uv tool install --reinstall "metalscope[llama]"   # once: the extra
metalscope llama install                     # once: llama.cpp at 3ea58b1 with the patch, built (--cuda on Linux)
metalscope llama ~/models/Qwen3.5-2B-Q4_K_M.gguf -- -ngl 99
metalscope llama stop
```

- `metalscope llama MODEL`, `llama serve GGUF`, `--name`, `--ctx` and `--` work as ds4's. The proxy is on 8011,
  llama-server on 8012 (`--llama-port`). `METALSCOPE_LLAMA_DIR` names a build (your own checkout of 3ea58b1 with the
  patch: doctor says how it differs), `METALSCOPE_LLAMA_GGUF` folders of GGUFs to list.
- llama-server's options go after `--`: its environment keeps no `LLAMA_ARG_*`, and your
  `~/.config/llama.cpp/config.ini` is not read (`/etc/llama.cpp/config.ini` is refused: it cannot be turned off).
- metalscope passes first `-b 512` (a trace's layer inputs are held in a buffer of width x batch x 4 bytes a layer,
  kept for the server's life: 0.4 GB on the 2B at llama-server's default 2048); your own `-b` wins, and a `-ub` without
  a `-b` gets a `-b` as large. On a model that routes (Qwen3.6) a decode must be one ubatch (the routing is read from
  its last): a `-b` without a `-ub` gets a `-ub` as large, and a `-b` above the `-ub` is refused. So a `-b` alone there
  also raises the ubatch, which grows llama-server's compute buffer. It passes last: one slot and no prompt cache
  (`-np 1 --cache-ram 0`: a prompt read under one steer is never reused under another), no projector, and no web page
  of another site (`--cors-origins localhost --no-webui --no-slots`). Refused, each with why: `-np`, `--cache-ram`,
  `--kv-unified`, `--slot-save-path`, `--context-shift`, speculative decoding (`--spec-type`, `--spec-default`, `-md`,
  `--spec-draft-hf`, the `--fim-*-spec` presets), `--control-vector*`, `-bs`, `--sleep-idle-seconds`, another model
  source (`-hf`, `-mu`, `-dr`) and a projector (`-mm`, `-mmu`; images are not traced). Started, `/props` must show
  one slot, no speculation, no backend sampling, no projector and the GGUF given.
- The proxy drops `scope` and `backend_sampling` from every request (and from `extra_params`) and refuses several
  prompts in one completion.
- The last layer's output is not read (its norms are empty), and its experts only on the rows the head reads (every
  reply token, a prompt's last row): its other prompt rows have none. With `positions=decode` the prompt's last row is
  read in a decode of its own and steered, as on ds4. A steer is added after layers 1 up: one at layer 0 is refused
  (400, naming the layer), a concept learned elsewhere at layer 0 included (`model link` shares a checkpoint's
  concepts, as on ds4).
- Flash Next: a GGUF made by llama.cpp's own converter (ds4's file is refused by name: llama.cpp does not load it; a
  split GGUF is given by its first file). Measured on ggml-org's IQ4_NL (95 GiB, of which 68.5 GiB is in memory while it
  serves: its per-layer token table, 27 GiB, is read a row per token; oMLX and ds4 hold nothing beside it). After a `concept learn` llama-server's own footprint (macOS `footprint`, which leaves out
  the mapped model file; 1.4 GB when loaded) was about 10 GB, on top of the 71 GB resident, read
  once at the job's end. Its MTP block is not loaded (speculative decoding is refused), and images are not traced. The lookup inspection's first run lets llama-server output every prompt row
  for its life (one reserve: 0.65 GB more footprint after a 699-row pass at `-b 512`; at most 1.02 GB, the logits
  buffer and the head's output in the compute buffer).
- Mistral 5 Nano: ggml-org's MXFP4 GGUF (the released MXFP4 weights as they are, 56 GiB; its MTP layer in the file,
  not loaded). Its template reads no `enable_thinking`: it thinks at the `reasoning_effort` a request sends (`low`,
  `high`, its default, `max`); its thinking comes back in `reasoning_content` and ends at
  `[/THINK]`, which top sees. It has no off, so metalscope's own requests with thinking off send `low` and
  llama-server's reasoning budget of 0 (`reasoning_budget_tokens`), which closes the thinking as it opens (`[THINK]`
  then `[/THINK]`, nothing in `reasoning_content`). Its 8 attention layers' recorded weights are read under its sparse
  attention's top-k mask: above 2,048 cells only the selected ones carry weight (at layer 3 the recorded attention
  equals a server's with the selection off on a short prompt and differs from it at 3,000 and 8,300 tokens). 45.1 tok/s
  untraced, 42.2 traced; llama-server's own memory 0.4 GB loaded, 1.3 GB after a run (the mapped GGUF not counted),
  and 55.7 GiB of the GGUF in memory.
- Muse Glimmer 1.5: Meta's Q4_K GGUF (15.7 GB, text only: no projector). Its template reads no `enable_thinking`:
  it thinks at the `reasoning_effort` a request sends (`low`, `medium`, `high`, `xhigh`, its default). Its thinking
  is a message to itself, in `reasoning_content`. While a reply streams, top shows it as answer, as on oMLX (its marks
  are special tokens the feed does not send); in the saved reply it is thinking from its opening header to the
  answer's (both runs of tokens). It has no off, and
  llama-server's reasoning budget does nothing on its chat format, so metalscope's own requests with thinking off send
  `low`, which still thinks a line. A recorded attention row is the softmax's: its attention output gate scales what
  attention returns, not the weights. A sliding window layer's row covers the keys in its window and sums to 1 over
  them; the layers' mean row is the full layers'. Recording its attention leaves its logits as they are, bit for
  bit (prompts of 32 to 8,000 tokens).
  30.4 tok/s untraced, 28.4 traced (daytime); llama-server's own memory 0.45 GB loaded, 1.2 GB after a run, and
  14.6 GiB of the GGUF in memory.
- Qwen4 35B A3B: measured on ggml-org's Q4_K_M (36 GB) and Q8_0 (59 GB); its `mtp-*.gguf` is not used and its vision
  tower not loaded. Its J-lens is one fitted on oMLX: `metalscope model link <the GGUF's served model> <the oMLX
  checkpoint>` shares it and the concepts, and `doctor --live` passes with the linked lens on both files (none ships).
- The edit: the word vector reads the GGUF's output head (`output.weight`, or the tied `token_embd.weight`; F32, F16,
  BF16, Q8_0, Q6_K or IQ4_NL; from the split that holds it) and its final norm's gain (none on Flash Next, whose head
  reads its mixer's output); a head with a bias, scales or Hadamard folding gives none (400). A head of another type
  still shows the edit, and its word vector is a 400 naming the ggml type. The removal is
  projected out in llama.cpp's control vector before its add. The rest of the reply asks llama-server for its tokens'
  bytes, so a character split at the edit reaches the client whole; that sorts the candidates left after sampling each
  token (greedy, it asks `top_k` 1: one; with `top_k`, `top_p` and `min_p` all off, the whole vocabulary).
- `concept learn` and `concept calibrate` work as on ds4: learn measures the served model while the proxy refuses
  chat. Its vector has every layer but the last, and its steer layer is picked from every 4th layer from 4
  (`--sweep-layers` from 1 to the last but one). Measured with its calibration: Qwen3.5 2B 20 min, Qwen3.6 35B 51 min,
  Flash Next 54 min (the learn's plan says these); the job's widget shows no time left, as its phases' shares
  were not measured on llama.
- A request's `reasoning_effort` reaches the chat template where the template has
  effort levels (llama-server's `/props`): the level of the same name, else the nearest (Flash Next's low, medium and
  xhigh: minimal and low go as low, high as xhigh). Without it Flash Next thought at xhigh whatever the client asked.
- llama-server's log is `~/.metalscope/llama/llama-server.log`; it opens scope files only in
  `~/.metalscope/llama/scope/` (`METALSCOPE_SCOPE_DIR`).

### Left out on llama.cpp, and why

Left out on purpose (the trace or the steer would be wrong with it):

| Left out | Why |
|---|---|
| Speculative decoding, Flash Next's MTP block included | It turns on the layer inputs a trace reads, and a rejected draft would be recorded as sampled. So Flash Next runs without MTP here. |
| The saved-prompt cache (`--cache-ram`), more than one slot, slot files, context shift | A prompt read under one steer must never be reused under another. The patch keys the one slot by its steer; these keep or move prompt states outside that key. A conversation still reuses its own prefix turn to turn. |
| Backend sampling | Sampling on the GPU skips the logits the trace reads each token's top 10 from. |
| ds4's own Flash Next GGUF | llama.cpp does not load it (it lacks metadata the converter writes), and reading it would mean patching llama.cpp's loader for one file. A GGUF from llama.cpp's converter works. |

Not possible through llama.cpp's API as it is:

| Left out | Why |
|---|---|
| A steer at layer 0 | A control vector is added after layers 1 and up. |
| The last layer's residual | The layer-input API has no entry for the last layer's output. Its logit lens is the model's real output, which is in the trace. |
| Experts on the last layer's prompt rows | Read only on the rows the head reads (every reply token, a prompt's last row). |

Not built or not measured:

| Left out | Why |
|---|---|
| Images | Image chunks decode at a second site in llama-server that the patch does not cover: a projector is refused. |
| DeepSeek V4.1 and Inkling 2 | Neither was run, and their steering needs its own work in llama.cpp. |
| Steering's effect on Mistral 5 Nano | A steered request completes; whether a steer moves its reply, `concept learn` and the word edit on it were not run. It has no J-lens. |
| Steering's effect on Muse Glimmer 1.5 | A steer changes its reply; `concept learn` was not run, and `concept calibrate` does not know its chat format. It has no J-lens. |
| The word edit on Muse Glimmer 1.5 | Its head is Q4_K, which the word vector's reader does not cover (a 400 naming the type). |
| Muse Glimmer's tool calls in top | A call after a message to itself shows as thinking: top's thinking ends at the answer's header. |
| Time left in the job widget | The phases' shares of a `concept learn` were not measured on llama; the totals are shown. |
| The word edit off a Mac | Its word vector is computed with MLX. |
| A head stored in another quantisation | The reader covers F32, F16, BF16, Q8_0, Q6_K and IQ4_NL; others are refused by name. |
| Linux and CUDA | Not run. `llama install --cuda` exists and is untested; every number here is from a Mac. |
| Long contexts beyond a read | Flash Next runs at its full 262,144 context (9 GB beside the model; a 250k-token conversation read, traced and inspected). Steering, a concept job or a long agent session at that depth: not run. |

## Checkpoints

A steering vector is a direction in a model's residual stream, so it belongs
to the model, not to the backend or quantisation serving it: directions, the
texts they were learned from, concept profiles and lenses are kept under the model's **checkpoint**
(`src/metalscope/models.py`). What depends on the engine and quantisation is
kept per **served model**: the norms that turn a dose into a size
(each served model's typical residual size per layer, from its own unsteered traces,
so `dose 0.4` is the same relative push on every engine) and the
calibrations (measured in conversation through that served model). Nothing falls back
from one served model to another: one with no unsteered traces of its own has no
norms, and steering it says so.

What was learned on a checkpoint is in its folder, including the texts each concept was learned from. Between
models only the description of a concept of yours is shared: each model writes its own texts from it.

```
~/.metalscope/models/<checkpoint>/
    checkpoint.json              {name, shape: {n_layers, width, hc, d_model}, served: [...], lens, jlens}
    experts-tally.npz            the expert tally (metalscope experts tally)
    concepts/<concept>/
        concept.json, pos.txt, neg.txt, task.json, writing.json   the texts it was learned from and how they were made
        vector.safetensors (vector.json), profile.json, generation files
        <served>/                calibration.json (it fits the profile), replies.jsonl, grades.json
    served/<served>/
        norms.json               its norms (metalscope vector norms SERVED)
        plain-chats/             the unsteered calibration conversations, reused by every concept
    lenses/<name>/               a J-lens; checkpoint.json names the one it reads
    fits/<fit id>/               a jlens learn fit in progress (lens-<served>-<corpus id>)
~/.metalscope/concepts/<concept>/concept.json   a concept of yours: {name, description} (none for a shipped one)
~/.metalscope/trash/<YYYYMMDD-HHMMSS>-<concept>-<checkpoint>/   a deleted concept's folder on one checkpoint, texts included (concept delete, d then y on the steer screen)
~/.metalscope/trash/<YYYYMMDD-HHMMSS>-<concept>-definition/     a deleted description (concept delete when no model has it)
~/.metalscope/traces/, index.jsonl  per served model: the traces
~/.metalscope/expert_layouts/<checkpoint>.json   the expert layout EXPERTS' grids are laid out by
```

Linking a served model to a checkpoint:

- A served model nothing links is its own checkpoint. `metalscope model link SERVED CKPT` makes a served model serve
  a checkpoint: SERVED's own folder (`served/SERVED/`) and its `jlens learn` fits move under CKPT, and from
  then on it reads CKPT's directions, texts, profiles, J-lens and expert tally. Its norms stay its own,
  and its calibrations do not move (calibrate it again under CKPT).
- A link is refused when their recorded shapes differ, while a job runs on SERVED, when SERVED holds data of its
  own (the message names the folders to move), or when CKPT has a folder by the same name already. A link that
  stopped part way finishes when run again.
- Nothing links by itself: `model show NAME` names up to three models of the same shape with data
  (`metalscope model link NAME X if it is the same model`), and `top`'s Steer page offers the same
  ([metalscope top](dock.md#metalscope-top)). `model list` shows every checkpoint, `model show NAME` where a name's data is.
- The shape is recorded the first time an engine or the ds4 or llama.cpp proxy opens the model, or oMLX installs its
  hooks on it (the offer needs it), and checked every time after, so a wrong link fails before a vector is applied.
- Re-profiling a concept, or new norms (`metalscope vector norms NAME --refresh`), makes the
  calibrations made before it out of date.

## Updating the engines

metalscope owns none of the engines, so it pins the version of each it was checked against, and `metalscope doctor`
says whether what is installed matches:

| | pinned in | on another version |
|---|---|---|
| oMLX | `TESTED_OMLX` in `omlx/install.py` (0.8.7, 0.8.9) | oMLX runs untraced and loads nothing of metalscope but the hook; `omlx install`, `omlx status` and doctor say so: install a tested oMLX, or update metalscope once it supports yours |
| ds4 | `DS4_COMMIT` in `ds4/build.py` (9954874) and `ds4/metalscope.patch` | `ds4 install` builds the pin; doctor fails when the build is not the pin and patch |
| llama.cpp | `LLAMA_COMMIT` in `llama/build.py` (3ea58b1, b13448) and `llama/metalscope.patch` | the same as ds4; a build of your own (no stamp) is compared by its git HEAD and warned about |

The stamp names the patch file's hash, so any change to `llama/metalscope.patch`, its message alone included, makes a
build `llama install` made stale: starting llama refuses it and doctor fails until `llama install` builds again.

Moving to a newer version:

1. oMLX: run `pytest tests/test_omlx_contract.py` (it reads the installed app's source, or `OMLX_APP=<bundle>`'s,
   and checks every oMLX function metalscope wraps or calls: it must hold on each version in `TESTED_OMLX`), read oMLX's diff for what those do, port what moved
   and set `TESTED_OMLX`. ds4: in a ds4 checkout carrying the metalscope commit (`ds4 install`'s build is one), rebase
   it onto the new commit, `make ds4-server ds4_test && ./ds4_test --metal-kernels`, then
   `git format-patch -1 --stdout > src/metalscope/ds4/metalscope.patch` and set `DS4_COMMIT`.
   Then compare its attention kernels with a CPU reference on a real model: `git am` `scripts/ds4-attn-check.patch`
   on top there, `make -B ds4-server` (plain `make` does not see an `.inc` file change), `DS4_SCOPE_ATTN_CHECK=1
   metalscope ds4 serve GGUF --ds4-dir CHECKOUT`, one traced reply, and read the `scope attn check` lines in
   ds4-server's log (`|dw|`, and `|dout|` on the reply's rows, 2e-6 or less). Then `git reset --hard HEAD^` there:
   the checkout's last commit is again the one `git format-patch -1` exports.
   Run `./ds4_test --metal-kernels` after a macOS update too: the lens kernel's rounding is Apple's tensor path's.
2. `.venv/bin/pytest`.
3. Serve a model with a learned concept on the new version (without one the concept steer is not checked) and run
   `metalscope doctor --live`: short traced and steered replies on
   each backend serving one, checking what the board draws end to end. A moved internal shows up here.

## Inkling 2

Inkling 2 runs its middle layers three times a token and has no single residual stream: its layers
here are its layer visits (48 on the Mini: layers 0 to 5, then 6 to 17 three times, then 18 to 23). The logit lens
reads the head's own mix at each visit: what the final norm and head would read had the model stopped there. The
J-lens reads the state at each visit: the finished blocks, the running sum, and in a later pass the previous
pass's messages; not the first block, which is the token's own embedding and reads as the token just read. A lens fitted on 8 windows of the default text (13 to 17 min a window)
had the model's own next token in its top 10 at 0.31 of held-out positions against the logit lens's 0.26, the mean
of 47 visits (as the top word 0.14 against 0.12; at the 7 visits the job scores, 0.41 against 0.31; fitted on to 16
windows, 0.44). Which reads
better depends on the visit: the J-lens through the second pass and the start of the third (0.41 against 0.15
in the second), the logit lens at the first 6 visits and in the last visits of each pass, where it climbs steeply.
Inside a pass the J-lens changes little from visit to visit: most of its state is finished blocks and the
previous pass's messages, which stay as they are until the next block.

Concepts steer whole replies on Inkling 2, thinking included (`concept learn`, `steer NAME`). A concept's direction
is learned on each visit's running sum, and a push at a visit spans the rest of its block of 6 visits, each visit with
its own direction and dose. A dose is a multiple of the running sum's norm. The steer layer is one of two, picked per
concept by `concept learn`: the model's first visit, which every pass restarts from, or the first visit of the last
pass (30 on the Mini). Measured offline (replies sampled as the model's config asks): a voice
(Shakespearean) takes at the start at doses 0.2 to 0.3 with the task kept, and loses the answer when pushed late; a
topic or a mood (fluffy, joyful, oceans) takes late, over visits 30 to 35, at 0.15 to 0.6, and breaks replies at the
start from 0.3. A random direction of the same size does nothing at 0.3 in either place; the middle passes and the
later blocks do nothing, lose the answer or loop.

One word of a reply can be changed on Inkling 2 (the word edit), as on the other models. The edit acts on
the running sum alone, over the last block's visits (42 to 46 on the Mini),
with the word's lens direction cut to the sum's part of the state. Measured on 80 next words (20 one-word answers, 60
words inside replies): removing the model's word there changed it in 74% (96% of the 52 it was less than
0.95 sure of), with 4.0 of its next 5 candidates still in the new top 5, and removing another word's direction
changed it in 3%. Over visits 18 to 44, the band the other models use, 62%; out of the whole state instead of the sum,
85% but with 3.1 of 5 kept, and junk tokens on the one-word answers. A swap (the new word pushed in at visit 44, the dose a
multiple of the running sum's norm there) made the new word the top one in 100% at the word edit's dose of 0.7, with 2.3
of the model's next 5 candidates kept (94% and 3.4 kept at 0.35). Held on every token of a reply the same push has no dose
that works: nothing up to 0.25 (0 of 5 replies took the word), and at 0.35 one reply took it, two looped and two
ignored it: a word changes one token, on every model.

## The jobs

The jobs, as run on a fresh install on that Mac: one concept learned with its calibration, and a
J-lens fitted (llama: 2026-12-02, Flash Next on ggml-org's IQ4_NL). Flash Next under oMLX leaves little memory free; its jobs fit because a job's own requests are
not traced.

| | Qwen3.6 35B, oMLX | Qwen3.8 27B (MTP), oMLX | Flash Next, oMLX | Flash Next, ds4 | Qwen3.5 2B, llama | Qwen3.6 35B, llama | Flash Next, llama |
|---|---|---|---|---|---|---|---|
| `concept learn` with its calibration | 25 to 43 min | 33 to 68 min | under 25 min, then 51 min to calibrate | 1 h 18 min to 2 h 28 min | 2 min, then 18 to calibrate | 51 min: about 6, then 44 to calibrate\* | 19 min, then 35 to calibrate |
| `jlens learn`, 4 windows | 2 h 37 min | not run | not run | needs oMLX | needs oMLX | needs oMLX | needs oMLX |

\* 50.8 min in all. The split is an estimate, not a measured phase time.

## J-lens fits

More windows stop helping: the held-out score of Flash Next's lens rose to 0.27 by its 12th window and was
0.28 at its 42nd; Inkling 2 Mini's was 0.41 at 8 windows and 0.44 at 16, the last four within 0.01 of each other.

## Long conversations on llama.cpp

Flash Next on llama.cpp at its full 262,144 context keeps 9 GB beside the model (5 GB at 131,072) and writes a
short reply as fast as at 32k. A longer conversation is read slower and written after slower: its engram
inspection took 4 min after 66,000 tokens, 8 after 122,000, 15 after 223,000 and 20 after 252,000, and the reply
after 252,000 was written at 26 tokens a second, traced, against 37 after 1,000.
