# metalscope

metalscope lets you look inside the language models you run on your own Mac, while they answer you. It hooks into
the local model server itself and records every reply: which experts each token went to, what the model was about to
say at each layer, how sure it was. It can also steer a reply, adding a style such as "joyful" to the model's
inner state on every token, learned from a few dozen example texts and checked in real conversations. You watch it
in a terminal of its own (`metalscope top`) or from the command line, whichever client you chat with.

## What it looks like

**The board.** `metalscope top` follows each reply as the model writes it. MAP colours each token by confidence,
LENS shows the word forming layer by layer, TOKENS the five likeliest, EXPERTS which experts fired and RESIDUAL
STREAM where a layer's raw contribution was far above its usual. `m` swaps it for the mini board, a narrow column.

## Requirements

- A Mac with Apple Silicon and macOS.
- Memory for the model: Qwen3.6 35B at 4 bits is about 20 GB on disk, so a Mac with 32 GB or more. The largest
  models here (Qwen3.8 Flash Next, DeepSeek V4.1 Flash) need 128 GB.
- [uv](https://docs.astral.sh/uv/) to install metalscope (`brew install uv`).
- Python 3.11 or newer (`uv tool install` fetches one; macOS's own `python3` is older).
- A server for the model, one of:
  - [oMLX](https://github.com/jundot/omlx) 0.8.7 or 0.8.9 (the versions metalscope is tested with: on
    another, oMLX runs untraced). Open oMLX.app once and set an **API key** on its admin page, http://127.0.0.1:8008/admin.
    It serves MLX models, Qwen3.6 among them.
  - [ds4](https://github.com/antirez/ds4) at commit 9954874, for Qwen3.8 Flash Next, Qwen4 35B A3B and DeepSeek V4.1 Flash from
    GGUF files. `metalscope ds4 install` fetches that commit and builds it with metalscope's patch (it needs Xcode's
    command line tools: `xcode-select --install`).
    Disk for its models: Qwen3.8 Flash Next Q4 is 165 GiB (about 177 GB), DeepSeek V4.1 Flash Q2 341 GiB (Q4 483 GiB).
    ds4's `download_model.sh` fetches them with Hugging Face's `hf` CLI (`uv tool install huggingface_hub`).
  - [llama.cpp](https://github.com/ggml-org/llama.cpp) at commit 3ea58b1 (llama-server), for Qwen3.5, Qwen3.6,
    Qwen3.8 Flash Next, Qwen4 35B A3B, Mistral 5 Nano and Muse Glimmer 1.5 GGUF files: `metalscope llama install` builds it with metalscope's patch (git
    and cmake), then `metalscope llama FILE.gguf` serves one (a split GGUF by its first file). Flash Next needs a GGUF
    made by llama.cpp's converter (ggml-org's IQ4_NL, 95 GiB, is the one measured), not ds4's file. What ds4 has works
    there too: the lenses, experts, steering, `concept learn`, the word edit and the engram inspection. Qwen4 35B A3B
    (ggml-org's Q4_K_M, 36 GB, or Q8_0, 59 GB) reads a J-lens fitted on oMLX (`metalscope jlens learn` there, then
    `metalscope model link`; none ships), which gives it the word edit too.
- For `metalscope top`, the terminal front end: [Node.js](https://nodejs.org) 22.19 or newer (`brew install node`).

## Features

What each one shows, and roughly how. Which model each runs on: [What works on each model](https://github.com/nanastassacos/metalscope/blob/main/docs/backends.md#what-works-on-each-model).

- **Replies and probabilities.** The reply with every token coloured by the probability the model gave it, the ten
  likeliest tokens at each step, and a map of the whole reply to jump to the unsure ones. Read from the model's own
  output at each step.
- **Logit lens.** The word the model would say if it stopped at each layer: that layer's state put through the
  model's own final norm and output head. Needs no setup.
- **Jacobian lens (J-lens).** The same question answered with a matrix fitted per layer, which reads the middle layers better
  and shows words the model holds but never says. One per model, fitted overnight (`metalscope jlens learn`), pulled
  (`metalscope jlens pull`) or converted from a published one.
- **Experts.** On a mixture-of-experts model, which experts each token went to at each layer, recorded from the
  router as it chooses.
- **Residual stream.** Each layer's raw layer contribution at each token: the size of what it added to the token's
  state, not its effect on the output. The spikes mark where it was far above its usual; or each layer's for the
  size of the state it read. On hyper-connection models, each also per stream.
- **Engram inspection.** On a model with an n-gram lookup, a second pass over a finished reply with the lookup
  switched off, to see which tokens it helped.
- **Word edit (experimental).** Change one word of a reply and let the model carry on from there: the new word's
  J-lens direction is pushed into the model's state at that one token.
- **Steering.** A concept such as "pirate" or "calm" added to the model's state at one layer on every token,
  thinking included: a direction learned on your model, at a dose calibrated in test chats
  ([Steering and concepts](https://github.com/nanastassacos/metalscope/blob/main/docs/steering.md)). 33
  concepts ship, and `concept learn` makes a new one.
- **Attention.** Where each reply token read from (on oMLX also prompt tokens: on Flash Next and Qwen4 35B A3B every
  one it read, on an M5; elsewhere the last 2,000): each attention layer's attention averaged over its heads, the
  heaviest sources kept. Recorded on all three backends (not on Inkling 2 Mini; on ds4's V4.1 for reply tokens only)
  and shown on `metalscope top`'s attention screen.
- **Sharing.** `concept pack` writes a model's concepts to a folder to upload, like a LoRA adapter; `concept pull`
  places one on a model you serve.

Everything shows live in `metalscope top`; the same data is on the command line and over HTTP.

## Quickstart: Qwen3.6 35B on oMLX

In oMLX's admin page, download `lmstudio-community/Qwen3.6-35B-A3B-MLX-4bit`; oMLX serves it as
`Qwen3.6-35B-A3B-MLX-4bit`. Then install metalscope and hook it into oMLX:

```bash
uv tool install metalscope
metalscope omlx install           # the hook oMLX loads when it starts
metalscope omlx restart
metalscope doctor                 # checks every piece
```

The example steers with `joyful`, a concept that ships with its texts. On our Mac its best dose on Qwen3.6 was
0.5: 15 of 18 replies in test conversations were joyful and still made sense.

**With `metalscope top`**:

1. `metalscope omlx Qwen3.6-35B-A3B-MLX-4bit` starts oMLX with the model loaded; `metalscope on` traces every
   request.
2. Chat a few messages with any client: Pi, or the `curl` below
   ([Using Pi (or any client)](https://github.com/nanastassacos/metalscope/blob/main/docs/dock.md#using-pi-or-any-client)).
   Steering sizes its doses from those traces (about 2,000 tokens of replies is enough).
3. `metalscope top` in another terminal: each token's confidence, lens and experts show as the reply is written.
4. `:concept learn joyful` in `top` (`y` starts it). It learns the vector from the shipped texts in a GPU job (oMLX
   unloads the model meanwhile), then calibrates it in conversation (chat works meanwhile): about half an hour in all
   on Qwen3.6. The job widget at the foot of the screen shows the steps.
5. `:steer joyful`: every request to the model from now on is steered at the calibrated dose. `:steer off` stops it.

In `top`, `?` explains the panel in focus, `g` inspects a reply's engram and `v` shows where each token read from
([the attention screen](https://github.com/nanastassacos/metalscope/blob/main/docs/dock.md#attention)); every key is in
the [command reference](https://github.com/nanastassacos/metalscope/blob/main/docs/commands.md).

**From the command line**, the same:

```bash
metalscope omlx Qwen3.6-35B-A3B-MLX-4bit                     # start oMLX with the model loaded
metalscope on                                                # trace every request
# chat a few messages with any client: doses are sized from those traces
metalscope concept learn joyful Qwen3.6-35B-A3B-MLX-4bit     # learn, then calibrate: about half an hour
metalscope steering on                                       # let requests steer
```

Then any client steers a request with one header (the key is the one you set in oMLX):

```bash
curl http://127.0.0.1:8008/v1/chat/completions -H "Content-Type: application/json" \
  -H "Authorization: Bearer YOUR_OMLX_API_KEY" \
  -H "X-Scope-Steer: joyful" \
  -d '{"model": "Qwen3.6-35B-A3B-MLX-4bit",
       "messages": [{"role": "user", "content": "How was your weekend?"}]}'
```

Or steer every request to the model without the header, until `metalscope steer off`:

```bash
metalscope steer joyful
```

`concept learn` ends with the calibration result and the next command:

```
learned joyful on Qwen3.6-35B-A3B-MLX-4bit: steer layer L12
in chat: 15/18 good @0.5
next: metalscope steering on, then send the header X-Scope-Steer: joyful (or metalscope steer joyful)
details: metalscope concept show joyful Qwen3.6-35B-A3B-MLX-4bit
```

## How it works

On oMLX, metalscope loads into oMLX's own Python through a small hook file and records
inside the real server, with its batching, prefix cache, speculative decoding and quantisation as they are. On ds4, a
patch to ds4's C and Metal code takes the same readings inside each step, and a proxy in front of it saves them;
llama.cpp's llama-server the same with a small C++ patch. One backend serves a model at a time: starting one's model
frees the others'. `metalscope on` traces every request, the
`X-Scope-Trace: on` header one request; traces are saved under `~/.metalscope/traces/`.

## Backends

Models metalscope has been run on, per backend (`TESTED` in `models.py`; a test keeps this table the same). A model
counts by its family: on oMLX the checkpoint's config.json `model_type` (as oMLX reads it), on ds4 and llama.cpp its
GGUF's architecture (they serve only these). Nothing gates on this list: a model outside
it is marked `untested` in the board's header (`no` in `metalscope doctor`'s table, `tested: false` in
`/scope/api/status`) and may trace, steer or edit
less well.

| backend | run on |
|---|---|
| oMLX | Qwen3.5 2B, Qwen3.8 27B (MTP), Qwen3.6 35B, Qwen3.8 Flash Next (MTP), Qwen4 35B A3B, Inkling 2 Mini (MTP), Mistral 5 Nano (MTP), Muse Glimmer 1.5 |
| ds4 | Qwen3.8 Flash Next, Qwen4 35B A3B, DeepSeek V4.1 Flash |
| llama.cpp | Qwen3.5 2B, Qwen3.6 35B (on llama.cpp 918fe46 only), Qwen3.8 Flash Next, Qwen4 35B A3B, Mistral 5 Nano, Muse Glimmer 1.5 |

## Documentation

- [Backends](https://github.com/nanastassacos/metalscope/blob/main/docs/backends.md): install in detail, upgrade and uninstall, who can reach it, oMLX, MTP models, ds4, llama.cpp, checkpoints, updating the engines.
- [Front ends](https://github.com/nanastassacos/metalscope/blob/main/docs/dock.md): the live feed, the J-lens, `metalscope top`, Pi or any other client, traces and their size budget.
- [Steering and concepts](https://github.com/nanastassacos/metalscope/blob/main/docs/steering.md): `steer` and `concept` in `top` and on the command line, the `X-Scope-Steer` header, concept profiles, sharing.
- [Command reference](https://github.com/nanastassacos/metalscope/blob/main/docs/commands.md): the command line and top's keys.
- [Measurements](https://github.com/nanastassacos/metalscope/blob/main/docs/measurements.md): `metalscope bench` results by model and engine.
- [Design and development](https://github.com/nanastassacos/metalscope/blob/main/docs/development.md): design rules, layout, development.
- [The capture contract](https://github.com/nanastassacos/metalscope/blob/main/docs/capture-format.md): the scope object, the capture and steering files an engine's patch writes and reads, the routes and the live feed.
- [Attention](https://github.com/nanastassacos/metalscope/blob/main/docs/attention.md): what is recorded of each token's attention, what top counts, how a count becomes a cell, a worked example, the engines' differences.
- [Glossary](https://github.com/nanastassacos/metalscope/blob/main/docs/glossary.md): one word for each thing, as top, the command line and these docs use them.

## Acknowledgements

- [ds4](https://github.com/antirez/ds4) by antirez (MIT): metalscope's patch modifies it and carries its code.
- [llama.cpp](https://github.com/ggml-org/llama.cpp) by the ggml authors (MIT): the same for llama-server.
- [oMLX](https://github.com/jundot/omlx) (Apache-2.0): the server metalscope hooks into.
- Anthropic's Jacobian lens ("Verbalizable Representations Form a Global Workspace in Language Models", 2026, and
  [anthropics/jacobian-lens](https://github.com/anthropics/jacobian-lens)): `jlens/fit.py` reimplements its estimator.
- [Pi](https://github.com/earendil-works/pi) by earendil-works: `metalscope top` is built on its terminal UI library, pi-tui.

## Licence

- metalscope is MIT ([LICENSE](https://github.com/nanastassacos/metalscope/blob/main/LICENSE)).
- The ds4 patch applies to antirez's ds4, which is MIT. The patch carries ds4's code, so ds4's licence is copied
  beside it: `src/metalscope/ds4/LICENSE.ds4`. metalscope's own changes in the patch are MIT. The llama.cpp patch
  likewise: `src/metalscope/llama/LICENSE.llama.cpp`.
- The concept texts in `src/metalscope/data/concepts` were written by models: Claude (Fable 5.1, Opus 5.5), Qwen3.6
  35B-A3B, Qwen3.8 Flash Next and DeepSeek V4.1 Flash. Each concept's `concept.json` (and `writing.json`, when it
  has one) names its writer. They ship under metalscope's MIT licence.
