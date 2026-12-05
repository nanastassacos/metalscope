# The capture contract

How an engine and metalscope talk, for someone writing a third engine's patch or a reader of their own. Two engines
implement it: ds4 (`src/metalscope/ds4/metalscope.patch`) and llama-server (`src/metalscope/llama/metalscope.patch`).
metalscope's side is `src/metalscope/hosted/`: `frames.py` reads and writes the files, `backend.py` turns a capture
into a trace, `proxy.py` sets the scope, `engine.py` measures.

The first half is between the proxy and the engine: the request's `scope` object, the capture file the engine
writes, the steering file it reads. The second half is what metalscope serves to its clients: the JSON routes and the
live stream. It is the same on every engine, oMLX included.

## 1. The request's `scope` object

A request to the engine carries a `scope` object beside its usual fields. Only metalscope sets it. The proxy removes a
client's `scope` from every body before passing it on.

The engine opens the files a scope names only inside one directory, its scope directory. A path outside it is refused.
ds4 takes the directory as `--scope-dir`; llama-server reads `METALSCOPE_SCOPE_DIR`. Without it, the engine ignores
`scope` and serves the request as any other. metalscope's directory is `~/.metalscope/<engine>/scope/` (mode 0700).

| Key | Type | Set by | Meaning |
|---|---|---|---|
| `trace` | path | proxy, engine | Write this request's capture file here, created new: a file already there is never written. |
| `topk` | int | proxy (10), engine (1) | How many next-token choices a head row records. |
| `lens` | [layer] | proxy | The layers the logit lens reads on the head rows. |
| `jlens` | path | proxy | A J-lens file to read beside the logit lens. |
| `steer` | path | proxy, engine | A steering file to apply. |
| `steer_decode_only` | bool | proxy, engine (false) | Apply the steering from the reply on, not on the prompt. |
| `fresh` | bool | engine (true) | Read the whole prompt; reuse none of the rows the server holds. |
| `rsum` | {`sink`} | engine | Sum every layer's prompt rows from position `sink` on (RSUM). |
| `logit_ids` | [id] | engine | Record each head row's log-probability at these ids (LIDS, STEP flag 64). At most 256. |
| `next_lp` | int | engine | From this prompt position on, each prompt token's log-probability and top 10 (NXLP, NXTK). |
| `lookup` | bool | engine (false) | Leave out what the model's n-gram lookup adds (Qwen3.8's PLE, V4.1's Engram). |
| `attn` | int | proxy (25) | Record the head rows' attention, this many sources a layer (STEP flag 128). 0 to 64; 0 or absent: none. Sent unless settings `attn` is false. |

"proxy" is a traced or steered chat request. "engine" is a measurement (`hosted/engine.py`): one greedy completion of
a prompt of token ids, sent straight to the engine's own port.

What each engine takes:

| Key | ds4 | llama-server |
|---|---|---|
| `trace`, `topk`, `steer`, `steer_decode_only`, `fresh`, `rsum`, `logit_ids` | yes | yes |
| `lens`, `jlens` | yes | yes (a J-lens layer below the last only) |
| `next_lp`, `lookup` | yes | yes (`lookup` on Flash Next; another model has no lookup to leave out) |
| `attn` | yes | yes |

llama-server reads the lenses in a graph of its own beside the decode's: a layer's residual (the J-lens: its J
times it) through the model's final norm and output head; on Flash Next, which has no final norm, through its head
mixer (each stream normed, mixed into one) and the head, the J-lens's rows straight into the head. A model whose head
it cannot repeat (a final norm its `MS_ARCHS` does not list, a bias, a Hadamard-folded head) is traced without
lenses: the header's n_lens is 0, no JLNS, and the server's log says why.

With `next_lp`, llama-server makes each prompt row from `next_lp - 1` on an output; the first such request raises the
server's outputs a batch for its life (one reserve). On Flash Next at `-b 512` its footprint grew 0.65 GB over a
699-row pass; the bound is the logits buffer and the head's output in the compute buffer, 2 × 512 × 248,320 × 4 bytes
= 1.02 GB.

A server reuses the prompt rows it holds only when they were read under the same steering (and, on llama-server,
with the lookup as it was read: `lookup` false is part of the rule). With
`steer_decode_only`, both engines steer from the prompt's last row on, so the first reply token is steered;
llama-server reads that row in a decode of its own (a STEP of one row).

## 2. The capture file, format 6

Little endian. A header, then records appended while the request runs. A reader follows the file as it grows: a
record not yet complete is read on the next look.

### Header

| Bytes | Field | Meaning |
|---|---|---|
| 8 | magic | `DS4SCOPE` |
| u32 | version | 6 |
| u32 | family | see Families |
| u32 | n_layer | traced layers (L) |
| u32 | n_hc | residual streams (hc): 4 on hyper-connection models, else 1 |
| u32 | n_embd | width of one stream |
| u32 | k | experts used per token; 0 when routing is not read |
| u32 | n_expert | experts per layer |
| u32 | n_vocab | vocabulary size |
| u32 | topk | choices per head row (K) |
| u32 | n_lens | logit-lens layers (nl) |
| u32[nl] | lens | those layers |

### Families

One id per family across engines. A new family takes the next id.

| Id | Family | Engine | GGUF architecture | Models |
|---|---|---|---|---|
| 1 | `qwen4` | ds4, llama-server | `qwen4exp` | Qwen3.8 Flash Next |
| 2 | `deepseek41` | ds4 | `deepseek41` | DeepSeek V4.1 |
| 3 | `qwen35` | llama-server | `qwen35` | Qwen3.5 dense (2B) |
| 4 | `qwen35moe` | llama-server | `qwen35moe` | Qwen3.6 35B |

### Records

Each record is a 4-byte ASCII tag, a u32 payload length, then the payload. A reader skips a tag it does not know.

| Tag | Payload | When |
|---|---|---|
| `JLNS` | u32 nj, u32 layers[nj] | right after the header, when a J-lens is read |
| `LIDS` | u32 n, i32 ids[n] | right after the header, with `logit_ids` |
| `PRMT` | u32 n, i32 prompt[n] | the whole prompt, before its first forward (the last PRMT holds) |
| `STEP` | below | one per forward pass |
| `RWND` | u32 pos | the server dropped positions pos and on: what is fed there next replaces them |
| `SUFX` | u32 pos, u32 n | n tokens the server inserted into the reply at pos (fed, not sampled) |
| `RSUM` | below | at the end, before END_, with `rsum` |
| `NXLP` | u32 pos0, u32 n, f32 lp[n] | with `next_lp`: lp[i] is log P(prompt[pos0 + i + 1]) read at row pos0 + i |
| `NXTK` | u32 pos0, u32 n, u32 k, i32 ids[n][k], f32 logp[n][k] | right after each NXLP: those rows' top k, likeliest first |
| `END_` | u32 n, i32 sampled[n], u32 len, char finish[len] | last |

### STEP

A forward over positions pos0 to pos0 + T - 1. The head read its last R rows. The rows may start past 0: a request
that reused rows the server held records from the first row it feeds, and PRMT still holds the whole prompt. A forward
over positions already written, with no RWND before it, adds nothing.

| Part | Layout | Present |
|---|---|---|
| head | u32 pos0, u32 T, u32 flags, u32 R | always |
| tokens | i32[T] | always |
| experts | i32[L][T][k] | always (0 bytes when k is 0) |
| weights | f32[L][T][k] | always (0 bytes when k is 0) |
| stream_norm | f32[L][T][hc] | always: each stream's norm after the layer |
| write_norm | f32[L][T][hc] | always: the norm of the layer's output less its input |
| resid_norm | f32[R][L] | flags & 4: the residual's norm as the head reads the row |
| lens | i32[R][nl][K], f32[R][nl][K] | flags & 2: the logit lens's top K and log-probabilities |
| J-lens | i32[R][nj][K], f32[R][nj][K] | flags & 16 |
| output | i32[R][K], f32[R][K], f32[R] | flags & 1: the next-token top K, log-probabilities, entropy |
| at ids | f32[R][n] | flags & 64: the next-token log-probabilities at the LIDS ids |
| attention | u32 na, u32 A, u32 C, u32 NR, u32 layers[na], then for each of the last NR head rows (1 ≤ NR ≤ R): i32 src[na][A], f32 w[na][A], f32 ent[na], i32 src_all[C], f32 w_all[C], f32 ent_all | flags & 128: the attention of the STEP's last NR head rows, in order. Per row and attention layer its softmax averaged over the heads: the A heaviest sources (positions, heaviest first) and weights, and the heads' mean entropy (nats); then the layers' mean row's C heaviest and its entropy |

A reader refuses a flag it does not know, and a record whose length its flags do not account for.

### RSUM

| Part | Layout |
|---|---|
| head | u32 L, u32 W (hc × n_embd), u32 sink |
| n | u32[L]: rows summed at each layer |
| sum | f32[L][W]: the sum of the prompt rows from position sink on, each position once |
| last | f32[L][W]: the prompt's last row |

`sink` is at most the prompt's last position. A layer the engine did not compute has n 0 and its last row NaN.

### END_

`sampled` is the reply as the server produced it, ending with the token that stopped it (the stop token, or the last
one at `max_tokens`). That last token is sampled, never fed, so no STEP holds it. Tokens a SUFX inserted are in it.

`finish` is `done` on a normal stop: a stop token, a stop word or `max_tokens`. Anything else names the reason. When
the engine stopped recording partway while the reply went on, `; trace stopped: <why>` follows. metalscope then saves
the trace as partial.

| Engine | Finish strings |
|---|---|
| ds4 | `done`, `cancelled`, `superseded`, `session closed` |
| llama-server | `done`, `cancelled` (also compute errors), `context exceeded` |

### Values not read

A value the engine did not read is NaN; an id not read is -1. What each engine leaves out:

| | ds4 | llama-server |
|---|---|---|
| Streams (hc) | 4 on its models | 4 on Flash Next, else 1 |
| Routing (k) | read | read on a MoE model (0 on a dense one, when a decode is more than one ubatch: `-b` above `-ub`, or when its layers route different numbers of experts): every layer of a decode's rows, the last layer on its head rows only, and with `next_lp` on those prompt rows too (they are outputs) (-1 / NaN on the others) |
| Last layer | read | not read: its stream_norm, write_norm and resid_norm are NaN, its RSUM n 0, its last row NaN; its routing on the output rows only (head rows, `next_lp`'s rows) |
| resid_norm (flags 4) | yes | yes; on Flash Next the head mixer's output norm, from the lens graph |
| Layer 0's write_norm | read (the embedding's) | NaN |
| Head rows | every reply row, an MTP verify's kept rows, a prompt chunk's last row | each decode's output rows from the prompt's last on; a prompt chunk with none has R 0 |
| Lenses, J-lens (flags 2, 16) | yes | yes; the logit lens at the last layer is the output's top k |
| Attention (flags 128) | with `attn`, on a STEP with R ≥ 1, for every kept row (NR = R: each accepted row of an MTP verify); Qwen3.8: every such STEP; V4.1: decode rows only (a prompt sweep's rows have none). V4.1's compressed keys stand at the first position they pool (row × ratio), summed with a raw key at that position: a position's weight is approximate there, the layer's entropy is over the keys as attended | with `attn`, on a STEP with R ≥ 1, for its last head row (NR = 1); a source past the row's cells is -1 (weight 0) |
| RWND, SUFX | yes | never written |
| NXLP, NXTK | with `next_lp` | with `next_lp`, after the STEP that read the rows |
| Steerable layers | every one | 1 to n-1 (a steering file naming layer 0 is refused) |

## 3. The steering file, version 2

Written by metalscope (`frames.write_steering`) in the scope directory, named by `steer`.

| Part | Layout |
|---|---|
| head | 8 bytes `DS4STEER`, u32 version (2), u32 n, u32 width, u32 n_remove |
| adds | n times: u32 layer, f32 vector[width] |
| removals | n_remove times: u32 layer, u32 k (1 to 8), f32 directions[k][width] |

Layers increase. Each vector is added to the whole residual row after its layer, already scaled. A removal's
directions are orthonormal; the row's part along them is taken out before that layer's add. `width` is hc × n_embd:
every stream.

llama-server refuses with 400 a file with a vector or removal at layer 0, or a width or layer that does not fit the
model.

The J-lens file is `DS4JLENS`, u32 version (1), u32 n, u32 in_width (hc × n_embd), u32 out_width
(n_embd), then n times u32 layer and f16 J[out_width][in_width], layers increasing.

## 4. The proxy's own routes

The proxy passes the OpenAI routes to the engine and serves `/scope` beside them. Every route answers only this
machine's clients: a request from another site's page gets 403, and a POST to `/v1` whose body is not JSON gets 415.

| Route | What |
|---|---|
| `POST /v1/chat/completions`, `/v1/completions`, `/v1/messages`, `/v1/responses` | Passed on. Traced or steered by the headers below. |
| `GET /v1/models` | The served model; `max_model_len` is the engine's context window. 503 when the engine does not answer. |
| `GET /scope/api/<engine>` | `{name, gguf, upstream}`: the served model, its GGUF and the engine's own URL, for measurements. ds4's is `/scope/api/ds4`, llama's `/scope/api/llama`. |

While a GPU job measures the served model, a POST to `/v1` gets 409 with the job's message. The engine's tokenize
route still passes.

Request headers:

| Header | Meaning |
|---|---|
| `X-Scope-Trace` | Trace this request: `on`, or `off` (`0`, `false`, `no`). Without it the server's mode decides. |
| `X-Scope-Trace-Client` | A name the live stream's `client` filter matches. |
| `X-Scope-Steer` | A steer to apply (docs/steering.md). The answer's `X-Scope-Steer-Accepted` says what was applied. |
| `X-Scope-Edit` | Answer an earlier traced reply again from one of its tokens (servers with `edit_at`). |

## 5. The JSON routes

Under `/scope`, the same on every backend (`web.py`). `GET /scope/api/status` names the backend's `engine` and its
`caps`; a route that needs a cap the backend lacks answers 409.

| Caps | Meaning |
|---|---|
| `load_copy` | A GPU job may unload the served model and load its own MLX copy (oMLX). |
| `measure_served` | A GPU job measures the served model where it is; chat is refused meanwhile (ds4, llama). |
| `token_prompts` | `/v1/completions` feeds a prompt of token ids as given. |
| `edit_at` | `X-Scope-Edit` works. |
| `lookup` | `POST /scope/api/lookup` works for a served model with an n-gram lookup. |

| Route | What |
|---|---|
| `GET /api/status` | Mode, models, active traces, engine, caps, each model's chat format (`reasoning`, `thinking_format`, `tested`, `edit`). |
| `POST /api/mode` | `{mode}`, `on` or `off`: tracing for every request. |
| `GET /api/live` | The live stream (below). |
| `GET /api/traces/{id}/routing` | A saved reply's routing per reply token, as the live stream sends it. |
| `POST /api/lookup` | How much the n-gram lookup helped each token of a saved reply. |
| `GET /api/experts/grid`, `/api/experts/specialists`, `/api/experts/expert` | The dock's expert views of one MoE layer. |
| `GET /api/concepts`, `/api/concepts/{name}/replies` | Learned concepts and a sample reply. |
| `GET /api/steering`, `/api/steering/{name}/chats` | Concepts as calibrated on the served copy, and their conversations. |
| `POST /api/steer` | Steering on or off. |
| `POST /api/steer/words` | A word vector for the one-token edit. |
| `GET /api/jobs`; `POST /api/jobs/{job}/seen`, `/api/jobs/{job}/cancel` | GPU jobs. |
| `GET /api/lens`, `GET`/`POST /api/lens/layers`, `POST /api/lens/use` | The J-lens and the layers the lenses read. |
| `GET`/`POST /api/lens/learn` | Plan or start a lens-learn job. |
| `GET`/`POST /api/model/link` | Link a served model to a checkpoint. |
| `GET`/`POST /api/concept/learn`, `POST /api/concept/calibrate`, `POST /api/concept/delete` | Concept jobs. |

## 6. The live stream

`GET /scope/api/live` is server-sent events, one JSON object per message. Query: `client` (only that client's
requests), `experts`, `lens`, `writes`, `attn` (add those fields to each token; `attn` also the `prompt` event). Its
events (`livestream.py`):

| Event | Fields |
|---|---|
| `start` | `rid, client, model, level, conversation, turn`, and `edit` for an answer from one token |
| `prompt` | `rid, client, n, tokens`: with `attn`, once the prompt is known, before its first token: each prompt token's `[text, kind]`, kind 0 template or special, 1 system, 2 user, 3 tool (a call, a result), 4 an earlier reply (Qwen's chat template; another's tokens are 1) |
| `prefill` | `rid, client, read`: the prompt tokens read so far, one per prefill chunk |
| `token` | `rid, client, i, id, text, p, entropy, alts, n_layers`, and the optional fields below |
| `end` | `rid, client, trace_id, n_tokens, text`: the final text |
| `capped` | `rid, client, tokens`: once saved, when the trace reached its cap |

A token's optional fields:

| Field | From the capture | Present |
|---|---|---|
| `lens`, `lens_by`, `lens10` | lens or J-lens ids and log-probabilities | when the head row read a lens |
| `experts`, `expert_w`, `expert_k` | experts, weights | with `experts`, when the file has routing (k > 0) |
| `writes`, `write_k`, `shares` | write_norm, stream_norm or resid_norm | with `writes` |
| `attn` | attention (flags 128) of the row that chose the token | with `attn`, when the engine recorded it |

`attn` is `{layers, L, Lreads, top, reads, spread}`: `L` each layer's `[[source, weight]]` heaviest first, `top` the
layers' mean row's; a source is a position in the conversation (the prompt's 0 to n - 1, then the reply's), weights
to 5 decimals, sources -1 left out. `Lreads` is each layer's exp(entropy), `reads` exp(their mean), `spread` the mean
row's exp(entropy), to 1 decimal. A trace keeps it as `attn_src`, `attn_w` ([n, A]), `attn_ent` per attention layer
and `attn_all_src`, `attn_all_w` ([n, C]), `attn_all_ent` (meta `attn_layers`), from the prompt's last row on (the rows
that chose a reply token); rows without it -1 / NaN.
`/scope/api/traces/{id}/events` takes the same asks.

oMLX writes no capture file: metalscope reads the same quantities in its own process (`capture.py`,
`adapters/generic.install_attention`), on models whose attention computes its queries in `_prepare_projected_qkv`
(mlx-vlm's Qwen3.5 family, Flash Next with QSA's selection): every row of a forward that reads logits, up to 16 (a
decode, every row of an MTP verify window, kept or not), else its last row; batch-one forwards only (rows of a batch
of several requests are -1 / NaN). Unless settings `attn` is false.

A token is announced about one forward after it is sampled, once its row is in the capture. The last sampled token
is never fed, so it has no routing or writes. `end` is authoritative.
