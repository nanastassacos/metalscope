# The capture contract

How an engine and metalscope talk, for someone writing another engine's patch or a reader of their own. Two engines
implement it: ds4 (`src/metalscope/ds4/metalscope.patch`) and llama-server (`src/metalscope/llama/metalscope.patch`).
metalscope's side is `src/metalscope/hosted/`: `frames.py` reads and writes the files, `backend.py` turns a capture
into a trace, `proxy.py` sets the scope, `engine.py` measures.

The first half is between the proxy and the engine: the request's `scope` object, the capture file the engine
writes, the steering file it reads. The second half is what metalscope serves to its clients: the JSON routes and the
live feed. It is the same on every engine, oMLX included.

## 1. The request's `scope` object

A request to the engine carries a `scope` object beside its usual fields. Only metalscope sets it. The proxy removes a
client's `scope` from every body before passing it on.

The engine opens the files a scope names only inside one directory, its scope directory. A path outside it is refused.
ds4 takes the directory as `--scope-dir`; llama-server reads `METALSCOPE_SCOPE_DIR`. Without it, the engine ignores
`scope` and serves the request as any other. So does a llama-server started by hand with a projector (`--mmproj`), its
log saying so (a `scope` it cannot read is still refused). metalscope's directory is `~/.metalscope/<engine>/scope/` (mode 0700).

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
| `attn_heads` | bool | proxy | With `attn`: each head's weight at those sources too (STEP flag 256). Sent with settings `attn_heads`. |

"proxy" is a traced or steered chat request. "engine" is a measurement (`hosted/engine.py`): one greedy completion of
a prompt of token ids, sent straight to the engine's own port.

What each engine takes:

| Key | ds4 | llama-server |
|---|---|---|
| `trace`, `topk`, `steer`, `steer_decode_only`, `fresh`, `rsum`, `logit_ids` | yes | yes |
| `lens`, `jlens` | yes | yes (a J-lens layer below the last only) |
| `next_lp`, `lookup` | yes | yes (`lookup` on Flash Next; another model has no lookup to leave out) |
| `attn` | yes | yes |
| `attn_heads` | yes | no |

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
with the lookup as it was read: `lookup` false is part of the rule). oMLX's prefix cache has no such key, so there a
steered request reuses none and stores none; a traced one reuses it as any request does. With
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
| 5 | `nemochonk` | llama-server | `nemochonk` | Mistral 5 Nano |
| 6 | `muse_glimmer` | llama-server | `muse-glimmer` | Muse Glimmer 1.5 |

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
| experts | i32[L][T][k] | always (0 bytes when k is 0): in the router's order (by its selection score, biased where the router has a bias) |
| weights | f32[L][T][k] | always (0 bytes when k is 0): the weights the layer mixes those experts with, after its renormalisation and scale (they need not sum to 1: Mistral 5 Nano's sum to 3.16); readers show each one's share, the weight over the row's sum |
| stream_norm | f32[L][T][hc] | always: each stream's norm after the layer |
| write_norm | f32[L][T][hc] | always: the norm of what the layer added: its output less its input, less what the layer keeps of its input streams where that is fixed (Mistral 5 Nano: its mixes, 0.81 to 0.95 of each stream a layer; NaN where they cannot be read) |
| resid_norm | f32[R][L] | flags & 4: the residual's norm as the head reads the row |
| lens | i32[R][nl][K], f32[R][nl][K] | flags & 2: the logit lens's top K and log-probabilities |
| J-lens | i32[R][nj][K], f32[R][nj][K] | flags & 16 |
| output | i32[R][K], f32[R][K], f32[R] | flags & 1: the next-token top K, log-probabilities, entropy |
| at ids | f32[R][n] | flags & 64: the next-token log-probabilities at the LIDS ids |
| attention | u32 na, u32 A, u32 C, u32 NR, u32 layers[na], then for each of the last NR head rows (1 ≤ NR ≤ R): i32 src[na][A], f32 w[na][A], f32 ent[na], i32 src_all[C], f32 w_all[C], f32 ent_all | flags & 128: the attention of the STEP's last NR head rows, in order. Per row and attention layer its softmax averaged over the heads: the A heaviest sources (positions, heaviest first) and weights, and the heads' mean entropy (nats); then the layers' mean row's C heaviest and its entropy. Every entropy is of the keys' weights renormalised to 1 (a sink left out) |
| heads | u32 H, u32 nh, u32 layers[nh], then for each of the NR rows: f16 hw[nh][H][A] | flags & 256 (with 128): layers are the attention's, in its order; each query head's weight at the row's A sources of its layer, in order (0 past them); their mean is w. V4.1: 128,000 bytes a row (40 layers, 64 heads, A 25) |
| sink mass | for each of the NR rows: f32 mass[na], then with flags & 256 f16 hmass[na][H] | flags & 512 (with 128), where the heads have sinks (V4.1): each layer row's weight on all its keys, the heads' mean, then each head's; the sinks' is 1 − mass |

A reader refuses a flag it does not know, and a record whose length its flags do not account for.

### RSUM

| Part | Layout |
|---|---|
| head | u32 L, u32 W (hc × n_embd), u32 sink |
| n | u32[L]: rows summed at each layer |
| sum | f32[L][W]: the sum of the prompt rows from position sink on, each position once |
| last | f32[L][W]: the prompt's last row |

`sink` is at most the prompt's last position. A layer the engine did not compute has n 0 and its last row NaN; one it
computed on fewer rows (V4.1's, below) has n below the prompt's.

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
| Streams (hc) | 4 on its models | 4 on Flash Next and Qwen4, 3 on Mistral 5 Nano, else 1 |
| Routing (k) | read | read on a MoE model (0 on a dense one, when a decode is more than one ubatch: `-b` above `-ub`, or when its layers route different numbers of experts): every layer of a decode's rows, the last layer on its head rows only, and with `next_lp` on those prompt rows too (they are outputs) (-1 / NaN on the others) |
| Last layer | read | not read: its stream_norm, write_norm and resid_norm are NaN, its RSUM n 0, its last row NaN; its routing on the output rows only (head rows, `next_lp`'s rows) |
| resid_norm (flags 4) | yes | yes; on Flash Next the head mixer's output norm, on Nano its head read's, from the lens graph |
| Layer 0's write_norm | read (the embedding's) | NaN |
| Prompt rows' layers | V4.1, from 512 prompt tokens (2,541 with SSD streaming): layers 20-39 on the prompt's last rows only (at least 1 + (39 − L) × 127 at layer L, rounded to its tiles), as ds4 schedules them; -1 / NaN on the others | every layer but the last |
| Head rows | every reply row, an MTP verify's kept rows, a prompt chunk's last row | each decode's output rows from the prompt's last on; a prompt chunk with none has R 0 |
| Lenses, J-lens (flags 2, 16) | yes | yes; the logit lens at the last layer is the output's top k |
| Attention (flags 128) | with `attn`, on a STEP with R ≥ 1 from the prompt's last row on (a prompt chunk before it has none), for every kept row (NR = R: each accepted row of an MTP verify); V4.1: decode rows only (a prompt sweep's rows have none). A row whose keys are not what the engine's selection guarantees stops it for the rest of the request (the server's log says why; metalscope marks the trace partial). V4.1's compressed keys stand at the first position they pool (row × ratio), summed with a raw key at that position: a position's weight is approximate there, the layer's entropy is over the keys as attended | with `attn`, on a STEP with R ≥ 1, for its last head row (NR = 1); a source past the row's cells is -1 (weight 0) |
| Heads (flags 256) | with `attn_heads`, on every row with attention; a position's weight sums the keys at it, as w does | never |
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
| `X-Scope-Trace-Client` | A name the live feed's `client` filter matches. |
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
| `GET /api/status` | Mode, models, active traces, engine, caps, each model's chat format (`reasoning`, `thinking_format`, `tested`, `edit`), the standing steers (`steers`, `{model: steer}`), the live feed's subscribers (`watchers`). |
| `POST /api/mode` | `{mode}`, `on` or `off`: tracing for every request. |
| `GET /api/live` | The live feed (below). |
| `GET /api/traces/{id}/routing` | A saved reply's routing per reply token, as the live feed sends it. |
| `GET /api/replies` | `{replies: [{id, rid, model, conversation, turn, started, n_tokens}]}`, oldest first: the newest `last` (5, at most 20) saved replies of this server's engine (`engine`: another's), or of one session (`conversation`, with its `client` when it has one; at most 100). |
| `GET /api/sessions` | `{sessions: [{id, client, title, first, last, turns, replies, written, context, model, live, trace}]}`, newest first: the newest `last` (50, at most 200) sessions of this server's engine (`engine`: another's); `trace` the newest reply `events` gives. |
| `GET /api/traces/{id}/events` | `{events}`: a saved reply as the live feed sent it, with the live feed's `experts`, `lens`, `writes` and `attn`. 409 when it cannot be rebuilt. |
| `GET /api/traces/{id}/attn` | `{at, rows}`: a saved reply's attention, rows `from` to `to` - 1 (below). |
| `GET /api/traces/{id}/placed` | `{replies, read_from, lenders, heads_to}`: the earlier replies in a saved reply's context, by where they start (below). |
| `POST /api/lookup` | How much the n-gram lookup helped each token of a saved reply. |
| `GET /api/experts/grid`, `/api/experts/specialists`, `/api/experts/expert` | The board's expert views of one MoE layer, over all chats or a session (`conversation`, with its `client` when it has one). |
| `GET /api/experts/usage` | Router weight per layer and expert over a session's saved replies, or (no `conversation`) the expert tally's. |
| `GET /api/concepts` | Learned concepts. |
| `GET /api/steering`, `/api/steering/{name}/chats` | Concepts as calibrated on the served model, and their conversations. |
| `GET /api/steer` | `{enabled, steers}`: steering on or off and the standing steers, `{model: steer}`; with `?model=M` also `model` and its `steer` (null without one). |
| `POST /api/steer` | `{enabled}`: steering on or off. `{model, steer}`: the model's standing steer, in the header's grammar, checked as the header is (400 with its refusal) and stored with its defaults filled; it turns steering on; `""` or null clears it. Answers `{enabled, model, steer, steers}`. |
| `POST /api/steer/words` | A word vector for the word edit. |
| `GET /api/jobs`; `POST /api/jobs/{job}/cancel` | `{latest}`: the newest GPU job's state; stop one. |
| `GET /api/lens`, `GET`/`POST /api/lens/layers`, `POST /api/lens/use` | The J-lens and the layers the lenses read. |
| `GET`/`POST /api/lens/learn` | Plan or start a lens-learn job. |
| `GET`/`POST /api/model/link` | Link a served model to a checkpoint. |
| `GET`/`POST /api/concept/learn`, `POST /api/concept/calibrate`, `POST /api/concept/delete` | Concept jobs. |

## 6. The live feed

`GET /scope/api/live` is server-sent events, one JSON object per message. Query: `client` (only that client's
requests), `experts`, `lens`, `writes`, `attn` (add those fields to each token; `attn` also the `prompt` and
`prompt_attn` events). Messages are handed over together, up to 50 ms after they were made, so a read may hold
several. Its events (`livestream.py`):

| Event | Fields |
|---|---|
| `start` | `rid, client, model, level, conversation, turn`, `edit` for an answer from one token (`{of, at, steer}`: it is reply `of`'s tokens before `at`, then its own, so its token 0 is the joined reply's token `at`; `steer` the edit's own), and `steer` when the reply runs steered (its header's or the model's standing steer, as `X-Scope-Steer-Accepted` echoes it) |
| `prompt` | `rid, client, n, tokens`: with `attn`, once the prompt is known, before its first token: each prompt token's `[text, kind]`, kind 0 template or special, 1 system, 2 user, 3 tool (a call, a result), 4 an earlier reply (Qwen's chat template; another's tokens are 1) |
| `prefill` | `rid, client, read`: the prompt tokens read so far, one per prefill chunk |
| `prompt_attn` | `rid, client, at, rows`: with `attn`, once the prefill is done, where the engine scored prompt rows (oMLX): the prompt's last `livestream.PROMPT_EVENT_ROWS` (1,000) at most, `rows[k]` the attention of the row at position `at + k` (it chose the prompt token after it), as a token's `attn`, or null; the rest by range (below) |
| `token` | `rid, client, i, id, text, p, entropy, alts, n_layers`; `kind` 0 a chat template token (as the prompt's kind 0), else 4; on the reply's first token `think`, where its thinking stands after the prompt's last 8 tokens (`true` open, `false` closed, `null` not known; a saved reply's from its saved prompt); and the optional fields below. A special token (the tokenizer's) is never sent: its place in the reply is a gap, counted as the template's |
| `end` | `rid, client, trace_id, n_tokens, text`: the final text. A request that ended without finishing (aborted, failed in the engine) or recorded nothing: `trace_id` and `text` null, `n_tokens` those announced, `unfinished` true |
| `capped` | `rid, client, tokens`: once saved, after its `end`, when the trace reached its cap: the reply's first `tokens` tokens kept |
| `lookup` | `client, ask, reading, done, next, elapsed, expect`: where a `POST /scope/api/lookup` is, to the client that asked (`lookup.Run`): the pass (0 with the lookup, 1 without), the shares of it done and at the next checkpoint, its seconds so far and expected |

A token's optional fields:

| Field | From the capture | Present |
|---|---|---|
| `lens`, `lens_by` | lens or J-lens ids | when the row that chose the token read a lens |
| `lens_logit` | lens ids | beside a J-lens, when the logit lens read too |
| `lens10`, `lens10_logit` | their ids and log-probabilities | with `lens`: of `lens` and of `lens_logit` |
| `experts`, `expert_w`, `expert_k`, `expert_layers` | experts, weights | with `experts`, when the file has routing (k > 0); not on the reply's last token (never fed) |
| `writes`, `write_k`, `shares` | write_norm, stream_norm or resid_norm | with `writes`; `shares` where every layer's output size is recorded and there are no `reads` |
| `reads`, `read_k` | none (Inkling 2 on oMLX) | with `writes` |
| `attn` | attention (flags 128) of the row that chose the token | with `attn`, when the engine recorded it |

`lens` is the lens's top word at every layer it read, shallow to deep, `[[layer, id, text], ...]`: the J-lens's where
one is installed (`lens_by` `"jlens"`), else the logit lens's (`"logit"`); `lens_logit` the logit lens's beside a
J-lens, the same form. `lens10` and `lens10_logit` are those layers' top 10, `{l, k, i, w, c, p}`: `l` the layers, `k`
the words a layer, `i` the distinct token ids and `w` their texts, `c` per cell (layer by layer, in rank order) an
index into `i` and `w`, `p` per cell a byte, round(−ln p × 20), 255 where none is known: about 2.5% relative near p = 1
(0.975 reads back as 0.95). `top`'s LENS draws the written token at the logit lens's last layer (the output) from `p`,
the token's own probability; it and `alts` are to 4 decimals.

`experts` are the experts of the forward the token was fed into, `expert_k` a layer, every MoE layer in order in one
list; `expert_layers` is the model layer (from 0) of each. `expert_w` is each expert's share of its layer's routed mix,
0-255, from the router probabilities as a trace keeps them (float16), so the live feed and a saved reply's routing give
the same bytes; an expert counts for a token (the expert tally, `top`'s reply count) when its share is among the token's
3 largest, ties in the router's order, and above 0 (a token with fewer counts for those). A MoE layer whose routing
was not recorded on a token (Mistral 5 Nano's recurrent ones on oMLX, on rows of a compiled block) keeps its place, its
ids and `expert_w` all 0, live and in a saved reply's routing; a layer that has routing always has a weight above 0.

`writes` (write_norm) is each layer's raw layer contribution in the forward that chose the token: the size of what it
added to the token's state, ‖out − in‖ per stream, not its effect on the output. One list, layer by layer, `write_k`
streams each (1 for a single residual). `shares` is one number a layer: its whole write (the root of its streams'
squares' sum) over the whole residual it read, the layer before's output; layer 0's is 0 (the embedding's size is not
recorded). `reads` is where each of Inkling 2's visits read from, `read_k` a visit: the share of each finished block,
the embedding's first (0 while not finished), then the running sum's. All to 3 significant digits.

`attn` is `{layers, L, Lreads, top, reads, spread}`: `L` each layer's `[[source, weight]]` heaviest first, the heads'
mean, `top` the layers' mean row's (its heaviest 100 on oMLX, 40 on ds4 and llama-server); a source is a position in the conversation (the prompt's 0 to n - 1, then the reply's), weights
to 5 decimals, sources -1 left out. `Lreads` is each layer's exp(entropy), `reads` exp(their mean), `spread` the mean
row's exp(entropy), to 1 decimal: the keys an even spread would cover. Where the heads have sinks (ds4's V4.1) it adds
`Lsink`, each layer's weight on them (1 − its weight on the keys), to 5 decimals. With settings `attn_heads` (oMLX and ds4) it adds `Hn`, the query heads a layer, and `Hb`:
one base64 string a layer, in `layers`' order, the float16 little-endian bytes of that layer's [`Hn`, k] weights,
head-major, k its sources in `L`, in `L`'s order. The heads' mean is `L`'s weight; a head's sum is its weight on the
sources kept. Where the heads have sinks also `Hs`: one base64 string of float16 [layers, `Hn`], each head's weight on
its sink. Present where the row has every head's weight on its sources; never on `prompt_attn`'s rows (those by
range). A trace keeps it as `attn_src`, `attn_w` ([n, A]), `attn_ent` per attention layer and `attn_all_src`,
`attn_all_w` ([n, C]), `attn_all_ent` (meta `attn_layers`; meta `attn_entropy` 2: the entropies are the keys'
renormalised, set where the model has no sinks or its rows hold `attn_mass`; a sink model's trace without it, and
its live rows without `attn_mass`, send their reads null), from the prompt's last row on (the rows that
chose a reply token), and on oMLX the prompt rows its prefill scored; rows without it -1 / NaN. Where the heads have sinks also
`attn_mass` per attention layer ([n]: the weight on the keys), with `attn_heads` `attn_hmass` ([n, heads]: each
head's). With `attn_heads` also `attn_hw`
([rows, heads, A], each head's weight at `attn_src`'s places, 0 past them): stored uncompressed from its first row
with heads (meta `attn_hw_from`) to its last, NaN inside where a row has none; a trace without `attn_hw_from` keeps
every row (NaN on the prompt rows, unless `attn_heads` is `"prompt"`). The weights are float16 (a trace saved before
keeps float32; both read the same). `/scope/api/traces/{id}/events` takes the same asks (with `attn`, the prompt's last
rows as one `prompt_attn`). `GET /scope/api/traces/{id}/attn?from=A&to=B` is rows A to B - 1 of a saved trace,
`{at, rows}`, each as a token's `attn` or null, at most `livestream.ATTN_RANGE_MAX` (1,024) a call (read off the file
alone, not the whole trace); `heads=0` leaves `Hn` and `Hb` out.
`GET /scope/api/traces/{id}/placed` lists the earlier replies of its conversation whose token ids begin its context
(`{replies: [{trace, start, n, read_from}], read_from, lenders}`): where an earlier request read text this one took from the
prompt cache. One whose prompt's ids begin it but whose own tokens the chat template rendered again (Mistral's newline
after `[THINK]`: at most 8 tokens skipped, 8 of its own matching after each) is listed too, `exact: false`, `n` its span
in this context and `shift` `[[q, d], ...]` (from position q on its token is `q - start - d`): top opens it; `lenders`
take its rows only where the ids agree, as any trace's. `lenders` (`[{trace, read_from, to}]`) are the traces whose
rows `read_from` to `to` - 1 stand for the rows a prompt cache served this one: the same conversation, model, engine, steer (its layers and positions too) and attention
layers, their fed token ids the same as its own up to `to` (a row depends only on the tokens up to it), `read_from` the
first of those rows it holds attention at (a lender holding none is left out).

oMLX writes no capture file: metalscope reads the same quantities in its own process (`capture.py`,
`adapters/generic.install_attention`), on models whose attention computes its queries in `_prepare_projected_qkv`
(mlx-vlm's Qwen3.5 family, Flash Next with QSA's selection): every row of a forward that reads logits, up to 16 (a
decode, every row of an MTP verify window, kept or not), else its last row; and a traced request's prefill, the
prompt rows it reads, each against the keys up to it. On Flash Next and Qwen4 35B A3B with tensor units (M5) `adapters/qsa_rows.py` scores
every one, up to 1,024 rows at a time, with QSA's selection made by oMLX's own kernels and a copy of its attention kernel
that keeps the scores (`tests/test_qsa_rows_omlx.py` holds it to the general path); elsewhere the general path scores
the last `capture.PROMPT_ATTN_MAX` (2,000), 16 rows at a time (QSA's selection as oMLX's prompt path makes it), as it costs 0.6-1.25 s a 1,000 rows. Rows a prompt cache served are not read
here, so have none: they are in the trace of the earlier request that read them. Batch-one forwards only (rows of a batch of several requests are -1 / NaN). Unless settings
`attn` is false. With settings `attn_heads` true, the same softmax gives each head's weight on its layer's kept sources
(`attn_hw`) on the rows that chose a reply token (8,000 bytes a row on Qwen4 35B A3B: 10 layers of 16 heads; 14,400
on Flash Next); `"prompt"` on the prompt rows too (about 500 MB more on a 64k prompt). They count toward a trace's cap
(1.5 GB in memory, `live.TRACE_MAX_BYTES`) and go first: from the row where a step would pass it, the trace keeps the rest
without heads (meta `attn_hw_to`; the live feed sends none from there, `/placed` answers `heads_to`), the reply
recorded. With `"prompt"`, a prompt chunk whose heads with the rest of the prompt's would leave less than 256 MB
(`live.HEADS_RESERVE`) for the reply keeps none: the block starts at a later chunk (`attn_hw_from`), so a long
prompt keeps its last rows' heads and the reply's (Qwen4: past ~91k prompt tokens). The setting takes effect at the next traced request when none is
in flight, as `attn` does. ds4 records them on the rows with attention (V4.1 and Qwen3.8; `"prompt"` adds none), the cap dropping them first as here; llama-server
records none.

A token is announced about one forward after it is sampled, once its row is in the capture. The last sampled token
is never fed, so it has no routing or writes. `end` is authoritative.
