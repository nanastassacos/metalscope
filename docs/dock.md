# Front ends

The live feed any client can read, the Jacobian lens (J-lens), `metalscope top`, other clients, and the traces they
save. Steering is in [Steering and concepts](steering.md), the keys and commands in the
[Command reference](commands.md). See the [glossary](glossary.md) for the words used here.

**Lenses.** Each traced reply records the logit lens: the word the model would say if it stopped at each layer. A
J-lens (one per model, fitted overnight, pulled or converted from a published one) reads the middle layers better and
shows words the model holds but never says.

## Live feed

Any client can follow traced replies as they are written at `GET /scope/api/live` (server-sent events, see
`livestream.py`); `experts=true` adds each token's expert routing, `lens=true` each read layer's top 10 and
`writes=true` each layer's raw layer contribution to each of its residual streams (one on most models; Inkling 2: its
running sum, and where each visit's inputs read from) and, without reads, its share of the residual it read;
`attn=true` adds each token's attention and, before a reply's first token, its prompt ([Attention](#attention)).
`GET /scope/api/traces/ID/routing[?last=N]` is a saved reply's routing in the same per-token form.
`GET /scope/api/replies[?last=N]` lists the server's engine's newest saved chats (5, at most 20; `engine=ds4` another
engine's; with `conversation`, one session's of any engine) and `GET /scope/api/traces/ID/events` gives one as the live
feed sent it (same asks), for a client that connects later; `GET /scope/api/sessions[?engine=]` lists the chats by
session. A reply of a model not loaded opens too, from the vocabulary each model leaves beside its checkpoint as it
loads (`~/.metalscope/models/<checkpoint>/vocab.json`); what needs the model itself (the word edit, LENS's size, a
first engram lookup, steering) waits for it.

One trace keeps at most 1.5 GB of records in memory (`live.TRACE_MAX_BYTES`; saved compressed, so a listing shows less; a Flash Next prompt token takes 4.6 KB of it, so
its whole 262k context fits). Each head's weights (settings `attn_heads`) go first: from there a row keeps the rest
(`meta.attn_hw_to`). Past it the reply goes on, the trace keeps the tokens up to the cap with `meta.capped`, and the
board says where the trace stops.

EXPERTS' grids lay each layer's experts out so that experts which fire on the same tokens sit together, once
`metalscope experts layout` has built the model's expert layout from its newest saved traces (kept in
`~/.metalscope/expert_layouts/<checkpoint>.json`; `--rebuild` builds it again). Until then the grid is in number
order and EXPERTS says so.

## J-lens: what the model holds but doesn't say

With a [J-lens](https://github.com/anthropics/jacobian-lens) installed
for the served model's checkpoint (`~/.metalscope/models/<checkpoint>/lenses/<name>/`, chosen with `metalscope jlens use`; see `jlens/`), the
J-lens is read beside the logit lens. Add a lens from a checkout of this repository:

```bash
python scripts/convert_lens.py LENS.pt ~/.metalscope/models/<checkpoint>/lenses/<name> --hf-model <hf id> --checkpoint <checkpoint>  # torch env
metalscope jlens use <served-model> <name>        # not needed while it is the checkpoint's only lens
```

Published lenses for ~40 open models: `neuronpedia/jacobian-lens` on Hugging Face.
Or fit one overnight: `metalscope jlens learn <served-model> --until 07:30`, then
`metalscope jlens use <served-model> <its name>`. A window took about 28 to 35 min on Flash Next and 12 to 17 on Inkling 2 Mini; the job stops if none fits before the
deadline ([lens-fit scores](backends.md#j-lens-fits)). Without a J-lens the board's LENS reads the
logit lens alone, and its edit has no word vectors. A lens belongs to the checkpoint: the same model on ds4
reads it once linked ([Checkpoints](backends.md#checkpoints)).

Or pull one someone shared: `metalscope jlens pull OWNER/REPO[@REV] <served-model>` (or a folder; a repo needs the
`share` extra). A shared lens is a lens folder's two files, `lens.safetensors` and `lens.json`, at the repo's root,
named by the repo; only its shape is checked. To share yours: `hf upload OWNER/REPO <lens folder>`.

## metalscope top

`metalscope top` is the terminal front end. It needs Node.js 22.19 or newer; the package carries it as one bundled
file (a checkout builds it: [Development](development.md#development)). It watches every client's traced replies and
steers through the server: the steer it shows and sets is the server's standing steer for the model watched,
applied to every request for that model that carries no steer of its own.

```bash
metalscope top            # METALSCOPE_URL, else the first known server that answers; none does: it waits
metalscope top llama      # or omlx, ds4, a URL
```

It follows every client's traced replies on each known server (oMLX, the ds4 proxy, the llama.cpp proxy), asking
every 3 s which answer, so a server started later is found. The header lists them: the one shown, those answering,
a dot on one with a reply running. `ctrl+n` shows the next one, with the replies it had since `top` started. A
server's 8 newest saved replies show when it connects (the newest two with all their readings). A server that is
stopped, while another answers, still shows its saved replies and sessions (read from the one that answers); its
header says it is stopped, and steering, `:`, the word edit and LENS's size say it is not running. `ctrl+c` quits. The keys are in the
[Command reference](commands.md).

What it shows depends on the terminal's size:

- **The board** (from 100 columns by 36 lines): a header with the steer on as a solid `STEER` chip (or
  `no steering`), a dim `untested` for a model outside the [Backends](../README.md#backends) table and a status only
  when something is wrong; then the reply strip (its title names the steer the reply ran under), then TOKENS, MAP
  and LENS (SETTLING over it) on the left, EXPERTS over RESIDUAL STREAM on the right (EXPERTS alone where the model
  records no raw layer contributions; `{` `}` give RESIDUAL STREAM a layer of EXPERTS' lines or take it back, remembered). A model
  without experts: MAP and LENS on the left, TOKENS over RESIDUAL STREAM on the right.
- **The one-panel board** (smaller, down to 44 by 23): the reply's last lines and one panel at a time; `tab` cycles
  them.
- **The mini board** (`m`, or under 23 rows; 50 columns): EXPERTS' layers, with MAP (its newest 3 lines; on a model
  without experts, the lines left), SETTLING and RESIDUAL STREAM under them, each as the board draws it; RESIDUAL
  STREAM's history takes a quarter of the rows (8 to 16 lines) and every line left over.
- **The large board** (from 223 columns by 60 lines): TOKENS over LENS beside MAP over SETTLING, through both lenses,
  RESIDUAL STREAM's views side by side under MAP (spikes by stream and largest by layer; a wider terminal shows as
  many of the model's views as fit, each at most 50 columns, or a column a layer); on the right EXPERTS over ROUTING
  SPREAD AND USAGE (for the reply up to the token in focus, or its session with it: the number of experts each
  layer's router weight is shared by, and the focus layer's experts by their share of it, as a histogram and a grid;
  a click on a layer's row picks it). Over all chats it is the expert tally's: the replies of the chats it counts,
  saved ones only (steered replies and automated runs left out). A model without experts keeps RESIDUAL STREAM on the
  right.

The panels: **MAP** is the reply a token a cell, coloured by confidence. **LENS** is the token in focus through the
logit lens or the J-lens, layer by layer (`s` switches lens where both were read; `-` `+` set the server's lens size,
how many layers the next traced reply reads: small 4, medium a third of the depth (at most 16), large half (at most
24), the count on LENS's title; on the board small is compact, medium fills LENS, large takes MAP's lines too, as
many as its layers need).
**SETTLING**, at the top of LENS, shows, for recent tokens, the
layer where the lens settles on the written word (5 lines at most). **TOKENS** is the token in focus: its probability and the model's top 5 (top 10 full size).
**RESIDUAL STREAM** (where its column has room, a mini board about 20 lines; `5` opens it full size) shows each
layer's raw layer contribution: the size of what the layer added to the token's state (‖out − in‖), not its effect
on the output. A cell a layer under the last tokens, the layers spread evenly over its whole width (a layer a column
or more, or a column a layer or more; full size, a column a layer from the left where they fit), its title naming the
model's streams and the view, which `s` switches. Views go by measure and
unit; on several streams (hyper-connections: 4 on Flash Next and V4.1, 3 on Mistral 5 Nano) `s` goes `spikes (hc)`, `largest (hc)`,
`spikes (layers)`, `largest (layers)`; on one stream only the last two, without the tag. `spikes (hc)` strikes a cell
where its layer's raw contribution to a stream is over 2 standard deviations past what it had so far in the reply
(from its 13th token) and is 1% or more of the layer's whole (below), in the colour of that stream; `largest (hc)`
lights each cell in the colour of its stream with the largest, as bright as the layer's whole against the whole of the
streams' means so far; `spikes (layers)` strikes the same way on a layer's whole raw contribution (the streams' combined, the
root of their squares' sum), in one colour; `largest (layers)` (where the layers' shares come with it: every model in
backends.md's table but Inkling 2) lights every layer by its whole raw contribution over the size of the residual it
read, in one colour, its brightness that share over the token's largest (half the share, half as bright; a tenth at
least; layer 0, which reads the embedding, never). Inkling 2 (one stream) has `spikes (raw contribution)`, as spikes
on one stream, and `spikes (reads)`, a cell struck where its layer visit leaned on one of its five sources far more
than usual. It opens on the first view. `?` on it says the model's line and the view's. A steered layer's raw
contribution includes the steer's push. **EXPERTS** lights the experts each layer used to read the token in focus (the other panels show the pass that wrote it); `4`,
then enter, opens a layer's page and from it an expert's page, with the tokens each expert is most distinctive for,
counted from your traced chats with their replies' router weight (`metalscope experts tally`; kept in
`~/.metalscope/models/<checkpoint>/experts-tally.npz`, never shared). `a` on EXPERTS steps what its tokens and
ROUTING SPREAD AND USAGE count over: the shown reply, its session (its conversation's saved replies; the default) or
all chats; each heading names it and what it counted (`session · 3 replies · 1,240 tok`). At the reply, the tokens
are the reply's own, by count. Where this model has no J-lens and a same-shape model has one, LENS points to the
Steer page. `g` opens engram inspection on a finished reply where the model has one (Flash Next, Qwen4 35B A3B; V4.1 with
disk streaming): which tokens the model's n-gram lookup helped. `?` explains the panel in focus where the key line was; on
a panel full size, and on the attention screen, it shows how each number is made.

**Steering.** `6` opens the Steer page: the concepts ranked by calibration, each one's test chats; ↑/↓ a concept, ←/→
its dose, enter adds it to the standing steer at that dose (up to 8 concepts) or changes its dose where it is in it;
no steering, or `x`, takes the concept under the cursor out (`x` on one not in it turns the steer off). `c`
calibrates the concept under the cursor, `d` then `y` deletes it, `n`/`N` step its test chats. On a model with
nothing learned whose shape matches a model with concepts or a J-lens, the page lists those models: `l` picks one to
link (again: the next) and `y` links it ([Checkpoints](backends.md#checkpoints)). The server's refusal is the page's
note. While the model has a standing steer the header shows it as a chip, and each reply's title says the steer it
ran under (`steered calm@0.6 L8`, from the live feed's `start`).

**GPU jobs.** While a learn, calibrate or J-lens learn job runs on the server shown, every page but the mini board
shows the job widget at its foot, over the key line: a head line (the job, its bar, percent, time left, whether chat
is paused, the stop key) and a line a step, the running one's spinner turning. Its lines come out of the page's
height, the page drawn as in a terminal that much shorter, and never take it below the least board (23 rows): on a
short terminal the steps furthest from the running one go first, then the rest, the head line last; with no line
left, the header shows the job and its time left. `option+x` (`alt+x`) on any page, or `C` on the Steer page, asks
on the head line; `y` stops the job, and what the stop says shows under the head line. A job that ends leaves its
result there (its steps, its outcome, the command that goes further) until the next key.

**The `:` line.** `:` on any page opens a line at the foot of the screen for a command:
`steer NAME [DOSE] [+ NAME …]` (sets the whole standing steer), `steer off`, `steer status`, `concept` or
`concept list`, `concept NAME`, `concept learn NAME [DESCRIPTION] [--corpus PATH]` (it says what the job does; `y`
starts it), `concept calibrate NAME`, `jlens` (the served model's J-lens and its others, one line), `jlens on`,
`jlens off`, `jlens use NAME`, `jlens learn [PATH] until HH:MM | windows N [fresh]` (`y` starts it; the job shows
at the foot). `:help`, or enter on an empty line, lists them; esc closes the line. What a
command says stays on the line until the next key.

**The word edit.** Where the server takes it, enter on LENS edits a word of the newest reply: `top` sends the edit
itself, as its own request, and the reply answered again from that token arrives on the live feed like any other;
the client whose reply it was is not touched.

## Using Pi (or any client)

Pi, or any OpenAI-compatible client, talks to the server as an ordinary client: oMLX's address (its settings'),
the ds4 proxy (127.0.0.1:8009) or the llama.cpp proxy (127.0.0.1:8011), whose `/v1/models` gives the context
window as `max_model_len`. Its replies are traced when tracing is on (`metalscope on`) or a request sends
`X-Scope-Trace: on`, and `top` follows them. It is steered through the server's standing steer
(`metalscope steer NAME [DOSE]`, or `top`'s Steer page and `:steer`), or per request with the `X-Scope-Steer` header
([Steering](steering.md)).

metalscope writes none of Pi's files. To pick a served model in Pi's `/model`, add a provider for its server to
`~/.pi/agent/models.json` by hand, one entry a model:

```json
{
  "providers": {
    "metalscope-omlx": {
      "name": "metalscope on omlx (local)",
      "baseUrl": "http://127.0.0.1:8008/v1",
      "api": "openai-completions",
      "apiKey": "OMLX_API_KEY",
      "models": [
        {
          "id": "MODEL",
          "name": "MODEL (metalscope)",
          "reasoning": true,
          "input": ["text"],
          "contextWindow": 262144,
          "maxTokens": 32768,
          "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0},
          "compat": {"supportsStore": false, "supportsDeveloperRole": false, "supportsUsageInStreaming": true,
                     "maxTokensField": "max_tokens", "thinkingFormat": "qwen-chat-template"}
        }
      ]
    }
  }
}
```

`MODEL` and its context are as `metalscope status` lists them. For oMLX the key is the one in
`~/.omlx/settings.json`; the ds4 proxy (`metalscope-ds4`, `http://127.0.0.1:8009/v1`) and the llama.cpp proxy
(`metalscope-llama`, `http://127.0.0.1:8011/v1`) check none, and any word does. `reasoning` and `thinkingFormat`
are for a model that thinks through Qwen's chat template; leave both out for one that does not think.

## Attention

From what an engine records to what a cell shows, with a worked example: [Attention](attention.md).

`v` switches between the board and the attention screen: where the token in focus read from, from each token's
attention (each attention layer's softmax averaged over its heads, its 25 heaviest sources). Across the top, the
band: where the reply so far read (upper block) and where the token in focus, or the passage highlighted, read (lower
block), on one axis from the session's first token to that token. Each block has bars of the selected layers' sum
(√ height, coloured by region; one scale for both) over a row per group of layers (five steps of one colour, of all
attention; one ladder for both), and under them the regions and turns, ▲ at the selection. A cell hovered tints
its column in both blocks and names its tokens and heaviest source; the right column gives each row's share from
1,000 or more tokens back and its median distance. Under the band, from 220 columns, two halves: on the left the
reply over the context as that token reads it (its heaviest sources with a few words either side, in reading
order, lit by weight); on the right what that token reads, each head's share where the reply has head weights, and
TOTALS, each source's weight over the reply, a line each. Narrower, the right half alone. Under 28 lines of body under the key line (a terminal under 32 rows), no
band: the right half keeps the single layers grid; `?` never changes which (its lines make the band shorter). Every
percentage is of all attention. The chat template is set aside: it takes much of the weight and says little.

Keys: the token keys step through the reply (later tokens stay, faint), esc or `q` follows the newest again; `l`
one layer or all, `w` the window (only the sources within the last 100k, 10k, 1k,
100, 50 or 10 tokens before each token, in TOTALS, both of the band's blocks or the single grid, and the token's
sources; only the sizes shorter than the context are offered, and the band's axis then starts where the window lets
the reply's first token read),
`a` rank template or template aside. `z` folds the session to what the token reads (a long question to its reads and its
last 160 tokens) or shows it in full; enter or a click opens or closes a folded block. The mouse over a token, a source,
a TOTALS row or a grid cell shows its text and numbers; a click on a reply token steps to it (again: lets it go), on a
head's tile pins it (esc lets it go; [Attention](attention.md#heads)), the wheel scrolls the session, the sources or
TOTALS under it (elsewhere, a token a notch), and hovering a source on the right scrolls the session to it. `o` (or `s`)
lists the server's sessions, live first: enter opens one's newest reply, and full-size MAP then shows that session's
replies, a rule over each turn; `f` follows the live feed again.

Attention is recorded with every traced reply, on llama-server, on ds4 (Flash Next; on V4.1 reply tokens only) and on
oMLX (every model in [Backends](../README.md#backends)' table but Inkling 2 Mini; a batch of several requests has none). On Flash Next it matched a
reference softmax to within 4e-7 on a weight on all three (V4.1's compressed keys are approximate). It costs about
2% of writing speed at 1-3.5k tokens on llama.cpp (9% at 15k), 3% on ds4 (6% at 15k), and on oMLX at 15k about 1 ms
a decode step, 7 ms a 4-row MTP window. On oMLX a traced
request also records the attention of the prompt rows it reads (a prompt cache's rows are read by the earlier request
that filled it): on Flash Next and Qwen4 35B A3B with tensor units (M5) every one, about 19 ms a 1,000 rows at 8k tokens, 20 ms at 30k, 37 ms at 100k
(measured on Qwen4 35B A3B; under a second for a fresh 31k prompt); elsewhere its last 2,000 rows, about +1.2 s a request at 8k, +2.2 s at 100k.
In `top`'s session a prompt token with a row is hovered and pinned as a reply
token; a saved reply's rows come from its trace, or from the earlier reply's that read them, as they come into view;
an earlier reply's token shows its row when hovered and still opens that reply when clicked. `"attn": false` in `~/.metalscope/settings.json` turns it off.
The live feed sends it only to a client asking `attn=true` (`top` while the screen is shown); a reply from before
comes from its trace.

## Traces and their size budget

`metalscope on` and `metalscope off` set tracing for every request; a request's `X-Scope-Trace` header overrides it.
Untraced requests run at full speed even while tracing is on. On oMLX a traced or steered request prefills its prompt
on its own: never in a forward shared with other prompts (oMLX's packed prefill) or with another Mac (oMLX's Prefill
Accelerator). A traced one reuses oMLX's prefix cache as any request does (the reused rows have no records); a steered
one reuses none. Traces live in `~/.metalscope/traces/<date>/<id>/` (`arrays.npz`,
`meta.json`, the top choices and lens readings among them), indexed by
`~/.metalscope/index.jsonl`. Turns of one chat are grouped into a conversation by fingerprinting the start of the
history.

A traced reply takes about 8 MB on disk, a long reply with thinking 30 MB or more. Traces are kept under a size
budget, 10 GB unless you set another (`metalscope traces keep 20GB`). After each saved trace the server checks the
total in the background and, past the budget, removes the oldest automated runs first (calibrations, ladders,
anything sent with a client name, `X-Scope-Trace-Client`, other than a Pi extension's from an earlier metalscope),
then the oldest chats. It never removes pinned traces
(`metalscope traces pin ID`) or each model's 20 newest unsteered traces, which steering sizes its doses from.
`metalscope traces auto off` turns the automatic cleanup off: then nothing goes until you prune, and doctor warns
when the traces are over the budget.
`metalscope traces` shows the total and the budget; `metalscope traces prune --dry-run` says what would go,
`metalscope traces prune` frees the space now. A trace folder a day old that the index does not list (a save
stopped part way, a lost line) is listed again first and counted like any other. `--older-than 7d` removes every trace older than a week and `--all`
every trace, whatever the budget (pins and those 20 kept). `metalscope doctor` shows the total and how much is
older than a week.
