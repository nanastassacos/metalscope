# Front ends

The live stream any client can read, the Jacobian lens, Pi, `metalscope top`, and the traces they save. Pi's commands are in
[Steering and concepts](steering.md#pis-commands-steer-concept) and the [Command reference](commands.md).

**Lenses.** Each traced reply records the logit lens: the word the model would say if it stopped at each layer. A
Jacobian lens (one per model, fitted overnight, pulled or converted from a published one) reads the middle layers better and
shows words the model holds but never says.

**Pi.** Pi's extension adds a dock with each token's confidence, alternatives, lens and experts, live, and the commands `/scope`, `/steer`, `/concept` and
`/jlens`.

## Live stream

Any client can follow traced replies as they are written at `GET /scope/api/live` (server-sent events, see
`livestream.py`); `experts=true` adds each token's expert routing, `lens=true` each read layer's top 10 and
`writes=true` how much each layer changed each of its residual streams (one on most models; Inkling 2: its running
sum, and where each visit's inputs read from) and, without reads, that change's share of the residual it read;
`attn=true` adds each token's attention and, before a reply's first token, its prompt ([Attention](#attention)).
`GET /scope/api/traces/ID/routing[?last=N]` is a saved reply's routing in the same per-token form.
`GET /scope/api/replies[?last=N]` lists the newest saved chats of the models loaded (5, at most 20) and
`GET /scope/api/traces/ID/events` gives one as the live stream sent it (same asks), for a client that connects later.

One trace keeps at most 1.5 GB of records (`live.TRACE_MAX_BYTES`; a Flash Next prompt token takes 4.6 KB of it, so
its whole 262k context fits). Past it the
reply goes on, the trace keeps the tokens up to the cap with `meta.capped`, and the dock says where the trace stops.

The dock's expert grids lay each layer's experts out so that experts which fire on the same tokens sit together, once
`metalscope experts layout` has built the model's map from its newest saved traces (kept in
`~/.metalscope/expert_layouts/<checkpoint>.json`; `--rebuild` builds it again). Until then the grid is in number
order and EXPERTS says so.

## Jacobian lens: what the model holds but doesn't say

With a [Jacobian lens](https://github.com/anthropics/jacobian-lens) installed
for the served model's checkpoint (`~/.metalscope/models/<checkpoint>/lenses/<name>/`, chosen with `/jlens use`; see `jlens/`), the
J-lens is read beside the logit lens. Add a lens from a checkout of this repository:

```bash
python scripts/convert_lens.py LENS.pt ~/.metalscope/models/<checkpoint>/lenses/<name> --hf-model <hf id> --checkpoint <checkpoint>  # torch env
metalscope jlens use <served-model> <name>        # not needed while it is the checkpoint's only lens
```

Published lenses for ~40 open models: `neuronpedia/jacobian-lens` on Hugging Face.
Or fit one overnight: `/jlens learn until 07:30` (`metalscope jlens learn <served-model> --until 07:30`),
then `/jlens use <its name>`. A window took about 28 to 35 min on Flash Next and 12 to 17 on Inkling 2 Mini; the job stops if none fits before the
deadline ([lens-fit scores](measurements.md#jacobian-lens-fits)). Without a J-lens the dock's LENS reads the
logit lens alone, and its edit has no word vectors. A lens belongs to the checkpoint: the same model on ds4
reads it once linked ([Checkpoints](backends.md#checkpoints)).

Or pull one someone shared: `metalscope jlens pull OWNER/REPO[@REV] <served-model>` (or a folder; a repo needs the
`share` extra). A shared lens is a lens folder's two files, `lens.safetensors` and `lens.json`, at the repo's root,
named by the repo; only its shape is checked. To share yours: `hf upload OWNER/REPO <lens folder>`.

## Pi

[Pi](https://github.com/earendil-works/pi) is a terminal coding agent
(`npm install -g @earendil-works/pi-coding-agent`). `metalscope pi install` installs metalscope's extension as a Pi
package (`metalscope pi remove` removes it); it ships inside the package (`src/metalscope/frontends/pi/`).

In Pi, pick a model with `/model`. The extension registers the backends as providers, `metalscope-omlx` (oMLX's
server, at its settings' address), `metalscope-ds4` (the ds4 proxy, 127.0.0.1:8009) and `metalscope-llama` (the
llama.cpp proxy, 127.0.0.1:8011), each with every model it has whether its server runs or not. Picking a model makes
it the one served, since one fits at a time: it runs `metalscope omlx NAME`, `metalscope ds4 NAME` or
`metalscope llama NAME`, which frees the other backends first. The switch starts when you pick the model,
its progress in the status line, and the first request waits for it. The live stream, the dock and the commands
follow the selected model's server. With `METALSCOPE_URL` set the extension registers that one server instead.
Each model's context window is what its server reports (131072 when it reports none), read again each time `/model`
opens. oMLX's context setting is not checked against memory: past what oMLX's memory guard admits, oMLX rejects the
prompt and Pi does not compact; start a new session with `/new`.

The first session after install says once where to look: "metalscope: replies are traced. ctrl+\ opens the dock,
/scope help the rest." (remembered in `~/.metalscope/pi.json`).

**The dock** (`ctrl+\` or `/scope dock`) is a live side panel. `ctrl+\` again steps in (the keys go to the dock),
again closes it. What it shows depends on its size:

- **The board** (a dock 100 columns by 36 lines, so a terminal 181 columns wide): a header with the steer on as a
  solid `STEER` chip (or `no steering`), a dim `untested` for a model outside the [Backends](../README.md#backends) table and a
  status only when something is wrong; then the reply strip (its title names the steer the reply ran under), then
  TOKENS, MAP and LENS (SETTLING over the telescope) on the left, EXPERTS over RESIDUAL STREAM on the right (EXPERTS
  alone where the model records no writes; `{` `}` give RESIDUAL STREAM a layer of EXPERTS' lines or take it back,
  remembered). A model without experts: MAP and LENS on the left, TOKENS over RESIDUAL STREAM on the right.
- **The one-panel board** (a smaller dock, down to 44 by 23): the reply's last lines and one panel at a time; `tab`
  cycles them.
- **The mini dock** (`m`, `/scope dock mini`, or under 23 rows; 50 columns, in a terminal
  from 100 columns, as the full dock): EXPERTS' layers, with MAP (its newest 3 lines; on a model without experts,
  the lines left), SETTLING and RESIDUAL STREAM under them, each as the board draws it; RESIDUAL STREAM's history
  takes a quarter of the dock's rows (8 to 16 lines) and every line left over. Under 100 columns the dock is hidden.

The panels: **MAP** is the reply a token a cell, coloured by confidence. **LENS** is the token in focus through the
logit lens or the J-lens, layer by layer (`s` switches lens where both were read; `-` `+` change how many layers the
next traced reply reads: small 4, medium a third of the depth (at most 16), large half (at most 24), the count on LENS's
title; on the board small is compact, medium fills LENS, large takes MAP's lines too, as many as its layers need).
**SETTLING**, at the top of LENS, shows, for recent tokens, the
layer where the lens settles on the written word (5 lines at most). **TOKENS** is the token in focus: its probability and the model's top 5 (top 10 full size).
**RESIDUAL STREAM** (where its column has room, a mini dock about 20 lines; `5` opens it full size) is a key a layer
under the last tokens, the layers spread evenly over its whole width (a layer a column or more, or a column a layer
or more; full size, a column a layer from the left where they fit), its title naming the model's streams and the view, which `s` switches. Views go by measure and
unit; on four streams (Flash Next and V4.1, hyper-connections) `s` goes `spikes (hc)`, `largest (hc)`,
`spikes (layers)`, `largest (layers)`; on one stream only the last two, without the tag. `spikes (hc)` strikes a key
where its layer changed a stream over 2 standard deviations past what it had so far in the reply (from its 13th
token), in the colour of the stream it changed; `largest (hc)` lights each key in the colour of the stream its layer
changed most; `spikes (layers)` strikes the same way on a layer's whole write (the four streams' combined, the root of
their squares' sum), in one colour; `largest (layers)` (where the writes come with the layers' shares: every model in
backends.md's table but Inkling 2) lights every layer by how much it changed the residual for the size of the
residual it read, in one colour, its brightness that share over the token's largest (half the share, half as bright;
a tenth at least; layer 0, which reads the embedding, never). Inkling 2 (one stream) has
`spikes (writes)`, as spikes on one stream, and `spikes (reads)`, a key struck where its layer visit leaned on one of
its five sources far more than usual. The dock opens on the first view. `?` on it says the model's line and the
view's. A steered layer's change includes the steer's push. **EXPERTS** lights the experts each layer used; `4`,
then enter, opens a layer's page and from it an expert's page, with the tokens each expert is most distinctive for,
counted from your traced chats (`metalscope experts tally`; kept in
`~/.metalscope/models/<checkpoint>/experts-tally.npz`, never shared). `6` opens the Steer page: the concepts ranked
by the chat test, each one's test chats, enter to steer. On a model with nothing learned whose shape matches a model
with concepts or a J-lens, the page lists those models and `l` links it to one ([Checkpoints](backends.md#checkpoints)); Pi's
pick list puts "Keep it separate" first. Where this model has no J-lens and such a model has one, LENS points to the
page. `g` opens engram inspection on a finished reply where the model has one (Flash Next; V4.1 with disk
streaming): which tokens the model's n-gram lookup helped. `?` explains the panel in focus where the key line was.
The keys are in the [Command reference](commands.md).

While a GPU job runs, a widget above the editor shows its steps and the time left. `/scope on` and `/scope off` set
the level; `/scope` alone shows what is on. Pi's requests are traced by header, independent of the global mode.

Untraced requests run at full speed even while tracing is on. On oMLX a traced or steered request prefills its whole
prompt on its own: no prefix reuse, and never in a forward shared with other prompts (oMLX's packed prefill) or with
another Mac (oMLX's Prefill Accelerator). Traces live in `~/.metalscope/traces/<date>/<id>/` (`arrays.npz`,
`meta.json`, the top choices and lens read-outs among them), indexed by
`~/.metalscope/index.jsonl`. Turns of one chat are grouped into a conversation by fingerprinting the start of the
history.

## metalscope top

`metalscope top` is the dock full-screen in a terminal of its own, outside Pi. It needs Node.js 22.19 or newer; the
package carries it as one bundled file (a checkout builds it: [Development](development.md#development)). It only
watches: no Steer page, word edit or engram inspection (steer from Pi or by header).

```bash
metalscope top            # METALSCOPE_URL, else the first known server that answers; none does: it waits
metalscope top llama      # or omlx, ds4, a URL
```

It follows every client's traced replies on each known server (oMLX, the ds4 proxy, the llama.cpp proxy), asking
every 3 s which answer, so a server started later is found. The header lists them: the one shown, those answering,
a dot on one with a reply running. `ctrl+n` shows the next one that answers, with the replies it had since `top`
started. A server's 8 newest saved replies show when it connects (the newest two with all their read-outs). A
server that goes away stays shown until it is back or `ctrl+n` leaves it. `ctrl+c` quits.

The board and its keys are the dock's ([Pi](#pi), [Command reference](commands.md)); `-` `+` on LENS set the server's
lens size as Pi's dock does, and `a` on EXPERTS switches between all chats and the shown reply's client. From 223
columns by 60 lines the board has a larger layout: TOKENS over the telescope beside MAP over SETTLING, through both
lenses; EXPERTS over RESIDUAL STREAM's two views side by side (spikes by stream, largest by layer).

### Attention

`v` switches between the board and the attention screen: where the token in focus read from, from each token's
attention (each attention layer's softmax averaged over its heads, its 25 heaviest sources). From 220 columns it has
two halves: on the left the reply over the context as that token reads it (its heaviest sources with a few words
either side, in reading order, lit by weight); on the right every layer's reads over the whole context, what the
last tokens read, and a tally of each source's weight over the reply, a line each. Narrower, the right half alone.
The chat template and the 3 tokens before a token are set aside: they take much of the weight and say little.

Keys: the token keys step through the reply (later tokens stay, faint), esc or `q` follows the newest again; `k` 10
or 25 sources a layer counted, `l` one layer or all, `w` the tally's window (the whole reply, the last 1000, 100, 50,
10), `a` the template ranked too, `o` the context's rows packed. The mouse over a token, a source, a tally row or a
grid cell shows its text and numbers; a click on a reply token steps to it, the wheel a token a notch.

Attention is recorded with every traced reply, on llama-server, on ds4 (Flash Next; on V4.1 reply tokens only) and on
oMLX (the Qwen3.5 family and Flash Next; a batch of several requests has none). On Flash Next it matched a
reference softmax to within 4e-7 on a weight on all three (V4.1's compressed keys are approximate). It costs about
2% of decode speed at 1-3.5k tokens on llama.cpp (9% at 15k), 3% on ds4 (6% at 15k), and on oMLX at 15k about 1 ms
a decode step, 7 ms a 4-row MTP window (`experiments/reports/attention-postmerge-checks.md`). `"attn": false` in `~/.metalscope/settings.json` turns it off.
The live stream sends it only to a client asking `attn=true` (`top` while the screen is shown); a reply from before
comes from its trace.

## Traces and their size budget

A traced reply takes about 8 MB on disk, a long Pi reply with thinking 30 MB or more. Traces are kept under a size
budget, 10 GB unless you set another (`metalscope traces keep 20GB`). After each saved trace the server checks the
total in the background and, past the budget, removes the oldest automated runs first (calibrations, ladders,
anything with a client other than Pi's), then the oldest chats. It never removes pinned traces
(`metalscope traces pin ID`) or each model's 20 newest unsteered traces, which steering sizes its doses from.
`metalscope traces auto off` turns the automatic cleanup off: then nothing goes until you prune, and doctor warns
when the traces are over the budget.
`metalscope traces` shows the total and the budget; `metalscope traces prune --dry-run` says what would go,
`metalscope traces prune` frees the space now. A trace folder a day old that the index does not list (a save
stopped part way, a lost line) is listed again first and counted like any other. `--older-than 7d` removes every trace older than a week and `--all`
every trace, whatever the budget (pins and those 20 kept). `metalscope doctor` shows the total and how much is
older than a week.
