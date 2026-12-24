# Command reference

See the [glossary](glossary.md) for the words used here.

The CLI (`metalscope --help` prints a shorter list; `scripts/omlx-python -m
metalscope.cli ...` runs the model-loading commands under oMLX's Python):

```
# backends: oMLX, ds4, llama (one serves a model at a time; starting one's model frees the others')
metalscope status [--json]               # each backend: running or not, its models and their context, what is loaded,
                                         # then how to switch, stop and get help (metalscope alone: the same)
metalscope help [COMMAND ...]            # this list (--help), or one command's options: metalscope help ds4 start
metalscope --version                     # the installed version
metalscope omlx [MODEL] | omlx start [MODEL] | omlx stop     # MODEL: ds4 and llama stopped first, MODEL loaded
metalscope ds4 [MODEL|GGUF] | ds4 start [MODEL|GGUF] [--name ID] [--ctx N] [--no-wait] [-- DS4-SERVER OPTIONS] | ds4 stop
                                         # in the background, at the model's full context; the others' models freed first
metalscope llama [MODEL|GGUF] | llama start [MODEL|GGUF] [--name ID] [--ctx N] [--no-wait] [-- LLAMA-SERVER OPTIONS] | llama stop
metalscope omlx install [--app PATH] | uninstall [--app PATH]
metalscope uninstall                     # back to stock: ds4 and llama stopped, the oMLX hook removed (and a Pi extension an
                                         # earlier metalscope installed); data kept
metalscope omlx status | restart [--model ID] | load ID | unload ID | settings ID key=value ...   [--url URL]
metalscope ds4 install [--dir DIR] [--source URL|PATH] [--force]
metalscope ds4 serve GGUF [--name ID] [--port 8009] [--ds4-dir DIR] [--ds4-port 8010] [-- DS4-SERVER OPTIONS]
metalscope llama install [--dir DIR] [--source URL|PATH] [--force] [--cuda]   # --cuda: Linux, an NVIDIA card
metalscope llama serve GGUF [--name ID] [--port 8011] [--llama-dir DIR] [--llama-port 8012] [-- LLAMA-SERVER OPTIONS]

# front ends: this command line and a terminal of its own
metalscope top [omlx|ds4|llama|URL]   # the terminal front end, every client's replies (Node 22.19+); ctrl+n the next
                                         # server, v the attention screen, 6 the Steer page, : a command, ctrl+c quits

# every day
metalscope on | off
metalscope doctor [--app PATH] [--live]   # every piece; what works on each model you have (info only)
                                         # --live: a traced and a steered reply on each backend; exits 1 when a check fails
metalscope bench [--backend omlx|ds4|llama] [--model ID] [--quick] [--rest 60] [--repeats 3] [--max-tokens 300] [--contexts 1000,4000,16000] [--top board|attention] [--heads on|prompt|off] [--heads-only | --memory-only] [--heads-rounds N] [--no-prompts] [--plan] [--json FILE] [--overnight]
metalscope needle [MODEL] [--context N] [--depth 0-1] [--seed N] [--think] [--max-tokens N]   # a needle in a haystack as one chat, to look at in top
metalscope steering on | off
metalscope steer NAME [DOSE] [+ NAME [DOSE] ...] | off | status [--model M]   # the served model's standing steer:
                                         # every request without an X-Scope-Steer header runs under it (alone: status)
metalscope traces | traces status         # saved traces: total, count, size budget (Traces and their size budget)
metalscope traces keep SIZE              # the budget, e.g. 20GB (default 10GB)
metalscope traces auto [on|off]          # automatic cleanup past the budget (on by default); off: only prune removes
metalscope traces prune [--dry-run] [--older-than AGE | --all]  # down to the budget now; or every trace older than
                                         # AGE (7d, 2w, 12h), or all unprotected; --dry-run: say what would go
metalscope traces pin | unpin ID         # never prune this trace, or let it go again
metalscope jobs [cancel [JOB]]
metalscope model list | show NAME | link SERVED CHECKPOINT
metalscope experts tally [NAME] [--rebuild|--clear]   # the expert tally (tokens, router weight) from your chats: its size, count it afresh, delete it
                                         # (cleared, saved traces are not counted again until --rebuild)
metalscope experts layout [NAME] [--rebuild]          # the expert layout EXPERTS' grids are laid out by: build it, or again
metalscope jlens status [NAME]
metalscope jlens learn NAME [PATH] --until HH:MM | --windows N [--fresh] [--model PATH] [--loader auto|mlx_lm|omlx] [--need-gb GB]
           [--job ID] [--origin cli|server]
metalscope jlens use NAME LENS
metalscope jlens pull DIR|OWNER/REPO[@REV] SERVED   # a shared lens (lens.safetensors, lens.json) placed for SERVED
metalscope jlens on | off NAME
metalscope concept list [NAME]
metalscope concept show CONCEPT NAME
metalscope concept learn CONCEPT NAME [--description TEXT] [--corpus DIR] [--engine auto|mlx|ds4|llama] [--url URL] [--model PATH]
           [--loader auto|mlx_lm|omlx] [--writer MODEL] [--need-gb GB] [--sweep-layers ..] [--strengths 0.1,..] [--seed 0]
           [--job ID] [--origin cli|server]
metalscope concept calibrate CONCEPT NAME [--max-tokens 4000] [--url URL] [--job ID] [--origin cli|server]
metalscope concept delete CONCEPT NAME [--yes]                    # its folder on NAME's checkpoint, texts included, to the trash
metalscope concept pack CKPT OUT_DIR [CONCEPT ... | --all] --base-model ID --license ID   # a package to share (Sharing concepts)
           [--license-name NAME] [--license-file PATH]
metalscope concept pull DIR|OWNER/REPO[@REV] SERVED                  # a package's concepts for SERVED

# research (measuring vectors and concepts by hand; top does not need these)
metalscope vector list NAME
metalscope vector norms NAME [--refresh]
```

`metalscope bench` times the model a backend serves now: writing speed with tracing off, at each lens size and
watched at medium (the live feed held open as `top`'s board, then its attention screen, holds it), on oMLX and ds4
settings `attn_heads` off, on (`--heads prompt`: and `"prompt"`, oMLX), off again at medium, each also reading fresh prompts of each
`--contexts` length (`--no-prompts`: writing alone), with each trace's size and save time (`--heads-only`: these
alone; `--heads-rounds N`: off and on N times, off again, with the mean cost and its spread), the word edit, engram
inspection after conversations of each `--contexts` length (`""`: none), and on oMLX the server's memory (its own
count, sampled 4 times a second) while one fresh prompt, the short one and one of each `--contexts` length, is read and
answered, tracing off and on (`--memory-only`: these alone). `--top board|attention` runs every writing
and heads row with the live feed held open as `top` holds it on that screen, and leaves out the two watched rows. It is
best effort: other requests to the server skew the numbers, and it says when front ends were already attached (every
traced row was then watched). Each measurement starts after a `--rest` (60 s; the Mac slows itself under
sustained load) and tracing off is measured again after watched to show any drift. It marks a part the model or server
cannot do as n/a with the reason; `--json` keeps every repeat; `--overnight` marks the run as made overnight with
the machine not in use; `--plan` prints the run and its rough length, sending nothing. It puts back the lens size and
`attn_heads`.

`metalscope needle` asks a served model one question whose answer is a single sentence (a pancake recipe's secret
ingredient) placed among about `--context` tokens of bland record-book notes, at `--depth` of them (0.5). With no
MODEL or `--context` it asks on a terminal: a model that can answer now (each of a running oMLX's, the one a hosted
engine serves) and a length (`8k`, `64000`; enter: 8,000). The request is an ordinary chat: traced whatever the mode,
no steer, thinking off (`--think`: on), a new haystack each run (`--seed` repeats one). It prints the reply, whether
it states the answer, and the trace; in `top` the session is "Volume LENGTH-DEPTH" and the attention screen (`v`)
shows where the answer's tokens read.

`metalscope top`'s keys (`?` on the board explains the panel in focus; on a panel full size it shows how each number is made):

| Where | Keys |
|---|---|
| Anywhere | `ctrl+n` the next server (a stopped one too: its saved sessions), `v` the attention screen, `:` a command, `option+x` (`alt+x`) stops the running job, asked first, `ctrl+c` quits |
| Board and panels | ←/→ or `h`/`l` a token, shift ←/→ ten, alt or cmd ←/→ or `H`/`L` a sentence, page up/down 25, home the first, `f` (or `end`) the newest, followed; `u`/`U` the next or previous unsure token |
| | `tab` the next panel, `?` what it shows, `s` the other lens (RESIDUAL STREAM: its view), `m` the mini board, `6` the Steer page, `g` engram inspection, esc back, `q` the board at once; the key line names the numbers that do something as one, `1-6 panel` |
| The board | `1` TOKENS, `2` MAP, `3` LENS, `4` EXPERTS, `5` RESIDUAL STREAM open that panel over the board; the same number again, the board; `o` the server's sessions, from any page but the mini board (`s` too on MAP and the attention screen) |
| The one-panel board | `tab` cycles the panels; a number picks one |
| LENS | ↑/↓ a layer, `-` `+` fewer or more layers read (small 4, medium 16, large 24 on Flash Next; past small, off), enter edits a word (experimental), `x` steering off |
| EXPERTS | `[`/`]` its layers; `{`/`}` a layer less or more, RESIDUAL STREAM the lines; `4`, then enter a layer's page (`tab` its other list), then an expert's (`b` the expert before); `a` the reply, its session or all chats; on the large board (223 by 60 and up) ↑/↓ also move ROUTING SPREAD AND USAGE under it, and a click on its list picks the layer |
| RESIDUAL STREAM | `s` the next view (spikes and largest by hc stream, then by layers; Inkling 2 spikes by raw contribution and reads: what the model records); `{`/`}` as on EXPERTS |
| TOKENS | ↑/↓ the next or previous unsure token |
| Steer page | ↑/↓ a concept, ←/→ a dose, enter adds the concept to the server's standing steer (or changes its dose), no steering or `x` takes it out; `c` calibrates it; `d` then `y` deletes it (to the trash), `n`/`N` a turn of its test chats, page up/down scroll them, `C` then `y` stops the running job, `6` the board; with nothing learned, `l` picks a same-shape model to link, `y` links it |
| Mini board | `[`/`]` more layers, `s` the next RESIDUAL STREAM view, `m` the board |
| `:` line | `steer NAME [DOSE] [+ NAME …]`, `steer off`, `steer status`, `concept [list]`, `concept NAME`, `concept learn NAME [DESCRIPTION] [--corpus PATH]` (`y` starts it), `concept calibrate NAME`, `jlens [status]`, `jlens on`, `jlens off`, `jlens use NAME`, `jlens learn [PATH] until HH:MM \| windows N [fresh]` (`y` starts it), `help`; ⌫ and typing, enter runs, esc closes |
| Attention screen | the token keys but `h`, `l`, `u` and `U`; shift ←/→ (or a drag in the session) pins a passage, read as one token (esc lets it go); esc or `q` the newest again; `l` one layer or all, `w` the window (all, last 100k, 10k, 1k, 100, 50, 10: those shorter than the reply's context), `a` rank template or template aside, `h` the heads grid's form, `z` the session full or folded to what is read, enter opens or closes a fold, `?` how each number is made, `v` the board; the mouse: a click steps to a token, the wheel scrolls the session or a list, elsewhere a token |

Editing a word on LENS (experimental): enter puts the cursor on the word the model wrote; ⌫ removes it, letters or
↑/↓ type another over it, `tab` goes to the next word, esc cancels, enter answers the reply again from that token with the edit at that one position, as `top`'s own request;
the new reply arrives on the live feed. The newest reply only, and not one that ran tools; it needs the
server's `edit_at` (oMLX, ds4 and llama.cpp have it) and a model the server takes the edit for.

`g` on a finished reply, where the model has an engram (Flash Next; V4.1 with disk streaming), reads the reply
again with and without it and marks in blue the tokens it helped; TOKENS shows each token's top choices without and
with it. `g` while it reads stops it; `g` again closes it. The reading holds the GPU, and on ds4 and llama.cpp chat is
refused meanwhile. On V4.1 ds4 reads the reply a token at a time (about 0.07 s a token each reading, on top of the
conversation's read), and an inspection expected to take over 10 minutes is refused.
