# Changelog

## 0.2.0 (2026-12-24)

### New

- `metalscope bench` measures memory on oMLX: the server's own count, sampled 4 times a second while one fresh
  prompt of each `--contexts` length is read and answered, tracing off and on (idle, reading, writing, in GB;
  `--memory-only`: these alone); `docs/measurements.md` gets a Memory table once a run has it. ds4 and llama.cpp
  have no such count.
  [Commands](docs/commands.md).
- `metalscope needle [MODEL] [--context N]`: a needle in a haystack as one traced chat. It asks for a model that can
  answer now and a context length (or takes them as given), plants one sentence among that many tokens of bland
  notes and asks for it; the reply, whether it states the answer, and the trace are printed, and the session opens
  in `top` (`v`: where the answer's tokens read). [Commands](docs/commands.md).
- Muse Glimmer 1.5 on oMLX 0.8.7: the logit lens through its head's scale and soft-cap, attention at all 52 layers
  (the window layers over their 2,048-key window, the mean row from the 13 full layers), read as on llama.cpp; a
  traced reply is the untraced one bit for bit; thinking off sends `reasoning_effort: low`. Known: top shows its
  thinking as answer while a reply streams. [Backends](docs/backends.md#omlx).
- Mistral 5 Nano on oMLX 0.8.7 (MTP): its 3 streams and what each layer writes, the logit lens, routing at its 28
  MoE layers (the 20 recurrent ones not on rows oMLX runs as its compiled MTP verify block) and attention at its 8
  attention layers, read as on llama.cpp; with thinking off it thinks at low effort, its template's own off.
  Steering's effect on it is not measured. [Backends](docs/backends.md#omlx).
- Attention per head on oMLX (experimental), behind settings `attn_heads` (off by default): each head's weight on its layer's 25
  heaviest sources, kept in the trace (`attn_hw`) and sent as the live feed's `attn.Hn` and `attn.Hb`;
  `scripts/attn_heads.py` ranks the heads on a range of a saved reply; top's attention screen shows them in a grid
  over TOTALS (hover or click a head). `true` keeps the reply's rows, `"prompt"` the prompt's too.
  [The capture contract](docs/capture-format.md#6-the-live-feed), [Attention](docs/attention.md#heads).
- Attention per head on ds4 too (experimental; V4.1, Flash Next and Qwen4 35B A3B): with settings `attn_heads`, each
  head's weight at each recorded layer's kept sources, from the same scores the mean is made of (STEP flag 256; the
  patch changes, so `metalscope ds4 install` rebuilds). `bench --heads-only` measures it on ds4.
  [The capture contract](docs/capture-format.md#step), [Attention](docs/attention.md#heads).
- top's heads grid (experimental, with settings `attn_heads`) in three forms, `h` to step them: full (a row a layer), compact (two layers a line, ▀; the default
  where a row a layer would take over half the column) and folded (one line). A head's heaviest source is
  underlined pink in the session; past 32 heads, 2 columns a head where they fit. [Attention](docs/attention.md#heads).
- top's attention screen: amber is what is read (never solid), pink the selection and what the mouse points at (and
  a head pinned). With nothing picked the session is lit by the whole reply's reads (TOTALS'); a token clicked or
  stepped to (`←/→`), or a passage, lights its own, the token solid pink (a hover over it pink text on a pink wash);
  a click on it or `esc` goes back to the whole reply. A click on a prompt token selects it, its row recorded or not,
  shown as a pinned reply token is; none of its rows recorded, its list under TOTALS is its title alone, `prompt
  attention not recorded`. The now line is one line; its shares by region are gone (the band shows them).
- A standing steer: `metalscope steer NAME [DOSE] [+ ...]` (or `POST /scope/api/steer {model, steer}`) steers every
  request to the served model that sends no `X-Scope-Steer` header, until `metalscope steer off`; one per model, in
  the server's memory (a restart drops it, and on oMLX the model unloading). `GET /scope/api/steer` and
  `/scope/api/status` (`steers`) list them, and the live feed's `start` event names the steer a reply runs under
  (`steer`). metalscope's own requests (learn, calibration, grading, `bench`, `doctor --live`) send a blank steer
  header, so none of them inherits it. [Steering](docs/steering.md#a-standing-steer).
- `top` steers. The steer it shows and sets is the server's standing steer for the model watched (status `steers`,
  `/scope/api/steer`). `6` opens the Steer page: enter adds a concept at the dose under the cursor (up to 8) or
  changes its dose, no steering or `x` takes it out, `c` calibrates it, `C` then `y` stops the running job, `l` then
  `y` links a same-shape model. The header shows the steer as a chip; each reply's title says the steer it ran
  under. A running learn, calibrate or J-lens learn job shows the job widget at the foot of every page (its steps,
  bar and time left; the page gives up those lines), `option+x` (`alt+x`) on any page stops it, asked first, and
  once it ends its result stays there until the next key. `:` opens a command line for `steer` and `concept`
  (`:help` lists them). The LENS word edit works in `top`: it sends the edit as
  its own request and shows the reply answered again from the live feed.
- `top` opens a saved reply whose model is not loaded: each model leaves its vocabulary beside its checkpoint as it
  loads (`~/.metalscope/models/<checkpoint>/vocab.json`), all a saved reply's words need. Each server lists its own
  engine's sessions; `ctrl+n` also reaches a stopped server while another answers, showing its saved replies and
  sessions (read from the one up), its header saying it is stopped. What needs the model itself (the word edit,
  LENS's size, a first engram lookup, steering, `:`) waits for it. A saved reply's title names the steer it ran under,
  as a live one's does. The index records each reply's engine (`engine`; older lines: the hosted engine whose
  `models.json` names the model or whose name ends it, `-ds4`, else oMLX), and `/scope/api/sessions` and `/scope/api/replies` take `engine`.
- `top`'s `:` line takes the J-lens commands: `:jlens` (status), `:jlens on`, `:jlens off`, `:jlens use NAME`,
  `:jlens learn [PATH] until HH:MM | windows N [fresh]` (`y` starts it; the job shows at the foot of the page).
- [Attention](docs/attention.md): how `top`'s attention screen is made, from what an engine records to what a cell,
  a bar and each number show, with an example worked by hand that a test holds to the code, and the engines'
  differences.
- `metalscope bench` also times the writing speed watched, at medium: the live feed held open as `top`'s board
  holds it, then as its attention screen does, and read while the replies are timed. `--overnight` marks the run's
  file as made overnight with the machine not in use; `docs/measurements.md` is made from such files
  (`scripts/measurements.py`, the files in `docs/bench/`), with watched columns.
- `metalscope bench --top board|attention` times every row with `top` attached, on its board or attention screen (the
  same stand-in as the watched rows, which it leaves out). `bench` also says when front ends were already attached, so
  every traced row was watched (`/scope/api/status` `watchers`, the live feed's subscribers). `docs/measurements.md`
  leaves both kinds of run out.
- oMLX 0.8.7 and 0.8.9 are the versions supported; 0.8.0 to 0.8.5 no longer are (an older oMLX runs untraced): update
  oMLX.app, then `metalscope omlx install` and `metalscope omlx restart`. The hook is a `sitecustomize.py` beside the
  package link, found through the `PYTHONPATH` metalscope opens oMLX.app with; `omlx install` removes the `.pth` an
  earlier metalscope wrote in `~/.local/lib/python3.11/site-packages`, and `omlx restart` quits and reopens an app
  that was started without the hook. A steered request sets oMLX's own `bypass_prefix_cache`, so it reads and writes
  none of oMLX's prefix stores. DFlash decoding (oMLX's block drafter, which replaces MTP) is not checked: a trace made
  under it is unchecked, and marked partial where oMLX 0.8.9 packs several requests' rows in one forward.
- oMLX 0.8.9 with MTP verifies up to 512 tokens at once when a reply copies its context (16 on 0.8.7): such a window is read
  as any reply's, every row's lenses and attention, live and saved. Past 16 rows oMLX's kernels round differently, so
  the values of such a stretch differ from an MTP-off run of the same text as under any rounding change (Qwen4 35B:
  residual norms 0.6% at the median, single rows far more; the output's top token the same on every row): the trace
  shows what was computed.
- Mistral 5 Nano on oMLX 0.8.9 has no routing at its 20 recurrent expert layers on nearly every reply row, MTP on or off
  (oMLX compiles one-token steps too). [Backends](docs/backends.md#omlx).
- Attention of prompt tokens on oMLX: a traced request records the attention of the prompt rows its prefill reads. On
  Flash Next and Qwen4 35B A3B with tensor units (M5) every row, by a scorer built on oMLX's own QSA kernels (Qwen4
  35B A3B: about 19 ms a 1,000 rows at 8k tokens, 20 ms at 30k, 37 ms at 100k); elsewhere the last 2,000 rows (about
  +1.2 s a request at 8k, +2.2 s at 100k). Rows a prompt cache served were read by an earlier request, and are in its
  trace. `top`'s attention screen shows them as a reply token's: hover a prompt token in the session for its sources,
  click to pin it (the session lights what it read); a saved reply's rows come from its trace or the earlier reply's
  that read them as they come into view (the new `/scope/api/traces/ID/attn?from=&to=`; `placed` now gives each
  reply's `read_from`). The live feed sends the prompt's last 1,000 as one `prompt_attn` event. Traces keep attention
  weights as float16 (older traces' float32 still read).
- `top`: `g` inspects a reply's engram over the whole session: MAP colours every earlier reply of the conversation too, and the sweep runs until the answer comes.
- `top`'s attention screen: under the panel, TOTALS (the reply so far, each row's layers lit by their own totals); a
  reply token hovered or pinned splits it, its own sources in the lower half, each pane with its own wheel. `w` now
  looks back from each token: only its sources within the last 100k, 10k, 1,000, 100, 50 or 10 tokens before it, the
  windows shorter than the reply's context offered (shares still of its whole attention). The grid marks the token in
  focus; the session draws it bold and underlined.
- `top`'s attention screen: a click on an earlier reply's words in the session opens that reply at that token (found
  by its token ids, `/scope/api/traces/ID/placed`; needs the server restarted), inside the whole session: what came
  after stays drawn, faint, and clickable (a click on the newest reply goes back to it); `f` comes back.
- `top`'s attention screen: a click on a reply token pins the panel to it (▣): hovering others leaves it; `esc` or a
  second click unpins.
- `top`'s attention screen: the token's sources list keeps the tokens just before it, lists up to 100 (oMLX's mean
  row now keeps its top 100, from 40; llama-server and ds4 send 40), and marks on each row which layers have that
  source in their own top (a cell a layer; narrower, several layers a cell).
- `top`'s attention screen: the left half is the session the reply is in, drawn like a chat transcript with its
  markdown, what the token in focus reads lit amber; `z` folds it to those reads. Hovering the right half scrolls it to
  that source. The CONTEXT panel and the hover card are gone.
- `top`: `s` picks a session (the server's sessions, live first, from the new `/scope/api/sessions`); `f` follows the
  live feed again. Full-size MAP shows the shown reply's session alone, a rule row over each turn's first reply,
  and asks for the session's earlier replies (`/scope/api/replies` takes `client` and `conversation`).
- `top`'s board in a terminal of 223 by 60 or more: EXPERTS and RESIDUAL STREAM take the full height; REPLY sits over
  the left two columns, taller; SETTLING is under LENS, for the lens in view only.
- `top`: `?` on a panel full size shows how each of its numbers is made, in up to six lines; on the large board,
  EXPERTS' `?` adds ROUTING SPREAD AND USAGE's and LENS's adds SETTLING's; engram inspection shows its own. The
  attention screen has `?` too, and its key line drops whole keys when it does not fit.
- `top`'s attention screen: a band cell hovered draws a bracket down its tokens' lines in the session, with the hover
  line's share beside it (`] 27%`), following the layers chosen.
- **Mistral 5 Nano** on llama.cpp (ggml-org's MXFP4 GGUF, family `nemochonk`): traced on its 3 streams, its experts
  (10 of 512) on its 28 MoE layers, attention at its 8 attention layers (read under its sparse selection), the logit
  lens through its head read, and steered a direction a stream. Its capture equals a reference program's within float
  noise; a traced reply equals the untraced one; its chat thinking comes back in `reasoning_content`. Its template has
  no thinking off: metalscope's own requests with thinking off send its lowest effort and llama-server's reasoning
  budget of 0. 45.1 tok/s untraced, 42.2 traced. [Backends](docs/backends.md#the-llamacpp-backend).
- **Muse Glimmer 1.5** on llama.cpp (Meta's Q4_K GGUF, family `muse_glimmer`), with no hook in its llama.cpp model file:
  attention at all 52 layers, its sliding window layers' too, the lenses through its final norm, head, logit scale and
  softcap, and steering. Known: top shows its thinking as answer while a reply streams; it has no thinking off
  (metalscope sends `low`). The patch changes: recording attention leaves the logits bit-identical on Glimmer (32 to 8,000
  prompt tokens) and on Qwen3.5 2B, Qwen4 35B, Flash Next and Mistral 5 Nano (32 and 3,000), grows the compute buffer
  by at most 56 MiB at 131,072 tokens (Glimmer at 1,048,576: 264 MiB), and records those four models' captures
  bit-identical to before. Run `metalscope llama install --force` once after updating. [Backends](docs/backends.md#the-llamacpp-backend).

### Changed

- A traced reply on oMLX is about 10% faster with `top` attached, at every lens size (Qwen4 35B, MTP on, the attention
  screen watched: 85 to 94 tokens a second at the medium lens, 100 to 111 with the lenses off; untraced 131 as
  before). Under MTP every layer's residual was read one row at a time; a row's named keys past 2,048 tokens are
  scored in place; the streams a layer read come from the next layer's own output; the attention kernel masks and
  scales its own scores. Attention weights past 2,048 tokens may differ in their last stored digit.
- The live feed hands a server's events over together, at most 50 ms after they were made, and encodes an event once
  for subscribers with the same asks: a second `top` on the same screen costs a reply almost nothing, and on oMLX
  the server spends 0.3 to 0.5 ms less a step on a watched reply. Events are the same; one may reach `top` up to
  50 ms later. A `top` that stalled and came back is caught up 32 events a write.
- A traced reply is faster on ds4 and llama.cpp with `top` attached (Qwen4 35B). ds4: 66 to 77 tokens a second at the
  large lens, 75 to 80 at small, 2% at medium and with the lenses off (the top choices found in blocks, a row's
  statistics in one dispatch, the lens rows' head product in a kernel of metalscope's own); lens log-probabilities
  may differ by 3e-5, nothing else recorded changes. llama.cpp: about 4% at every lens size, and a traced
  8,700-token prompt read in 5.1 s where it took 6.6 (a prompt chunk's norms on threads); its traces are
  byte-identical. Both patches changed: run `metalscope ds4 install` and `metalscope llama install` once after
  updating.
- top's attention band shows more than a cell's largest region: a bar is stacked by region in proportion to the
  cell's weight, and a strip cell holding two regions shows the second beneath the first. On a 403,665-token
  session (1,837 tokens a cell) 83 of the 219 strip cells now show a second region, mostly the model's thinking
  inside tool results. No number changes. [Attention](docs/attention.md).
- Where a reply's thinking opens and ends is one rule in top, grading and the Steer page: read over its text (a mark
  split across tokens, or a run of them, counts), and an end mark ends only thinking that is open, so an answer that
  quotes one after its thinking, or with thinking off, stays answer. The live feed's first token event says where
  the prompt left the thinking (`think`), and top's MAP, a reply's counts and EXPERTS read the reply from there.
- ds4: a traced DeepSeek V4.1 prompt runs ds4's own schedule, as an untraced one does: from 512 prompt tokens (2,541
  with SSD streaming) layers 20-39 run on the prompt's last rows only, so the trace leaves the other prompt rows empty
  there (ids -1, NaN). The patch kept every row at every layer under 8,192 rows while tracing (extra engine work);
  that is gone, so `metalscope ds4 install` rebuilds. [The capture contract](docs/capture-format.md#values-not-read).
- top's attention screen: the reading-from strip (the last tokens' reads by region) is gone; the band carries it.
- Removed: the routes `GET /scope/api/concepts/NAME/replies` and `POST /scope/api/jobs/JOB/seen`, and the `jobs` and
  `gpu` fields of `GET /scope/api/jobs` (`latest` stays; `metalscope jobs` lists the last ten). A job the server
  starts runs with `--origin server` (was `pi`): restart the server after updating, since one still running the old
  code starts its jobs with `--origin pi`, which the new command line refuses.
- The Pi extension is removed, with `metalscope pi install|remove`: `metalscope top` and the command line are the
  front ends. The dock is `metalscope top`; `/steer` is `:steer` in `top` or `metalscope steer` (the standing steer);
  `/concept` is `:concept` or `metalscope concept`; `/jlens` is `:jlens` or `metalscope jlens`; `/scope on|off` is
  `metalscope on|off`, `/scope jobs` `metalscope jobs`. `/steer again` and `/steer replay` are gone. Pi still works
  as an ordinary client of the server ([Using Pi (or any client)](docs/dock.md#using-pi-or-any-client), with the
  provider entry to add to Pi's `models.json` by hand: metalscope writes none of Pi's files). An
  installed extension: `metalscope uninstall` removes it (with the rest of metalscope's engine changes), or by hand
  `pi remove PATH` with the path `pi list` shows (it ends in `metalscope/frontends/pi`); `metalscope doctor` names a
  leftover one.
- `top`: EXPERTS' tokens and ROUTING SPREAD AND USAGE count over one scope, `a` stepping it: the reply shown, its
  session (the default; its conversation's saved replies, not every reply of its client) or all chats. Each heading
  names it and what it counted, e.g. `session · 3 replies · 1,240 tok`. At the reply, EXPERTS' tokens and its pages
  are the reply's own, by count; ROUTING SPREAD AND USAGE over a session adds the shown reply to the saved ones where
  they do not count it yet, and over all chats draws the expert tally's, which now also keeps the router weight of
  the replies it counts (steered replies left out; a tally from 0.1.x is counted afresh: the newest 200 saved replies
  on first use, every one with `metalscope experts tally --rebuild`). EXPERTS' lists no longer show two sources side
  by side.
  New route `/scope/api/experts/usage` (a session's, or without `conversation` the tally's); the expert routes take
  a session as `conversation` (with its `client`), no longer a client alone, and answer `traces`.
- `top`'s attention screen: with a window (`w`) set, the band's axis starts where the window lets the reply's first
  token (or a pinned prompt token or passage) read, not at the session's first token; its header names the axis's
  tokens and how many they are (the length alone without a window), and a row of token numbers under the region
  strip's labels marks the axis: its first and last token and round steps between (the band is a line taller: from 32
  rows).
- `top`'s large board: RESIDUAL STREAM shows as many of the model's views side by side as fit (two at least, none
  twice); `tab` stops on each, and `s` changes the one in focus to a view not shown.
- `top`'s attention screen: the layers grid is now a band across the full width, under the header. Its upper block
  shows where the reply so far read, its lower block where the token in focus (or the passage highlighted) read, on
  one axis from the session's first token to it: bars of the selected layers (√ height, one scale for both) over
  a row per group of layers in five steps (one ladder for both), with the regions, turns and the selection marked
  under them. A cell hovered tints its column in both blocks; `w` windows both blocks alike. Under 27 lines of body
  (counted under the key line, so `?` only makes the band shorter) the single grid stays.
- One word for each thing in `top`, the command line and the docs ([glossary](docs/glossary.md)): board, screen,
  served model, norms, dose, calibration, word edit, live feed, lens size, template, TOTALS (the attention screen's
  panel, before TALLY). Wording only: no command, option, route or header is renamed.
- ds4 moves from b3f5018 to 9954874 (49 commits). **Qwen4 35B A3B** runs on ds4 (its own GGUF,
  `download_model.sh qwen4-35b-q4k`): traced, routed and steered as Flash Next is, 109 tok/s with `--mtp`, 101
  traced. Flash Next is about 5% faster traced; its readings are unchanged (old build against new, bit-identical
  but where MTP drafts differently). **DeepSeek V4.1 Flash** runs with the 1214 Q2 file: traced, routed, attention on
  all 40 layers, 22 tok/s (19 with `top` watching). Run `metalscope ds4 install` once after updating.
- The patched llama-server, started by hand with a projector (`--mmproj`), ignores a request's `scope` (its log says so):
  no trace and no steering. metalscope itself never starts it with one.
- llama.cpp moves from b12973 to b13448 (3ea58b1). Readings and steering are bit-identical on Qwen4 35B and Flash
  Next. On the 2B, llama.cpp's own change to its last layer moves the head's output at a prompt's last row computed in
  a batch (the first untraced token's log-probability by 0.0028; the tokens are the same); everything below the head
  is bit-identical. Speeds are within 1% of before. Run `metalscope llama install --force` once after updating.
- llama.cpp on Qwen4 and Flash Next: the patched llama-server, run by hand, takes a stock `--control-vector` (the
  model's width, added to every stream as upstream's; it was refused), and makes the steering projection's tensors
  only when metalscope first sets one. metalscope's steering and readings are unchanged, bit for bit on the
  2B and Qwen4 35B.
- oMLX: a traced request reuses oMLX's prefix cache as an untraced one does (with oMLX's SSD or hot cache on), so a
  long chat's next turn reads only its new text. Its trace keeps every token and starts its records where the prefill
  began (meta `read_from`), as ds4 and llama-server traces do. Steered requests still reuse and store nothing. Every
  oMLX forward is now filed by its position, MTP or not.
- `top`'s EXPERTS and ROUTING SPREAD AND USAGE number layers as the model does, from 0 (`L11`), on a model with
  dense layers between its MoE layers too; before, they counted the MoE layers from 1. The live feed's tokens carry
  `expert_layers` and `/scope/api/traces/ID/routing` gives `layers`. From an older server they read `MoE 12`.
- `metalscope doctor`'s Models table says what works on each model you have: `tested`, `J-lens`, `experts`,
  `engram`, `concepts`, `word edit` (was `edit`; `no` without a J-lens), `attention`. Nothing
  is loaded; `?` where it is not known. `metalscope status --json` gives each oMLX model's `family`.
- `top`'s attention screen gives every percentage as a share of all attention, so a band cell's share is the sum of
  its sources' in the list (which now reads the layers' own rows, not the engine's mean row). The tokens just before a
  token are drawn like any other source; only the template is set aside (`a`), and the set-aside line says what is
  not recorded. `k` is gone: every recorded source counts.
- `top`'s attention screen draws faster on long replies, every screen as before: TOTALS and the whole reply's reads
  keep their heaviest 128 sources instead of sorting all of them (77,000 at 18,000 tokens) on every token and key.
  On the longest saved reply (18,784 tokens) a frame's paint while it streams goes from 61 to 14 ms at its end (13
  to 6 ms at 660 tokens), `←/→` on the finished reply from 21-23 to 4-5 ms. The live feed is cut into events in
  one pass: the first 6.6 MB of an attention reply took 40-370 ms of `top`'s time, now 1-5 ms.

### Fixed

- `metalscope bench`, the heads rows: a reply whose prompt the cache served up to its last row was flagged "heads on
  prompt rows" though its heads were on the reply rows as asked (Mistral 5 Nano, whose short prompt is cached). The
  flag now goes by the setting the row asked for.
- oMLX, MTP on, two or more requests at once: some forwards run for one request alone (a verify window of its own width,
  the token closing a cache block), and their records were filed under the first request, and a steered request among
  them failed. Each is now recorded and steered as its own request's. Traces saved before this keep what they hold.
- oMLX, MTP on: when a request joined others under way, the token each of those was at was not recorded and a steer was
  not applied to it. After a rejected draft the trace and `top` kept the draft in its place, with no word. The token is
  now recorded and steered as any other. Traces saved before this keep what they hold.
- oMLX, MTP on: a trace whose prompt and reply so far oMLX read again (a request joining, MTP given up) is marked
  partial, saying that those rows' attention and most of their lenses are not kept. They were replaced silently.
- ds4: a `--host` passed on after `--` (`metalscope ds4 serve M -- --host 0.0.0.0`) made ds4-server, which has no
  key, listen on that address. It now listens on this machine only, at the proxy's port, with the model the proxy
  names, whatever follows `--`.
- oMLX, MTP on: a reply's residual norms and logit-lens rows were not the ones the same reply gives with MTP off
  (Qwen4 35B: norms off by up to 0.5%, the lens's first pick different in 0.3% of reads). They are now the same,
  value for value, in windows of up to 16 rows. Traces saved before this with MTP on keep their old values. The reply, routing, attention,
  J-lens and final logits were never affected.
- Mistral 5 Nano on oMLX: while a reply streamed, `top` could show one layer's experts beside another layer's tokens
  and grid, its list of layers changing from token to token: the live feed left out the MoE layers a token has no
  routing at. Every token now carries all 28 in order, one with no routing as weights of 0, shown empty as in a saved
  reply. ROUTING SPREAD AND USAGE's shares are over the tokens routed at that layer (they were over all of the reply's:
  too small there), and a layer with none shows a dash. Saved tallies read right as they are; other models' numbers
  are the same. A trace saves all 28 layers too, one that recorded nothing as empty rows: behind a prompt oMLX's cache
  held but for its last token, only the 8 attention layers were saved, and the session's and the tally's counts would
  have put them at other layers.
- oMLX: a traced request whose quantised attention cache held fewer than 8 keys (a prompt of a token or two) could
  abort the server.
- A traced forward that raised part way (out of memory) left the records its first layers made, and on Inkling 2
  the reads its visits carried, to the next forward: they could be filed into another request's trace. They are
  dropped when the rows are cleared.
- A reply oMLX requeued under memory pressure was saved with its own tokens twice (the prompt oMLX folded them into,
  then the reply): repeated tokens, shifted rows, a wrong prompt length. It is saved with its prompt as first read.
- `top`: a request arriving while others read their prompt or wait took their start from them (model, steer,
  session), so replies showed no steer and fell outside their session. Each keeps its start, however many wait.
- `metalscope ds4|llama serve`: when the engine's server died, serve exited 130 as if stopped by hand, with only
  the watch's log line; it ends by saying the server exited, with exit code 1.
- A J-lens fit, and the held-out scores of a lens fit, counted the first 16 positions of a text (the attention
  sink's) when a window started 1 to 15 tokens in; they are skipped as in a window from the start.
- `top`: a reply-strip token wider than the strip lost 4 characters at each wrap; IN THIS REPLY's token left its
  column after wide text (Chinese, Japanese, Korean, emoji); the engram view could count a token whose gain is
  exactly 0.1 nats differently from Python (it held the log-probabilities as single precision).
- `top`'s attention screen read a reply longer than 4,096 tokens by its newest 4,096 alone, under the same
  "reply so far": `top` let the older tokens' attention go, and the band, the layers grid and TOTALS count what
  it holds. It now holds every token's attention, while a reply streams and when a saved one is opened, so the
  totals are the whole reply's and an old token can be selected. On the longest saved reply (18,784 tokens,
  10 layers) the capped total shared 1 of the whole reply's top 10 passages; held whole it takes 43 MB more.
  The same for the other readings `top` cut by count: routing (its totals counted the newest 4,096 tokens) and
  the lens's runner-ups (the newest 2,048) are kept on every token, a saved reply's routing is read whole, and a
  passage in the prompt reads every row of its own (it read its last 4,096; the rows `top` reads are all kept).
- oMLX: reading a long prompt traced with attention on grew oMLX's memory count with the prompt (Muse Glimmer 1.5:
  43 GB at 30,000 prompt tokens, 69 GB at 60,000, against 22 GB untraced). It was MLX's buffer cache: the prompt's
  last rows are scored in windows, each a little wider than the last, so no freed buffer was reused. Every window is
  scored at one width now: 31 to 32 GB from 30,000 to 100,000 tokens, the same records, output and speed.
- oMLX: tracing alone added memory while a long prompt was read (Qwen4 35B at 16,000 tokens: 27.5 GB over
  untraced). A prompt chunk's per-layer records were held to the chunk's end, and the output logits of every prompt
  row were read and then dropped. Records are now evaluated layer by layer and those logits are not read: Qwen4
  91 → 64 GB at 16,000 tokens (untraced 62 to 63), Flash Next no longer refuses long traced prompts at the memory
  ceiling, and a traced prompt is read sooner (Qwen4: first token 1.1 s earlier at 16,000 tokens).
- oMLX: two more prompt reads that were computed and then dropped. A prompt chunk read both lenses on its last 64
  rows, and a prompt with a short chunk (16 tokens or fewer) before a longer one read and kept that later chunk's
  output logits. Neither is read now; such a prompt's later chunks keep no read-outs, as any other prompt's (their
  rows' logits and lens reads are -1 / NaN in the saved trace where they were kept before). A test now
  measures a traced prompt read's memory against an untraced one's.
- oMLX: writing a reply traced with attention on grew oMLX's memory count step by step (Qwen3.8 27B after a
  132,000-token prompt: 29 to 78 GB over 315 tokens, against 29 GB untraced), the same buffer cache cause in the
  places the fix above did not reach: a reply's attention scores, a little wider every step; the layers' mean row of
  each prompt window (Qwen4 35B, Flash Next, Mistral 5 Nano); Muse Glimmer's window layers while their window fills.
  All are sized in steps now (an eighth to a quarter of the keys, 4,096 at most), the later keys masked: the same
  records; on synthetic arrays the cache stays flat (16 layers at 128k keys: 1.3 GB, against 18 GB after 100 steps)
  and a step is no slower. Under 16,384 keys the cache grows a little where the size changes (0.3 GB as a reply's
  keys go from 300 to 1,800 on 48 synthetic layers, against 13.7 GB before) and attention on a short prompt costs
  what it did.
- ds4 and llama.cpp answered a request naming another model with the one loaded, under its name: such a request is
  now refused (409, naming both models and the command to switch); no model named, or the served one, passes.
- A closed capture session stayed referenced by the QSA row reader, and through it the model after oMLX evicted it.
- A prompt's cached rows were borrowed from a reply whose steer had failed or applied partly: neither lends nor
  borrows now.
- `ds4 install` and `llama install` took a build made without `--cuda` as current for `--cuda` (and the reverse).
- `top`'s attention screen on a reply whose prompt a cache served: its prompt rows before the cache's end come from
  a saved trace that read the same tokens on the same model, engine and steer (`/scope/api/traces/ID/placed`'s
  `lenders`); where none holds them, the head says "prompt read from cache: no row before N" (the panels were
  blank with no word why).
- `top`'s session folded to its reads (`z`): a long question (over 320 tokens) folds to the passages read and its last
  160 tokens instead of showing whole.
- `top`'s session folded to its reads (`z`): a passage begins and ends on whole words, and a line's part with no
  word at a passage's edge goes to the gap beside it (a turn's first line no longer shows "." alone).
- `top`'s attention screen: TOTALS is in order of share. It held a row above one up to 10% heavier; while a reply
  streams, a row now moves one place a frame toward its own.
- `top` on DeepSeek V4.1: a prompt's system, user and tool tokens are told apart (DeepSeek's template is read as
  ds4 writes it; every prompt token counted as system before), in the attention screen's regions and the session.
- `top`'s attention screen, the session folded to its reads (`z`): stepping back no longer hides what the reply
  wrote after the token in focus (it showed "N tok to come" in its place): the message in focus keeps up to 160
  tokens after the token in focus, dimmed; later messages stay a summary line.
- `top`'s large board on a very wide terminal: each of RESIDUAL STREAM's views keeps the board's width (50
  columns, or a column a layer on a model with more layers) instead of stretching a layer over many columns.
- `top`: a reply whose attention screen was opened mid-way gets the rest of its attention once it ends.
- `top`'s attention screen: a Qwen reply's thinking ends where its `</think>` was (the engine does not send that
  token), so its answer counts as reply, not thinking.
- Attention regions: an earlier reply that called a tool counts as a reply; only the call and its result are tool.
- ds4 on Flash Next and Qwen4: a long prompt no longer loses its reply's attention now and then. ds4 required every
  row to attend its own position, but a sparse row at the end of a block of 4 sees itself only when its indexer picks
  that block; a prompt chunk's last row missing it stopped the attention for the whole request. The own position is
  now required only where ds4's selection guarantees it, a prompt chunk before the prompt's last row records no
  attention (none was kept), and ds4's log line gives the key count, the largest and smallest key and whether the
  row's own position was there. A reply whose attention stops is saved partial saying so (`ds4-server recorded no
  attention`, `... recorded attention up to reply token N only`). Run `metalscope ds4 install` again.

### Known

- oMLX: a steered reply that is stopped (the client closes the connection) is released with nothing saved.
- A stopped reply that was not steered is saved with no mark that it is partial.
- `top` in a terminal under 223 columns, on a model with no expert layout: the hint under EXPERTS is cut short (it
  names `metalscope experts layout`). On a panel at full size the key line says `esc back`; the panel's number or
  `q` returns to the board.
- Qwen3.8 Flash Next on oMLX was not checked for this release: no copy of the model was on disk. It was last run on
  oMLX 0.8.7 (2026-12-21).

## 0.1.3 (2026-12-05)

### New

- llama.cpp backend: everything ds4 has (traces, lenses, experts, steering), on Qwen3.5 2B, Qwen3.6 35B, Qwen3.8
  Flash Next and Qwen4 35B A3B. Install with `uv tool install "metalscope[llama]"`, then `metalscope llama install`.
- `metalscope top`: the dock full-screen in a terminal of its own, watching every client's replies. Needs Node 22.19.
- Live attention on all three engines: where each token looked, on `top`'s attention screen (`v`).
- Qwen4 35B A3B on oMLX and llama.cpp.
- oMLX 0.8.5 support.

### Changed

- ds4's patch changed: run `metalscope ds4 install` again.
- Tracing with MTP on oMLX is up to 2.7x faster.
- The Pi extension is tested against Pi 1.6.1.

### Fixed

- `metalscope omlx stop` when oMLX's menu-bar app is not running.
- `metalscope experts tally --clear` now holds across server restarts.

## 0.1.2 (2026-11-29)

- ds4 moves from 5379c1c to b3f5018 (246 commits: faster V4.1 and Qwen3.8 decode and prefill, a session memory leak
  on `/ctx` fixed). Run `metalscope ds4 install` again: it rebuilds ds4 at the new commit with the patch.
- `metalscope jlens pull DIR|OWNER/REPO[@REV] SERVED` places a shared Jacobian lens for the served model, so it need
  not be fitted overnight. A shared lens is a lens folder's `lens.safetensors` and `lens.json` (upload with
  `hf upload`); only its shape is checked, and a lens of yours by that name is never overwritten.

## 0.1.1 (2026-11-26)

- oMLX 0.8.4 is supported beside 0.8.0, 0.8.2 and 0.8.3. Inkling 2 Mini is traced on its new fused kernels as on
  0.8.3, and writes 100 tokens a second untraced (71 on 0.8.3). With LoopCD on (off by default), its second run of
  the last layers is neither recorded nor steered, and a steer on those layers acts up to 1.5 times stronger.
- metalscope installs from PyPI: `uv tool install metalscope`, in the README, the docs and the install hints.
- CI: the three GitHub Actions moved to their Node 24 releases.
- The dock's board is laid out again: TOKENS, MAP and LENS on the left, EXPERTS over RESIDUAL STREAM on the right
  (`{` `}` move the divider between them). On a model without experts TOKENS sits over RESIDUAL STREAM. The panel
  keys follow the order: `1` TOKENS, `2` MAP, `3` LENS, `4` EXPERTS, `5` RESIDUAL STREAM, `6` the Steer page.
- The lenses read at three sizes, by name: small (4 layers), medium (a third of the depth, at most 16; the default)
  and large (half, at most 24), spread evenly with the last layer always read. A number saved by 0.1.0 is mapped
  once. LENS grows with its size: small is compact, medium fills its panel, large takes MAP's spare lines.
- The residual stream is recorded on models with one stream too (Qwen3.5 2B, Qwen3.8 27B, Qwen3.6 35B).
- RESIDUAL STREAM's views are named by what they measure and over what: spikes or largest, by hyper-connection
  stream or by layer (Inkling 2: spikes by writes or by reads). Largest is drawn by each layer's share of the change,
  not as a top five. The panel fills its width, and `?` explains the view on screen.
- LENS's speed line per size counts only replies read at that size's number of layers.
- Engram inspection keeps the written token's row however short TOKENS is.

## 0.1.0 (2026-11-24)

First public version.

- Tracing inside the server: a hook for oMLX 0.8.0, 0.8.2 and 0.8.3 (the app is not modified) and a patch and proxy for ds4 at
  5379c1c. Each token's confidence, alternatives, logit lens, experts and residual stream are recorded.
- Engram inspection: a second pass over a finished reply with the model's n-gram lookup off, on models that have one.
- Jacobian lens: fit one per model, or convert a published one.
- Word swap (experimental): one word of a reply removed or swapped in the dock, through the Jacobian lens.
- Steering by request header, thinking included, dosed from the model's own traces.
- Concepts: learn a direction from texts (33 ship; for a new name the model writes its own), calibrate it in
  conversation, `concept pack` and `concept pull` to share.
- Everything learned on a model is kept in that model's folder, `~/.metalscope/models/<model>/`.
- Pi extension: a live dock and the `/scope`, `/steer`, `/concept` and `/jlens` commands.
- `metalscope doctor` checks the install and the engine versions.
- `metalscope uninstall` puts the engines back to stock in one step.
- Run on Qwen3.5 2B, Qwen3.8 27B, Qwen3.6 35B, Qwen3.8 Flash Next and Inkling 2 Mini (oMLX), and on Qwen3.8 Flash
  Next and DeepSeek V4.1 Flash (ds4).
- Inkling 2 Mini needs oMLX 0.8.3 (an older oMLX's Inkling 2 is refused). It is traced over its 48 layer visits; its
  Jacobian lens is fitted on each visit's state (`/jlens learn`), and concepts steer it over a block of 6 visits.
