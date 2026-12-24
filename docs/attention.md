# Attention

How `metalscope top`'s attention screen (`v`) is made: what the engine records for each token, what `top` counts from
it, and how each count becomes a cell, a bar or a number. The screen and its keys are in
[Front ends](dock.md#attention); the words are the [glossary](glossary.md)'s.

## What is measured

The row at position q of a forward reads the keys at positions 0 to q and chooses the token at q + 1. Reply token i's
row is at position n - 1 + i, n the prompt's length. At each layer with softmax attention the engine takes, for that
row, each head's softmax over the keys the row attends and averages it over the heads: one weight for each position
up to q, the layer's attention row. The layers' mean row is the mean of the layers' rows, position by position (on
Muse Glimmer, of its full layers' only, below).

Only layers with softmax attention have such a row. On the Qwen3.5 family, Flash Next and
Qwen4 those are the full-attention layers (10 of Qwen4 35B's 40: layers 3, 7 … 39); the layers between them have no
softmax. The screen's layers are these, under the model's own numbers: a row `L15-23` holds the recorded layers from
15 to 23, not every layer between.

Of each attention row the trace and the live feed keep:

- each layer's 25 heaviest sources (positions, heaviest first) and their weights;
- each layer's heads' mean entropy, in nats, of the keys' weights renormalised to 1 (a sink left out);
- the mean row's heaviest sources (100 on oMLX, 40 on ds4 and llama.cpp) and its entropy; `top` reads the layers'
  rows instead, so every number has the same sources;
- on a model with sinks (V4.1), each layer's weight on them.

A source outside its layer's 25 heaviest is never seen: it counts 0 in the band, TOTALS and the now line, however
many such sources share the rest of the weight. The weights kept sum to less than 1 where a row is spread. The live
feed sends them to 5 decimals; a trace keeps them as float16 ([live feed](capture-format.md#6-the-live-feed)).

## What top counts

Every percentage on the screen has one base, all of the attention. A row's weights at a layer sum to 1 (on a model
with attention sinks, V4.1, to less: the heads' sinks keep the rest), so a source's share over several rows and layers is its summed
weight divided by rows × layers. `l` picks one layer or all of them. Nothing is renormalised and nothing leaves the
base, so the panels' shares add up and compare. Each share is a floor: not recorded is the weight past each layer's 25
heaviest. On a model with sinks their weight is its own figure, `sink`, beside it.

`top` takes every recorded source of each row and layer. A source j's distance is d = q - j: 0 is the token fed in,
just before the token written. Each source is, in this order:

| Source | Drawn |
|---|---|
| a chat template token (kind 0: specials, role names) | set aside; `a` (rank template) draws it |
| d of `w` or more, where `w` is set (100k, 10k, 1k, 100, 50, 10: those shorter than the newest row's context) | left out (the now line's `earlier`) |
| any other | its weight, the head mean the engine sent |

Setting aside and `w` only hide a source; its weight stays in the base. The set-aside line gives the rest of all
attention: the template's and what is not recorded. With every source TOTALS can list (its 128 heaviest) and, with `w`,
what lies further back, they make 100%. Two tallies are kept:

- **The reply so far**: reply tokens 0 to the token in focus, each by its own row (d and `w` from its own position),
  summed by source and layer. The band's upper block and TOTALS.
- **The token shown**: the token pinned (or the passage), else the token hovered, else the token in focus. A passage:
  each of its tokens that has a row (prompt rows included), each counted from its own position, summed. The lower
  block, the now line and the sources list.

## From counts to the band

**The axis.** Both blocks share one axis, from the session's first token to the latest of the token in focus, the
token shown and a passage's end. The band has the screen's width less 20 columns as cells (8 for the labels, 12 for
the numbers). Tokens a cell = ⌈L / cells⌉, L the axis's length rounded up to a multiple of 2^(⌊log₂ length⌋ - 3)
(a sixteenth to an eighth of it), so the cells stay put as the session grows. The cells filled are
⌈length / tokens a cell⌉. With `w` set, the axis starts at the earliest token a counted row can read (the reply's
first token, or a pinned prompt token or passage before it, less `w`), and the band's header names the axis's tokens and how many they are; a row of token numbers under the region strip's labels marks the axis (its first and last token, round steps between).

**Rows and shares.** Each block has a row for each group of layers (`L3-7`: several layers where the rows do not
fit), and over them the bars: the layers `l` selects. A row's weight on a cell is the weight of the cell's sources
at the row's layers, set-aside sources left out (the template's drawn with `a`). A cell's share is that weight over
the block's pairs at the row's layers: its rows with attention × the row's layers.

**Steps.** A row's cell is lit in five steps of one colour: step s where its share is at least the s-th edge. The
edges are 0.006%, 0.02%, 0.05%, 0.15% and 0.5% × 232 / the cells filled (232: a 30k-token session at about 130 tokens
a cell). With fewer cells each cell holds more, so the edges rise. Both blocks use one ladder; the caption prints it.

**Bars.** A bar's height is √(share / scale) of the bar lines (4, 3 or 2 as the room allows), in eighths, rounded. A
cell at or above the first edge gets one eighth at least; a cell past the scale is full, its top lighter. Each
block's scale is its 3rd-heaviest cell's share rounded up to 1, 1.5, 2, 3, 5 or 7.5 × 10ⁿ; the band takes the larger
(a block that read nothing has none). The ticks at the left give the share at each bar line's top: scale × (k / lines)²,
k lines from the bottom. A bar is stacked by region: each region's part of the height is its part of the cell's
weight, in eighths, the reply's at the bottom, then thinking, tool, user and sys. A character has two colours, so
where two regions and the bar's top fall in one character the larger of the two is drawn alone.

**The numbers at the right.** For each row and the bars: `≥1k`, the share of all attention drawn in the row at d of
1,000 or more; `med`, the median d of the weight drawn. Below 32, d is exact; above, it falls in eighths of a doubling
and reads as the bin's middle (within 4.4%). `med` prints whole under 1,000, then as 8.2k or 174k; `–` where the row read nothing.

**The strip and labels.** Under the blocks each cell shows the region holding most of its tokens (the template only
where it has nothing else) and, beneath it, the region holding the most after that where the cell has a second (a
mark that it is there, not its size: a cell of 1,800 tokens holds whole turns). ▲ at the token shown or the
passage, pink at a source hovered, lit beneath where the session's lines are in view (a cell of two there:
underlined). The labels: `sys`, `t1`, `t2` … where each user turn starts, and `reply` (▸ where it
does not fit) where the reply starts.

**The hover line.** A cell hovered names its block (`so far`, `token`, `passage`), its row, its tokens and their
regions, its share and step (`reads 23% step 5`), its heaviest source at the row's layers with that source's share,
that source's d from the block's own token's row (`3 back`), and where the source is in the session. Where the
session shows (220 columns and wider), the cell's tokens are pink in it, with a bracket down their lines and the same
share on the heaviest source's line (`├ 23%`).

## The rest of the screen

| Part | What it is |
|---|---|
| `now` | the token shown (nothing picked, the newest) at the layers chosen, on one line: its template, earlier (`w`), sink and not recorded shares; by region, the band's lower block |
| `reads ~N` | exp of the layers' mean head entropy, each of the keys' weights renormalised to 1: the keys an even spread would cover, on every engine; a passage's, exp of its rows' mean; `l`, `w` and `a` leave it. A V4.1 reply without it (saved before it, or served by a ds4 build without its sink figure) shows `~–` |
| `top 10 hold` | the sources list's 10 heaviest, as shares of all attention |
| sources list | every source the layers chosen recorded for the token shown, template aside but with `a`, within `w`, a line each: its share of all attention; a cell a layer, lit where that layer's 25 have it |
| TOTALS | the reply so far's weight on each source at the layers chosen, heaviest first; while a reply streams, a row moves up or down one place a frame |
| set aside | the reply so far's template, sink (a model with sinks) and not recorded; with `a`, sink and not recorded alone (the template is in TOTALS) |
| heads | with head weights, over TOTALS while it keeps 6 lines: each head's share of the band cell hovered, else of the token's heaviest cell ([Heads](#heads)) |
| session | what is read, lit amber by weight (never solid): nothing picked, the whole reply's reads (TOTALS' shares, the top 5 bold); a token picked (clicked, or stepped to with ←/→) or a passage, its reads, it solid pink (the token in focus underlined). A click on a prompt token selects it too; it shows as a pinned reply token does (its list under TOTALS); with none of its rows recorded, the list is its title alone, `prompt attention not recorded` (`prompt attention loading` until the trace answers). A click on it, or `esc` (after a head pinned), lets it go |

Under 28 lines of body the band gives way to the single grid: the reply so far
lit against each row's heaviest cell, the token's sources marked, its median d at the right.

Pink is the selection (the token picked or the passage, and its name's chips) and what the mouse points at: a band
cell, a list row, a head (a head pinned stays pink). Over the selection, a hover is pink text on a pink wash, underlined.

## Heads

Experimental, and off unless set: `"attn_heads": true` in `~/.metalscope/settings.json` (oMLX and ds4; the next
request records them, no restart). With it, the heads grid sits over TOTALS. Its place is the band cell hovered, else the
token's heaviest cell; its first line names it. A row a layer, a tile a head, lit by that head's share of the place
over the same rows as the cell's block (slate under 0.5%), the share on it from 10% (a whole number, no sign). Tiles
widen with the panel, up to 6 columns; a thin dark line parts them. A layer's mean at the right is the band's cell at
that layer. Narrower, the tiles go to 2 columns (colour alone), then 1; past 32 heads, 2 columns a head where they fit,
else 1; many layers, a row as the band groups them.
`h` steps three forms, the key line naming the next. Full is a row a layer, the default where each layer's row fits
in half the column. Compact, the default otherwise, puts two layers on a line: ▀ in the upper layer's colour over the
lower's; hovered, both are named, and a click pins the stronger. Folded is one line: the layers' means, then the
place; a click on it unfolds. With `l` on one layer, its row is shown alone.
A head hovered, or clicked to pin it, is outlined pink and takes its layer's row in the place's block, in pink: its
share of each cell. Its heaviest source is underlined pink in the session. Let go, the row is the layer's again;
`esc` names the head it lets go.

It shows where each head looked, not what it caused. A head's weights are kept only on its layer's 25 heaviest
sources, so every head share is a floor; the head's line gives its sink (V4.1) and what it did not record. top keeps head weights on a
reply's newest tokens up to 128 MiB (about 1,008 rows on 40 layers of 64 heads with their sinks); older tokens show the layer's weights
alone, and the grid's line says so. A saved reply's prompt rows come with head weights only for a passage over the
prompt (or a prompt token pinned), where all its rows fit beside the tokens'; they stay while they fit, the oldest let
go first. Rows scrolled past come without.

## A worked example

A prompt of 8 tokens, a reply of 3, attention at layers 3 and 7. The token in focus is `#2` (` eggs`), all layers,
no window, the template aside, on a screen 120 columns by 40 lines.

| position | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| token | ⟨start⟩ | "system" | ↵ | " Be" | " brief" | ↵ | " Pancakes" | " please" | " Whisk" | " the" | " eggs" |
| region | template | template | template | sys | sys | sys | user | user | reply #0 | reply #1 | reply #2 |

Each reply token's attention row, as the engine sent it:

| token written | its row | L3: source weight | L7: source weight |
|---|---|---|---|
| #0 " Whisk" (8) | 7 | 0 0.5 · 3 0.2 · 6 0.1 · 7 0.1 | 4 0.4 · 6 0.3 · 1 0.2 |
| #1 " the" (9) | 8 | 8 0.5 · 3 0.3 | 6 0.6 |
| #2 " eggs" (10) | 9 | 6 0.4 | 3 0.1 · 4 0.1 |

Row 7 reads 0 and, at L7, 1: the template, set aside. Every other source is drawn. The reply so far has 3 rows at 2
layers, 6 pairs; token #2 alone has 2. One token a cell, so cell b is position b:

| what | value |
|---|---|
| set aside: template (sources 0, 1) | 0.7 |
| all weight recorded | 3.8 |
| pairs: 3 rows × 2 layers | 6 |
| set aside line: 0.7 / 6, 1 − 3.8 / 6 | template 12% · not recorded 37% |
| reply so far, L3 | 3 0.5 · 6 0.5 · 7 0.1 · 8 0.5 (row 1.6) |
| reply so far, L7 | 3 0.1 · 4 0.5 · 6 0.9 (row 1.5) |
| reply so far, bars (L3 + L7) | 3 0.6 · 4 0.5 · 6 1.4 · 7 0.1 · 8 0.5 (row 3.1) |
| token #2, L3 | 6 0.4 (row 0.4) |
| token #2, L7 | 3 0.1 · 4 0.1 (row 0.2) |
| token #2, bars | 3 0.1 · 4 0.1 · 6 0.4 (row 0.6) |
| tokens a cell; cells filled | 1; 11 |
| steps: 0.006% 0.02% 0.05% 0.15% 0.5% × 232 / 11 | ≥0.13% ≥0.42% ≥1.1% ≥3.2% ≥11% |
| reply so far, L3, cell 3: 0.5 / 3 | 17% step 5 |
| reply so far, L7, cell 3: 0.1 / 3 | 3.3% step 4 |
| reply so far, bars, cell 6: 1.4 / 6 | 23% step 5 |
| token #2, bars, cell 6: 0.4 / 2 | 20% step 5 |
| token #2, L7, cell 4: 0.1 / 1 | 10% step 4 |
| bar scale: reply so far (3rd heaviest 0.083), token #2 (0.05); the larger | 0.1, 0.05; 0.1 |
| ticks at the bar lines' tops: 0.1 × (4/4)², (2/4)², (1/4)² | 10% 2.5% 0.63% |
| bar, reply so far, cell 4: √(0.083 / 0.1) × 32 = 29.2 | 29 eighths |
| bar, reply so far, cells 3 and 6: at and past the scale | 32 eighths, 32 eighths |
| bar, token #2, cell 3: √(0.05 / 0.1) × 32 = 22.6 | 23 eighths |
| ≥1k and med: reply so far's bars, L3, L7 | 0% 2 · 0% 3 · 0% 2 |
| ≥1k and med: token #2's bars, L3, L7 | 0% 3 · 0% 3 · 0% 5 |
| hover: the reply so far's bar at cell 6 | so far · all · tokens 6–6 user · reads 23% step 5 · heaviest Pancakes 23% · 3 back · turn 1 ❯ |
| TOTALS: each source's weight of 6 | 6 23% · 3 10% · 4 8.3% · 8 8.3% · 7 1.7% |
| now line, #2: L3 and L7, of 2 | template 0% · not recorded 70% |
| #2's sources (pinned), top 10 | 6 20% · 3 5.0% · 4 5.0% · top 10 30% |
| #0 pinned, " Be" (3), L3 + L7: sources list; band | 10%; 10% |
| #0 pinned, " Be" (3), L3: sources list; band | 20%; 20% |

The bars have 4 lines, 32 eighths. The reply so far's L3 `med` is 3: of its 1.6, 0.6 is at d 0, 0.1 at d 1 and 0.4
at d 3, which passes half. Token #2's source 6 reads 20% in the sources list and in the band: 0.4 over its 2 pairs.
Token #0's " Be" reads 10% at both layers (0.2 over 2 pairs) and 20% at L3 alone, in the list and the band alike. A
test holds every value here to `top`'s code.

## What it shows and what it does not

- Where the model read, as softmax weights: not what made the token. The values the keys carry and everything after
  attention are not in it.
- Thin attention is invisible. A source outside each layer's 25 heaviest counts 0; a row spread over thousands of
  keys (a large `reads ~N`) keeps a small part of its weight above the cut.
- Means dilute. A layer's row is the mean of its heads, so one head's sharp read is diluted by the others; all
  layers is their sum over their number. The reply so far sums every token's row, so one token's hard read is a small share
  there: the lower block shows the token alone. A passage reads the mean of its rows.
- A cell sums its tokens. At 130 tokens a cell a share is those tokens' together; the hover line names the heaviest.
- The template takes much of the weight and says little, so the band and TOTALS set it aside (`a` ranks it).
- Every percentage is of all attention, so a cell's share is the sum of its sources' in the list, and hiding a source
  changes no other number. `top 10 hold` and `N sources hold` are of the whole row too.
- `top` holds the attention of every token of a reply, so the reply so far is the whole reply's (about 3 KB a token
  at 10 layers, 12 KB at 52, without the heads' weights; those keep their own budget, and the heads grid says when
  it is cut). A passage in the prompt reads every row of its own, read from the saved trace as they are needed.

## By engine and model

| Engine | Models with attention | Rows | Kept: a layer, mean row | Known differences |
|---|---|---|---|---|
| oMLX | the Qwen3.5 family (Qwen3.5 2B, Qwen3.8 27B, Qwen3.6 35B), Flash Next, Qwen4 35B A3B, Mistral 5 Nano (its 8 attention layers), Muse Glimmer 1.5; Inkling 2 Mini: none | every reply token's (each row of an MTP verify window); a traced request's prompt rows: every row its prefill reads on Flash Next and Qwen4 35B A3B with tensor units (M5), elsewhere its last 2,000 | 25, 100 | rows a prompt cache served are in the trace of the request that read them: `top` shows them from there, or says none is kept; a batch of several requests has none |
| ds4 | Qwen3.8 Flash Next, Qwen4 35B A3B; DeepSeek V4.1 Flash | every reply token's (each accepted row of an MTP verify); V4.1: decode rows only | 25, 40 | V4.1 keeps each head's sink in its softmax's denominator, so a row's weights may sum to less than 1, the sinks' weight recorded a layer (Qwen3.8 and Qwen4 have no sinks); V4.1 reads the last 128 tokens' own keys and, from layer 2, the compressed keys its indexer picks (layers 0 and 1 none); a compressed key pools 2 positions in layers 2 to 19 and 1 from layer 20, and stands at the first, summed with a raw key there: a weight there is approximate, the layer's entropy is over the keys as attended |
| llama.cpp | Qwen3.5 2B, Qwen3.6 35B (checked on llama.cpp 918fe46, not on the current pin), Flash Next, Qwen4 35B A3B, Mistral 5 Nano (its 8 attention layers), Muse Glimmer 1.5 | the last head row of each step: a reply token's | 25, 40 | none of these models has attention sinks |

On Flash Next, whose attention reads a selection of the keys (QSA), each engine's row covers the keys the engine
selected; a key outside the selection has no weight. Mistral 5 Nano's attention selects its keys too (its top k, above
2,048 keys): its rows cover the keys selected, the same way. Muse Glimmer's sliding window layers (three in four)
see the last 2,048 positions: their rows cover those keys and sum to 1 over them, and the mean row is its full
layers'; the live feed's `top` and `spread` are of that mean row, its `reads` of all 52 layers. How each engine records it: the
[capture contract](capture-format.md); what it costs and how closely it matched a reference: [Front ends](dock.md#attention).
