# Glossary

One word for each thing, as `metalscope top`, the command line and these docs use them.

## The tool

| Term | Meaning |
|---|---|
| metalscope | The tool: it traces and steers models served on your Mac. |
| top | The terminal front end, `metalscope top`. |
| board | top's main screen of panels. On a large terminal it is the large board; `m` gives the mini board; a small terminal gets the one-panel board. |
| screen | A view that takes the whole terminal: the board, the attention screen, the steer screen. |
| panel | A named block on a screen: TOKENS, MAP, LENS, EXPERTS, RESIDUAL STREAM, ROUTING SPREAD AND USAGE. |
| view | Another drawing of the same panel (RESIDUAL STREAM's views). |
| page | A drill-down inside EXPERTS: a layer page, an expert page. |

## Replies and traces

| Term | Meaning |
|---|---|
| request | One HTTP call to the server. Headers and tracing apply to a request. |
| reply | What the model wrote for a request, token by token. |
| trace | A traced reply saved on disk. |
| readings | What a trace holds for each token: lenses, experts, attention, the residual. |
| session | One conversation: its turns in order. |
| client | The app that sent the requests. One client can hold many sessions. |
| live feed | The server's running feed of events for the reply being written. |

## Engines and models

| Term | Meaning |
|---|---|
| engine | The program that runs the model: oMLX, ds4, llama.cpp. |
| backend | An engine as metalscope runs it, with its hook or patch. |
| server | The address a front end follows: oMLX's, or a backend's proxy. |
| checkpoint | A model's weights. Vectors, profiles and the J-lens belong to a checkpoint. |
| served model | A name a backend serves a checkpoint under. Norms and calibrations belong to a served model. |

## Lenses

| Term | Meaning |
|---|---|
| logit lens | The model's own output head read at a layer. |
| J-lens | The Jacobian lens: a matrix fitted for a checkpoint that reads a layer better than the logit lens. |
| lens size | How many layers the lenses read: small, medium, large, or off. |

## Experts and attention

| Term | Meaning |
|---|---|
| expert layout | Where each expert sits in EXPERTS' grids, so experts that fire together sit together. |
| tally | Which tokens each expert takes, counted over traced chats: all of them, or a session's. |
| routing spread | How many experts a layer's router weight is shared by, over the reply so far or its session. |
| template | The chat template's own tokens, which the attention screen can set aside. |
| totals | The attention screen's list of each source's weight over the reply. |
| band | The attention screen's strip across the top: where the reply so far read over where the token in focus (or a passage) read, layer by layer, on one context axis. |
| engram inspection | The reply read again without the model's n-gram lookup, to show where the lookup mattered. |

## Steering

| Term | Meaning |
|---|---|
| steer | To push a reply along a concept while it is written; a steer is what is on. |
| concept | Something to steer toward or away from. Each has a vector for each checkpoint. |
| dose | How hard a steer pushes: a multiple of the layer's norm. |
| norms | Each layer's usual residual size on a served model: the scale a dose is measured in. |
| steer layer | The layer a steer acts at. |
| calibration | The search for a concept's working dose on a served model, run as test chats. |
| word edit | One word of the newest reply changed; the model carries on from it. |

## Speed

| Term | Meaning |
|---|---|
| writing speed | Tokens a second while a reply is written, in tok/s: the tokens after the first streamed, over the time to the last (`bench`; a ds4 or llama.cpp trace, as the proxy relays them); a trace on oMLX, the tokens its decode forwards feed, over their time. |
| traced, untraced | With tracing on or off for the request. |
| watched | Written while a front end follows the reply. |
