# Release gates

A release goes out when every gate below passes, in order. A gate that fails stops the release until it is fixed
or the claim it guards is taken out of the release.

The list is not complete and is not meant to stay as it is. When something goes wrong that no gate would have
caught, before or after a release, the gates change: add one, or widen one, and note why under
[Changes to the gates](#changes-to-the-gates). A gate that has stopped finding anything can be dropped the same way.

| # | Gate | Passes when |
|---|---|---|
| 1 | Scope frozen | Every change since the last release is listed, and each one's "not checked" note is empty or accepted |
| 2 | Automated checks | On the release tree: `pytest`, `ruff check`, `src/metalscope/frontends/top/test.sh` (on Node 22 too, the oldest supported), `uv build`; under oMLX's Python, `scripts/omlx-python -m pytest tests/*_omlx.py` (the files the first run skips for want of `omlx`) |
| 3 | Engines live | `metalscope doctor --live` passes on every backend the release claims, at the pinned engine versions, one model at a time |
| 4 | `top` in a real terminal | The [walk-through](#the-top-walk-through) passes |
| 5 | Speed | Untraced and traced (each lens size) tok/s within noise of the last release, measured overnight with the machine not in use (`metalscope bench`); watching costs within the known band (the board about 0, the attention screen at most 6%), over alternated rounds; on oMLX, settings `attn_heads` on against off in the same run, decode and prompt reading, reported |
| 6 | Steering | One shipped concept at its default dose still gives its measured effect |
| 7 | Docs match | README, `docs/commands.md`, `docs/dock.md`, `docs/measurements.md` and the changelog describe what ships |
| 8 | Clean install | The built wheel's file list (`unzip -l`) is the package's Python, its data, the two patches with their licences and `top.mjs`, besides the wheel's own metadata (no `node_modules`, `frontends/pi` or tests): an untracked folder in the checkout a build runs from is packaged. In a fresh environment: `metalscope doctor` passes, `metalscope top` starts |
| 9 | Go | The maintainer's word; then publish, and check a clean install from PyPI |

oMLX's Python has no pytest of its own: run those files with the venv's on the path
(`PYTHONPATH=.venv/lib/python3.11/site-packages scripts/omlx-python -m pytest tests/*_omlx.py`).

Which backends gate a release: oMLX with the reference model always; ds4 and llama.cpp when their code, patch or
pin changed since the last release.

## The top walk-through

In a real terminal (not a headless render), at the large size (255 by 63) and at a small one (under 223 by 60),
on a reply as it streams and on a saved one. Each line is seen to work or the gate fails.

Board
- [ ] The board draws whole at both sizes: no cut titles, no blank panel that should have content
- [ ] `tab` moves the focus through the panels; ←/→ step tokens; `?` explains the panel in focus; `esc` backs out
- [ ] Each panel opens full size by its number and returns
- [ ] While a reply streams the board follows it, and stepping back to an earlier token holds there
- [ ] `ctrl+n` moves to the next server; a stopped one shows its saved sessions

EXPERTS and ROUTING SPREAD AND USAGE (a model with experts, the large size)
- [ ] ↑/↓ with EXPERTS in focus moves the layer in the grids, the list and the histogram together
- [ ] A click on a layer's row picks that layer
- [ ] ←/→ changes the panel's numbers (the reply up to the token in focus); the title's token count follows
- [ ] At the small size the board is as before: no routing panel, RESIDUAL STREAM in its old place

Attention screen (`v`)
- [ ] The session and the right half draw; a click pins a token and `esc` lets it go
- [ ] A drag over tokens and shift ←/→ mark a passage; the right half follows it; `esc` lets it go and the view follows the newest token again
- [ ] A click on a fold opens it and does nothing else
- [ ] `l`, `w`, `a` change the sources and the totals as the key line says
- [ ] With settings `attn_heads` on (oMLX or ds4), a new reply draws the heads grid over TOTALS; `h` steps its three forms; a head hovered or clicked takes the place's row

Anything odd seen along the way that no line covers is written down and becomes a line.

## Changes to the gates

- 2026-12-09: first written. Gates 4, 5 and 8 are new; before, a release was checked by the automated suites and
  `doctor --live` alone, and `top` was not covered.
- 2026-12-10: gate 2 also runs the four test files that need oMLX's own Python (43 tests); nothing ran them
  automatically.
- 2026-12-15: gate 2 no longer runs the Pi extension's suite: the extension was removed, `top` is the front end.
- 2026-12-22: gate 2 runs every `tests/*_omlx.py` file under oMLX's Python (it named four; Mistral 5 Nano's and Muse
  Glimmer's had been added since and nothing ran them). The walk-through has a line for the heads grid: it is off by
  default, so the user had not seen it in `top` until asked where it was.
- 2026-12-23: gate 8 reads the wheel's file list. A test build with a stand-in for a leftover, untracked
  `frontends/pi/` packed its modules, and no gate looked.
- 2026-12-24: gate 2 runs `top`'s tests on Node 22 as well as the machine's own. 0.2.0's release branch failed the
  public repository's checks on one test whose own code overflowed Node 22's call stack and not Node 26's.
