# Design and development

metalscope's design rules, the repository's layout, and working on it from a checkout.

## Design rules

1. **Observe, don't reconstruct.** Hooks sit on the real modules (instance
   class-swap, see `hooks.py`), so captures include RoPE, sinks, fused
   kernels, quantisation and decode-time state exactly as served.
2. **No extra syncs.** Hooks emit lazy reductions; the caller folds them into
   the step's existing `mx.async_eval`. Host transfer happens off the hot path.
3. **Reduce on GPU.** Norms and top-k leave the GPU as small arrays.
4. **Architecture specifics live in adapters** (`adapters/`). Capture code
   is model-agnostic.
5. **Traces are the interface.** What a reply recorded is read back from its
   trace on disk, never recomputed.

## Layout

```
src/metalscope/       the package: tracing inside a server (live.py, capture.py, hooks.py, tracer.py), the /scope
                      routes (web.py), steering (steer.py), the command line (cli.py, doctor.py), traces (store.py)
  omlx/               the oMLX backend: the hook, the patches into oMLX's engine, its admin API, the word edit
  hosted/             an engine patched to record and steer, behind metalscope's proxy: the capture files
                      (docs/capture-format.md), following a request into a trace, the proxy, measurements on the
                      served model; what differs per engine is a Host
  ds4/                the ds4 backend: its Host, ds4-server's launch, the build, the ds4 patch and ds4's licence
  llama/              the llama.cpp backend: its Host, llama-server's launch, the build, the patch and llama.cpp's licence
  adapters/           per-architecture capture points
  engines/            what a measurement runs on: an MLX copy of the model, or the model a backend serves
  concepts/           concept profiles: the texts on disk, the statistics, the sweeps
  learn/              the GPU jobs (concept learn and calibrate, jlens learn): planning, running, grading
  jlens/              the J-lens: loading, choosing and fitting one
  data/concepts/      the shipped concepts
  frontends/top/      `metalscope top` (TypeScript; the wheel carries its bundle, dist/top.mjs); test.sh
tests/                pytest; a temporary data home, never ~/.metalscope (tests/__init__.py)
scripts/              a checkout's tools: attn_heads.py, convert_lens.py, ds4-attn-check.patch, measurements.py,
                      omlx-python
```

## Development

From a checkout, for development:

```bash
uv sync --python 3.11 --extra dev     # the locked versions (uv.lock); the tests pin model internals
.venv/bin/metalscope omlx install && .venv/bin/metalscope omlx restart
cd src/metalscope/frontends/top && npm install     # `metalscope top`: its bundle's build, tests and type-check
```

oMLX loads the package through the hook's link, so a server restart picks up changes to `src/metalscope/`.
A server running older code than is installed (after an upgrade or a change here) says so: `metalscope doctor`
gives the restart (`metalscope omlx restart`; ds4: `metalscope ds4 stop`, then
`metalscope ds4`; llama.cpp the same with `llama`).

```bash
.venv/bin/pytest
```

`scripts/omlx-python` runs oMLX's bundled interpreter with this repo importable.
`python3 scripts/measurements.py` makes `docs/measurements.md` from the `metalscope bench --json` files in
`docs/bench/` (a model's newest run on each engine); a test fails while the doc is stale.
`scripts/attn_heads.py` ranks the heads of a trace recorded with settings `attn_heads` by their weight on a range of
tokens.

`metalscope top` runs one bundled file. In a checkout it is rebuilt when a source in `frontends/top/` is newer
(`top.py`); `bash src/metalscope/frontends/top/test.sh` runs its tests. A worktree may link its `frontends/top/node_modules`
to another checkout's (git ignores the link): `npm install` there would write through it, so remove the link first.
The wheel carries the bundle, not `top`'s sources; the sdist carries both. `uv build` rebuilds a stale bundle
where the folder has its dev packages and fails without a fresh one (`hatch_build.py`; `python -m metalscope.top` builds
it by hand).

`METALSCOPE_DISABLE=1` starts oMLX without metalscope; `metalscope omlx uninstall`
removes the hook.

## Releases

A release goes out when the gates in [release.md](release.md) pass: the automated suites, each backend live, `top`
in a real terminal, speed, steering, the docs, and a clean install.
