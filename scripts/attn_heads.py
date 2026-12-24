"""Which heads look at a place: for one row of a saved trace recorded with settings ``attn_heads`` (oMLX), each head's
weight on the sources at token positions a..b, as a share of all attention (its layer's kept sources only: a floor).
The sources counted are those top's heads grid counts (livestream.counted): at or before the row, the template's set
aside unless --template (top's `a`), within --win tokens back where given (top's `w`).

    PYTHONPATH=src python scripts/attn_heads.py TRACE TOKEN A B [--row] [--top 12] [--template] [--win N]

TRACE is a trace id (the index's) or its folder; TOKEN a reply token (0 the first: its row is the prompt's last
position + TOKEN), or with --row a position. Prints the top heads by share on the range, each layer's mean (its row's
weight there: top's layer value), and how many heads hold 80% of each layer's weight there."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from metalscope.livestream import counted, head_sink, token_kinds  # noqa: E402
from metalscope.store import HEADS, meta_fields, read_index, read_rows  # noqa: E402


def kinds_of(path) -> list[int]:
    """Each position's kind as top has it (livestream.token_kinds, specials by their text). A trace without its
    conversation's first tokens (tokens_cut) is refused: its sources are the whole conversation's positions."""
    m = json.loads((Path(path) / "meta.json").read_text())
    if m.get("tokens_cut"):
        sys.exit(f"{path}: the trace lacks the conversation's first {m['tokens_cut']} tokens (tokens_cut)")
    return token_kinds(m["token_text"], m["tokens"], m["prompt_len"], set())


def measure(path, row: int, a: int, b: int, template: bool = False, win: int = 0) -> dict:
    """Row ``row`` of the trace at ``path``, sources a..b (inclusive) that the heads grid counts (livestream.counted,
    ``template`` and ``win`` its `a` and `w`): ``layers``; ``layer_means`` each layer's share
    there (its row's weight, attn_w, on those sources: top's band and the grid's mean; the heads' mean to their
    float16s); ``shares`` [na, heads] each head's; ``recorded`` [na, heads] each head's weight on
    all its layer's kept sources (a position 0 to the row: top's rule); ``sink`` [na, heads] each head's weight on its
    sink where the heads have sinks (attn_hmass: V4.1), else None; ``top`` every (layer, head, share), heaviest first;
    ``hold80`` each layer's fewest heads holding 80% of its weight there."""
    meta = meta_fields(path, tokens=False)       # the heads' block is kept from meta attn_hw_from on
    got = read_rows(path, lambda key: key.split("/")[0] in ("attn_src", "attn_w", HEADS, "attn_hmass"), row, row + 1,
                    {HEADS: meta["heads_from"] if meta else 0})
    layers = sorted(int(k.split("/")[1]) for k in got if k.startswith("attn_hw/"))
    if not layers:
        raise SystemExit("no heads' block in that trace: record it with settings attn_heads true")
    empty = not all(len(got[f"attn_hw/{l}"]) for l in layers)
    hw = None if empty else np.stack([got[f"attn_hw/{l}"][0] for l in layers]).astype(np.float64)   # [na, heads, A]
    if empty or not np.isfinite(hw).all():
        hf, ht = (meta or {}).get("heads_from"), (meta or {}).get("heads_to")
        if ht is not None and row >= ht:
            raise SystemExit(f"row {row} has no heads: the trace cap stopped them at row {ht}")
        if hf is not None and row < hf:
            why = ("prompt rows: settings attn_heads \"prompt\" keeps those" if hf >= meta["prompt_len"] - 1 else
                   "the rows before were not scored or left the reply's heads room under the trace cap")
            raise SystemExit(f"row {row} has no heads: they start at row {hf} ({why})")
        raise SystemExit(f"row {row} is past the trace's last" if empty else
                         f"row {row} has no heads (its step's attention could not be read)")
    src = np.stack([got[f"attn_src/{l}"][0] for l in layers])                       # [na, A]
    kinds = kinds_of(path)
    kind = lambda j: kinds[j] if 0 <= j < len(kinds) else 4                         # noqa: E731
    inside = np.vectorize(lambda j: bool(a <= j <= b and counted(int(j), row, kind(int(j)), template, win)),
                          otypes=[bool])(src)
    shares = (hw * inside[:, None]).sum(-1)
    kept = (hw * ((src >= 0) & (src <= row))[:, None]).sum(-1)
    hm = [got.get(f"attn_hmass/{l}") for l in layers]
    hm = np.stack([x[0] for x in hm]).astype(np.float64) if all(x is not None and len(x) for x in hm) else None
    sink = head_sink(hm) if hm is not None and hm.shape == kept.shape and np.isfinite(hm).all() else None
    w = np.stack([got[f"attn_w/{l}"][0] for l in layers]).astype(np.float64)        # [na, A]
    top = sorted(((l, h, float(shares[i, h])) for i, l in enumerate(layers) for h in range(hw.shape[1])),
                 key=lambda x: -x[2])

    def hold(s):
        c = np.cumsum(np.sort(s)[::-1])
        return int(np.searchsorted(c, 0.8 * c[-1] - 1e-12) + 1) if c[-1] > 0 else 0
    return dict(row=row, layers=layers, shares=shares, layer_means=(w * inside).sum(-1), recorded=kept, sink=sink,
                top=top, hold80=[hold(s) for s in shares])


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("trace", help="a trace id or its folder")
    ap.add_argument("token", type=int, help="a reply token (0 the first), or with --row a position")
    ap.add_argument("a", type=int, help="the range's first token position")
    ap.add_argument("b", type=int, help="its last")
    ap.add_argument("--row", action="store_true", help="TOKEN is a position")
    ap.add_argument("--top", type=int, default=12)
    ap.add_argument("--template", action="store_true", help="count the template's tokens (top's a)")
    ap.add_argument("--win", type=int, default=0, help="only sources fewer than N tokens back (top's w)")
    args = ap.parse_args(argv)
    path = Path(args.trace)
    if not (path / "meta.json").exists():
        path = Path(next((e["path"] for e in read_index() if e.get("id") == args.trace), args.trace))
    meta = json.loads((path / "meta.json").read_text())
    P, text = meta["prompt_len"], meta["token_text"]
    row = args.token if args.row else P - 1 + args.token
    m = measure(path, row, args.a, args.b, args.template, args.win)
    clip = lambda s: repr(s if len(s) <= 60 else s[:28] + " … " + s[-28:])           # noqa: E731
    chose = f"chose {clip(text[row + 1])}" if row + 1 < len(text) else "the last row"
    print(f"{path.name}  row {row} ({chose})  sources {args.a}..{args.b} {clip(''.join(text[args.a:args.b + 1]))}")
    aside = "the template counted" if args.template else "the template set aside"
    print(f"a head's share: its weight there, of all its attention (its layer's 25 heaviest sources only; {aside}"
          f"{f', within {args.win} back' if args.win else ''})\n")
    sink = m["sink"]
    print(f"top {args.top} heads        share   layer mean   head's 25 hold" + ("   sink" if sink is not None else ""))
    idx = {l: i for i, l in enumerate(m["layers"])}
    for l, h, s in m["top"][:args.top]:
        i = idx[l]
        print(f"  L{l} h{h:<12} {s:7.2%}   {m['layer_means'][i]:9.2%}   {m['recorded'][i, h]:12.1%}"
              + (f"   {sink[i, h]:5.1%}" if sink is not None else ""))
    H = m["shares"].shape[1]
    print("\nlayer        mean   heads holding 80%")
    for l, mean, k in zip(m["layers"], m["layer_means"], m["hold80"]):
        print(f"  L{l:<6} {mean:7.2%}   {k} of {H}")
    print(f"  all     {float(np.mean(m['layer_means'])):7.2%}")


if __name__ == "__main__":
    main()
