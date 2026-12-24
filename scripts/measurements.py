"""docs/measurements.md made from the `metalscope bench --json` files in docs/bench/, for each model on each engine
each section from the newest run that has it: python3 scripts/measurements.py. tests/test_measurements.py checks the
doc is its output."""

import json
import sys
import textwrap
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FOLDER, DOC = ROOT / "docs" / "bench", ROOT / "docs" / "measurements.md"
ENGINES = {"omlx": "oMLX", "ds4": "ds4", "llama": "llama.cpp"}
# Each served model's name in the doc, an engine's rows in this order (a model not here after them, as served).
NAMES = {
    "Qwen4-35B-A3B-oQ8e-mtp": "Qwen4 35B A3B oQ8e (MTP)",
    "Qwen3.8-Flash-Next-oQ4e-mtp": "Flash Next oQ4e (MTP)",
    "Qwen3.8-27B-oQ4e-mtp": "Qwen3.8 27B oQ4e (MTP)",
    "Qwen3.5-2B-4bit": "Qwen3.5 2B 4bit",
    "Qwen3.6-35B-A3B-MLX-4bit": "Qwen3.6 35B",
    "Inkling-2-Mini-oQ4e-mtp": "Inkling 2 Mini oQ4e (MTP)",
    "NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp": "Mistral 5 Nano oQ4e (MTP)",
    "Muse-Glimmer-1.5-30B-oQ4e": "Muse Glimmer 1.5 oQ4e",
    "Qwen3.8-Flash-Next-ds4-q4k": "Flash Next Q4 (MTP)",
    "Qwen4-35B-A3B-ds4-q4k": "Qwen4 35B A3B Q4_K (MTP)",
    "DeepSeek-V4.1-Flash-ds4-q2": "DeepSeek V4.1 Flash 1017",
    "DeepSeek-V4.1-Flash-1214-ds4-q2": "DeepSeek V4.1 Flash 1214",
    "Qwen3.5-2B-Q4_K_M-llama": "Qwen3.5 2B Q4_K_M",
    "Qwen3.8-Flash-Next-IQ4_NL-llama": "Flash Next IQ4_NL",
    "Qwen4-35B-A3B-Q8_0-llama": "Qwen4 35B A3B Q8_0",
    "Qwen3.6-35B-A3B-UD-Q4_K_M-llama": "Qwen3.6 35B Q4_K_M",
}
SPEED = ("tracing off", "on, lenses off", "on, small", "on, medium", "on, large", "watched, board",
         "watched, attention screen")
WIDTH = 117


def runs(folder: Path) -> list[dict]:
    """Each model on each engine, in the doc's order: {section: the newest file that has it} (``SECTIONS``; a
    --memory-only run updates the Memory table alone). A run with a front end attached to every row (bench --top, or
    ``watchers``) is left out: its columns are not the table's."""
    newest: dict = {}
    for f in sorted(folder.glob("*.json")):
        d = json.loads(f.read_text())
        if d.get("top") or d.get("watchers"):
            continue
        got = newest.setdefault((d["engine"], d["model"]), {})
        for k, has in SECTIONS.items():
            if has(d) and (k not in got or d["when"] > got[k]["when"]):
                got[k] = d
    order = list(NAMES)
    place = lambda key: (list(ENGINES).index(key[0]), order.index(key[1]) if key[1] in order else len(order), key[1])
    return [got for key, got in sorted(newest.items(), key=lambda kv: place(kv[0])) if got]


def speeds(d: dict) -> list:
    """Writing speed at each of SPEED's settings (None where the run has none)."""
    got: dict = {}
    for r in d.get("speed") or []:
        if "heads" in r:                           # attn_heads' rows: not a column here
            continue
        key = (f"watched, {r['watched']}" if r.get("watched") else "tracing off" if not r["traced"]
               else "on, lenses off" if r["step"] == "off" else f"on, {r['step']}")
        got.setdefault(key, r.get("tps"))          # tracing off: the first, not the one again
    return [got.get(k) for k in SPEED]


def request(d: dict) -> list | None:
    """The On request readings: the word edit's cell and the engram inspection's by conversation length ({} where no
    length has a time; "?" at one that has none), None where the run has neither."""
    edit = seconds((d.get("edit") or {}).get("first_s"))
    looked = {r["target"]: seconds(r.get("seconds")) or "?" for r in (d.get("lookup") or {}).get("rows") or []}
    looked = looked if set(looked.values()) - {"?"} else {}
    return [edit, looked] if edit or looked else None


def seconds(x) -> str:
    return "" if x is None else f"{x:.1f}" if x < 10 else f"{x:.0f}"


def row(*cells) -> str:
    return "| " + " | ".join(cells) + " |"


def render(folder: Path = FOLDER) -> str:
    shown = runs(folder)
    head = lambda d: [NAMES.get(d["model"], d["model"]), ENGINES.get(d["engine"], d["engine"]), d["when"][:10]]
    used = list({id(d): d for s in shown for d in s.values()}.values())
    nights = sorted({d["when"][:10] for d in used if d.get("overnight")})
    lead = "`metalscope bench` on an M5 Max with 128 GB, and the date of each run."
    if nights:
        dates = f"{', '.join(nights[:-1])} and {nights[-1]}" if len(nights) > 1 else nights[0]
        day = [" on ".join(head(d)[:2]) for d in used if d["when"][:10] in nights and not d.get("overnight")]
        lead += (f" Runs of {dates} were made overnight with the machine not in use"
                 + (f", but for {', '.join(day)}" if day else "") + ".")
    out = ["# Measurements", "", textwrap.fill(lead, WIDTH), "", "## Writing speed", "", textwrap.fill(
        "Tokens a second: a 300-token reply, the median of 3, each setting after a minute's rest. The lens sizes read 4 "
        "layers (small), a third of the depth (medium, at most 16) and half of it (large, at most 24). Watched: at "
        "medium, `top`'s board or attention screen following the reply.", WIDTH), "",
        row("model", "engine", "run", *SPEED), "|" + "---|" * (3 + len(SPEED))]
    out += [row(*head(d), *("" if v is None else f"{v:g}" for v in speeds(d))) for s in shown if (d := s.get("speed"))]
    out += ["", "## On request", "", textwrap.fill(
        "Seconds: one word of a 300-token reply changed, until the new word shows; the engram inspection of a reply "
        "after a conversation of each length (tokens).", WIDTH), ""]
    asked = [(d, *request(d)) for s in shown if (d := s.get("request"))]
    lengths = sorted({n for _, _, looked in asked for n in looked})      # a column a length some run shown has
    out += [row("model", "engine", "run", "word edit", *(f"engram, {n:,}" for n in lengths)), "|" + "---|" * (4 + len(lengths))]
    out += [row(*head(d), edit, *(looked.get(n, "") for n in lengths)) for d, edit, looked in asked]
    mem = [s["memory"] for s in shown if "memory" in s]
    if mem:                                        # the section only once a run has the reading
        out += ["", "## Memory", "", textwrap.fill(
            "GB, oMLX's own count, what its memory guard acts on: the oMLX process's physical footprint as macOS "
            "counts it (less graphics memory MLX has released), at least MLX's active memory, so the Python heap and "
            "CPU-side buffers too; during a request MLX's part is a value cached by oMLX's scheduler. Sampled 4 times "
            "a second while one fresh prompt is read and up to 128 tokens are written: idle before it, then the "
            "largest sample while reading (to the first piece of text) and while writing (to the reply's end), "
            "tracing off and traced at medium. A largest sample is a lower bound on the peak; –: no sample landed "
            "in that window (the reply ended first). Runs before 2026-12-22 also count the trace's save in writing, "
            "traced, and their first row's idle and reading, off can hold what the step before left. ds4 and "
            "llama.cpp have no such count.", WIDTH), "",
            row("model", "engine", "run", "prompt tokens", "idle", "reading, off", "writing, off", "reading, traced",
                "writing, traced"), "|" + "---|" * 9]
        out += [row(*head(d), *cells) for d in mem for cells in memory(d)]
    return "\n".join(out) + "\n"


def gb(r: dict | None, k: str) -> str:
    """A memory row's ``k`` in GB to one decimal, rounded half up from the stored value (bench keeps two: 91.05 is
    91.1); where it has none, why: the row's n/a (refused, no reading) or – (no sample in that window)."""
    if not r:
        return ""
    if r.get(k) is not None:
        return str(Decimal(str(r[k])).quantize(Decimal("0.1"), ROUND_HALF_UP))
    return r["na"].split(":")[0] if r.get("na") else "–"


def memory(d: dict) -> list[list[str]]:
    """A run's memory rows (bench.memory), a prompt length each: its tokens, the count idle (before the untraced
    reply), reading and writing with tracing off, then traced (gb's cells)."""
    by: dict = {}
    for r in (d.get("memory") or {}).get("rows") or []:
        by.setdefault(r["target"], {})[r["traced"]] = r
    out = []
    for pair in by.values():
        off, on = pair.get(False), pair.get(True)
        n = next((r["prompt_tokens"] for r in (off, on) if r and r.get("prompt_tokens")), None)
        out.append([f"{n:,}" if n else f"~{(off or on)['target']:,}", gb(off or on, "idle"), gb(off, "read"),
                    gb(off, "write"), gb(on, "read"), gb(on, "write")])
    return out


SECTIONS = {"speed": lambda d: any(v is not None for v in speeds(d)), "request": request, "memory": memory}


if __name__ == "__main__":
    DOC.write_text(render())
    print(f"{DOC.relative_to(ROOT)}: {len(runs(FOLDER))} runs", file=sys.stderr)
