"""docs/attention.md's worked example is top's fixture: its tables, line for line, are rendered here from
``frontends/top/test/fixtures/attention-example.json``, whose expected values top's own test computes
(``test/attention.test.ts``). A change to how top counts or draws fails that test; the fixture changed to match fails
this one until the doc says the same."""

import json
from pathlib import Path

import pytest

import metalscope

ROOT = Path(__file__).resolve().parent.parent
DOC = ROOT / "docs" / "attention.md"
FIXTURE = Path(metalscope.__file__).parent / "frontends" / "top" / "test" / "fixtures" / "attention-example.json"
SHOW = {"<|im_start|>": "⟨start⟩", "\n": "↵"}     # as top shows them
KINDS = ["template", "sys", "user"]


def _show(text: str) -> str:
    return SHOW.get(text, f'"{text}"')


def tables(fx: dict) -> list[str]:
    """The example's tables as the doc writes them: the positions, each reply token's attention row, the values."""
    ctx, reply = len(fx["prompt"]), fx["reply"]
    n = ctx + len(reply)
    lines = ["| position | " + " | ".join(str(j) for j in range(n)) + " |",
             "|---" * (n + 1) + "|",
             "| token | " + " | ".join([_show(t) for t, _ in fx["prompt"]] + [_show(t) for t in reply]) + " |",
             "| region | " + " | ".join([KINDS[k] for _, k in fx["prompt"]] + [f"reply #{i}" for i in range(len(reply))]) + " |",
             "| token written | its row | " + " | ".join(f"L{l}: source weight" for l in fx["layers"]) + " |",
             "|---" * (2 + len(fx["layers"])) + "|"]
    for i, row in enumerate(fx["rows"]):
        cells = [" · ".join(f"{j} {w}" for j, w in layer) for layer in row]
        lines.append(f"| #{i} {_show(reply[i])} ({ctx + i}) | {ctx + i - 1} | " + " | ".join(cells) + " |")
    lines += ["| what | value |", "|---|---|"] + [f"| {what} | {value} |" for what, value in fx["expect"]]
    return lines


@pytest.mark.skipif(not FIXTURE.exists(), reason="no top tests here (an installed package)")
def test_the_docs_worked_example_is_tops_fixture():
    doc = DOC.read_text().splitlines()
    missing = [line for line in tables(json.loads(FIXTURE.read_text())) if line not in doc]
    assert not missing, "docs/attention.md's worked example differs from the fixture:\n" + "\n".join(missing)
