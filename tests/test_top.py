"""`metalscope top`'s launcher (top.py): when the bundle is built again, and a failed build leaving the last one whole."""

import os
import stat

import pytest

from metalscope import top


def _tree(tmp_path):
    src = tmp_path / "top"
    (src / "node_modules" / "@earendil-works" / "pi-tui").mkdir(parents=True)
    (src / "top.ts").write_text("x")
    (src / "package.json").write_text("{}")
    (src / "node_modules" / "@earendil-works" / "pi-tui" / "package.json").write_text('{"version": "1"}')
    bundle = src / "dist" / "top.mjs"
    bundle.parent.mkdir()
    bundle.write_text("built")
    return src, bundle


@pytest.mark.parametrize("newer", ["top.ts", "package.json", "node_modules/@earendil-works/pi-tui/package.json"])
def test_stale_on_any_input_newer(tmp_path, newer):
    src, bundle = _tree(tmp_path)
    for p in [*src.rglob("*.ts"), *src.rglob("package.json")]:
        os.utime(p, (1000, 1000))
    os.utime(bundle, (2000, 2000))
    assert not top.stale(bundle, src)
    os.utime(src / newer, (3000, 3000))
    assert top.stale(bundle, src)


def test_failed_build_keeps_the_bundle(tmp_path):
    src, bundle = _tree(tmp_path)
    esbuild = src / "node_modules" / ".bin" / "esbuild"
    esbuild.parent.mkdir()
    esbuild.write_text("#!/bin/sh\necho broken >&2\nfor a; do case $a in --outfile=*) echo half > ${a#--outfile=};; esac; done\nexit 1\n")
    esbuild.chmod(esbuild.stat().st_mode | stat.S_IEXEC)
    with pytest.raises(SystemExit, match="broken"):
        top.build(bundle, src)
    assert bundle.read_text() == "built"
    assert [p.name for p in bundle.parent.iterdir()] == ["top.mjs"]


def test_node_too_old_said_up_front(monkeypatch):
    monkeypatch.setattr(top.shutil, "which", lambda _: "/usr/bin/node")
    monkeypatch.setattr(top, "node_version", lambda _: (20, 11))
    with pytest.raises(SystemExit, match="needs Node 22.19 or later; /usr/bin/node is 20.11"):
        top.run(None)
