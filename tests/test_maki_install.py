"""The Maki front end: `metalscope maki install|remove` writes the Lua plugin, its grants, oMLX's model snapshot and
Maki's saved model, and takes them out again without touching an unrelated plugin.toml or the saved model."""

import json
import stat

import pytest

from metalscope import cli, config, maki_install

MODEL = "Swift-1.5-Qwen3.8-27B-4bit-MLX-vision"


@pytest.fixture
def maki(tmp_path, monkeypatch):
    """An empty Maki config and state, and oMLX's one model without asking a server."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    monkeypatch.setenv("METALSCOPE_HOME", str(tmp_path / "data"))
    monkeypatch.setattr(maki_install, "snapshot", lambda: dict(
        command="/usr/local/bin/metalscope",
        omlx=dict(base_url="http://127.0.0.1:8000",
                  models=[dict(id=MODEL, ctx=262144, reasoning=True, thinking_format="qwen-chat-template")])))
    return tmp_path


def _config(maki):
    return maki / "config" / "maki"


def test_install_writes_the_plugin_grants_snapshot_and_saved_model(maki, capsys):
    spec = maki_install.install()
    c = _config(maki)
    assert spec == f"metalscope-omlx/{MODEL}"
    assert (c / "lua" / "metalscope.lua").read_text() == (config.MAKI_PACKAGE / "metalscope.lua").read_text()
    assert 'require("metalscope")' in (c / "init.lua").read_text()
    assert (c / "plugin.toml").read_text() == maki_install.PLUGIN_TOML
    snap = json.loads((maki / "data" / "maki.json").read_text())
    assert snap["command"] == "/usr/local/bin/metalscope"
    assert snap["default_model"] == MODEL
    assert snap["omlx"]["base_url"] == "http://127.0.0.1:8000"
    assert snap["omlx"]["models"][0]["ctx"] == 262144
    saved = maki / "state" / "maki" / "model"
    assert saved.read_text() == f"metalscope-omlx/{MODEL}\n"
    assert stat.S_IMODE(saved.stat().st_mode) == 0o600
    assert "Maki now starts on" in capsys.readouterr().out


def test_install_twice_keeps_one_require(maki):
    maki_install.install()
    maki_install.install()
    assert (_config(maki) / "init.lua").read_text().count('require("metalscope")') == 1


def test_install_keeps_the_other_requires_in_init_lua(maki):
    init = _config(maki) / "init.lua"
    init.parent.mkdir(parents=True)
    init.write_text('require("other")\n')
    maki_install.install()
    assert init.read_text() == 'require("other")\nrequire("metalscope")\n'


def test_install_refuses_a_plugin_toml_without_the_grants(maki):
    plugin = _config(maki) / "plugin.toml"
    plugin.parent.mkdir(parents=True)
    plugin.write_text("[permissions]\nfs_read = true\n")
    with pytest.raises(SystemExit, match="exists without run"):
        maki_install.install()
    assert not (_config(maki) / "lua" / "metalscope.lua").exists()


def test_remove_takes_the_plugin_out_and_leaves_the_saved_model(maki, capsys):
    maki_install.install()
    assert maki_install.remove() is True
    c = _config(maki)
    assert not (c / "lua" / "metalscope.lua").exists()
    assert not (c / "init.lua").exists()
    assert not (maki / "data" / "maki.json").exists()
    assert (maki / "state" / "maki" / "model").exists()
    assert maki_install.remove() is False
    assert "not installed" in capsys.readouterr().out


def test_cli_maki_install_honours_model_and_remove(maki):
    cli.main(["maki", "install", "--model", "Other-Model"])
    assert (maki / "state" / "maki" / "model").read_text() == "metalscope-omlx/Other-Model\n"
    cli.main(["maki", "remove"])
    assert not (_config(maki) / "lua" / "metalscope.lua").exists()


def test_the_plugin_wires_the_live_view():
    lua = (config.MAKI_PACKAGE / "metalscope.lua").read_text()
    for needle in ("/scope/api/live", "x-scope-trace", "x-scope-trace-client", "status_segment", "open_win",
                   "curl", "lens=1&writes=1", "win:recv", "PAGE_NAMES", "RESIDUAL", 'scope = "plugin"',
                   "is already the session model", "/scope board"):
        assert needle in lua, needle
    assert "run = true" in maki_install.PLUGIN_TOML       # the SSE reader is a curl job
