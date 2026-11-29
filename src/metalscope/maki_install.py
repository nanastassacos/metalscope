"""The Maki front end: a Lua plugin that lists oMLX's models in /model, starts the picked one, and adds /scope.

Maki has no package manager, so `metalscope maki install` writes the plugin into the global Maki config
(~/.config/maki/init.lua, lua/metalscope.lua, plugin.toml) and a snapshot of oMLX's models into
~/.metalscope/maki.json. The plugin reads the snapshot at load, so a model oMLX lists now stays pickable while oMLX is
down; picking it starts it (`metalscope omlx MODEL`). The installed model also becomes Maki's saved model.
"""

from __future__ import annotations

import json
import os
import shutil
import tomllib
from pathlib import Path

from . import config

SLUG = "metalscope-omlx"
DEFAULT_MODEL = "Swift-1.5-Qwen3.8-27B-4bit-MLX-vision"
REQUIRE = 'require("metalscope")'
PLUGIN_TOML = """# metalscope's Maki plugin: it starts oMLX models and adds /scope.
[permissions]
run = true
fs_read = true
session_settings = true
net = true
net_hosts = ["127.0.0.1", "localhost"]
"""
REQUIRED_GRANTS = ("run", "fs_read", "session_settings", "net")


def config_dir() -> Path:
    """The global Maki config: ~/.config/maki (XDG_CONFIG_HOME when set)."""
    xdg = os.environ.get("XDG_CONFIG_HOME")
    return (Path(xdg) if xdg else Path.home() / ".config") / "maki"


def state_dir() -> Path:
    """Maki's state: ~/.local/state/maki (XDG_STATE_HOME when set). Its `model` file is the saved model."""
    xdg = os.environ.get("XDG_STATE_HOME")
    return (Path(xdg) if xdg else Path.home() / ".local/state") / "maki"


def command() -> str:
    """How the plugin runs metalscope: the one on PATH now, else the name (Maki's PATH may differ)."""
    return shutil.which("metalscope") or "metalscope"


def snapshot() -> dict:
    """oMLX's base URL and chat models as metalscope sees them now, for the plugin to register (name, context,
    thinking controls; vision when a model says so)."""
    from . import backends
    st = backends.omlx_models()
    models = [dict(id=m["name"], ctx=m.get("ctx"), reasoning=bool(m.get("reasoning")),
                   thinking_format=m.get("thinking_format"), **({"vision": True} if m.get("vision") else {}))
              for m in st["models"]]
    return dict(command=command(), omlx=dict(base_url=st["url"], models=models))


def _plugin_toml(path: Path) -> None:
    """Write the grants when Maki has no plugin.toml; when it has one, insist on ours instead of rewriting the
    user's file (other plugins live beside this one under the same [permissions])."""
    if not path.exists():
        config.atomic_write(path, PLUGIN_TOML)
        return
    with open(path, "rb") as f:
        data = tomllib.load(f)
    perms = data.get("permissions") or {}
    missing = [k for k in REQUIRED_GRANTS if not perms.get(k)]
    if not perms.get("net_hosts"):
        missing.append("net_hosts")
    if missing:
        raise SystemExit(f"maki: {path} exists without {', '.join(missing)}; add them under [permissions] in that "
                         "file and run this again")


def _add_require(path: Path) -> None:
    text = path.read_text() if path.exists() else ""
    if any(line.strip() == REQUIRE for line in text.splitlines()):
        return
    sep = "" if not text or text.endswith("\n") else "\n"
    config.atomic_write(path, text + sep + REQUIRE + "\n")


def install(model: str | None = None, data: dict | None = None, log=print) -> str:
    """Write the plugin, its permissions, the model snapshot and the saved model. Returns the model's spec."""
    model = model or DEFAULT_MODEL
    data = data or snapshot()
    data = dict(data, default_model=model)
    c = config_dir()
    _plugin_toml(c / "plugin.toml")                        # before writing: a refusal leaves nothing behind
    lua = c / "lua" / "metalscope.lua"
    lua.parent.mkdir(parents=True, exist_ok=True)
    config.atomic_write(lua, (config.MAKI_PACKAGE / "metalscope.lua").read_text())
    _add_require(c / "init.lua")
    config.atomic_write(config.home() / "maki.json", json.dumps(data, indent=2) + "\n")
    spec = f"{SLUG}/{model}"
    saved = state_dir() / "model"
    config.atomic_write(saved, spec + "\n")
    saved.chmod(0o600)                                     # Maki writes it 0600
    log(f"installed the Maki plugin in {c}; in Maki: /model lists oMLX's models as {SLUG}/... (picking one starts "
        f"it), /scope starts or stops the backend. Maki now starts on {spec}.")
    return spec


def remove(log=print) -> bool:
    """Take the plugin out and forget the snapshot; the saved model is left as it is. True when anything was
    installed."""
    c = config_dir()
    installed = False
    lua = c / "lua" / "metalscope.lua"
    if lua.exists():
        lua.unlink()
        installed = True
    init = c / "init.lua"
    if init.exists():
        lines = init.read_text().splitlines()
        kept = [line for line in lines if line.strip() != REQUIRE]
        if len(kept) != len(lines):
            if kept:
                config.atomic_write(init, "\n".join(kept) + "\n")
            else:
                init.unlink()
            installed = True
    data = config.home() / "maki.json"
    if data.exists():
        data.unlink()
        installed = True
    log(f"removed the Maki plugin from {c}" if installed else "Maki plugin: not installed")
    return installed
