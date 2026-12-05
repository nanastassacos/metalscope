"""The build's check that a package carries `metalscope top`'s bundle (frontends/top/dist/top.mjs, git-ignored): built
again here when it is stale and the folder has its dev packages, else the build fails rather than ship without it.
Editable installs (`uv sync`, CI) are left alone: a checkout builds the bundle when `metalscope top` runs."""

import importlib.util
from pathlib import Path

from hatchling.builders.hooks.plugin.interface import BuildHookInterface


class CustomBuildHook(BuildHookInterface):
    def initialize(self, version, build_data):
        if version == "editable":
            return
        path = Path(self.root) / "src" / "metalscope" / "top.py"
        spec = importlib.util.spec_from_file_location("_metalscope_top", path)
        top = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(top)        # standard library only
        src = Path(self.root) / "src" / "metalscope" / "frontends" / "top"
        bundle = src / "dist" / "top.mjs"
        if top.stale(bundle, src) and (src / "node_modules" / ".bin" / "esbuild").exists():
            top.build(bundle, src)
        if top.stale(bundle, src):
            raise RuntimeError(f"{bundle} is {'stale' if bundle.exists() else 'missing'}: run `npm install` in {src}, "
                               "then `python -m metalscope.top`, then build again")
