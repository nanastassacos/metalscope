"""Helpers that import no MLX (the hosted tests use them, and test_mlx_free runs those tests with MLX refused):
draining a live-stream queue, waiting for saved traces, a capture filed as a trace, a served model's strength table, a
small GGUF, an engine's build from a stand-in repository."""

import asyncio
import json
import struct
import subprocess
import time
from pathlib import Path

import pytest

from metalscope import config, models
from metalscope.hosted.backend import Run
from metalscope.live import TraceManager
from metalscope.store import Trace, read_index


def drain(loop, q, mgr=None):
    """The events ``q`` holds; with ``mgr``, once its live feed's thread has sent all it was given."""
    if mgr is not None:
        mgr.streamer.pool.submit(lambda: None).result()
    loop.run_until_complete(asyncio.sleep(0))
    out = []
    while not q.empty():
        out.append(q.get_nowait())
    return out


def wait_saved(mgr, n, timeout=5):
    end = time.time() + timeout
    while mgr.saved < n and time.time() < end:
        time.sleep(0.02)
    assert mgr.saved >= n


def file_capture(tracer, path, asked=(), meta=None, **wants):
    """The capture file at ``path`` followed (Run) as a traced request of ``tracer``'s, in a manager of its own, tracing
    on: its index entry, its saved trace, and the events a live subscriber got (``wants``: attn, lens, experts). The
    request's id and conversation are the file's name."""
    config.save_settings(mode="on")
    mgr, rid = TraceManager(), path.stem
    mgr.tracers[id(tracer)] = tracer
    loop = asyncio.new_event_loop()
    q = mgr.hub.subscribe(loop, None, **wants)
    mgr.register(rid, "on", dict(conversation=rid, turn=1, **(meta or {})))
    run = Run(rid, tracer, path, manager=mgr, asked=asked)
    run.pump()
    run.finish(True)
    wait_saved(mgr, 1)
    events = drain(loop, q, mgr)
    loop.close()
    (entry,) = (e for e in read_index() if e["conversation"] == rid)          # saved once
    return entry, Trace.load(entry["path"]), events


def write_norms(model, layers, value=10.0, streams=None):
    p = models.norms_path(model)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(dict(
        model=model, traces=["t"], layers={str(l): value for l in layers},
        streams={str(l): streams for l in layers} if streams else {}, hc_count=len(streams) if streams else 1)))


# ---------------------------------------------------------------- GGUFs

def tensor_gguf(path: Path, tensors: dict, **kv) -> Path:
    """A GGUF of ``tensors`` ({name: (dims, ggml type, bytes)}, 32-aligned) and ``kv`` (__ for a dot; a bool, an int
    as u32, a string, a list of ints as i32 or of strings)."""
    def s(x: str) -> bytes:
        b = x.encode()
        return struct.pack("<Q", len(b)) + b

    def value(v) -> bytes:
        if isinstance(v, bool):
            return struct.pack("<I?", 7, v)
        if isinstance(v, int):
            return struct.pack("<II", 4, v)
        if isinstance(v, str):
            return struct.pack("<I", 8) + s(v)
        if isinstance(v[0], int):
            return struct.pack(f"<IIQ{len(v)}i", 9, 5, len(v), *v)
        return struct.pack("<IIQ", 9, 8, len(v)) + b"".join(map(s, v))
    info, data = [], b""
    for name, (dims, typ, raw) in tensors.items():
        info.append(s(name) + struct.pack(f"<I{len(dims)}QIQ", len(dims), *dims, typ, len(data)))
        data += raw + bytes(-len(raw) % 32)
    head = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kv))
    head += b"".join(s(k.replace("__", ".")) + value(v) for k, v in kv.items()) + b"".join(info)
    path.write_bytes(head + bytes(-len(head) % 32) + data)
    return path


def gguf(path: Path, arch: str, **kv) -> Path:
    """A header-only GGUF: its architecture and ``kv`` (tensor_gguf's)."""
    return tensor_gguf(path, {}, general__architecture=arch, **kv)


# ---------------------------------------------------------------- an engine's build

GIT = ["git", "-c", "user.name=t", "-c", "user.email=t@t", "-c", "init.defaultBranch=main"]


def sh(*cmd, cwd=None):
    return subprocess.run(list(cmd), cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()


def patched_repo(tmp_path, monkeypatch, build, source: str, files: dict):
    """An engine's stand-in repository at a base commit (``files``, and ``source`` reading "base") and a patch
    (format-patch) that adds "patched" to ``source``, both set as ``build``'s, which installs into tmp_path/built.
    (the repository, the patch)"""
    src, patch = tmp_path / f"{build.name}-src", tmp_path / "metalscope.patch"
    for name, text in {**files, source: "base\n"}.items():
        (src / name).parent.mkdir(parents=True, exist_ok=True)
        (src / name).write_text(text)
    sh(*GIT, "init", "-q", cwd=src)
    sh(*GIT, "add", "-A", cwd=src)
    sh(*GIT, "commit", "-qm", "base", cwd=src)
    base = sh("git", "rev-parse", "HEAD", cwd=src)
    (src / source).write_text("base\npatched\n")
    sh(*GIT, "commit", "-qam", "metalscope: the hooks", cwd=src)
    patch.write_text(sh("git", "format-patch", "--stdout", f"{base}..HEAD", cwd=src) + "\n")
    sh(*GIT, "reset", "-q", "--hard", base, cwd=src)           # upstream has no metalscope commit
    monkeypatch.setattr(build, "commit", base)
    monkeypatch.setattr(build, "patch", patch)
    monkeypatch.setenv(f"METALSCOPE_{build.name.upper()}_DIR", str(tmp_path / "built"))
    return src, patch


def check_builds_once(build, src, patch, d):
    """``build`` (patched_repo's) installs into ``d``: the patched server, which serve finds; nothing again until the
    patch changes, when serve refuses the build until it is installed again."""
    log = []
    assert build.install(source=str(src), log=log.append) == d
    assert build.exe(d).read_text() == "base\npatched\n" and build.current(d)
    assert build.find_dir() == d and build.drift(d) is None
    log.clear()
    build.install(source=str(src), log=log.append)
    assert log == [f"{build.what} is built with this metalscope's patch at {d}"]               # nothing done
    patch.write_text(patch.read_text().replace("+patched", "+patched again"))
    assert not build.current(d)
    with pytest.raises(SystemExit, match=f"metalscope's {build.what} build is older than this metalscope"):
        build.find_dir()
    build.install(source=str(src), log=log.append)
    assert build.exe(d).read_text() == "base\npatched again\n" and build.current(d)
