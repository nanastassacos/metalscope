"""The hosted side (llama.cpp, ds4: their proxy, the command line, doctor) runs where MLX is not installed (Linux).
``test_the_hosted_tests_pass_without_mlx`` runs the hosted tests (llama, ds4, the hosted engine, this file) in a child
pytest that refuses every mlx import, with conftest's isolation as in any run; the tests that compute with MLX
themselves are marked ``mlx`` and left out. This module imports no MLX at its top."""

import contextlib
import io
import json
import os
import socket
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
MLX = ("mlx", "mlx_lm", "mlx_vlm")
HOSTED_TESTS = ["tests/test_hosted.py", "tests/test_ds4_engine.py", "tests/test_llama.py", "tests/test_ds4.py",
                "tests/test_mlx_free.py"]
CHILD = """
import sys
class NoMlx:
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in %r:
            raise ModuleNotFoundError(f"No module named {name!r} (the test's blocker)", name=name)
sys.meta_path.insert(0, NoMlx())
import pytest
rc = pytest.main(sys.argv[1:])
leaked = [m for m in sys.modules if m.split(".")[0] in %r]
print("mlx imported:", leaked)
sys.exit(rc or bool(leaked))
""" % (MLX, MLX)


def mlx_blocked() -> bool:
    return any(type(f).__name__ == "NoMlx" for f in sys.meta_path)


def test_the_hosted_tests_pass_without_mlx():
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(ROOT / "src"), str(ROOT)]))
    r = subprocess.run([sys.executable, "-c", CHILD, "-q", "-p", "no:cacheprovider", "-m", "not mlx", *HOSTED_TESTS,
                        "--deselect", "tests/test_mlx_free.py::test_the_hosted_tests_pass_without_mlx"],
                       cwd=ROOT, env=env, capture_output=True, text=True, timeout=600)
    assert r.returncode == 0 and "mlx imported: []" in r.stdout, r.stdout[-6000:] + r.stderr[-4000:]


def mlx_lens_file(path: Path, jacobians: dict) -> None:
    """A lens.safetensors as mx.save_safetensors writes it: float16, ``"__metadata__": null``, the header not padded,
    the tensors' data in an order of its own (the last key's first)."""
    blobs = {k: np.ascontiguousarray(v, "<f2").tobytes() for k, v in jacobians.items()}
    head, off = {"__metadata__": None}, 0
    for k in reversed(list(blobs)):
        head[k] = dict(data_offsets=[off, off + len(blobs[k])], dtype="F16", shape=list(jacobians[k].shape))
        off += len(blobs[k])
    h = json.dumps(dict(sorted(head.items(), key=lambda kv: kv[0] != "__metadata__")), separators=(",", ":")).encode()
    path.write_bytes(len(h).to_bytes(8, "little") + h + b"".join(blobs[k] for k in reversed(list(blobs))))


def test_the_hosted_side_runs_without_mlx(tmp_path, monkeypatch):
    """The command line's parsers and file-only commands; the llama proxy before a stand-in llama-server: a traced
    reply with an MLX-written J-lens sent to the engine, a steered one (its steering file and readout norm), the
    dock's routes, a word vector (/scope/api/steer/words) from the GGUF's head and the lens; a removal's steering
    file; doctor with every server down; and, without MLX, ``jlens learn`` refused in one line. No server is reached:
    every socket connect is refused."""
    from fastapi import FastAPI, Request
    from fastapi.responses import JSONResponse
    from fastapi.testclient import TestClient
    import httpx

    from metalscope import bench, cli, client, config, doctor, jlens, steer, vectors
    from metalscope.hosted import frames
    from metalscope.hosted.backend import HostedTracer
    from metalscope.hosted.proxy import Served, build_app
    from metalscope.live import MANAGER
    from metalscope.llama.host import HOST
    from metalscope.store import Trace, read_index
    from tests.hosted_helpers import wait_saved, write_norms
    from tests.test_llama import CAPTURE, QwenTok, tensor_gguf

    def refused(self, *a, **k):
        raise ConnectionRefusedError("no server is reached in this test")
    monkeypatch.setattr(socket.socket, "connect", refused)
    monkeypatch.setattr(socket.socket, "connect_ex", lambda self, *a: 111)
    monkeypatch.setattr(doctor, "pi_listed", lambda: None)            # not the machine's Pi

    def cli_run(*words, code=0) -> str:
        """``metalscope WORDS``'s output; it must end with exit status ``code``."""
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            try:
                cli.main(list(words))
                got = 0
            except SystemExit as exc:
                got = exc.code or 0
        assert got == code or (code and isinstance(got, str) and code in got), (words, got, out.getvalue())
        return out.getvalue()

    for words in (["--help"], *([c, "--help"] for c in (
            "on", "off", "status", "jobs", "jlens", "traces", "experts", "vector", "doctor", "bench", "concept",
            "steering", "omlx", "pi", "uninstall", "model", "llama", "ds4")),
            ["llama", "install", "--help"], ["llama", "serve", "--help"], ["ds4", "serve", "--help"],
            ["concept", "learn", "--help"], ["concept", "list", "--help"]):
        cli_run(*words)
    assert bench.conversation(300) and bench.median([3, 1, 2]) == 2 and client.candidates()

    # the model: the 2B (its real capture), its GGUF's head, and a J-lens for its checkpoint as MLX writes one
    name, E, L, V = "q2b-llama", 2048, 24, 8
    rng = np.random.default_rng(0)
    head = rng.standard_normal((V, E)).astype(np.float32)
    gain = rng.uniform(0.5, 2.0, E).astype(np.float32)
    gguf = tensor_gguf(tmp_path / "q.gguf", {"output.weight": ((E, V), 0, head.tobytes()),
                                             "output_norm.weight": ((E,), 0, gain.tobytes())})
    lens_dir = jlens.lenses_dir(name) / "tiny"
    lens_dir.mkdir(parents=True)
    mlx_lens_file(lens_dir / "lens.safetensors", {f"J.{l}": 0.01 * rng.standard_normal((E, E)) for l in (11, 20)})
    (lens_dir / "lens.json").write_text(json.dumps(dict(checkpoint=name)))
    assert "tiny is now the lens for q2b-llama" in cli_run("jlens", "use", name, "tiny")
    J = {int(k[2:]): v for k, v in vectors.read_tensors(lens_dir / "lens.safetensors").items()}
    assert J[11].dtype == np.float16 and sorted(J) == [11, 20]

    config.save_settings(mode="off", steer=True)
    seen, files = [], {}
    fake = FastAPI()

    async def answer(request: Request):
        body = json.loads(await request.body())
        seen.append((request.url.path, body))
        scope = body.get("scope") or {}
        for kind in ("steer", "jlens"):
            if scope.get(kind):
                files[kind] = Path(scope[kind]).read_bytes()      # removed once the reply is over
        if scope.get("trace"):
            Path(scope["trace"]).write_bytes(CAPTURE.read_bytes())
        return JSONResponse({"choices": [{"message": {"content": "hi"}}]})
    fake.post("/v1/chat/completions")(answer)

    @fake.get("/v1/models")
    async def listed():
        return {"data": [{"id": "x", "meta": {"n_ctx": 8192, "n_ctx_train": 262144}}]}

    t = HostedTracer(HOST, name, QwenTok(), "qwen35", L, 1, E, 0, 0, gguf=gguf)
    MANAGER.tracers[id(t)] = t
    app = build_app(Served(name, gguf, "http://llama", t), transport=httpx.ASGITransport(app=fake))
    msg = {"model": name, "messages": [{"role": "user", "content": "pancakes"}]}
    try:
        with TestClient(app, base_url="http://127.0.0.1:8011", client=("127.0.0.1", 50000)) as http:
            assert http.get("/scope/api/status").json()["engine"] == "llama"
            saved = MANAGER.saved
            r = http.post("/v1/chat/completions", json=msg, headers={"X-Scope-Trace": "on"})
            assert r.status_code == 200, r.text
            assert seen[-1][1]["scope"]["topk"] == 10 and files["jlens"][:8] == b"DS4JLENS"
            n_layers, width, out_width = struct.unpack_from("<III", files["jlens"], 12)
            assert (n_layers, width, out_width) == (2, E, E)
            assert files["jlens"][28:28 + 2 * E * E] == J[11].tobytes()     # the lens's f16 as it is
            wait_saved(MANAGER, saved + 1, timeout=30)
            first = read_index()[0]
            assert Trace.load(first["path"]).meta["adapter"] == "llama"

            # steering: a vector saved (numpy safetensors), steered at a layer the lens reads and one it does not
            vec = vectors.Vector("soccer", {l: vectors.unit(rng.standard_normal(E)) for l in (3, 11)},
                                 dict(source="test", hc_count=1))
            vectors.save_vector(name, vec)
            write_norms(name, [3, 11])
            r = http.post("/v1/chat/completions", json=msg, headers={"X-Scope-Steer": "soccer@0.4", "X-Scope-Trace": "on"})
            assert r.status_code == 200, r.text
            magic, version, n_vec, width, n_rem = struct.unpack_from("<8sIIII", files["steer"])
            assert (magic, version, n_vec, width, n_rem) == (b"DS4STEER", 2, 2, E, 0)
            added = np.frombuffer(files["steer"], "<f4", E, 24 + 4)                      # layer 3's, after its index
            loaded = vectors.load_vector(name, "soccer")
            np.testing.assert_allclose(added, 0.4 * 10.0 * loaded.vectors[3], rtol=1e-6)
            wait_saved(MANAGER, saved + 2, timeout=30)
            meta = Trace.load(read_index()[0]["path"]).meta["steer"]
            want = np.linalg.norm(J[11].astype(np.float32) @ loaded.vectors[11])
            assert meta["name"] == "soccer" and list(meta["readout_norm"]) == ["11"], meta
            assert abs(meta["readout_norm"]["11"] - want) < 1e-5 * want

            # a word vector: the GGUF's head row and gain through the lens, with numpy
            r = http.post("/scope/api/steer/words", json={"name": "w-pancake", "words": ["<5>"], "ids": [5], "model": name})
            assert r.status_code == 200, r.text
            assert r.json()["layers"] == [11, 20]
            word = vectors.load_vector(name, "w-pancake")
            for l in (11, 20):
                want = vectors.unit(((head[[5]] * gain) @ J[l].astype(np.float32)).sum(0))
                np.testing.assert_allclose(word.vectors[l], want, rtol=1e-5, atol=1e-7)

            for route in ("/scope/api/concepts", "/scope/api/steering", "/scope/api/jobs", "/scope/api/lens/layers",
                          f"/scope/api/lens?model={name}", f"/scope/api/concept/learn?name=soccer2&model={name}",
                          f"/scope/api/traces/{first['id']}/routing"):
                r = http.get(route)
                assert r.status_code < 500, (route, r.status_code, r.text)
            assert http.get("/scope/api/lens").json()["installed"] is True
    finally:
        MANAGER.tracers.pop(id(t), None)

    # a removal's rows and the steering file that carries them
    q = steer.remove_rows([vec.vectors[3], vec.vectors[3], vectors.unit(rng.standard_normal(E))])
    assert isinstance(q, np.ndarray) and q.shape == (2, E)
    frames.write_steering(tmp_path / "s.steer", {}, E, {3: q})

    # files-only commands, and doctor with every server down (conftest: no oMLX settings, ports or processes)
    assert "soccer" in cli_run("vector", "list", name) and name in cli_run("model", "list")
    cli_run("concept", "list")
    cli_run("traces", "status")
    out = cli_run("doctor", "--app", str(tmp_path / "no-omlx.app"), code=1)          # no oMLX: a check fails
    assert "llama" in out and "Traces" in out
    if mlx_blocked():                                 # with MLX, this would start a lens fit
        cli_run("jlens", "learn", name, "--windows", "1", code="a J-lens fit runs on MLX, which is not installed")


@pytest.mark.mlx
def test_a_numpy_lens_makes_the_word_direction_mlx_makes():
    """jlens.concept_vectors on a hosted engine's numpy lens and head rows, against the MLX maths on the same inputs
    run on MLX's CPU stream (Metal's float32 matmul is ~4e-4 off exact here; numpy and MLX's CPU 2e-7)."""
    import mlx.core as mx

    from metalscope import jlens

    rng = np.random.default_rng(3)
    E, W = 64, 128
    J = (0.05 * rng.standard_normal((E, W))).astype(np.float16)
    rows = rng.standard_normal((3, E)).astype(np.float32)
    gain = rng.uniform(0.5, 2.0, E).astype(np.float32)
    for g in (gain, None):
        got = jlens.concept_vectors(jlens.Lens({2: J}), 2, rows, g)
        with mx.stream(mx.cpu):
            want = np.array(jlens.concept_vectors(jlens.Lens({2: mx.array(J)}), 2, mx.array(rows),
                                                  None if g is None else mx.array(g)))
        assert isinstance(got, np.ndarray) and got.shape == (3, W)
        np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-5 * float(np.abs(want).max()))
