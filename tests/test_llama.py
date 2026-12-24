"""The llama.cpp backend against stand-ins: its host (shape from the GGUF, refused options and request fields, the
tokenize routes, readiness), its proxy in front of a stand-in llama-server (a capture the real patch wrote, filed as a
trace), the launcher (`llama serve`'s command and environment, `llama start` and status beside ds4) and its build."""

import json
import os
import shutil
import struct
import subprocess
import threading
import time
import types
from pathlib import Path

import numpy as np
import pytest

from metalscope import backends as B, cli, config
from metalscope.hosted.backend import HostedTracer, Run
from metalscope.live import TraceManager
from metalscope.ds4 import host as ds4_host
from metalscope.llama import build, host as llama_host
from metalscope.llama.host import HOST
from metalscope.store import Trace, read_index
from tests.hosted_helpers import (GIT, check_builds_once, drain, file_capture, gguf, patched_repo, sh, tensor_gguf,
                                  wait_saved, write_norms)

FIXTURES = Path(__file__).parent / "fixtures"
CAPTURE = FIXTURES / "llama-qwen35-2b.bin"     # the patched llama-server's capture of a 2B reply (step 1)
IM_END = 248046
PROXY = "http://127.0.0.1:8011"


class QwenTok:
    all_special_ids = [IM_END]

    def decode(self, ids):
        return "".join(f"<{int(i)}>" for i in ids)


def tracer(name="q2b-llama"):
    return HostedTracer(HOST, name, QwenTok(), "qwen35", 24, 1, 2048, 0, 0)


# ---------------------------------------------------------------- the host

def test_the_shape_is_the_ggufs_with_one_stream_and_the_moe_familys_routing(tmp_path):
    dense = gguf(tmp_path / "d.gguf", "qwen35", qwen35__block_count=25, qwen35__nextn_predict_layers=1,
                 qwen35__embedding_length=2048)
    moe = gguf(tmp_path / "m.gguf", "qwen35moe", qwen35moe__block_count=40, qwen35moe__embedding_length=2048,
               qwen35moe__expert_count=256, qwen35moe__expert_used_count=8)
    assert HOST.shape(dense) == dict(family="qwen35", n_layer=24, n_hc=1, n_embd=2048, k=0, n_expert=0)
    assert HOST.shape(moe) == dict(family="qwen35moe", n_layer=40, n_hc=1, n_embd=2048, k=8, n_expert=256)
    # Flash Next: ds4's reading of the same schema (4 streams; the MTP block left out), from a GGUF llama.cpp's
    # converter made (its rope sections); ds4's own file (none) is refused by name
    shape = dict(qwen4exp__block_count=49, qwen4exp__nextn_predict_layers=1, qwen4exp__embedding_length=2560,
                 qwen4exp__hyper_connection__count=4, qwen4exp__expert_count=512, qwen4exp__expert_used_count=10)
    flash = gguf(tmp_path / "f.gguf", "qwen4exp", qwen4exp__rope__dimension_sections=[11, 11, 10, 0], **shape)
    assert HOST.shape(flash) == dict(family="qwen4", n_layer=48, n_hc=4, n_embd=2560, k=10, n_expert=512)
    with pytest.raises(ValueError, match="ds4f.gguf is ds4's Flash Next GGUF .*llama.cpp does not load"):
        HOST.shape(gguf(tmp_path / "ds4f.gguf", "qwen4exp", **shape))
    assert HOST.routing == {"qwen35moe": dict(rule="qwen3_5_moe", shared=1), "qwen4": dict(rule="qwen3_5_moe", shared=1),
                            "nemochonk": dict(rule="nemochonk", shared=1)}
    # Qwen4 35B A3B: the same architecture, its own sizes (40 layers, 4 streams of 2048, 8 of 256)
    q4 = gguf(tmp_path / "q4.gguf", "qwen4exp", qwen4exp__rope__dimension_sections=[11, 11, 10, 0],
              qwen4exp__block_count=40, qwen4exp__embedding_length=2048, qwen4exp__hyper_connection__count=4,
              qwen4exp__expert_count=256, qwen4exp__expert_used_count=8)
    assert HOST.shape(q4) == dict(family="qwen4", n_layer=40, n_hc=4, n_embd=2048, k=8, n_expert=256)
    # Mistral 5 Nano: 3 streams, its MTP layer left out; the layers that route, those whose expert FFN is not 0 wide
    # (the real file's 28 of 40; the MTP layer's entry past n_layer ignored); its k one number, and needed
    ff = [0, 0, 0] + [2048] * 3 + [0] + [2048] * 34
    nano = dict(nemochonk__block_count=41, nemochonk__nextn_predict_layers=1, nemochonk__embedding_length=3072,
                nemochonk__hyper_connection__count=3, nemochonk__expert_count=512,
                nemochonk__expert_feed_forward_length=ff)
    want = dict(family="nemochonk", n_layer=40, n_hc=3, n_embd=3072, k=10, n_expert=512,
                moe_layers=[3, 4, 5] + list(range(7, 40)))
    assert HOST.shape(gguf(tmp_path / "n1.gguf", "nemochonk", nemochonk__expert_used_count=10, **nano)) == want
    with pytest.raises(ValueError, match="without nemochonk.expert_used_count"):
        HOST.shape(gguf(tmp_path / "n2.gguf", "nemochonk", **nano))
    with pytest.raises(ValueError, match="n3.gguf: nemochonk.expert_used_count is a list .*one number"):
        HOST.shape(gguf(tmp_path / "n3.gguf", "nemochonk", nemochonk__expert_used_count=[10] * 41, **nano))
    # Muse Glimmer 1.5: dense, one stream (its sliding window layers are attention layers like the rest)
    glim = gguf(tmp_path / "g.gguf", "muse-glimmer",
                **{"muse-glimmer__block_count": 52, "muse-glimmer__embedding_length": 5120})
    assert HOST.shape(glim) == dict(family="muse_glimmer", n_layer=52, n_hc=1, n_embd=5120, k=0, n_expert=0)
    with pytest.raises(ValueError, match="covers Qwen3.5 \\(qwen35\\), Qwen3.6 \\(qwen35moe\\), Qwen3.8 Flash Next "
                                         "and Qwen4 \\(qwen4exp\\), Mistral 5 Nano \\(nemochonk\\), "
                                         "Muse Glimmer 1.5 \\(muse-glimmer\\)"):
        HOST.shape(gguf(tmp_path / "o.gguf", "deepseek41"))
    assert (HOST.max_lens, HOST.last_layer_read, HOST.steer_from, HOST.caps, HOST.lookup, HOST.jlens) == (
        64, False, 1, frozenset({"token_prompts", "measure_served", "edit_at"}), {"qwen4": ds4_host.LOOKUP["qwen4"]},
        frozenset({"qwen35", "qwen35moe", "qwen4", "nemochonk", "muse_glimmer"}))


@pytest.mark.mlx
def test_a_llama_tracer_reads_its_checkpoints_j_lens_below_the_last_layer():
    """llama-server reads a J-lens on every family it traces (Host.jlens; ds4's is Qwen3.8 only), one stream wide.
    The capture holds no residual for the last layer, so the J-lens there is not asked for; the logit lens still
    reads it (llama-server takes it from the output)."""
    import mlx.core as mx

    from metalscope import jlens as J

    E, L = 8, 6
    J.save(J.Lens({l: mx.full((E, E), 0.01 * (l + 1)) for l in range(L)}, dict(checkpoint="lens-llama")),
           J.lenses_dir("lens-llama") / "tiny-learned")
    J.use("tiny-learned", "lens-llama")
    for family in ("qwen35", "qwen35moe"):
        t = HostedTracer(HOST, "lens-llama", QwenTok(), family, L, 1, E, 0, 0, gguf=Path("x.gguf"))
        t.install(None)
        assert t.lens is not None and t.lens.name == "tiny-learned"
        assert t.lens_steps()[t.lens_step] == ([0, 2, 3, 5], [0, 2, 3, 5])     # the step's layers, as on oMLX
        assert t.read_layers() == ([0, 2, 3], [0, 2, 3, 5])                    # what llama-server is asked for
    f = t.jlens_file()
    assert f.parent == HOST.scope_dir()                                         # where llama-server may open it
    data = f.read_bytes()
    assert data[:8] == b"DS4JLENS" and struct.unpack_from("<IIII", data, 8) == (1, 3, E, E)
    assert len(data) == 24 + 3 * (4 + 2 * E * E)
    layers = [struct.unpack_from("<I", data, 24 + j * (4 + 2 * E * E))[0] for j in range(3)]
    J2 = np.frombuffer(data, "<f2", E * E, 24 + 2 * (4 + 2 * E * E) + 4)
    assert layers == [0, 2, 3] and np.allclose(J2, 0.04, atol=1e-4)


@pytest.mark.parametrize("args, said", [
    (["-np", "4"], "-np is refused: metalscope runs one slot"),
    (["--parallel", "2"], "--parallel is refused"),
    (["--cache-ram", "1024"], "--cache-ram is refused: metalscope turns the prompt cache off"),
    (["-cram", "1024"], "-cram is refused"),
    (["-kvu"], "-kvu is refused"),
    (["--slot-save-path", "/tmp/s"], "--slot-save-path is refused: a restored slot"),
    (["--context-shift"], "--context-shift is refused: a context shift moves rows"),
    (["--spec-type", "draft-simple", "-md", "d.gguf"], "--spec-type is refused: speculative decoding"),
    (["-md", "d.gguf"], "-md is refused: speculative decoding"),
    (["--spec-draft-hf", "o/r"], "--spec-draft-hf is refused"),
    (["--spec-default"], "--spec-default is refused"),
    (["--fim-qwen-7b-spec"], "--fim-qwen-7b-spec is refused"),
    (["--control-vector", "v.gguf"], "--control-vector is refused: metalscope's steering sets the control vector"),
    (["--cache_ram", "8"], "--cache-ram is refused"),                  # llama.cpp reads _ as - in a -- option
    (["--control_vector_scaled", "v.gguf:2"], "--control-vector-scaled is refused"),
    (["-bs"], "-bs is refused: sampling on the GPU"),
    (["--backend_sampling"], "--backend-sampling is refused"),
    (["-hf", "o/r"], "-hf is refused: metalscope serves the GGUF it is given"),
    (["--hf-repo", "o/r"], "--hf-repo is refused"),
    (["-mu", "https://x/m.gguf"], "-mu is refused"),
    (["--docker_repo", "gemma3"], "--docker-repo is refused"),
    (["-mm", "p.gguf"], "-mm is refused: images are not traced yet"),
    (["--mmproj-url", "https://x"], "--mmproj-url is refused"),
    (["--mmproj-auto"], "--mmproj-auto is refused"),
    (["--sleep-idle-seconds", "60"], "--sleep-idle-seconds is refused: asleep, llama-server frees the model"),
])
def test_options_metalscope_does_not_run_llama_server_with_are_refused_each_with_why(args, said):
    with pytest.raises(SystemExit, match="^llama-server " + said):
        HOST.check_options(["-c", "8192", *args])
    HOST.check_options(["-c", "8192", "-ngl", "99", "--no-context-shift", "-no-kvu", "--jinja", "--no_mmproj"])


@pytest.mark.parametrize("args, said", [
    (["-b", "1024", "-ub", "512"], "-b 1024 above -ub 512"),
    (["--batch-size", "2048", "--ubatch_size", "1024"], "-b 2048 above -ub 1024"),
    (["-ub", "256", "--batch_size", "512"], "-b 512 above -ub 256"),
    (["-b", "4096", "-ub", "1024", "-ub", "512"], "-b 4096 above -ub 512"),           # the last one counts
    (["-b", "1024"], None), (["-ub", "1024"], None), (["-b", "512", "-ub", "1024"], None),
    (["-b", "512", "-ub", "512"], None),
])
def test_a_batch_above_the_ubatch_is_refused_on_a_model_that_routes(args, said, tmp_path):
    """The routing is read from a decode's last ubatch: a decode must be one. A -b or a -ub alone gets the other as
    large (first()); llama.cpp caps a -ub above the -b at the -b. A dense model reads no routing: its options pass, and
    so do they with the model not known."""
    moe = gguf(tmp_path / "m.gguf", "qwen35moe", qwen35moe__block_count=40, qwen35moe__embedding_length=2048,
               qwen35moe__expert_used_count=8)
    if said:
        with pytest.raises(SystemExit, match=f"^llama-server {said} is refused: a trace reads a decode's expert "
                                             "routing from its last ubatch"):
            HOST.check_options(args, moe)
    else:
        HOST.check_options(args, moe)
    HOST.check_options(args, gguf(tmp_path / "d.gguf", "qwen35", qwen35__block_count=24, qwen35__embedding_length=2048))
    HOST.check_options(args)


def test_a_system_wide_llama_cpp_config_is_refused(monkeypatch, tmp_path):
    """llama.cpp applies /etc/llama.cpp/config.ini before the command line, and nothing turns it off: it could set a
    control vector, which /props does not show."""
    from metalscope.llama import host
    monkeypatch.setattr(host, "SYSTEM_CONFIG", tmp_path / "config.ini")
    HOST.check_options([])
    (tmp_path / "config.ini").write_text("[*]\ncontrol-vector = v.gguf\n")
    with pytest.raises(SystemExit, match="config.ini sets llama-server options metalscope cannot check"):
        HOST.check_options([])


def test_a_clients_scope_and_backend_sampling_never_reach_llama_server():
    body = dict(model="m", scope={"trace": "/x"}, backend_sampling=True, n=1,
                extra_params=dict(scope={"steer": "/y"}, backend_sampling=True, seed=3))
    assert HOST.clean(body) is None
    assert body == dict(model="m", n=1, extra_params=dict(seed=3))
    assert HOST.clean(dict(extra_params="x")) is None


@pytest.mark.parametrize("prompt, refused", [
    ("one", False), ([1, 2, 3], False), (["one"], False), ([1, "mixed", 2], False),     # one prompt each
    (["one", "two"], True), ([[1, 2], [3]], True), ([{"prompt_string": "a"}, "b"], True),   # several
])
def test_several_prompts_in_one_completion_are_refused(prompt, refused):
    """llama-server answers an array with no number in it as one completion a prompt, all under the one scope."""
    why = HOST.clean(dict(prompt=prompt))
    assert (why is not None) == refused
    if refused:
        assert why == "2 prompts in one request: metalscope's llama-server traces one prompt a request"


def test_tokenizing_text_and_a_chat_uses_llama_servers_own_routes():
    asked = []

    def post(path, body):
        asked.append((path, body))
        return {"prompt": "<|im_start|>user\nhi<|im_end|>\n"} if path == "/apply-template" else {"tokens": [1, 2]}
    assert HOST.tokenize(post, {"text": "<|im_end|>", "specials": True}) == [1, 2]
    assert HOST.tokenize(post, {"text": "plain"}) == [1, 2]
    assert HOST.tokenize(post, {"messages": [{"role": "user", "content": "hi"}], "thinking": False}) == [1, 2]
    HOST.tokenize(post, {"messages": [{"role": "user", "content": "hi"}]})
    assert asked[0] == ("/tokenize", dict(content="<|im_end|>", add_special=False, parse_special=True))
    assert asked[1] == ("/tokenize", dict(content="plain", add_special=False, parse_special=False))
    assert asked[2] == ("/apply-template", dict(messages=[{"role": "user", "content": "hi"}],
                                                chat_template_kwargs={"enable_thinking": False}))
    assert asked[3] == ("/tokenize", dict(content="<|im_start|>user\nhi<|im_end|>\n", add_special=True, parse_special=True))
    assert asked[4] == ("/apply-template", dict(messages=[{"role": "user", "content": "hi"}]))   # the template's default


def test_ready_waits_for_the_load_then_refuses_a_server_not_as_started_and_an_unpatched_one(monkeypatch):
    """/health 503 while loading; then /props must say one slot, no speculation, no backend sampling, no projector and
    the model passed (a config file could change what the command line did not), and a one-token scoped request must
    write its capture file in the scope directory (the patch, METALSCOPE_SCOPE_DIR)."""
    import httpx
    st = dict(health=503, slots=1, spec="none", writes=True, bs=False, vision=False, model="/m/q.gguf")
    sent = []
    monkeypatch.setattr(HOST, "gguf", Path("/m/q.gguf"))
    monkeypatch.setattr(HOST, "chat", HOST.chat)        # ready() sets it from the template: restored after

    def get(url, **kw):
        if url.endswith("/health"):
            return types.SimpleNamespace(status_code=st["health"])
        params = {"speculative.types": st["spec"], "backend_sampling": st["bs"]}
        return types.SimpleNamespace(json=lambda: dict(
            total_slots=st["slots"], default_generation_settings=dict(params=params), model_path=st["model"],
            modalities=dict(vision=st["vision"], audio=False)))

    def post(url, json=None, **kw):
        sent.append((url, json))
        if st["writes"]:
            Path(json["scope"]["trace"]).write_bytes(b"DS4SCOPE")
        return types.SimpleNamespace(status_code=200)
    monkeypatch.setattr(httpx, "get", get)
    monkeypatch.setattr(httpx, "post", post)
    assert HOST.ready("http://s") is False and not sent
    st["health"] = 200
    assert HOST.ready("http://s") is True
    url, body = sent[-1]
    assert url == "http://s/completion" and body["n_predict"] == 1
    assert Path(body["scope"]["trace"]).parent == HOST.runs_dir().resolve() and not Path(body["scope"]["trace"]).exists()
    st["writes"] = False
    with pytest.raises(SystemExit, match="takes no scope requests .*METALSCOPE_SCOPE_DIR.*metalscope llama install"):
        HOST.ready("http://s")
    st.update(writes=True, spec="draft-mtp")
    with pytest.raises(SystemExit, match="decodes speculatively \\(draft-mtp"):
        HOST.ready("http://s")
    st.update(spec="none", slots=4)
    with pytest.raises(SystemExit, match="runs 4 slots, not 1"):
        HOST.ready("http://s")
    st.update(slots=1, bs=True, vision=True, model="/other.gguf")
    with pytest.raises(SystemExit, match="^llama-server is not as metalscope started it: it samples on the GPU "
                                         "\\(backend sampling\\); it reads vision \\(a projector\\): images are not "
                                         "traced yet.*; it serves /other.gguf, not /m/q.gguf$"):
        HOST.ready("http://s")


def test_ready_keeps_the_templates_reasoning_efforts_and_status_reports_them(monkeypatch):
    """The chat template's efforts (/props chat_template_caps) go into the status's chat entry (Pi sends its thinking
    level as one: without it Qwen3.8 Flash Next's template thinks at xhigh); a template without them adds nothing."""
    import httpx
    caps = dict(reasoning_effort_levels=["low", "medium", "xhigh"])
    monkeypatch.setattr(HOST, "gguf", None)
    monkeypatch.setattr(HOST, "chat", HOST.chat)
    monkeypatch.setattr(HOST, "efforts", ())
    monkeypatch.setattr(httpx, "get", lambda url, **kw: types.SimpleNamespace(status_code=200, json=lambda: dict(
        total_slots=1, default_generation_settings=dict(params={}), chat_template_caps=caps)))
    monkeypatch.setattr(httpx, "post", lambda url, json=None, **kw: (Path(json["scope"]["trace"]).write_bytes(b"x"),
                                                                    types.SimpleNamespace(status_code=200))[1])
    assert HOST.ready("http://s") is True
    assert HOST.chat_format("qwen3_8")["efforts"] == ["low", "medium", "xhigh"]
    caps.clear()
    assert HOST.ready("http://s") is True and "efforts" not in HOST.chat_format("qwen3_8")


def test_ready_reads_the_thinking_switch_from_the_template(monkeypatch):
    """A template that reads enable_thinking takes the switch (Qwen); Mistral 5 Nano's reads none and thinks at its
    reasoning efforts, so its status entry has no switch (grade then asks its lowest effort for thinking off)."""
    import httpx
    props = dict(total_slots=1, default_generation_settings=dict(params={}),
                 chat_template="{%- if enable_thinking %}<think>{%- endif %}")
    monkeypatch.setattr(HOST, "chat", HOST.chat)        # restored after
    monkeypatch.setattr(HOST, "gguf", None)
    monkeypatch.setattr(HOST, "efforts", ())
    monkeypatch.setattr(httpx, "get", lambda url, **kw: types.SimpleNamespace(status_code=200, json=lambda: props))
    monkeypatch.setattr(httpx, "post", lambda url, json=None, **kw: (Path(json["scope"]["trace"]).write_bytes(b"x"),
                                                                    types.SimpleNamespace(status_code=200))[1])
    assert HOST.ready("http://s") is True and HOST.chat_format("qwen3_8")["thinking_format"] == "qwen-chat-template"
    props.update(chat_template="[THINK]{{ reasoning_effort }}[/THINK]", model_path="/m/nano.gguf",
                 chat_template_caps=dict(reasoning_effort_levels=["low", "high", "max"]))
    families = {"/m/nano.gguf": "nemochonk", "/m/glimmer.gguf": "muse_glimmer"}

    def shape(gguf):
        if str(gguf) not in families:
            raise FileNotFoundError(gguf)
        return dict(family=families[str(gguf)])
    monkeypatch.setattr(HOST, "shape", shape)
    assert HOST.ready("http://s") is True
    got = HOST.chat_format("nemochonk")
    assert (got["reasoning"], got["thinking_format"], got["efforts"]) == (True, None, ["low", "high", "max"])
    # its template has no off (efforts low, high, max; "none" would be dropped and default to high): thinking off is
    # llama-server's reasoning budget of 0, which ends the thinking as soon as it opens; its family read from the GGUF
    # llama-server serves (model_shape's), the one start passed or else /props' model_path
    assert got["off_fields"] == {"reasoning_budget_tokens": 0}
    monkeypatch.setattr(HOST, "gguf", Path("/m/nano.gguf"))
    assert HOST.ready("http://s") is True and HOST.chat_format("nemochonk")["off_fields"]
    # Muse Glimmer's format is parsed by llama.cpp's own muse-glimmer parser, which gives the budget no thinking tags:
    # no off, its lowest effort only (grade.thinks_anyway); nor a GGUF not known (none given, or not read)
    for model, path in ((Path("/m/glimmer.gguf"), "/m/glimmer.gguf"), (None, None), (None, "/m/gone.gguf")):
        monkeypatch.setattr(HOST, "gguf", model)
        props["model_path"] = path
        assert HOST.ready("http://s") is True and "off_fields" not in HOST.chat_format("muse_glimmer"), (model, path)
    monkeypatch.setattr(HOST, "gguf", None)
    props.update(chat_template="{%- if enable_thinking %}<think>{%- endif %}")
    assert HOST.ready("http://s") is True and "off_fields" not in HOST.chat_format("qwen3_8")     # the switch is off


def test_llama_server_starts_with_the_options_first_and_metalscopes_last_and_a_clean_environment(monkeypatch, tmp_path):
    exe = build.BUILD.exe(tmp_path)
    exe.parent.mkdir(parents=True)
    exe.write_text("")
    seen = {}
    monkeypatch.setattr(HOST, "gguf", None)
    monkeypatch.setattr(subprocess, "Popen", lambda cmd, **kw: seen.update(cmd=cmd, **kw))
    monkeypatch.setenv("LLAMA_ARG_SPEC_TYPE", "draft-simple")
    monkeypatch.setenv("LLAMA_ARG_N_GPU_LAYERS", "99")
    monkeypatch.setenv("LLAMA_SERVER_SLOTS_DEBUG", "1")
    monkeypatch.setenv("METALSCOPE_SCOPE_DIR", "/elsewhere")
    monkeypatch.setenv("XDG_CONFIG_HOME", "/home/me/.config")
    moe = gguf(tmp_path / "m.gguf", "qwen35moe", qwen35moe__block_count=40, qwen35moe__embedding_length=2048,
               qwen35moe__expert_used_count=8)
    HOST.start(tmp_path, moe, 8012, ["-c", "8192", "--port", "9"], tmp_path / "log")
    assert seen["cmd"] == [str(exe), "-b", "512", "-c", "8192", "--port", "9", "-m", str(moe),
                           "--port", "8012", "--host", "127.0.0.1", "-np", "1", "--cache-ram", "0", "--no-mmproj",
                           "--cors-origins", "localhost", "--no-webui", "--no-slots"]
    env = seen["env"]
    assert env["METALSCOPE_SCOPE_DIR"] == str((config.home() / "llama" / "scope").resolve())
    assert not [k for k in env if k.startswith("LLAMA_")]             # every option is on the command line
    assert env["XDG_CONFIG_HOME"] == str(config.home() / "llama" / "config")    # the user's config.ini not read
    assert not list(Path(env["XDG_CONFIG_HOME"]).iterdir()) and HOST.gguf == moe
    with pytest.raises(SystemExit, match="--cache-ram is refused"):
        HOST.start(tmp_path, moe, 8012, ["--cache-ram", "8"], tmp_path / "log")
    # -b 512 first (the layer inputs' buffer is width x batch a layer); a -ub without a -b gets a -b as large
    # (llama.cpp caps the ubatch at the batch), a -b without a -ub on a model that routes a -ub as large (a decode one
    # ubatch); both given: the user's, after -b 512. A dense model's -b alone stays alone, and passes above a -ub.
    dense = gguf(tmp_path / "d.gguf", "qwen35", qwen35__block_count=24, qwen35__embedding_length=2048)
    for g, given, before in ((moe, ["-ub", "1024"], ["-b", "1024"]), (dense, ["--ubatch_size", "2048"], ["-b", "2048"]),
                             (moe, ["--batch-size", "2048"], ["-ub", "2048"]), (dense, ["-b", "1024"], ["-b", "512"]),
                             (moe, ["-ub", "1024", "-b", "512"], ["-b", "512"]), (moe, ["-c", "8192"], ["-b", "512"]),
                             (dense, ["-ub", "1024", "-b", "4096"], ["-b", "512"])):
        HOST.start(tmp_path, g, 8012, given, tmp_path / "log")
        assert seen["cmd"][1:3 + len(given)] == [*before, *given], given
    with pytest.raises(SystemExit, match="-b 4096 above -ub 1024 is refused"):
        HOST.start(tmp_path, moe, 8012, ["-ub", "1024", "-b", "4096"], tmp_path / "log")


# ---------------------------------------------------------------- the output head's rows (the word vector)

def q6_k_reference(raw: bytes) -> np.ndarray:
    """ggml-quants.c dequantize_row_q6_K, loop for loop."""
    y = []
    for blk in range(len(raw) // 210):
        b = raw[210 * blk:210 * (blk + 1)]
        d = np.frombuffer(b[208:210], np.float16).astype(np.float32)[0]
        out = np.zeros(256, np.float32)
        for n in range(2):
            ql, qh, sc = b[64 * n:], b[128 + 32 * n:], np.frombuffer(b[192 + 8 * n:200 + 8 * n], np.int8)
            for l in range(32):
                is_ = l // 16
                q = [((ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32,
                     ((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32,
                     ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32,
                     ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32]
                for j in range(4):
                    out[128 * n + l + 32 * j] = d * np.float32(sc[is_ + 2 * j]) * np.float32(q[j])
        y.append(out)
    return np.concatenate(y)


def q6_k_tensor(rng, width: int, n_rows: int) -> bytes:
    """Random Q6_K rows: every bit pattern of the quants and scales, a finite f16 d a block."""
    blocks = rng.integers(0, 256, (n_rows * width // 256, 210), dtype=np.uint8)
    blocks[:, 208:210] = rng.uniform(-0.05, 0.05, (len(blocks), 1)).astype(np.float16).view(np.uint8)
    return blocks.tobytes()


def test_the_head_rows_are_read_from_a_q6_k_tensor_as_ggml_dequantises_them(tmp_path):
    from metalscope.hosted.vocab import gguf_rows
    rng = np.random.default_rng(0)
    raw = q6_k_tensor(rng, 512, 6)
    path = tensor_gguf(tmp_path / "q6.gguf", {"t": ((512, 6), 14, raw)})
    got = gguf_rows(path, "t", [5, 0, 3])
    for n, r in enumerate((5, 0, 3)):
        assert np.array_equal(got[n], q6_k_reference(raw[r * 420:(r + 1) * 420]))     # bit for bit
    with pytest.raises(ValueError, match="has 6 rows: no row 6"):
        gguf_rows(path, "t", [6])
    q4_k = tensor_gguf(tmp_path / "q4.gguf", {"t": ((256, 2), 12, bytes(2 * 144))})
    with pytest.raises(ValueError, match="t is Q4_K: metalscope reads .*Q8_0, Q6_K and IQ4_NL rows"):
        gguf_rows(q4_k, "t", [0])
    odd = tensor_gguf(tmp_path / "odd.gguf", {"t": ((300, 1), 14, bytes(210))})
    with pytest.raises(ValueError, match="300 wide, not whole blocks of 256"):
        gguf_rows(odd, "t", [0])


def iq4_nl_reference(raw: bytes) -> np.ndarray:
    """ggml's dequantize_row_iq4_nl, a block at a time: y[j] = d * kvalues_iq4nl[qs[j] & 0xf], y[j + 16] = d *
    kvalues_iq4nl[qs[j] >> 4]."""
    kv = (-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113)
    out = []
    for at in range(0, len(raw), 18):
        b = raw[at:at + 18]
        d = np.float32(np.frombuffer(b[:2], np.float16)[0])
        y = np.empty(32, np.float32)
        for j in range(16):
            y[j], y[j + 16] = d * np.float32(kv[b[2 + j] & 0xF]), d * np.float32(kv[b[2 + j] >> 4])
        out.append(y)
    return np.concatenate(out)


def test_the_head_rows_are_read_from_an_iq4_nl_tensor_as_ggml_dequantises_them(tmp_path):
    """IQ4_NL (Flash Next's converter GGUF stores its head mixer so): every nibble, a finite f16 d a block."""
    from metalscope.hosted.vocab import gguf_rows
    rng = np.random.default_rng(3)
    blocks = rng.integers(0, 256, (4 * 128 // 32, 18), dtype=np.uint8)
    blocks[:, :2] = rng.uniform(-0.05, 0.05, (len(blocks), 1)).astype(np.float16).view(np.uint8)
    raw = blocks.tobytes()
    path = tensor_gguf(tmp_path / "iq.gguf", {"t": ((128, 4), 20, raw)})
    got = gguf_rows(path, "t", [3, 1])
    for n, r in enumerate((3, 1)):
        assert np.array_equal(got[n], iq4_nl_reference(raw[r * 72:(r + 1) * 72]))      # bit for bit


@pytest.mark.parametrize("typ, name, block", [(8, "Q8_0", 34), (20, "IQ4_NL", 18)])
def test_rows_of_blocks_of_32_not_whole_are_refused(tmp_path, typ, name, block):
    from metalscope.hosted.vocab import gguf_rows
    odd = tensor_gguf(tmp_path / "odd.gguf", {"t": ((48, 1), typ, bytes(2 * block))})
    with pytest.raises(ValueError, match=f"t: {name} rows 48 wide, not whole blocks of 32"):
        gguf_rows(odd, "t", [0])


def test_llamas_word_vector_reads_the_head_tied_or_not_and_the_final_norms_gain_as_stored(tmp_path):
    rng = np.random.default_rng(1)
    E, V = 256, 4
    embd = q6_k_tensor(rng, E, V)
    gain = rng.uniform(0.2, 6.4, E).astype(np.float32)
    norm = ((E,), 0, gain.tobytes())
    tied = tensor_gguf(tmp_path / "tied.gguf", {"token_embd.weight": ((E, V), 14, embd), "output_norm.weight": norm})
    rows, gamma = HOST.unembed(tied, [2, 1])
    assert np.array_equal(np.array(rows[0]), q6_k_reference(embd[2 * 210:3 * 210]))
    assert np.array_equal(np.array(gamma), gain)
    head = rng.standard_normal((V, E)).astype(np.float32)
    untied = tensor_gguf(tmp_path / "untied.gguf", {"token_embd.weight": ((E, V), 14, embd), "output_norm.weight": norm,
                                                    "output.weight": ((E, V), 0, head.tobytes())})
    rows, _ = HOST.unembed(untied, [3])
    assert np.array_equal(np.array(rows[0]), head[3])


def test_flash_nexts_word_vector_is_its_head_rows_with_no_gain_read_across_a_split_gguf(tmp_path):
    """Flash Next (qwen4exp) reads its head through the mixer: the word vector is the head rows and no gain, as on ds4.
    A split GGUF (llama.cpp's NAME-00001-of-0000N.gguf) has its header in the first file and the head in another: read
    there. A split not on disk, or a head of a type the reader cannot dequantise (IQ4_XS), is refused by name."""
    rng = np.random.default_rng(2)
    E, V = 64, 5
    d = rng.uniform(0.01, 0.05, (V * E // 32, 1)).astype(np.float16)
    q = rng.integers(-128, 128, (V * E // 32, 32), dtype=np.int8)
    raw = np.concatenate([d.view(np.uint8), q.view(np.uint8)], axis=1).tobytes()      # Q8_0: f16 d, 32 int8
    want = (q.astype(np.float32) * d.astype(np.float32)).reshape(V, E)
    first = tensor_gguf(tmp_path / "F-00001-of-00002.gguf", {}, general__architecture="qwen4exp")
    second = tensor_gguf(tmp_path / "F-00002-of-00002.gguf", {"output.weight": ((E, V), 8, raw)})
    rows, gain = HOST.unembed(first, [4, 0])
    assert gain is None and np.array_equal(np.array(rows), want[[4, 0]])
    second.unlink()
    with pytest.raises(ValueError, match="F-00001-of-00002.gguf is split; F-00002-of-00002.gguf is not on disk"):
        HOST.unembed(first, [0])
    iq = tensor_gguf(tmp_path / "iq.gguf", {"output.weight": ((256, 2), 23, bytes(2 * 136))},
                     general__architecture="qwen4exp")
    with pytest.raises(ValueError, match="output.weight is IQ4_XS: metalscope reads F32, F16, BF16, Q8_0, Q6_K and IQ4_NL"):
        HOST.unembed(iq, [0])


@pytest.mark.parametrize("extra, kv, said", [
    ({"output.bias": ((4,), 0, bytes(16))}, {}, "has a bias"),
    ({"output_norm.bias": ((256,), 0, bytes(1024))}, {}, "has a bias"),
    ({}, {"prism__hadamard__weight_names": ["blk.0.ffn_down.weight", "output.weight"]}, "Hadamard-folded"),
    ({}, {"prism__hadamard__tied_output": True}, None),                       # the head is not the tied one
    ({"output.scale": ((1,), 0, bytes(4))}, {}, "has scales"),
])
def test_a_head_the_lens_graph_would_refuse_gives_no_word_vector(tmp_path, extra, kv, said):
    tensors = {"output.weight": ((256, 4), 0, bytes(4096)), "output_norm.weight": ((256,), 0, bytes(1024)), **extra}
    path = tensor_gguf(tmp_path / "m.gguf", tensors, **kv)
    if said is None:
        assert HOST.unembed(path, [0])[0].shape == (1, 256)
        tensors.pop("output.weight")
        tensors["token_embd.weight"] = ((256, 4), 0, bytes(4096))
        path = tensor_gguf(tmp_path / "tied.gguf", tensors, **kv)
        said = "Hadamard-folded"
    with pytest.raises(ValueError, match=said):
        HOST.unembed(path, [0])


# ---------------------------------------------------------------- the proxy in front of a stand-in llama-server

@pytest.fixture
def proxied(tmp_path):
    """The proxy in front of a stand-in llama-server: every body it gets is kept; a traced request's capture is the
    2B's real one, copied where the scope names it. Its tracer goes on MANAGER (conftest takes it off)."""
    from fastapi import FastAPI, Request
    from fastapi.responses import JSONResponse
    from fastapi.testclient import TestClient
    import httpx

    from metalscope.hosted.proxy import Served, build_app
    from metalscope.live import MANAGER

    config.save_settings(mode="off")
    seen, heads = [], []
    fake = FastAPI()

    async def answer(request: Request):
        body = json.loads(await request.body())
        seen.append((request.url.path, body))
        heads.append({k.lower() for k in request.headers})
        if request.url.path == "/apply-template":
            return JSONResponse({"prompt": "<|im_start|>user\n" + body["messages"][0]["content"]})
        if request.url.path == "/tokenize":
            return JSONResponse({"tokens": [len(body["content"]), int(body["parse_special"]), int(body["add_special"])]})
        trace = (body.get("scope") or {}).get("trace")
        if trace:
            threading.Thread(target=lambda: shutil.copyfile(CAPTURE, trace)).start()
        return JSONResponse({"choices": [{"message": {"content": "hi"}}]})
    for route in ("/v1/chat/completions", "/v1/completions", "/v1/messages", "/v1/responses", "/apply-template",
                  "/tokenize"):
        fake.post(route)(answer)

    @fake.get("/v1/models")
    async def listed():
        return {"data": [{"id": "x", "meta": {"n_ctx": 8192, "n_ctx_train": 262144}}]}

    t = tracer()
    MANAGER.tracers[id(t)] = t
    app = build_app(Served(t.name, tmp_path / "q.gguf", "http://llama", t), transport=httpx.ASGITransport(app=fake))
    with TestClient(app, base_url=PROXY, client=("127.0.0.1", 50000)) as client:
        client.heads = heads
        yield client, seen, MANAGER


def test_through_the_proxy_a_traced_reply_is_saved_from_llama_servers_capture(proxied):
    client, seen, mgr = proxied
    assert client.get("/v1/models").json()["data"][0] == dict(client.get("/v1/models").json()["data"][0],
                                                               id="q2b-llama", max_model_len=8192)
    assert client.get("/scope/api/llama").json()["upstream"] == "http://llama"
    status = client.get("/scope/api/status").json()
    assert status["engine"] == "llama" and sorted(status["caps"]) == ["edit_at", "measure_served", "token_prompts"]
    assert status["chat"]["q2b-llama"] == dict(reasoning=True, thinking_format="qwen-chat-template", tested=True, edit=True)
    steps = client.get("/scope/api/lens/layers").json()["steps"]               # LENS's sizes: the logit lens's layers
    assert [s["layers"] for s in steps] == [[5, 11, 17, 23], [2, 5, 8, 11, 14, 17, 20, 23], list(range(1, 24, 2))]
    saved = mgr.saved
    config.save_settings(attn_heads=True)
    msg = {"model": "q2b-llama", "messages": [{"role": "user", "content": "pancakes"}]}
    r = client.post("/v1/chat/completions", json=msg, headers={"X-Scope-Trace": "on", "X-Scope-Trace-Client": "t1"})
    assert r.status_code == 200
    scope = seen[-1][1]["scope"]
    # medium, the default: the last layer too (llama-server reads it as the output); no J-lens for this model
    assert scope["lens"] == [2, 5, 8, 11, 14, 17, 20, 23] and scope["topk"] == 10 and "jlens" not in scope
    assert scope["attn"] == 25                         # attention, every traced request (settings attn: on by default)
    assert "attn_heads" not in scope                   # llama-server records no head's own weight
    assert Path(scope["trace"]).parent == HOST.runs_dir()
    wait_saved(mgr, saved + 1)
    entry = read_index()[0]
    tr = Trace.load(entry["path"])
    assert entry["client"] == "t1" and tr.meta["adapter"] == "llama"
    # the stand-in's capture holds no lens rows and no attention: each asked for and not read says so (llama-server
    # logs why)
    assert tr.meta.get("partial") == ["llama-server read no logit lens (its log says why)",
                                      "llama-server recorded no attention (its log says why)"]
    assert tr.tokens[-2:] == [822, 59904] and tr.prompt_len == 20
    assert "router_ids" not in tr.kinds() and np.isnan(tr.get("hc_stream_norm", 23)).all()
    assert not list(HOST.runs_dir().glob("*"))                                 # the request's files removed


def test_the_attn_setting_off_sends_llama_server_no_attention(proxied):
    client, seen, mgr = proxied
    config.save_settings(attn=False)
    msg = {"model": "q2b-llama", "messages": [{"role": "user", "content": "pancakes"}]}
    saved = mgr.saved
    r = client.post("/v1/chat/completions", json=msg, headers={"X-Scope-Trace": "on"})
    assert r.status_code == 200 and seen[-1][1]["scope"]["trace"] and "attn" not in seen[-1][1]["scope"]
    wait_saved(mgr, saved + 1)
    with pytest.raises(ValueError, match="attn must be true or false"):
        config.save_settings(attn=1)


def test_prompt_kinds_read_the_qwen_chat_templates_turns():
    """The prompt event's kinds: 0 template (headers, their newline, specials, between turns, an empty think block),
    1 system, 2 user, 3 tool (a call's block and a result), 4 an earlier reply (a calling turn's text and thinking
    too); another template's tokens are 1 but the specials."""
    from metalscope.livestream import prompt_kinds
    texts = ["<|im_start|>", "system", "\n", "Be", " brief", "<|im_end|>", "\n",
             "<|im_start|>", "user", "\n", "Hi", "<|im_end|>", "\n",
             "<|im_start|>", "assistant", "\n", "<think>", "ok", "</think>", "Hello", "<|im_end|>", "\n",
             "<|im_start|>", "assistant", "\n", "<think>", "hm", "</think>", "Let", " me", "<tool_call>", "{}",
             "</tool_call>", " then", "<|im_end|>", "\n",
             "<|im_start|>", "user", "\n", "<tool_response>", "42", "<|im_end|>", "\n",
             "<|im_start|>", "assistant", "\n", "<think>", "\n\n", "</think>", "\n\n"]
    want = [0, 0, 0, 1, 1, 0, 0,
            0, 0, 0, 2, 0, 0,
            0, 0, 0, 0, 4, 0, 4, 0, 0,
            0, 0, 0, 0, 4, 0, 4, 4, 3, 3,
            3, 4, 0, 0,
            0, 0, 0, 3, 3, 0, 0,
            0, 0, 0, 0, 0, 0, 0]
    assert prompt_kinds(texts, list(range(len(texts))), set()) == want
    assert prompt_kinds(["<s>", "a", "b"], [1, 2, 3], {1}) == [0, 1, 1]


def test_prompt_kinds_read_mistrals_template():
    """Mistral 5 Nano's prompt (its template's control tokens): system and the tool list 1, the settings template,
    [INST] .. [/INST] user, after it an earlier reply (its thinking too) up to </s>, a [TOOL_CALLS] call and a
    [TOOL_RESULTS] block tool, the reply going on after the results; the marks themselves 0."""
    from metalscope.livestream import prompt_kinds

    turns = [("<s>", 0), ("[SYSTEM_PROMPT]", 0), ("Be", 1), (" brief", 1), ("[/SYSTEM_PROMPT]", 0),
             ("[AVAILABLE_TOOLS]", 0), ("[{", 1), ("}]", 1), ("[/AVAILABLE_TOOLS]", 0),
             ("[MODEL_SETTINGS]", 0), ("{}", 0), ("[/MODEL_SETTINGS]", 0),
             ("[INST]", 0), ("Hi", 2), ("[/INST]", 0), ("[THINK]", 0), ("hm", 4), ("[/THINK]", 0), ("Let", 4),
             ("[TOOL_CALLS]", 0), ("f", 3), ("[ARGS]", 0), ("{}", 3), ("[TOOL_RESULTS]", 0), ("42", 3),
             ("[/TOOL_RESULTS]", 0), ("So", 4), ("</s>", 0), ("[INST]", 0), ("More", 2), ("[/INST]", 0)]
    texts = [t for t, _ in turns]
    assert prompt_kinds(texts, list(range(len(texts))), set()) == [k for _, k in turns]


def test_mistrals_control_tokens_are_the_templates_in_a_reply():
    """A reply token is the template's by its text alone (livestream.template_text, the token event's ``kind`` top
    reads): Nano's thinking marks and control tokens as Qwen's are; its words are not."""
    from metalscope.livestream import template_text

    assert all(template_text(t) for t in ("[THINK]", "[/THINK]", "[TOOL_CALLS]", "[ARGS]", "</s>", "<think>"))
    assert not any(template_text(t) for t in ("Hi", "[", "THINK", " [THINK"))


def test_nanos_attention_entropies_are_its_keys():
    """Mistral 5 Nano has no sinks (llama.cpp's nemochonk loads no attn_sinks): its rows' weights sum to 1, so a trace
    of it is marked as holding the keys' renormalised entropies (store.old_entropy False, live.py stamps it)."""
    from metalscope import store

    assert not store.old_entropy(dict(model="NemoChonk-Nano-95B-A7B-Preview-MXFP4-llama", routing=dict(rule="nemochonk")))


def test_prompt_kinds_read_deepseeks_template():
    """DeepSeek V4.1's prompt as ds4 renders it: the headers are single tokens, <tool_result> and the DSML calls
    plain text over several; the system text's own example of a call stays system."""
    from metalscope.livestream import prompt_kinds

    turns = [("<｜begin▁of▁sentence｜>", 0), ("<｜System｜>", 0), ("Reasoning", 1), (" Effort", 1),
             ("<", 1), ("｜DSML｜", 1), (" calls>", 1), ("x", 1), ("</", 1), ("｜DSML｜", 1), (" calls>", 1),
             ("<｜User｜>", 0), ("Hi", 2), (" there", 2),
             ("<｜Assistant｜>", 0), ("<think>", 0), ("hm", 4), ("</think>", 0), ("ok", 4), ("\n\n", 4),
             ("<", 3), ("｜DSML｜", 3), (" calls", 3), (">\n", 3), ("f", 3), ("</", 3), ("｜DSML｜", 3), (" calls>", 3),
             ("<｜end▁of▁sentence｜>", 0),
             ("<｜User｜>", 0), ("<tool", 3), ("_result>", 3), ("42", 3), ("</tool_result", 3), (">", 3),
             ("\n\n", 2), ("more", 2), ("<｜Assistant｜>", 0), ("<think>", 0)]
    texts = [t for t, _ in turns]
    assert prompt_kinds(texts, list(range(len(texts))), set()) == [k for _, k in turns]


def test_wrong_model_never_reaches_hosted_server(proxied):
    """llama-server answers with the model it serves whatever a request names: another one is refused, traced or not;
    no model, or the served one by its short name, passes."""
    client, seen, _ = proxied
    for path in ("/v1/chat/completions", "/v1/completions", "/v1/messages", "/v1/responses"):
        for level in ("on", "off"):
            r = client.post(path, json={"model": "other"}, headers={"X-Scope-Trace": level})
            assert r.status_code == 409
            message = r.json()["error"]["message"]
            assert "other" in message and "q2b-llama" in message
    assert seen == []
    for body in ({"prompt": "x"}, {"model": "some-org/q2b-llama", "prompt": "x"}):
        assert client.post("/v1/completions", json=body).status_code == 200
    assert len(seen) == 2


def test_while_a_learn_job_measures_the_served_model_chat_is_refused_and_tokenizing_passes(proxied):
    """concept learn on llama (learn/window.py ServedWindow): the GPU lock held, the proxy refuses chat with the job's
    message, as ds4's does; tokenizing and metalscope's routes answer."""

    from metalscope import gpulock
    client, seen, _ = proxied
    msg = {"model": "q2b-llama", "messages": [{"role": "user", "content": "pancakes"}]}
    lock = gpulock.GpuLock(gpulock.Holder("learning fluffy", stage="presence", eta=time.time() + 600)).acquire()
    try:
        for path in ("/v1/chat/completions", "/v1/completions", "/v1/messages"):
            r = client.post(path, json=msg)
            assert r.status_code == 409, path
            assert r.json()["error"]["message"].startswith("Model 'q2b-llama' cannot answer now: learning fluffy: presence")
        assert seen == []                                                       # llama-server never saw them
        assert client.post("/v1/scope/tokenize", json={"text": "hi"}).json() == {"tokens": [2, 0, 0]}
        assert "latest" in client.get("/scope/api/jobs").json()
    finally:
        lock.release()
    assert client.post("/v1/chat/completions", json=msg).status_code == 200


def test_through_the_proxy_a_clients_scope_and_several_prompts_never_reach_llama_server(proxied):
    client, seen, _ = proxied
    evil = {"trace": "/tmp/written", "steer": "/etc/hosts"}
    for route in ("/v1/chat/completions", "/v1/completions", "/v1/messages", "/v1/responses"):
        body = {"model": "q2b-llama", "prompt": "x", "scope": evil, "backend_sampling": True,
                "extra_params": {"scope": evil, "min_p": 0.1}}
        assert client.post(route, json=body).status_code == 200
        path, sent = seen[-1]
        assert path == route and "scope" not in sent and "backend_sampling" not in sent
        assert sent["extra_params"] == {"min_p": 0.1}
    n = len(seen)
    r = client.post("/v1/completions", json={"model": "q2b-llama", "prompt": ["a", "b", "c"]})
    assert r.status_code == 400 and r.json()["error"]["message"].startswith("3 prompts in one request")
    assert len(seen) == n


def test_through_the_proxy_a_browsers_headers_and_a_malformed_edit_never_reach_llama_server(proxied):
    """llama-server runs with --cors-origins localhost: an Origin that is not its own is refused there, so the proxy
    (which checked it: a loopback page may call it) does not pass it on. An X-Scope-Edit is refused while steering
    is off (403), and one that does not parse is a 400."""
    client, seen, _ = proxied
    msg = {"model": "q2b-llama", "messages": [{"role": "user", "content": "hi"}]}
    browser = {"Origin": "http://127.0.0.1:3000", "Referer": "http://127.0.0.1:3000/", "Sec-Fetch-Site": "same-site",
               "Sec-Fetch-Mode": "cors"}
    assert client.post("/v1/chat/completions", json=msg, headers=browser).status_code == 200
    assert not client.heads[-1] & {"origin", "referer", "sec-fetch-site", "sec-fetch-mode"}
    n = len(seen)
    r = client.post("/v1/chat/completions", json=dict(msg, stream=True), headers={"X-Scope-Edit": "x@3 remove~a/1"})
    assert r.status_code == 403 and "steering is off" in r.text and len(seen) == n
    config.save_settings(steer=True)
    r = client.post("/v1/chat/completions", json=dict(msg, stream=True), headers={"X-Scope-Edit": "x:3:cat"})
    assert r.status_code == 400 and "an edit is RID@TOKEN STEER" in r.text and len(seen) == n


def llama_sse(pieces, used=3):
    """A completion stream as llama-server sends it asked for each chunk's logprobs (Host.stream_bytes): ``pieces``
    (bytes) as text with what is not UTF-8 replaced, and as the bytes they are; the finish with the usage."""
    for raw in pieces:
        text = raw.decode("utf-8", "replace")
        tok = {"id": 7, "token": text, "bytes": list(raw), "logprob": 0.0, "top_logprobs": []}
        choice = dict(text=text, index=0, logprobs=dict(content=[tok]), finish_reason=None)
        yield f"data: {json.dumps(dict(choices=[choice]))}\n\n".encode()
    yield (f'data: {{"choices":[{{"text":"","index":0,"logprobs":null,"finish_reason":"stop"}}],'
           f'"usage":{{"completion_tokens":{used}}}}}\n\n').encode()
    yield b"data: [DONE]\n\n"


def test_an_edit_on_llama_projects_the_word_out_at_the_edited_row_and_joins_a_split_character(tmp_path):
    """llama has edit_at: the shared edit path (tests/test_ds4.py's EditRig behind llama's host). The edited token's
    completion is decode-only with a version 2 steering file holding the removal's rows; the rest asks for its
    chunks' bytes (stream_bytes; greedy, with top_k 1) and, the client sending no max_tokens, none (llama-server
    stops at the context's end). A character split between the kept tokens and the rest (31 32: "é") reaches the
    client whole, though llama-server's text has it replaced. A removal at layer 0 is a 400 naming the layer."""
    from tests.test_ds4 import EditRig, save_word, stream_of

    a = lambda body: ([31], "length", "�", 200)
    b = lambda body: ([32, 22, 0], llama_sse([b"\xa9 ok", b"</think>\n\nDone"]))
    with EditRig(tmp_path, a=a, b=b, host=HOST) as rig:
        saved = rig.manager.saved
        assert rig.chat().status_code == 200
        rid = rig.rid()
        r = rig.chat(f"{rid}@1 remove~soccer/1-2", max_tokens=None)
        assert r.status_code == 200, r.text
        (_, one), (_, rest) = rig.seen[1], rig.seen[2]
        assert one["prompt"] == [1, 2, 3, 11] and one["scope"]["steer_decode_only"] is True
        magic, version, n_vec, _width, n_rem = struct.unpack_from("<8sIIII", rig.steers[0])
        assert (magic, version, n_vec, n_rem) == (b"DS4STEER", 2, 0, 2)
        assert rest["prompt"] == [1, 2, 3, 11, 31] and rest["n_probs"] == 1 and rest["post_sampling_probs"] is True
        # a thinking mark or tool call opener that is a control token (Mistral's [/THINK], [TOOL_CALLS]) is in the text
        # only when asked for by name; a mark that is a run of tokens by its control tokens (Glimmer's <|eom|>, ...)
        from metalscope.edit import TOOL_OPENERS
        assert set(rest["preserved_tokens"]) == {"<think>", "</think>", "[THINK]", "[/THINK]", "<|message|>", "<|eom|>",
                                                 "<|start|>"} | set(TOOL_OPENERS)
        assert "top_k" not in rest                                      # temperature 0.6: the client's sampling
        assert "max_tokens" not in rest
        reasoning, content, finish, usage, errors = stream_of(r)
        assert (reasoning, content, finish, errors) == ("Hmmé ok", "Done", "stop", [])
        wait_saved(rig.manager, saved + 3)
        save_word(rig.name, "rugby", [0, 1, 2], seed=2)
        n = len(rig.seen)
        r = rig.chat(f"{rid}@1 remove~rugby/0-1")
        assert r.status_code == 400 and len(rig.seen) == n
        assert r.json()["error"]["message"].startswith("llama-server cannot steer at layer 0")
        assert rig.chat(f"{rid}@1 remove~soccer/1-2", temperature=0, top_k=0).status_code == 200
        assert rig.seen[-1][1]["top_k"] == 1                            # greedy: one candidate for the bytes' sort


def test_through_the_proxy_a_steer_at_a_layer_llama_server_cannot_steer_is_refused_naming_it(proxied):
    """The control vector starts at layer 1: a plan with a vector at layer 0 is a 400 that names the layer and what
    works, before llama-server is asked; the request is not left active."""
    from metalscope import vectors
    client, seen, mgr = proxied
    config.save_settings(steer=True)
    rng = np.random.default_rng(1)
    vecs = {l: vectors.unit(rng.standard_normal(2048)) for l in (0, 3)}
    vectors.save_vector("q2b-llama", vectors.Vector("soccer", vecs, dict(source="test", hc_count=1)))
    write_norms("q2b-llama", [0, 3])
    msg = {"model": "q2b-llama", "messages": [{"role": "user", "content": "hi"}]}
    n, before = len(seen), set(mgr.requests)
    r = client.post("/v1/chat/completions", json=msg, headers={"X-Scope-Steer": "soccer@0.4"})
    assert r.status_code == 400 and len(seen) == n and set(mgr.requests) == before
    assert r.json()["error"]["message"] == (
        "llama-server cannot steer at layer 0: it adds a vector after layers 1 to 23; steer at one of those "
        "(NAME@DOSE/LAYER), or learn the concept on llama")
    r = client.post("/v1/chat/completions", json=msg, headers={"X-Scope-Steer": "soccer@0.4/3"})
    assert r.status_code == 200 and seen[-1][1]["scope"]["steer"]


@pytest.fixture
def linked_home(tmp_path, monkeypatch):
    """METALSCOPE_HOME reached through a symlink (as /var is /private/var on a Mac)."""
    real = tmp_path / "real-home"
    real.mkdir()
    (tmp_path / "link").symlink_to(real)
    monkeypatch.setenv("METALSCOPE_HOME", str(tmp_path / "link"))
    return real


def test_the_scope_paths_llama_server_is_sent_are_resolved(linked_home, proxied):
    """llama-server compares a scope's paths with its scope directory resolved: the proxy sends them resolved."""
    client, seen, mgr = proxied
    msg = {"model": "q2b-llama", "messages": [{"role": "user", "content": "pancakes"}]}
    assert client.post("/v1/chat/completions", json=msg, headers={"X-Scope-Trace": "on"}).status_code == 200
    trace = Path(seen[-1][1]["scope"]["trace"])
    assert trace.parent == linked_home.resolve() / "llama" / "scope" / "runs" == HOST.runs_dir()
    wait_saved(mgr, 1)


def test_the_proxy_tokenizes_as_a_token_prompts_server_does(proxied):
    """client.Client.tokenize and a hosted engine's chat encoding: POST /v1/scope/tokenize, made with llama-server's
    /apply-template and /tokenize."""
    client, seen, _ = proxied
    assert client.post("/v1/scope/tokenize", json={"text": "abc", "specials": True}).json() == {"tokens": [3, 1, 0]}
    got = client.post("/v1/scope/tokenize", json={"messages": [{"role": "user", "content": "hi"}], "thinking": True})
    assert got.json() == {"tokens": [len("<|im_start|>user\nhi"), 1, 1]}
    assert seen[-2] == ("/apply-template", {"messages": [{"role": "user", "content": "hi"}],
                                            "chat_template_kwargs": {"enable_thinking": True}})
    assert client.post("/v1/scope/tokenize", json={"nothing": 1}).status_code == 400


# ---------------------------------------------------------------- finish strings

@pytest.mark.parametrize("finish, partial", [
    ("cancelled", None), ("context exceeded", None),
    ("done; trace stopped: routing not read", ["llama's trace stopped: routing not read"]),
])
def test_llama_servers_finish_strings_save_the_trace_whole_unless_it_stopped_partway(tmp_path, finish, partial):
    """END_'s finish names why the reply ended (cancelled, context exceeded): the trace is what was served, whole.
    `; trace stopped: why` (ms-scope.cpp's ms_stop) saves it partial, with why."""
    config.save_settings(mode="on")
    mgr, t = TraceManager(), tracer()
    mgr.tracers[id(t)] = t
    mgr.register("rid-f", "on", dict(conversation="c", turn=1))
    data = CAPTURE.read_bytes()
    end = data.rindex(b"END_")
    m = struct.unpack_from("<I", data, end + 8)[0]
    fb = finish.encode()
    body = data[end + 8:end + 12 + 4 * m] + struct.pack("<I", len(fb)) + fb
    path = tmp_path / "r.bin"
    path.write_bytes(data[:end] + b"END_" + struct.pack("<I", len(body)) + body)
    run = Run("rid-f", t, path, manager=mgr)
    run.pump()
    assert run.reader.end.finish == finish
    run.finish(True)
    wait_saved(mgr, 1)
    assert Trace.load(read_index()[0]["path"]).meta.get("partial") == partial


def test_a_j_lens_asked_for_and_not_read_saves_the_trace_partial_saying_so(tmp_path):
    """llama-server traces a reply without a J-lens it refuses (a file not for this model; its log says why): no JLNS
    record. The trace says so; one that did not ask for it is whole."""
    config.save_settings(mode="on")
    mgr, t = TraceManager(), tracer()
    mgr.tracers[id(t)] = t
    runs = (("rid-j", ("jlens",), ["llama-server read no J-lens (its log says why)"]), ("rid-n", (), None))
    for n, (rid, asked, partial) in enumerate(runs):
        mgr.register(rid, "on", dict(conversation=rid, turn=1))
        path = tmp_path / f"{rid}.bin"
        shutil.copyfile(CAPTURE, path)
        Run(rid, t, path, manager=mgr, asked=asked).finish(True)
        wait_saved(mgr, n + 1)
        assert Trace.load(read_index()[0]["path"]).meta.get("partial") == partial, rid


def test_a_capture_stopped_before_its_first_step_saves_nothing_but_why(tmp_path, caplog):
    """A steering file llama-server cannot use (here of another width) is found as the request starts: its capture is
    the header, the prompt and, once the unsteered reply is done, the end record with the reply and why, no STEP
    (ms_scope_open). Nothing is saved (nothing was recorded); the log says why, and the request is not left active."""
    config.save_settings(mode="on")
    mgr, t = TraceManager(), tracer()
    mgr.tracers[id(t)] = t
    mgr.register("rid-w", "on", dict(conversation="c", turn=1))
    data, why = CAPTURE.read_bytes(), "the steering vectors are 1024 wide, the model 2048"
    fin = f"done; trace stopped: {why}".encode()
    end = struct.pack("<IiiI", 2, 11, IM_END, len(fin)) + fin
    path = tmp_path / "w.bin"
    path.write_bytes(data[:data.index(b"STEP")] + b"END_" + struct.pack("<I", len(end)) + end)
    run = Run("rid-w", t, path, manager=mgr)
    run.pump()
    assert run.reader.prompt and run.reader.end.sampled == [11, IM_END] and run.reader.end.stopped == why
    run.finish(True)
    mgr.release("rid-w")
    mgr.writer.shutdown(wait=True)              # a save under way would be in the index
    assert f"llama's trace stopped: {why}" in caplog.text
    assert read_index() == [] and "rid-w" not in mgr.requests


# ---------------------------------------------------------------- a MoE model's routing

def moe_capture(path: Path, k: int = 2, L: int = 3, nx: int = 4, attn: bool = False, verify: bool = False) -> Path:
    """A Qwen3.6-like capture as the patch writes one (ms_step): prompt [1..5] in chunks of 3 (no output row) and 2
    (its last row the head's), then the reply 11, 12 and the stop token. Layer l's experts at position p are
    (3p + l + j) % nx, weights 0.75, 0.25 (likeliest first); the last layer runs on the head's rows only: its other rows
    -1 / NaN. ``attn``: each head STEP's attention as llama-server records it (flag 128, NR = 1: the last head row's)
    at layer 1, row q's sources q, q - 1 at 0.6, 0.3, entropy 1, its mean row's the same at 0.5, 0.25, entropy 1.5.
    ``verify``: the reply's two rows in one STEP with two head rows (a draft model's verify)."""
    def rec(tag: bytes, body: bytes) -> bytes:
        return tag + struct.pack("<I", len(body)) + body

    def step(pos0, tokens, R, top=None):
        T, pos = len(tokens), np.arange(pos0, pos0 + len(tokens))
        ex = ((3 * pos[None, :, None] + np.arange(L)[:, None, None] + np.arange(k)) % nx).astype("<i4")
        w = np.broadcast_to(np.array([0.75, 0.25][:k], "<f4"), (L, T, k)).copy()
        ex[L - 1, :T - R], w[L - 1, :T - R] = -1, np.nan
        norms = np.full((L, T, 1), 2.0, "<f4")
        norms[L - 1] = np.nan
        body = struct.pack("<IIII", pos0, T, (5 | (128 if attn else 0)) if R else 0, R)
        body += np.asarray(tokens, "<i4").tobytes()
        body += ex.tobytes() + w.tobytes() + norms.tobytes() + norms.tobytes()
        if R:
            body += np.full((R, L), 2.0, "<f4").tobytes() + np.array([[top] + list(range(40, 49))] * R, "<i4").tobytes()
            body += np.array([[np.log(0.9)] + [-5.0] * 9] * R, "<f4").tobytes() + np.full(R, 0.3, "<f4").tobytes()
        if R and attn:
            q = pos0 + T - 1
            body += struct.pack("<IIIII2i2ff2i2ff", 1, 2, 2, 1, 1, q, q - 1, 0.6, 0.3, 1.0, q, q - 1, 0.5, 0.25, 1.5)
        return rec(b"STEP", body)
    prompt = [1, 2, 3, 4, 5]
    path.write_bytes(b"DS4SCOPE" + struct.pack("<10I", 6, 4, L, 1, 4, k, nx, 300, 10, 0)
                     + rec(b"PRMT", struct.pack("<I5i", 5, *prompt)) + step(0, prompt[:3], 0)
                     + step(3, prompt[3:], 1, 11)
                     + (step(5, [11, 12], 2, IM_END) if verify else step(5, [11], 1, 12) + step(6, [12], 1, IM_END))
                     + rec(b"END_", struct.pack("<I3iI", 3, 11, 12, IM_END, 4) + b"done"))
    return path


def test_a_moe_capture_files_routing_every_reader_takes_with_the_last_layers_prompt_rows_empty(tmp_path):
    """Qwen3.6 on llama-server: every layer's routing on the reply rows and on the prompt's rows below the last layer,
    which routes the head's rows only (-1 / NaN on the others). The trace's meta.routing is the family's rule; the live
    stream's reply tokens, the dock's saved routing, the expert tally and the expert map's corpus take it (the tally and
    the corpus per layer: a prompt row still counts at the layers it was routed at)."""
    import base64

    from metalscope import experts, layout, tally
    t = HostedTracer(HOST, "q36-llama", QwenTok(), "qwen35moe", 3, 1, 4, 2, 4)
    entry, tr, events = file_capture(t, moe_capture(tmp_path / "r.bin"), experts=True)
    P, n = 5, 7
    assert entry["experts"] and not tr.meta.get("partial") and tr.prompt_len == P and len(tr.tokens) == n
    assert tr.meta["routing"] == dict(rule="qwen3_5_moe", shared=1, k=2, exact=True, num_experts=4)
    pos = np.arange(n)
    for l in range(3):
        ids, w = tr.get("router_ids", l), tr.get("router_probs", l)
        routed = pos >= (P - 1 if l == 2 else 0)
        assert ids.shape == (n, 2) and (ids[~routed] == -1).all() and np.isnan(w[~routed]).all()
        np.testing.assert_array_equal(ids[routed, 0], (3 * pos[routed] + l) % 4)
        assert (w[routed] == np.float16([0.75, 0.25])).all()
    tokens = [e for e in events if e["type"] == "token"]
    assert [e["id"] for e in tokens] == [11, 12]
    for i, e in enumerate(tokens):                             # the forward each reply token was fed into: P + i
        assert e["expert_k"] == 2 and e["experts"] == [(3 * (P + i) + l + j) % 4 for l in range(3) for j in range(2)]
        assert e["expert_w"] == [191, 64] * 3
        assert e["expert_layers"] == [0, 1, 2]
    r = layout.reply_routing(entry["path"])
    assert (r["start"], r["n"], r["L"], r["k"], r["layers"]) == (0, 2, 3, 2, [0, 1, 2])
    got = np.frombuffer(base64.b64decode(r["ids"]), "<u2").reshape(2, 3, 2)
    assert got.tolist() == [[[(3 * (P + i) + l + j) % 4 for j in range(2)] for l in range(3)] for i in range(2)]
    acc = tally.Acc()
    assert acc.add_trace(Path(entry["path"]), entry["id"]) and acc.rows == [n, n, n - (P - 1)] and acc.N == n
    c = experts.build_corpus([tr])
    assert c.n == c.total_positions == n and (c.ids[:2] >= 0).all()
    assert (c.ids[2, :P - 1] == -1).all() and (c.ids[2, P - 1:] >= 0).all()


@pytest.mark.parametrize("verify", [False, True])
def test_llama_servers_attention_is_its_last_head_rows(tmp_path, verify):
    """llama-server records the attention of a STEP's last head row (flag 128, NR = 1): the trace keeps it there, from
    the prompt's last row on; a verify's earlier head row has none."""
    config.save_settings(mode="on")
    mgr = TraceManager()
    t = HostedTracer(HOST, "q36-llama", QwenTok(), "qwen35moe", 3, 1, 4, 2, 4)
    mgr.tracers[id(t)] = t
    mgr.register("rid-at", "on", dict(conversation="c", turn=1))
    Run("rid-at", t, moe_capture(tmp_path / "r.bin", attn=True, verify=verify), manager=mgr).finish(True)
    wait_saved(mgr, 1)
    tr = Trace.load(read_index()[0]["path"])
    rows = [4, 6] if verify else [4, 5, 6]
    assert tr.meta["attn_layers"] == [1]
    assert np.nonzero(np.isfinite(tr.get("attn_all_ent")))[0].tolist() == rows
    for q in rows:
        assert tr.get("attn_src", 1)[q].tolist() == [q, q - 1] and tr.get("attn_all_w")[q].tolist() == [0.5, 0.25]


@pytest.mark.parametrize("header_k, gguf_k, partial", [(2, 8, None), (0, 2, ["llama-server read no expert routing "
                                                                                "(its log says why)"])])
def test_the_captures_k_wins_over_the_ggufs_and_none_read_on_a_moe_model_saves_it_partial(tmp_path, header_k, gguf_k,
                                                                                          partial, caplog):
    """The server routes with the k its header says (an --override-kv can make it other than the GGUF's): the trace
    says that one, and the log the difference. A header with none on a model that routes (-b above -ub, layers routing
    different numbers: llama-server's log says why) saves the trace partial, saying so."""
    config.save_settings(mode="on")
    mgr = TraceManager()
    t = HostedTracer(HOST, "q36-llama", QwenTok(), "qwen35moe", 3, 1, 4, gguf_k, 4)
    mgr.tracers[id(t)] = t
    mgr.register("rid-k", "on", dict(conversation="c", turn=1))
    Run("rid-k", t, moe_capture(tmp_path / "r.bin", k=header_k), manager=mgr).finish(True)
    wait_saved(mgr, 1)
    tr = Trace.load(read_index()[0]["path"])
    assert tr.meta.get("partial") == partial
    if header_k:
        assert tr.meta["routing"]["k"] == header_k == t.routing.k and tr.get("router_ids", 0).shape == (7, header_k)
        assert "llama-server routes 2 experts a token, its GGUF 8: traces say 2" in caplog.text
    else:
        assert "router_ids" not in tr.kinds() and "routing" not in tr.meta


# ---------------------------------------------------------------- the launcher

@pytest.fixture
def models_dir(tmp_path, monkeypatch):
    folder = tmp_path / "gguf"
    folder.mkdir()
    monkeypatch.setenv("METALSCOPE_LLAMA_GGUF", str(folder))
    q = gguf(folder / "Qwen3.5-2B-Q4_K_M.gguf", "qwen35", qwen35__context_length=262144, qwen35__block_count=24,
             qwen35__embedding_length=2048)
    gguf(folder / "Flash.gguf", "qwen4exp", qwen4exp__context_length=262144)      # ds4's, not llama's
    return q


def test_llamas_models_are_its_servable_ggufs_and_starting_one_stops_ds4_first(models_dir, monkeypatch):
    assert [(m["name"], m["ctx"], m["family"]) for m in B.models("llama")] == [("Qwen3.5-2B-Q4_K_M-llama", 262144, "qwen35")]
    with pytest.raises(SystemExit, match="Flash.gguf is ds4's Flash Next GGUF .*which llama.cpp does not load: serve it "
                                         "with metalscope ds4, or give llama a GGUF made by llama.cpp's converter"):
        B.model("llama", str(models_dir.parent / "Flash.gguf"))
    events, started = [], []
    real_stop, real_serving = B._stop, B.serving
    monkeypatch.setattr(B, "_stop", lambda engine, log=print, timeout=90: events.append(f"stop {engine}") or True)
    monkeypatch.setattr(B, "serving", lambda engine: None)
    monkeypatch.setattr(B, "_wait", lambda *a, **k: None)
    monkeypatch.setattr(B.subprocess, "Popen", lambda cmd, **kw: started.append(cmd) or types.SimpleNamespace(pid=4242))
    with pytest.raises(SystemExit, match="--cache-ram is refused"):
        B.start("llama", "Qwen3.5-2B-Q4_K_M-llama", args=["--cache-ram", "64"], wait=False, log=lambda s: None)
    assert events == [] and started == []                                       # refused before anything stops
    from metalscope import models
    name = "Qwen3.5-2B-Q4_K_M-llama"
    models.check_shape(name, models.shape_of(40, 1, 4096))                      # its checkpoint another model's shape
    with pytest.raises(SystemExit, match="not the same model"):
        B.start("llama", name, ctx=8192, wait=False, log=lambda s: None)
    assert events == [] and started == []                                       # refused before ds4 is stopped
    (models.models_dir() / name / models.RECORD).unlink()
    B.start("llama", name, ctx=8192, wait=False, log=lambda s: None)
    assert events == ["stop llama", "stop ds4"]       # a server its killed serve left, then one model at a time
    cmd = started[0]
    assert cmd[3:6] == ["llama", "serve", str(models_dir.resolve())] and cmd[cmd.index("--") + 1:] == ["-c", "8192"]
    assert json.loads((HOST.home() / "serving.json").read_text())["name"] == "Qwen3.5-2B-Q4_K_M-llama"
    assert B.strip_ctx(["-ngl", "99", "--ctx-size=4096"], "llama") == (["-ngl", "99"], 4096)
    # Serving it already: nothing starts, and the other engines are stopped all the same (a stale record of ds4's, its
    # pid another process's by now, is removed there: a front end would ask to switch on every message)
    monkeypatch.setattr(B, "_stop", real_stop)
    monkeypatch.setattr(B, "serving", lambda engine: dict(pid=1, name=name, ctx=8192, ready=True)
                        if engine == "llama" else real_serving(engine))
    monkeypatch.setattr(B, "_pgrep", lambda *a: [])                             # no other process on the machine
    monkeypatch.setattr(B, "_command", lambda pid: "/bin/zsh -l")               # the record's pid, reused by a shell
    stale = B._host("ds4").home() / "serving.json"
    stale.parent.mkdir(parents=True, exist_ok=True)
    stale.write_text(json.dumps(dict(pid=os.getpid(), name="Q-ds4", ctx=8192, server=os.getpid())))
    said = []
    B.start("llama", name, wait=False, log=said.append)
    assert not stale.exists() and len(started) == 1 and said == [f"llama already serves {name}"]


def test_starting_ds4_or_omlx_stops_llama(monkeypatch):
    events = []
    monkeypatch.setattr(B, "_stop", lambda engine, log=print, timeout=90: events.append(engine) or True)
    B.stop_others("ds4")
    B.stop_others(None)
    assert events == ["llama", "ds4", "llama"]


def test_llama_words_start_stop_and_status_lists_it_beside_ds4(monkeypatch, capsys):
    seen = []
    monkeypatch.setattr(B, "start", lambda engine, spec=None, **kw: seen.append((engine, spec, kw)))
    monkeypatch.setattr(B, "stop", lambda engine, log=print: seen.append((f"{engine} stop",)) or False)
    monkeypatch.setattr(B, "other_servers", lambda engine: [77] if engine == "llama" else [])
    cli.main(["llama", "/m/q.gguf", "--ctx", "8192", "--", "-ngl", "99"])
    cli.main(["llama", "stop"])
    assert seen == [("llama", "/m/q.gguf", dict(name=None, ctx=8192, args=["-ngl", "99"], wait=True)), ("llama stop",)]
    assert "left alone: llama-server pid 77, not started by metalscope" in capsys.readouterr().out
    monkeypatch.setattr(B, "serving", lambda engine: dict(pid=1, name="Q-llama", ctx=8192, ready=True)
                        if engine == "llama" else None)
    monkeypatch.setattr(B, "models", lambda engine: [dict(name="Q-llama", gguf="/m/q.gguf", args=[], ctx=262144,
                                                          arch="qwen35", family="qwen35")] if engine == "llama" else [])
    monkeypatch.setattr(B, "memory_free", lambda: 50)
    cli.main(["status", "--json"])
    st = json.loads(capsys.readouterr().out)
    assert st["llama"]["serving"] == "Q-llama" and st["llama"]["url"] == "http://127.0.0.1:8011"
    assert st["llama"]["models"] == [dict(name="Q-llama", ctx=8192, gguf="/m/q.gguf", args=[], loaded=True,
                                          reasoning=True, thinking_format="qwen-chat-template", tested=True, edit=True)]
    cli.main(["status"])
    out = capsys.readouterr().out
    assert "llama serving Q-llama  http://127.0.0.1:8011" in out and "  Q-llama" in out and "8,192  serving" in out
    assert "metalscope llama MODEL" in out and "stop    metalscope llama stop\n" in out


def test_llama_serve_hands_the_options_to_the_shared_serve_with_its_build(monkeypatch, tmp_path, models_dir):
    from metalscope.hosted import proxy as hosted
    exe = build.BUILD.exe(tmp_path / "ll")
    exe.parent.mkdir(parents=True)
    exe.write_text("")
    seen = {}
    monkeypatch.setattr(hosted, "serve", lambda host, gguf, name, port, d, sport, extra: seen.update(
        host=host.name, port=port, d=d, sport=sport, extra=extra))
    cli.main(["llama", "serve", str(models_dir), "--llama-dir", str(tmp_path / "ll"), "--", "-c", "4096"])
    assert (seen["host"], seen["port"], seen["sport"], seen["extra"]) == ("llama", 8011, 8012, ["-c", "4096"])
    with pytest.raises(SystemExit, match="no llama.cpp build: `metalscope llama install`"):
        cli.main(["llama", "serve", str(models_dir)])


# ---------------------------------------------------------------- the build

@pytest.fixture
def llama_src(tmp_path, monkeypatch):
    """hosted_helpers.patched_repo with a stand-in cmake that "builds" build/bin/llama-server from server.cpp (the
    arguments it got are kept beside it)."""
    if shutil.which("git") is None:
        pytest.skip("git")
    fake = tmp_path / "cmake"
    fake.write_text('#!/bin/sh\nif [ "$1" = "--build" ]; then mkdir -p "$2/bin" && cp "$2/../server.cpp" '
                    '"$2/bin/llama-server"; else mkdir -p "$4" && echo "$@" > "$4/configured"; fi\n')
    fake.chmod(0o755)
    monkeypatch.setattr(build, "cmake", lambda: str(fake))
    return patched_repo(tmp_path, monkeypatch, build.BUILD, "server.cpp", {".gitignore": "/build*\n"})


def test_install_builds_once_and_again_only_when_the_patch_changes(llama_src, tmp_path):
    d = tmp_path / "built"
    check_builds_once(build.BUILD, *llama_src, d)
    configured = (d / "build" / "configured").read_text()
    assert "-DLLAMA_BUILD_SERVER=ON" in configured and "-DGGML_CUDA=ON" not in configured


def test_a_hand_made_checkout_is_used_as_it_is_and_doctor_says_how_it_differs(llama_src, tmp_path):
    """No stamp (METALSCOPE_LLAMA_DIR at one's own clone, as ~/code/llama.cpp): serve uses it; install refuses to
    reset it; drift compares its HEAD with the commit and the patch."""
    src, patch = llama_src
    d = tmp_path / "built"
    sh("git", "clone", "-q", str(src), str(d))
    sh(*GIT, "am", "-q", str(patch), cwd=d)
    exe = build.BUILD.exe(d)
    exe.parent.mkdir(parents=True)
    exe.write_text("x")
    assert build.BUILD.find_dir() == d and not build.BUILD.current(d) and build.BUILD.drift(d) is None
    with pytest.raises(SystemExit, match="is a llama.cpp checkout `metalscope llama install` did not make"):
        build.BUILD.install(source=str(src), log=lambda *_: None)
    (d / "server.cpp").write_text("an edit\n")
    assert build.BUILD.drift(d) == "1 file changed since its last commit"
    sh(*GIT, "commit", "-qam", "more", cwd=d)
    assert build.BUILD.drift(d).startswith("its HEAD is not ") and build.BUILD.drift(d).endswith(f" + {patch.name}")


def test_cuda_is_linux_only():
    import sys
    if sys.platform == "darwin":
        with pytest.raises(SystemExit, match="--cuda is for Linux"):
            build.configure_args(Path("/x"), cuda=True)
    else:
        assert "-DGGML_CUDA=ON" in build.configure_args(Path("/x"), cuda=True)
    assert "-DGGML_CUDA=ON" not in build.configure_args(Path("/x"), cuda=False)


def test_install_builds_again_when_cuda_changes_and_an_older_stamp_is_a_build_without(llama_src, tmp_path, monkeypatch):
    """The stamp names --cuda: CPU then CUDA builds again, the same again is nothing, CUDA then CPU builds again with
    CUDA said off (CMake's cache would keep it on). A stamp from before (no cuda) is a build without, for install and
    serve. On a Mac --cuda is refused even over a build install would keep."""
    from types import SimpleNamespace

    from metalscope.hosted.build import STAMP
    src, _ = llama_src
    configured = lambda: (d / "build" / "configured").read_text()
    log = []
    d = build.BUILD.install(source=str(src), log=log.append)
    with pytest.raises(SystemExit, match="--cuda is for Linux"):
        build.BUILD.install(source=str(src), cuda=True, log=log.append)
    monkeypatch.setattr(build, "sys", SimpleNamespace(platform="linux"))
    build.BUILD.install(source=str(src), cuda=True, log=log.append)
    assert "-DGGML_CUDA=ON" in configured() and build.BUILD.current(d, cuda=True) and build.BUILD.current(d)
    log.clear()
    build.BUILD.install(source=str(src), cuda=True, log=log.append)
    assert log == [f"llama.cpp is built with this metalscope's patch at {d}"]
    build.BUILD.install(source=str(src), log=log.append)
    assert "-DGGML_CUDA=OFF" in configured() and build.BUILD.current(d, cuda=False)
    stamp = json.loads((d / STAMP).read_text())
    (d / STAMP).write_text(json.dumps({k: v for k, v in stamp.items() if k != "cuda"}))
    log.clear()
    build.BUILD.install(source=str(src), log=log.append)
    assert log == [f"llama.cpp is built with this metalscope's patch at {d}"]
    assert build.BUILD.find_dir() == d and not build.BUILD.current(d, cuda=True)


def test_the_shipped_patch_is_llama_cpps_format_patch_with_its_licence():
    text = build.PATCH.read_text()
    assert text.startswith("From ") and "tools/server/ms-scope.cpp" in text and len(build.LLAMA_COMMIT) == 40
    assert "src/metalscope/hosted/frames.py" in text and "metalscope/ds4/frames.py" not in text
    assert (build.PATCH.parent / "LICENSE.llama.cpp").read_text().startswith("MIT License")
    assert llama_host.MAX_IDS == 256 and "MS_MAX_IDS  = 256" in text
    assert llama_host.MAX_LENS == 64 and "MS_MAX_LENS = 64" in text


def test_an_attn_subscriber_joining_mid_request_gets_the_prompt_once():
    """The prompt event goes to each attn subscriber once: to those there when it is known, and to one that joins
    while the request runs, before its next step; never to one that did not ask."""
    import asyncio
    from types import SimpleNamespace
    from metalscope.livestream import LiveHub, LiveStreamer
    hub, loop = LiveHub(), asyncio.new_event_loop()
    streamer = LiveStreamer(hub)
    tracer = SimpleNamespace(tokenizer=SimpleNamespace(decode=lambda xs: "".join(f"<{x}>" for x in xs),
                                                       all_special_ids=[]))
    rt = SimpleNamespace(request_id="r1", meta={"client": "c"}, level="on", live=None)
    streamer.on_register(rt)
    streamer.on_prompt(rt, [5, 6, 7], tracer)             # nobody listening yet
    first, plain = hub.subscribe(loop, None, attn=True), hub.subscribe(loop, None)
    streamer.on_step(rt, {}, tracer)
    streamer.on_step(rt, {}, tracer)
    late = hub.subscribe(loop, None, attn=True)
    streamer.on_step(rt, {}, tracer)
    streamer.on_step(rt, {}, tracer)
    got = {name: [e for e in drain(loop, q) if e["type"] == "prompt"]
           for name, q in (("first", first), ("plain", plain), ("late", late))}
    assert [len(got[k]) for k in ("first", "plain", "late")] == [1, 0, 1]
    assert got["late"][0]["n"] == 3 and got["late"][0]["rid"] == "r1"
    loop.close()


def test_the_patch_carries_no_commit_trailers():
    """The patch is upstream's to read, as ds4's is: no Co-Authored-By or Claude-Session lines."""
    text = build.PATCH.read_text()
    assert text.startswith("From ") and "Claude-Session" not in text and "Co-Authored-By" not in text
