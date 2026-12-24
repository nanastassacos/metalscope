"""Helpers several test files share: tiny MLX models, a stand-in tokenizer, a fake GPU
child, a fake profile, synthetic expert traces, the steering tests' vectors and middleware runs, and the learn tests'
hosted-engine job (ds4_setup, ds4_child), supplied corpus and open-descriptor check."""

import asyncio
import json
import sys
from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from mlx_lm.models import llama, qwen3_moe
from mlx_lm.models.base import create_attention_mask, scaled_dot_product_attention

from fastapi import FastAPI
from fastapi.testclient import TestClient

from metalscope import concepts as C, gpulock, hooks, middleware, models, vectors, web
from metalscope.learn import gpu, job as J, plan as P, writer as W
from metalscope.omlx import admin as omlx_admin, backend as omlx_backend
from metalscope.store import Trace


D = 64


E, K = 32, 4


VOCAB: dict[str, int] = {}   # shared across traces so equal texts get equal token ids


TOKENS = mx.array([[1, 5, 9, 2, 7]])


def is_hooked(module: nn.Module) -> bool:
    return bool(module.__dict__.get(hooks._HOOKS_ATTR))


def tiny_moe():
    args = qwen3_moe.ModelArgs(
        model_type="qwen3_moe", hidden_size=64, num_hidden_layers=2,
        intermediate_size=128, num_attention_heads=4, num_key_value_heads=2,
        num_experts=8, num_experts_per_tok=2, decoder_sparse_step=1,
        mlp_only_layers=[], moe_intermediate_size=32, rms_norm_eps=1e-5,
        vocab_size=100, head_dim=16, rope_theta=10000.0,
        tie_word_embeddings=False, max_position_embeddings=512, norm_topk_prob=True,
    )
    mx.random.seed(0)
    model = qwen3_moe.Model(args)
    mx.eval(model.parameters())
    return model


def tiny_llama(layers=3):
    args = llama.ModelArgs(
        model_type="llama", hidden_size=64, num_hidden_layers=layers,
        intermediate_size=128, num_attention_heads=4, num_key_value_heads=2,
        rms_norm_eps=1e-5, vocab_size=100, tie_word_embeddings=False,
    )
    mx.random.seed(0)
    model = llama.Model(args)
    mx.eval(model.parameters())
    return model


class ProjectedAttention(llama.Attention):
    """mlx-lm's llama attention computing its queries as mlx-vlm's Qwen3.5 attention does, in
    ``_prepare_projected_qkv`` (which returns them with the keys after the cache's update): what the attention capture
    reads (adapters.generic.install_attention)."""

    num_attention_heads = property(lambda self: self.n_heads)       # mlx-vlm's name for it

    def __call__(self, x, mask=None, cache=None):
        return self.attend(x, mask, cache)

    def attend(self, x, mask=None, cache=None):
        """The call's output, computed without calling the module (a verifier's ``_attention``: Qwen35Verifier)."""
        B, L, _ = x.shape
        q, k, v, _, mask = self._prepare_projected_qkv(self.q_proj(x), self.k_proj(x), self.v_proj(x), cache, None,
                                                       None, mask)
        out = scaled_dot_product_attention(q, k, v, cache=cache, scale=self.scale, mask=mask)  # a quantized one too
        return self.o_proj(out.transpose(0, 2, 1, 3).reshape(B, L, -1))

    def _prepare_projected_qkv(self, q, k, v, cache, position_ids, position_embeddings, mask):
        B, L, _ = q.shape
        q, k, v = (a.reshape(B, L, n, -1).transpose(0, 2, 1, 3)
                   for a, n in ((q, self.n_heads), (k, self.n_kv_heads), (v, self.n_kv_heads)))
        off = cache.offset if cache is not None else 0
        q, k = self.rope(q, offset=off), self.rope(k, offset=off)
        if cache is not None:
            k, v = cache.update_and_fetch(k, v)
        return q, k, v, None, mask


def projected_llama(layers=3, heads=8, kv_heads=2, hidden=64, vocab=100):
    """tiny_llama with ProjectedAttention (8 query heads on 2 KV heads), in bfloat16 as served models are: attention
    the capture records. Fewer heads make them wider (2 on 1: 32, as a quantized cache's groups need)."""
    args = llama.ModelArgs(
        model_type="llama", hidden_size=hidden, num_hidden_layers=layers,
        intermediate_size=2 * hidden, num_attention_heads=heads, num_key_value_heads=kv_heads,
        rms_norm_eps=1e-5, vocab_size=vocab, tie_word_embeddings=False,
    )
    mx.random.seed(0)
    model = llama.Model(args)
    mx.eval(model.parameters())
    model.set_dtype(mx.bfloat16)
    for layer in model.model.layers:
        layer.self_attn.__class__ = ProjectedAttention
    return model


def hc_write(streams, branch, gate):
    """A pending write applied, as oMLX's qwen4_exp does (adapters.qwen4_exp.apply_write)."""
    return streams + (branch[..., None, :] * gate[..., None]).reshape(*streams.shape)


class Qwen4ExpFakeLayer(nn.Module):
    """A llama block as a Flash Next layer: it reads its streams' mean and writes its change into each stream by a gate
    of that stream's own, left pending for the next layer as (streams, branch, gate) when ``defer_write``."""

    def __init__(self, block, gate):
        super().__init__()
        self.block, self.gate = block, gate

    def __call__(self, x, inputs=None, mask=None, cache=None, write=None, defer_write=False):
        if write is not None:
            x = hc_write(x, *write)
        B, T, _ = x.shape
        hc = self.gate.shape[0]
        h = x.reshape(B, T, hc, -1).mean(axis=2)
        out = (x, self.block(h, mask, cache) - h, mx.broadcast_to(self.gate, (B, T, hc)))
        return out if defer_write else hc_write(*out)


class Qwen4ExpFakeMixer(nn.Module):
    def __init__(self, norm, hc):
        super().__init__()
        self.norm, self.hc = norm, hc

    def __call__(self, x):
        return self.norm(x.reshape(*x.shape[:-1], self.hc, -1).mean(axis=-2))


class Qwen4ExpFakeModel(nn.Module):
    """Flash Next's shape around a tiny llama (the qwen4_exp adapter takes it): ``hc`` streams, the embedding tiled into
    them, each layer's write deferred into the next (``defer``, oMLX's fused writes) or applied at once."""

    def __init__(self, base, hc, defer):
        super().__init__()
        self.args = SimpleNamespace(hc_count=hc, hidden_size=base.args.hidden_size)
        self.embed_tokens = base.embed_tokens
        self.layers = [Qwen4ExpFakeLayer(b, mx.random.uniform(0.5, 1.5, (hc,), key=mx.random.key(i)))
                       for i, b in enumerate(base.layers)]
        self.hyper_connection_mixer = Qwen4ExpFakeMixer(base.norm, hc)
        self.defer = defer

    def __call__(self, inputs, cache=None):
        h = mx.tile(self.embed_tokens(inputs), (1, 1, self.args.hc_count))
        cache = cache or [None] * len(self.layers)
        mask, write = create_attention_mask(h, cache[0]), None
        for layer, c in zip(self.layers, cache):
            h = layer(h, inputs, mask=mask, cache=c, write=write, defer_write=self.defer)
            if self.defer:
                h, write = h[0], h[1:]
        return self.hyper_connection_mixer(h if write is None else hc_write(h, *write))


class FlashNextLike(nn.Module):
    def __init__(self, layers=3, hc=4, defer=True):
        super().__init__()
        base = tiny_llama(layers)
        self.model = Qwen4ExpFakeModel(base.model, hc, defer)
        self.lm_head = base.lm_head
        mx.eval(self.parameters())

    @property
    def layers(self):       # make_prompt_cache's count
        return self.model.layers

    def __call__(self, inputs, cache=None):
        return self.lm_head(self.model(inputs, cache))


def flash_next_writes(model, ids, sizes=False):
    """A ``FlashNextLike`` model's layers run by hand over ``ids`` (no cache): each layer's output streams less the
    streams it read (pending writes applied), a norm per stream, [L, B, T, hc] (CaptureSession's resid_write_norm);
    ``sizes``: with each layer's output streams' norms beside them, the same shape (hc_stream_norm)."""
    inner = model.model
    hc = inner.args.hc_count
    h, write, out, size = mx.tile(inner.embed_tokens(ids), (1, 1, hc)), None, [], []
    mask = "causal" if ids.shape[1] > 1 else None
    per_stream = lambda x: np.linalg.norm(np.array(x, np.float32).reshape(*x.shape[:-1], hc, -1), axis=-1)
    for layer in inner.layers:
        before = h if write is None else hc_write(h, *write)
        r = layer(h, mask=mask, write=write, defer_write=True)
        h, write = r[0], r[1:]
        out.append(per_stream(hc_write(*r) - before))
        size.append(per_stream(hc_write(*r)))
    return (np.stack(out), np.stack(size)) if sizes else np.stack(out)


def fake_child(monkeypatch, lines, seen, rc=0, interrupt=False):
    """subprocess.Popen for a job's GPU child (``python -m CHILD``): checks the command is this Python on a module with
    arguments every child accepts (gpu.child_parser), records it, who holds the lock when it starts and the descriptors
    it is passed, then prints ``lines`` and exits with ``rc`` (or, ``interrupt``, the job is cancelled while it runs)."""
    real = J.subprocess.Popen

    class Child:
        pid = 987654321

        def __new__(cls, cmd, **kw):           # only the GPU child is faked (subprocess.run uses Popen too)
            return super().__new__(cls) if cmd[1:2] == ["-m"] else real(cmd, **kw)

        def __init__(self, cmd, **kw):
            assert cmd[0] == sys.executable, cmd
            try:
                gpu.child_parser(cmd[2]).parse_known_args(cmd[3:])
            except SystemExit:
                raise AssertionError(f"a GPU child would refuse its arguments: {cmd}") from None
            seen.update(cmd=cmd, holder=gpulock.held(), pass_fds=kw.get("pass_fds"))
            self.done = False

            def out():
                yield from lines
                if interrupt:
                    raise KeyboardInterrupt("stopped")
                self.done = True
            self.stdout = out()

        def wait(self, timeout=None):
            self.done = True
            return rc

        def poll(self):
            return rc if self.done else None
    monkeypatch.setattr(J.subprocess, "Popen", Child)


class Tok:
    def decode(self, ids):
        return "".join(f"<{i}>" for i in ids)


class SizedTok(Tok):
    """Tok with a vocabulary size (the tiny models'): models.save_vocab writes its table as it attaches."""
    all_special_ids: list = []

    def __len__(self):
        return 100


def fake_profile(home, model="tiny", name="toy", layers=(0, 1, 2), peak=1):
    rng = np.random.default_rng(0)
    vec = vectors.Vector(name, {l: vectors.unit(rng.standard_normal(D)) for l in layers}, dict(hc_count=1))
    vectors.save_vector(model, vec)
    stats = {}
    for l in layers:
        stats[str(l)] = dict(heldout=4.0 if l == peak else 2.0, dprime=5.0, perm_p95=0.5, p_value=0.005, permutations=200,
                             streams=[], fold_repeats=5)
    prof = dict(concept=name, title="Toy", description="d", model=model, stats=stats,
                adjacent_cosine={}, n_pos=3, n_neg=3, position="mean",
                writer=dict(first=0, jump=1, rule="p < 0.01"),
                reader=dict(layer=1, base_p=0.3, base_chosen=0.25, best=dict(strength=0.5, concept=0.8, control=0.1, effect=0.7, concept_mass_ratio=0.97,
                                                                         control_mass_ratio=1.0, chosen=0.6, control_chosen=0.3)),
                generation=dict(layer=1, strength=0.5, instruction="why", max_tokens=4, shifts=[0], task_items=[], items=[],
                                ladder_instruction="why, at length", ladder_tokens=160, reader_strength=0.5, below_edge=True,
                                summary={k: dict(n=0, target=0.5, lettered=1.0, concept_words=0.2, stopped=1.0, distinct=0.9)
                                         for k in ("base", "concept", "control")},
                                ladder=[generation_rung(0.0), generation_rung(0.5), generation_rung(2.0, text="", n=0)]))
    d = models.concept_dir(model, name)
    d.mkdir(parents=True, exist_ok=True)
    (d / "profile.json").write_text(json.dumps(prof))
    return vec, prof


def generation_rung(strength, text="A) fine, and said to the end.", n=12):
    """One stored ladder reply, as ``generation`` records it."""
    return dict(item=0, strength=strength, target_letter="A", letter="A" if text else None, hits=[], text=text, n_tokens=n, stopped=True,
                distinct=1.0 if n else 0.0, distinct_window=1.0 if n else 0.0, early_stop=False, short=n < C.SHORT_TOKENS)


def random_ids(rng, L, T, k=K, n=E):
    return np.stack([np.stack([rng.choice(n, k, replace=False) for _ in range(T)]) for _ in range(L)])


def make_trace(texts, ids, prompt_len=None, probs=None, title="t"):
    """Trace with router records ids [L, T, k] and one token id per distinct text."""
    for t in texts:
        VOCAB.setdefault(t, len(VOCAB))
    arrays = {}
    for l in range(ids.shape[0]):
        arrays[f"router_ids/{l}"] = ids[l].astype(np.int32)
        arrays[f"router_probs/{l}"] = (np.full(ids[l].shape, 0.1, np.float32) if probs is None else probs[l])
    return Trace(arrays, [VOCAB[t] for t in texts], list(texts),
                 len(texts) // 2 if prompt_len is None else prompt_len, dict(num_experts=E, title=title))


def run_middleware(scope_headers, body, app_response=200, resolve_model=None):
    from metalscope.middleware import TraceContextMiddleware, REQUEST_CTX
    seen = {}

    async def app(scope, receive, send):
        seen["ctx"] = REQUEST_CTX.get()
        msg = await receive()
        seen["body"] = msg["body"]
        await send({"type": "http.response.start", "status": app_response, "headers": [(b"content-type", b"text/plain")]})
        await send({"type": "http.response.body", "body": b"ok"})

    sent = []

    async def send(m):
        sent.append(m)

    messages = iter([{"type": "http.request", "body": body, "more_body": False}])

    async def receive():
        return next(messages)

    scope = dict(type="http", method="POST", path="/v1/chat/completions",
                 headers=[(k.encode(), v.encode()) for k, v in scope_headers.items()])
    middleware = TraceContextMiddleware(app, resolve_model=resolve_model)
    asyncio.new_event_loop().run_until_complete(middleware(scope, receive, send))
    return seen, sent


def manual_logits(model, tokens, add=None):
    """Hook-free reference forward; ``add``: {layer: [D] vector} added after that layer."""
    h = model.model.embed_tokens(tokens)
    for i, layer in enumerate(model.model.layers):
        h = layer(h, mask="causal", cache=None)
        if add and i in add:
            h = h + mx.array(add[i]).astype(h.dtype)[None, None]
    return model.lm_head(model.model.norm(h))


def manual_residuals(model, ids, layers):
    """Hook-free residuals after each of ``layers``: {layer: [T, D] float32} for one row."""
    h, out = model.model.embed_tokens(mx.array([ids])), {}
    for i, layer in enumerate(model.model.layers):
        h = layer(h, mask="causal", cache=None)
        if i in layers:
            out[i] = np.array(h[0].astype(mx.float32))
    return out


def learn_job(name, description, model_path, model_name, engine="mlx", corpus=None, writer=None, **kw):
    """A LearnJob as `concept learn` makes one, from its plan (P.learn_plan); a plan that refuses is ValueError."""
    plan = P.learn_plan(name, model_name, description, corpus, writer, engine)
    if plan["taken"]:
        raise ValueError(plan["taken"])
    return J.LearnJob(plan, model_path, model_name, **kw)


def rand_vec(name, layers, width=D, seed=1):
    rng = np.random.default_rng(seed)
    return vectors.Vector(name, {l: vectors.unit(rng.standard_normal(width)) for l in layers},
                        dict(source="test", hc_count=1, natural_norm={l: 3.0 for l in layers}))


def scope_client(backend=None) -> TestClient:
    """The /scope routes on a fresh app, as oMLX mounts them (``backend``: another web.Backend), the local-only check
    off."""
    app = FastAPI()
    web.mount(app, backend or omlx_backend.BACKEND)
    app.dependency_overrides[middleware.local_only] = lambda: None
    return TestClient(app)


PROXY = "http://127.0.0.1:8009"


def ds4_setup(monkeypatch, proxy_name="m", route="/scope/api/ds4"):
    """A learn job's surroundings on ds4 (or the hosted engine whose info ``route`` it is): the proxy answers
    ``route`` as serving ``proxy_name`` (a list: one per ask, the last from then on); the corpus writer, the result
    and the calibration are faked; oMLX's admin must never be asked. Returns what went where."""
    from metalscope import client
    from metalscope.learn import calibrate as K, job as J
    asked, names = [], list(proxy_name) if isinstance(proxy_name, list) else [proxy_name]

    def get(self, path, timeout=60):
        if path != route:                     # another engine's info route: not this proxy's (404)
            raise client.ServerError(f"404 {path}", 404)
        asked.append((self.url, path))
        return dict(name=names.pop(0) if len(names) > 1 else names[0], gguf="/m.gguf", upstream="http://127.0.0.1:8010")
    monkeypatch.setattr(client.Client, "get", get)

    def write(wr, name, desc, on_stage=None):
        asked.append((wr.server.url, "writer", wr.model))
        return dict(concept=dict(kind="style", contrast="plain", learned=dict(writer=wr.model, request=desc, date="2026-10-28")),
                    pos=["p"], neg=["n"], task=dict(items=[1, 2]),
                    writing=dict(writer=wr.model, date="2026-10-28", request=desc, prompts=["spec?", "pairs?", "items?"]),
                    log=dict(requests=3, seconds=1))
    monkeypatch.setattr(W, "write", write)

    monkeypatch.setattr(J.LearnJob, "measured", lambda self: dict(steerable=True, reason=None))

    def calibrate(name, model, server=None, log=None, on_progress=None):
        asked.append((server.url, "calibrate"))
        return dict(version=4, default_dose=0.4, good=15, turns=18, reason="15/18 good @0.4")
    monkeypatch.setattr(K, "calibrate", calibrate)
    monkeypatch.setattr(omlx_admin, "Admin", lambda *a, **k: pytest.fail("a ds4 learn job asked oMLX"))
    killed = []
    monkeypatch.setattr(J.os, "killpg", lambda pid, sig: killed.append((pid, sig)))
    return asked, killed


def ds4_child(monkeypatch, lines, rc=0, interrupt=False):
    """subprocess.Popen for the GPU child: records its command and who holds the lock, prints ``lines``, exits with
    ``rc`` (or the job is cancelled while it runs)."""
    from metalscope.learn import job as J
    real, seen = J.subprocess.Popen, {}

    class Child:
        pid = 987654321

        def __new__(cls, cmd, **kw):           # only the GPU child is faked (subprocess.run uses Popen too)
            return super().__new__(cls) if cmd[1:3] == ["-m", J.LearnJob.CHILD] else real(cmd, **kw)

        def __init__(self, cmd, **kw):
            seen.update(cmd=cmd, holder=gpulock.held(), pass_fds=kw.get("pass_fds"), env=kw.get("env"))
            self.done = False

            def out():
                yield from lines
                if interrupt:
                    raise KeyboardInterrupt("stopped")
                self.done = True
            self.stdout = out()

        def wait(self, timeout=None):
            self.done = True
            return rc

        def poll(self):
            return rc if self.done else None
    monkeypatch.setattr(J.subprocess, "Popen", Child)
    return seen


def child_event(**kw) -> str:
    return "@@" + json.dumps(kw) + "\n"


CHILD_LINES = [child_event(stage="connecting"), child_event(stage="presence"),
               child_event(step="presence", summary="held-out d′ 4.00 at L8"),
               child_event(stage="measuring the items"), child_event(stage="selection sweep", n=0, total=10),
               child_event(stage="selection sweep", n=10, total=10), child_event(stage="fluency ladder", n=0, total=4),
               child_event(step="fluency ladder", summary="replies break from dose 1.6 · test dose 0.4"),
               child_event(stage="test sweep", n=0, total=4), "a log line\n",
               child_event(stage="done", profile="/p/profile.json")]


def supplied_corpus(d, pairs=10, learned=None, pos_edit=None):
    """A supplied corpus in DIR ``d``: ``pairs`` pairs, 10 items, ``learned`` in concept.json; ``pos_edit(lines)``."""
    d.mkdir(parents=True, exist_ok=True)
    pos = [f"He bit the crisp apple {i} and heard the sharp snap ring out in the quiet kitchen today." for i in range(pairs)]
    neg = [f"He bit the ripe apple {i} and felt the soft flesh give way in the quiet kitchen today." for i in range(pairs)]
    if pos_edit:
        pos_edit(pos)
    concept = dict(title="Crisp", kind="content", contrast="soft textures", description="Crisp textures. Contrast: soft.",
                   words=["crisp"], **({"learned": learned} if learned else {}))
    (d / "concept.json").write_text(json.dumps(concept))
    (d / "pos.txt").write_text("\n".join(pos) + "\n")
    (d / "neg.txt").write_text("\n".join(neg) + "\n")
    items = [dict(prompt=f"Which snack {i}?", options=["chips", "pudding"], target="chips") for i in range(10)]
    (d / "task.json").write_text(json.dumps(dict(items=items)))
    return d


def fds_on(path) -> list[int]:
    """This process's open descriptors on ``path``'s file."""
    import os
    want = os.stat(path)
    out = []
    for name in os.listdir("/dev/fd"):
        try:
            if os.path.samestat(os.fstat(int(name)), want):
                out.append(int(name))
        except OSError:
            pass
    return out
