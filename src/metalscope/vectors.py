"""Steering vectors: stored per checkpoint, and made.

A vector is unit-norm per layer, stored in the concept's folder for the served model's
checkpoint as ``~/.metalscope/models/<checkpoint>/concepts/<name>/vector.safetensors`` (keys
``v.<layer>``; models.py) with ``vector.json`` beside it (layers, width, natural norm,
provenance), so every served copy of a checkpoint steers with the same ones. A name is a
folder name and a steering header token (``check_name``). Made by ``concept learn``
(concepts/run.py, the diff of means) or ``from_lens`` (Jacobian-lens concept directions for
some words, the server's /api/steer/words: a concept folder with no texts). Steering with
them is steer.py's.
"""

from __future__ import annotations

import json
import math
import os
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from . import config, models

NAME_RE = models.NAME_RE        # a file name and a header token; no leading dot (temp files)
NAME_MAX = 96                   # the longest job id a name makes adds 31 (learn/state.py new_job_id); job ids are NAME_RE's


def check_name(name: str) -> str:
    """A vector name: letters, digits, _ . -, not starting with a dot, at most NAME_MAX characters. Called
    before the expensive work (building a vector) and again when saving."""
    if not NAME_RE.fullmatch(name or "") or len(name) > NAME_MAX:
        raise ValueError(f"bad vector name {name!r}: letters, digits, _ . - only, not starting with a dot, "
                         f"at most {NAME_MAX} characters")
    return name


# ---------------------------------------------------------------- on disk

@dataclass
class Vector:
    name: str
    vectors: dict[int, np.ndarray]           # layer -> [width] float32, unit norm
    meta: dict = field(default_factory=dict)  # width, hc_count, natural_norm, source, made, ...

    @property
    def layers(self) -> list[int]:
        return sorted(self.vectors)

    @property
    def width(self) -> int:
        return int(next(iter(self.vectors.values())).shape[0])

    @property
    def hc_count(self) -> int:
        return int(self.meta.get("hc_count", 1))

    def stream_norms(self, layer: int) -> np.ndarray:
        """Norm of each hyper-connection stream block of the (unit) vector."""
        return np.linalg.norm(self.vectors[layer].reshape(self.hc_count, -1), axis=-1)


NUMPY_TYPES = {"F64": "<f8", "F32": "<f4", "F16": "<f2", "I64": "<i8", "I32": "<i4", "I16": "<i2", "I8": "i1",
               "U8": "u1", "BOOL": "?"}


def safetensors_header(p) -> tuple[int, dict[str, tuple[str, list, tuple[int, int]]]]:
    """A safetensors file's header (8 bytes of its length, then JSON; no tensor read): that length and ``{key: (dtype,
    shape, (start, end))}``, the offsets into the data after it, each checked to lie within the file. ValueError when
    it is not one."""
    p = Path(p)
    size = p.stat().st_size
    with p.open("rb") as f:
        n = int.from_bytes(f.read(8), "little")
        if size < 10 or not 2 <= n <= min(size - 8, 100 << 20):
            raise ValueError("no safetensors header")
        try:
            head = json.loads(f.read(n))
        except ValueError:
            raise ValueError("its header is not JSON") from None
    if not isinstance(head, dict):
        raise ValueError("its header is not a table of tensors")
    out, body = {}, size - 8 - n
    for k, t in head.items():
        if k == "__metadata__":
            continue
        t = t if isinstance(t, dict) else {}
        off, dims = t.get("data_offsets"), t.get("shape")
        if not (isinstance(t.get("dtype"), str) and isinstance(dims, list) and all(isinstance(x, int) and x >= 0 for x in dims)
                and isinstance(off, list) and len(off) == 2 and all(isinstance(x, int) for x in off)
                and 0 <= off[0] <= off[1] <= body):
            raise ValueError(f"its tensor {k!r} is not described as safetensors describes one")
        out[k] = (t["dtype"], t["shape"], (off[0], off[1]))
    return n, out


def read_tensors(path) -> dict[str, np.ndarray]:
    """A safetensors file's tensors as numpy arrays (``safetensors_header``'s), read whole (read-only views of it);
    BF16, which numpy lacks, widened to float32 (exactly). ValueError for a file that is not one, or a type there is
    no numpy array of."""
    n, table = safetensors_header(path)
    body = memoryview(Path(path).read_bytes())[8 + n:]
    out = {}
    for k, (dtype, dims, (start, end)) in table.items():
        raw = body[start:end]
        if dtype == "BF16":
            a = (np.frombuffer(raw, "<u2").astype(np.uint32) << 16).view(np.float32)
        elif dtype in NUMPY_TYPES:
            a = np.frombuffer(raw, NUMPY_TYPES[dtype])
        else:
            raise ValueError(f"{path}: tensor {k} is {dtype}, which metalscope does not read")
        out[k] = a.reshape(dims)
    return out


def write_f32(path, tensors: dict[str, np.ndarray]) -> None:
    """Tensors as a float32 safetensors file (its header padded to 8 bytes, as the format asks)."""
    arrays = {k: np.ascontiguousarray(v, "<f4") for k, v in tensors.items()}
    head, off = {}, 0
    for k, a in arrays.items():
        head[k] = dict(dtype="F32", shape=list(a.shape), data_offsets=[off, off + a.nbytes])
        off += a.nbytes
    h = json.dumps(head, separators=(",", ":")).encode()
    h += b" " * (-len(h) % 8)
    with open(path, "wb") as f:
        f.write(len(h).to_bytes(8, "little") + h)
        for a in arrays.values():
            f.write(a.tobytes())


def save_vector(model_name: str, vec: Vector) -> Path:
    """Store a vector under its name (letters, digits, _ . - only: the name is
    a file name and arrives in the steering header). The sidecar first, then the
    tensor file, each written to a temp name and renamed: a steered request never
    loads a partial one, and a vector is never found (its tensor file) without its
    meta (a word's ``token_ids``: steer.check_words)."""
    check_name(vec.name)
    path = models.vector_path(model_name, vec.name)
    d = path.parent
    d.mkdir(parents=True, exist_ok=True)
    meta = dict(vec.meta, name=vec.name, layers=vec.layers, width=vec.width, unit=True,
                made=vec.meta.get("made") or time.strftime("%Y-%m-%dT%H:%M:%S"))
    config.atomic_write(path.with_suffix(".json"), json.dumps(meta, indent=1))
    fd, tmp = tempfile.mkstemp(dir=d, prefix=".vector.", suffix=".safetensors")
    os.close(fd)
    try:
        write_f32(tmp, {f"v.{l}": v for l, v in vec.vectors.items()})
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    return d


def find_vector(model_name: str, name: str) -> Optional[Path]:
    if not NAME_RE.fullmatch(name or ""):
        return None
    p = models.vector_path(model_name, name)
    return p if p.exists() else None


def load_vector(model_name: str, name: str) -> Vector:
    path = find_vector(model_name, name)
    if path is None:
        raise ValueError(f"no steering vector {name!r} for {model_name} at {models.vector_path(model_name, name)}")
    vecs = {}
    for k, v in read_tensors(path).items():
        if k.startswith("v."):
            # A copy: the last bit of a norm depends on the array's alignment, and the file's is any.
            vecs[int(k.split(".", 1)[1])] = unit(v.astype(np.float32))
    meta_path = path.with_suffix(".json")
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    return Vector(name, vecs, meta)


def list_vectors(model_name: str) -> list[dict]:
    out = []
    for p in models.vector_paths(model_name):
        meta = config.read_json(p.with_suffix(".json"))
        if meta is not None:
            out.append(dict(name=p.parent.name, layers=meta.get("layers"), width=meta.get("width"),
                            source=meta.get("source"), made=meta.get("made")))
    return out


def is_words(meta) -> bool:
    """Whether a vector's meta (its vector.json) is a word vector's (``from_lens``: its ``token_ids``), not a
    concept's."""
    return isinstance(meta, dict) and "token_ids" in meta


def unit(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, np.float32)
    return v / max(float(np.linalg.norm(v)), 1e-12)


def dprime(a: np.ndarray, b: np.ndarray) -> float:
    """Separation of two sets of scores: the gap of their means over their
    pooled standard deviation."""
    pooled = math.sqrt((float(a.var(ddof=1)) + float(b.var(ddof=1))) / 2) + 1e-6
    return float((a.mean() - b.mean()) / pooled)


# ---------------------------------------------------------------- making vectors

def from_lens(unembed, tokenizer, model_name: str, name: str, words: list[str], lens,
              layers: Optional[list[int]] = None, ids: Optional[list[int]] = None,
              columns: Optional[Callable[[int, int], slice]] = None) -> Vector:
    """A steering vector from Jacobian-lens concept directions: the (unit) sum
    over ``words`` of ``J_l^T (gamma * u_t)`` at each layer (jlens.concept_vectors).
    ``columns``: (layer, the direction's width) -> the part of it a steer
    writes, cut before it is made unit (a tracer's ``lens_columns``; Inkling 2:
    the running sum's, H wide at every visit, so hc_count 1; ValueError for a
    lens not as wide as the model's state); None: all of it.
    ``unembed(ids)``: the tokens' output-head rows and the final norm's gain or
    None (a tracer's ``unembed``: the MLX model's, or the GGUF's on ds4).
    Its natural norm per layer is kept in meta. ``lens``: the loaded Lens (the
    server passes its own; loading one is gigabytes). ``ids``: the words'
    tokens themselves (top's word edit: a word as shown, with or without a
    leading space), each checked against its word; else each word's token after a
    space, ValueError naming the words longer than one (meta's ``cut`` stays,
    empty: older vectors may name words cut to a first token)."""
    from . import jlens
    check_name(name)
    if ids is None:
        pairs = jlens.first_token_ids(tokenizer, words)
        long = [w for w, _ in pairs if len(tokenizer.encode(" " + w, add_special_tokens=False)) > 1]
        if long:
            raise ValueError(f"{', '.join(long)}: more than one token; a word vector takes one-token words")
    else:
        pairs = [(w.strip(), i) for w, i in zip(words, ids, strict=True)]
        wrong = [f"{i} is not {w!r}" for w, i in pairs if not w or tokenizer.decode([i]).strip() != w]
        if wrong:
            raise ValueError(f"token {', '.join(wrong)}")
    if not pairs:
        raise ValueError("no words")
    ids = [i for _, i in pairs]
    rows, gamma = unembed(ids)
    layers = layers or lens.layers
    vecs, natural = {}, {}
    for l in layers:
        if l not in lens.jacobians:
            raise ValueError(f"the lens has no layer {l}")
        v = np.array(jlens.concept_vectors(lens, l, rows, gamma)).sum(0)   # [width]
        if columns is not None:
            v = v[columns(l, v.shape[0])]
        natural[l] = float(np.linalg.norm(v))
        vecs[l] = unit(v)
    J = lens.jacobians[layers[0]]                                          # [d_model, W]: W / d_model streams
    hc = 1 if columns is not None else int(J.shape[1]) // int(J.shape[0])
    lens_dir = jlens.find_for(model_name)
    meta = dict(source=f"J-lens concept direction for {', '.join(w for w, _ in pairs)}",
                words=[w for w, _ in pairs], token_ids=ids, cut=[], hc_count=hc,
                natural_norm=natural, lens=str(lens_dir.name) if lens_dir else None)
    return Vector(name, vecs, meta)

