"""A model's vocabulary from its GGUF, enough to turn ids into text; the GGUF's metadata and rows of a tensor.

metalscope needs each recorded id's text (the sampled tokens, every top-k and
lens alternative) and which ids are special. The GGUFs metalscope's hosts serve (Qwen3.8 Flash Next,
DeepSeek V4/V4.1) carry a GPT-2 style byte-level BPE vocabulary, so decoding
is mapping each token's characters back to bytes. The table is read once from
the GGUF header and cached in the host's home (~/.metalscope/ds4/).
"""

from __future__ import annotations

import functools
import hashlib
import json
import os
import re
import struct
from pathlib import Path
from typing import TYPE_CHECKING, Iterable

from .. import config

if TYPE_CHECKING:
    import numpy as np

CONTROL, USER_DEFINED = 3, 4      # tokenizer.ggml.token_type values that decode as their own text
_SCALAR = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}


def _byte_decoder() -> dict[str, int]:
    """GPT-2's bytes_to_unicode, inverted: printable bytes map to themselves,
    the rest to code points from 256 up."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs, n = bs[:], 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def read_gguf_meta(path: Path, arrays: tuple[str, ...] = (), tensors: bool = False):
    """A GGUF header's metadata: every scalar and string, and the arrays named
    in ``arrays`` (others are skipped). ``tensors``: also the tensor table,
    ``{name: (dims, ggml type, absolute offset)}``, returned as (meta, table)."""
    with open(path, "rb") as f:
        if f.read(4) != b"GGUF":
            raise ValueError(f"{path} is not a GGUF file")
        _version, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))

        def string() -> str:
            (n,) = struct.unpack("<Q", f.read(8))
            return f.read(n).decode("utf-8", "replace")

        def value(t: int, keep: bool):
            if t == 8:
                return string()
            if t == 9:
                et, n = struct.unpack("<IQ", f.read(12))
                if et == 8:
                    if keep:
                        return [string() for _ in range(n)]
                    for _ in range(n):                  # skipped unread: a vocabulary is ~150k strings
                        f.seek(struct.unpack("<Q", f.read(8))[0], 1)
                    return None
                fmt = _SCALAR[et]
                if not keep:
                    f.seek(struct.calcsize(fmt) * n, 1)
                    return None
                return list(struct.unpack(f"<{n}{fmt[1]}", f.read(struct.calcsize(fmt) * n)))
            fmt = _SCALAR[t]
            return struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]

        meta = {}
        for _ in range(n_kv):
            key = string()
            (t,) = struct.unpack("<I", f.read(4))
            v = value(t, key in arrays)
            if v is not None:
                meta[key] = v
        if not tensors:
            return meta
        table = {}
        for _ in range(n_tensors):
            name = string()
            (nd,) = struct.unpack("<I", f.read(4))
            dims = struct.unpack(f"<{nd}Q", f.read(8 * nd))
            typ, off = struct.unpack("<IQ", f.read(12))
            table[name] = (dims, typ, off)
        align = int(meta.get("general.alignment", 32))
        start = -(-f.tell() // align) * align
        return meta, {k: (d, t, start + o) for k, (d, t, o) in table.items()}


def gguf_splits(path: Path) -> list[Path]:
    """A split GGUF's files by llama.cpp's names (NAME-00001-of-0000N.gguf, the first one given: llama.cpp loads a
    split model from it), in order; [path] for one file."""
    m = re.fullmatch(r"(.*)-00001-of-(\d{5})\.gguf", Path(path).name)
    if not m:
        return [Path(path)]
    return [Path(path).with_name(f"{m[1]}-{i:05d}-of-{m[2]}.gguf") for i in range(1, int(m[2]) + 1)]


@functools.lru_cache(maxsize=4)
def _gguf_tensors(path: str, stamp: tuple) -> tuple[dict, dict]:
    meta, table = read_gguf_meta(Path(path), ("prism.hadamard.weight_names",), tensors=True)
    out = {k: (*v, Path(path)) for k, v in table.items()}
    for other in gguf_splits(Path(path))[1:]:
        out.update({k: (*v, other) for k, v in read_gguf_meta(other, tensors=True)[1].items()})
    return meta, out


def gguf_tensors(path: Path) -> tuple[dict, dict]:
    """read_gguf_meta(path, tensors=True) (with the Hadamard-folded weights' names), its tensor table extended to
    ``{name: (dims, ggml type, absolute offset, file)}`` over every split of a split GGUF; cached by the files' identity
    (path, size, mtime): the header holds the vocabulary, slow to skip. A split not on disk is refused."""
    first = Path(path).resolve()
    files = gguf_splits(first)
    missing = [f.name for f in files if not f.exists()]
    if missing:
        raise ValueError(f"{first.name} is split; {', '.join(missing)} is not on disk")
    return _gguf_tensors(str(first), tuple((os.stat(f).st_size, os.stat(f).st_mtime_ns) for f in files))


GGML_F32, GGML_F16, GGML_Q8_0, GGML_Q6_K, GGML_IQ4_NL, GGML_BF16 = 0, 1, 8, 14, 20, 30
IQ4_NL_VALUES = (-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113)   # ggml-common.h kvalues_iq4nl
# ggml's type names (ggml.h), for saying which a head is when its rows cannot be read here
GGML_TYPES = {0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1", 8: "Q8_0", 9: "Q8_1", 10: "Q2_K",
              11: "Q3_K", 12: "Q4_K", 13: "Q5_K", 14: "Q6_K", 15: "Q8_K", 16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS",
              19: "IQ1_S", 20: "IQ4_NL", 21: "IQ3_S", 22: "IQ2_S", 23: "IQ4_XS", 29: "IQ1_M", 30: "BF16",
              34: "TQ1_0", 35: "TQ2_0", 39: "MXFP4", 40: "NVFP4", 41: "Q1_0", 42: "Q2_0", 43: "F8_E4M3"}


def _q6_k(raw: bytes) -> "np.ndarray":
    """Q6_K blocks of 256 (ggml-common.h block_q6_K: 128 bytes of low nibbles, 64 of high bit pairs, 16 int8 scales, an
    f16 d) as ggml's dequantize_row_q6_K computes them: d * scale * q in float32, q the 6 bits less 32."""
    import numpy as np
    b = np.frombuffer(raw, np.uint8).reshape(-1, 210)
    ql, qh = b[:, :128].reshape(-1, 2, 64), b[:, 128:192].reshape(-1, 2, 1, 32)       # two halves of 128 values
    lo = np.concatenate([ql & 0xF, ql >> 4], axis=2)                                  # [blocks, 2, 128]
    hi = ((qh >> np.array([0, 2, 4, 6], np.uint8)[:, None]) & 3).reshape(-1, 2, 128)
    q = ((lo | (hi << 4)).astype(np.int8) - np.int8(32)).astype(np.float32).reshape(-1, 2, 8, 16)
    d = b[:, 208:210].copy().view(np.float16).astype(np.float32)                      # [blocks, 1]
    ds = d[:, :, None] * b[:, 192:208].copy().view(np.int8).astype(np.float32).reshape(-1, 2, 8)
    return (ds[..., None] * q).reshape(-1)


def _iq4_nl(raw: bytes) -> "np.ndarray":
    """IQ4_NL blocks of 32 (block_iq4_nl: an f16 d, 16 bytes of nibbles, the low ones the first 16 values) as ggml's
    dequantize_row_iq4_nl computes them: d * kvalues_iq4nl[nibble] in float32."""
    import numpy as np
    b = np.frombuffer(raw, np.uint8).reshape(-1, 18)
    d = b[:, :2].copy().view(np.float16).astype(np.float32)                           # [blocks, 1]
    q = np.concatenate([b[:, 2:] & 0xF, b[:, 2:] >> 4], axis=1)                        # [blocks, 32]
    return (d * np.array(IQ4_NL_VALUES, np.float32)[q]).reshape(-1)


def gguf_rows(path: Path, tensor: str, rows: list[int]) -> "np.ndarray":
    """Rows of a 2-D GGUF tensor (``[n_rows][row width]``, ggml's dims (width, n_rows)), dequantised to float32:
    the output head's rows of a few tokens without loading the model. F32, F16, BF16, Q8_0, Q6_K and IQ4_NL; any other
    type is refused by name. A split GGUF's tensor is read from the split that holds it."""
    import numpy as np
    _meta, table = gguf_tensors(path)
    if tensor not in table:
        raise ValueError(f"{Path(path).name} has no tensor {tensor!r}")
    dims, typ, off, path = table[tensor]
    width, n_rows = int(dims[0]), int(np.prod(dims[1:], dtype=np.int64))
    if typ in (GGML_Q8_0, GGML_IQ4_NL) and width % 32:
        raise ValueError(f"{tensor}: {GGML_TYPES[typ]} rows {width} wide, not whole blocks of 32")
    if typ == GGML_Q8_0:
        per = width // 32 * 34                        # blocks of 32: an f16 scale, then 32 int8
    elif typ == GGML_Q6_K:
        if width % 256:
            raise ValueError(f"{tensor}: Q6_K rows {width} wide, not whole blocks of 256")
        per = width // 256 * 210
    elif typ == GGML_IQ4_NL:
        per = width // 32 * 18                        # blocks of 32: an f16 scale, then 16 bytes of nibbles
    elif typ in (GGML_F16, GGML_BF16):
        per = 2 * width
    elif typ == GGML_F32:
        per = 4 * width
    else:
        raise ValueError(f"{tensor} is {GGML_TYPES.get(typ, f'ggml type {typ}')}: metalscope reads F32, F16, BF16, "
                         f"Q8_0, Q6_K and IQ4_NL rows")
    bad = [int(r) for r in rows if not 0 <= int(r) < n_rows]
    if bad:
        raise ValueError(f"{tensor} has {n_rows} rows: no row {bad[0]}")
    out = np.empty((len(rows), width), np.float32)
    with open(path, "rb") as f:
        for n, r in enumerate(rows):
            f.seek(off + int(r) * per)
            raw = f.read(per)
            if typ == GGML_Q8_0:
                b = np.frombuffer(raw, np.uint8).reshape(-1, 34)
                d = b[:, :2].copy().view(np.float16).astype(np.float32)          # [blocks, 1]
                q = b[:, 2:].copy().view(np.int8).astype(np.float32)             # [blocks, 32]
                out[n] = (q * d).reshape(-1)
            elif typ == GGML_Q6_K:
                out[n] = _q6_k(raw)
            elif typ == GGML_IQ4_NL:
                out[n] = _iq4_nl(raw)
            elif typ == GGML_F16:
                out[n] = np.frombuffer(raw, np.float16).astype(np.float32)
            elif typ == GGML_BF16:
                out[n] = (np.frombuffer(raw, np.uint16).astype(np.uint32) << 16).view(np.float32)
            else:
                out[n] = np.frombuffer(raw, np.float32)
    return out


def read_gguf_vocab(path: Path) -> tuple[list[str], list[int], str, list[str]]:
    """tokenizer.ggml.tokens, .token_type, .model and .merges from a GGUF's header."""
    meta = read_gguf_meta(path, ("tokenizer.ggml.tokens", "tokenizer.ggml.token_type", "tokenizer.ggml.merges"))
    tokens = meta.get("tokenizer.ggml.tokens")
    if tokens is None:
        raise ValueError(f"{path} has no tokenizer.ggml.tokens")
    return (tokens, meta.get("tokenizer.ggml.token_type") or [1] * len(tokens), meta.get("tokenizer.ggml.model", "gpt2"),
            meta.get("tokenizer.ggml.merges") or [])


class GgufTokenizer:
    """What metalscope asks of a tokenizer: ``decode(ids)``, ``all_special_ids``
    and, with the GGUF's merges, ``encode(text)`` (a word's first token, for
    a word vector: byte-level BPE with the merges, no special tokens)."""

    def __init__(self, tokens: list[str], types: list[int], merges: list[str] | None = None):
        self._tokens, self._merges, self._bpe = tokens, merges, None
        dec = _byte_decoder()
        self._bytes: list[bytes] = []
        for tok, typ in zip(tokens, types):
            # Special and added tokens are stored as their text; the rest as byte-level characters.
            byte_level = typ not in (CONTROL, USER_DEFINED) and all(c in dec for c in tok)
            self._bytes.append(bytes(dec[c] for c in tok) if byte_level else tok.encode("utf-8"))
        self.all_special_ids = [i for i, typ in enumerate(types) if typ == CONTROL]

    def __len__(self) -> int:
        return len(self._bytes)

    def decode(self, ids: Iterable[int]) -> str:
        return self.decode_bytes(ids).decode("utf-8", "replace")

    def decode_bytes(self, ids: Iterable[int]) -> bytes:
        """The tokens' bytes: a character can be split between two tokens (edit.py joins replies so)."""
        n = len(self._bytes)
        return b"".join(self._bytes[i] for i in (int(x) for x in ids) if 0 <= i < n)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        if not self._merges:
            raise ValueError("this GGUF tokenizer has no merges: it decodes only")
        if self._bpe is None:
            from tokenizers import Tokenizer, decoders, models, pre_tokenizers
            vocab = {t: i for i, t in enumerate(self._tokens)}
            bpe = Tokenizer(models.BPE(vocab, [tuple(m.split(" ", 1)) for m in self._merges], fuse_unk=False))
            bpe.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True)
            bpe.decoder = decoders.ByteLevel()
            self._bpe = bpe
        return list(self._bpe.encode(text, add_special_tokens=False).ids)


def tokenizer_for(gguf: Path, cache_dir: Path) -> GgufTokenizer:
    """The GGUF's tokenizer, cached in ``cache_dir`` by file identity (path, size, mtime)."""
    gguf = Path(gguf).resolve()
    st = gguf.stat()
    key = hashlib.sha1(f"{gguf}:{st.st_size}:{int(st.st_mtime)}".encode()).hexdigest()[:16]
    cache = Path(cache_dir) / f"vocab-{key}.json"
    try:
        data = json.loads(cache.read_text())
        return GgufTokenizer(data["tokens"], data["types"], data["merges"])
    except (OSError, ValueError, KeyError):
        pass
    tokens, types, model, merges = read_gguf_vocab(gguf)
    if model != "gpt2":
        raise ValueError(f"{gguf.name}: tokenizer model {model!r}; metalscope decodes byte-level BPE (gpt2)")
    config.atomic_write(cache, json.dumps(dict(gguf=str(gguf), tokens=tokens, types=types, merges=merges)))
    return GgufTokenizer(tokens, types, merges)
