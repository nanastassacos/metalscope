"""A profile's presence, and writing a profile: ``profile`` and ``write_profile``.

``profile`` measures the direction and its statistics at every layer (stats) on an engine (engines/) and saves the
vector; ``concept learn``'s GPU stage (learn/gpu.py) adds the items, sweeps, ladder and test to it.
``write_profile`` saves ``profile.json``.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from .. import config, models
from ..engines import samples
from ..vectors import Vector, check_name, save_vector, unit
from .corpus import Concept
from .measure import fluency_rungs
from .stats import adjacent_cosine, carrier_band, contrast_stats, reader_best, writer_layer


def profile(engine, concept: Concept, log_fn: Callable[[str], None] = print) -> dict:
    """The concept's presence as a JSON-ready dict: the diff-of-means direction at every layer,
    saved as the concept's vector (with the engine's ``block`` where a push spans one), with its
    statistics, the writer and the carrier band. The vector and profile are the checkpoint's
    (``engine.checkpoint``); ``measured_on`` names the engine and the served model the measurements ran on."""
    check_name(concept.name)                    # the vector is saved under it; refuse before the GPU work
    model_name = engine.checkpoint
    layers = engine.residual_layers()           # every layer, but llama.cpp's last (its output is not read)
    position, chat = "mean", False              # each text's mean residual, the text alone (no chat turn)
    t0 = time.perf_counter()
    out = dict(concept=concept.name, model=model_name, measured_on=dict(engine=engine.kind, served=engine.served),
               title=concept.meta.get("title", concept.name),
               description=concept.meta.get("description", ""), inspiration=concept.meta.get("inspiration", ""),
               n_pos=len(concept.pos), n_neg=len(concept.neg), position=position)

    log_fn(f"[{concept.name}] residuals of {len(concept.pos)} + {len(concept.neg)} texts at {len(layers)} layers ({position} position)")
    P = samples(engine, concept.pos, layers, position, chat)
    N = samples(engine, concept.neg, layers, position, chat)
    hc = engine.shape.hc
    vecs, natural, stats = {}, {}, {}
    for l in layers:
        st = contrast_stats(P[l], N[l], hc_count=hc)
        stats[l] = st
        d = P[l].mean(0) - N[l].mean(0)
        natural[l], vecs[l] = float(np.linalg.norm(d)), unit(d)
    block = engine.block                        # a push spans its block (steer.push_layers; Inkling 2)
    vec = Vector(concept.name, vecs, dict(
        source=f"concept {concept.name}: diff-of-means, {len(concept.pos)} vs {len(concept.neg)} texts, "
               f"{position} position",
        n_pos=len(concept.pos), n_neg=len(concept.neg), position=position, chat=chat, hc_count=hc, natural_norm=natural,
        dprime={l: stats[l]["dprime"] for l in layers}, **({"block": block} if block else {})))
    save_vector(model_name, vec)
    cos = adjacent_cosine(vec)
    out["stats"] = {l: stats[l] for l in layers}
    out["adjacent_cosine"] = cos
    out["writer"] = writer_layer(stats)
    out["carrier"] = carrier_band(cos, start=out["writer"]["first"])
    log_fn(f"[{concept.name}] writer: first significant layer ({out['writer']['rule']}) {out['writer']['first']}, "
           f"largest jump at {out['writer']['jump']}; carrier band {out['carrier']}")
    out["seconds"] = time.perf_counter() - t0
    return jsonable(out)   # string keys throughout, as read back from profile.json


def attach_generation(prof: dict, gen: dict) -> dict:
    """Store a fresh ``generation`` run in ``prof`` (in place), with ``reader_strength``, the reader's dose, and
    ``below_edge``, whether the run's own is under the fluency edge of its ladder; True when nothing broke. Both are
    for ``generation_dose_why``; 0.1.x's ``concept pull`` refuses a profile without them."""
    gen = dict(gen)
    gen["reader_strength"] = reader_best(prof)[1].get("strength")
    edge = (fluency_rungs(gen) or {}).get("edge")
    gen["below_edge"] = bool(edge is None or float(gen["strength"]) < edge - 1e-9)
    prof["generation"] = jsonable(gen)
    return prof


def sweep_json(sw: dict, per_prompt: bool = False) -> dict:
    """A ``sweep`` for profile.json: the baseline means, the concept and control curves [layers, strengths] (means over
    the prompts; ``chosen`` is the target choice rate) and, with ``per_prompt``, every prompt's numbers for the
    per-item view: [layers, strengths, prompts]."""
    out = dict(layers=sw["layers"], strengths=sw["strengths"], n_prompts=sw["n_prompts"], seeds=sw["seeds"],
               determinism=float(sw["determinism"]), seconds=float(sw["seconds"]),
               **{f"base_{m}": float(sw[f"base_{m}"].mean()) for m in ("logodds", "mass", "p", "chosen")},
               **{f"{k}_{m}": np.nanmean(sw[f"{k}_{m}"], axis=-1).tolist() for m in ("logodds", "mass", "chosen")
                  for k in ("concept", "control")})
    if per_prompt:
        out["prompts"] = dict(items=sw["items"], shifts=sw["shifts"], **{k: sw[k].tolist() for k in (
            "base_logodds", "base_p", "concept_logodds", "concept_p", "control_logodds", "control_p", "concept_mass",
            "base_chosen", "concept_chosen", "control_chosen")})
    return out


def jsonable(o):
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, float) and not math.isfinite(o):
        return None
    return o


def write_profile(prof: dict, out_dir: Optional[Path] = None) -> Path:
    d = out_dir or models.concept_dir(prof["model"], prof["concept"])
    d.mkdir(parents=True, exist_ok=True)
    prof = jsonable(prof)
    config.atomic_write(d / "profile.json", json.dumps(prof, indent=1, ensure_ascii=False))
    return d
