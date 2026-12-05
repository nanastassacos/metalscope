"""Sharing concepts: ``concept pack`` writes a package of a checkpoint's concepts, ``concept pull`` places one under
the checkpoint of the model the user serves; ``jlens pull`` places a shared J-lens the same way (``pull_lens``).

A package works like a LoRA adapter: it declares the base model it was made on (the packer types its Hugging Face
id, nothing is read from weight files) and the user names the served model to use it with. Only the shape is checked
(models.SHAPE_KEYS), the manifest's and each vector file's own tensors: a vector of another shape cannot steer, so a
mismatch refuses; anything else is the user's to try. One package is one Hugging Face repo, for one base model. Each
concept's texts are kept apart from what was learned from them on the packer's checkpoint (on disk both are in one
folder, models.concept_dir), with each served copy's calibration kept as a reference only::

    manifest.json        {format, base_model, license, checkpoint, shape, made_with, made, made_on: [{served, engine}],
                          concepts: [{name, steer_layer}]}
    README.md            the model card: YAML front matter (base_model, adapter, license, tags), then per concept what
                         it is, who wrote its texts, how it did on the packer's copy; setup; licences
    LICENSE              the file the packer gave (--license-file), else a short note naming the licence
    <concept>/           concept.json, pos.txt, neg.txt, task.json, writing.json (the texts its vector was learned from)
        <checkpoint>/    vector.safetensors, vector.json, profile.json and the other files learn wrote there
            reference/<served>/   calibration.json, replies.jsonl, grades.json: how it did on the packer's copy

Pack takes the concepts that ship with metalscope (data/concepts/) learned on the checkpoint; the packer's own need
``names`` (or ``all_``). The texts it packs are the checkpoint's own (concepts.texts_dir); a concept with none there
goes without. Pull copies the texts, vector and profile into the concept's folder on the user's checkpoint
(the profile's ``model`` rewritten to it, the packer's checkpoint kept in ``measured_on``, where it came from in
``source``); references stay in the download. A calibration belongs to the
served copy that ran it, so the user calibrates their own (``concept calibrate``): no default dose comes with a
package. Uploading is the user's (``hf upload``).

A shared lens needs no pack: it is a lens folder's two files (``LENS_FILES``, jlens) at the root of a repo or folder,
named by the repo's or folder's name; pull checks its tensors against the served model's shape and places it in the
checkpoint's lenses/ (``pull_lens``).
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import time
from pathlib import Path
from typing import Optional

from . import config, models, store
from .concepts.corpus import TEXTS
from .vectors import safetensors_header

FORMAT = 1
REFERENCE = "reference"
REFERENCE_FILES = ("calibration.json", "replies.jsonl", "grades.json")
SUFFIXES = (".safetensors", ".json", ".jsonl", ".txt")   # what a package's checkpoint folder may hold
DTYPES = {"F32": 4, "F16": 2, "BF16": 2}            # the vector's tensor types load_vector reads (cast to float32)
HF_REPO = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.\-]*/[A-Za-z0-9][A-Za-z0-9_.\-]*$")
REVISION = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.\-/]*$")   # a branch, tag or commit of a repo
LICENSE_ID = re.compile(r"^[a-z0-9][a-z0-9.\-]*$")  # a Hugging Face licence id: apache-2.0, mit, other...
CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]")   # C0 but tab and newline, DEL, C1: what drives a terminal
TAGS = ("steering-vectors", "activation-steering", "representation-engineering", "apple-silicon", "metalscope")
ENGINE_TAGS = {"mlx": "mlx", "ds4": "gguf"}         # what the served copies' weights were
# What a pull downloads (huggingface_hub's * spans folders): a package's files, or a lens's two at the repo's root. A
# model repo named by mistake downloads no weights, and pull then finds no manifest or lens.
PACKAGE_FILES = ["manifest.json", *(f"*/{f}" for f in TEXTS), *(f"*/*/*{s}" for s in SUFFIXES)]
LENS_FILES = ["lens.safetensors", "lens.json"]


def install(extra: str = "") -> str:
    """The install line, in one place."""
    pkg = f"metalscope[{extra}]" if extra else "metalscope"
    return f'`uv tool install "{pkg}"`'


def _name(s, what: str) -> str:
    if not isinstance(s, str) or not models.NAME_RE.fullmatch(s):
        raise ValueError(f"the package names a bad {what} {s!r}")
    return s


def _version() -> str:
    from importlib.metadata import PackageNotFoundError, version
    try:
        return version("metalscope")
    except PackageNotFoundError:
        return "unknown"


def _inside(p: Path, roots: tuple[Path, ...]) -> bool:
    """Not a link, or a link to somewhere inside one of ``roots`` (resolved: the fetched folder, and for a Hugging
    Face cache snapshot the blobs its files link to, ``_roots``); a link elsewhere would copy one of the user's files
    into the model's folder."""
    return not p.is_symlink() or any(p.resolve().is_relative_to(r) for r in roots)


def _files(d: Path, roots: tuple[Path, ...] = ()) -> list[Path]:
    """The files directly in ``d`` (no folders or dotfiles: temp files start with a dot), a link only into ``roots``."""
    return sorted(p for p in d.iterdir() if p.is_file() and models.NAME_RE.fullmatch(p.name) and _inside(p, roots)) if d.is_dir() else []


def shipped() -> set[str]:
    """The concepts that ship with metalscope (data/concepts/)."""
    from .concepts.corpus import DATA_DIR
    return {p.name for p in DATA_DIR.iterdir() if (p / "concept.json").is_file()} if DATA_DIR.is_dir() else set()


# ---------------------------------------------------------------- pack

def pack(model: str, out_dir, base_model: str, names: Optional[list[str]] = None, *, license: str = "",
         license_name: str = "", license_file=None, all_: bool = False) -> dict:
    """Write a package of ``model``'s checkpoint into ``out_dir``: the shipped concepts (``shipped``) with a vector
    and a profile there, ``names``, or with ``all_`` every one. ``base_model`` is the base model's Hugging Face id,
    ``license`` the package's (a Hugging Face licence id; ``other`` needs ``license_name`` and ``license_file``),
    copied in as LICENSE from ``license_file`` or written as a note naming it. ``out_dir`` is new, empty or an earlier
    package (whose concept folders, README and LICENSE are replaced). The manifest written, with ``left_out``: the
    concepts with a vector and profile not packed, and ``no_texts``: the ones packed without texts (none on the
    checkpoint). ValueError naming what is missing."""
    from .concepts import calibration_of, texts_dir
    from .concepts.stats import reader_best
    ckpt = models.checkpoint_of(model)
    rec = models.record(ckpt)
    base_model, license, license_name = (base_model or "").strip(), (license or "").strip(), (license_name or "").strip()
    if not HF_REPO.fullmatch(base_model):
        raise ValueError("--base-model is the base model's Hugging Face id, as its publisher names it "
                         f"(e.g. Qwen/Qwen3.6-35B-A3B){f', not {base_model!r}' if base_model else ''}")
    if not LICENSE_ID.fullmatch(license):
        raise ValueError("--license is the package's licence, as a Hugging Face licence id (usually the base model's: "
                         f"apache-2.0, mit, or other with --license-name and --license-file){f', not {license!r}' if license else ''}")
    lic = Path(license_file).expanduser() if license_file else None
    if lic is not None and not lic.is_file():
        raise ValueError(f"--license-file {lic} is not a file")
    if license == "other" and (not LICENSE_ID.fullmatch(license_name) or lic is None):
        raise ValueError("--license other needs --license-name (e.g. qwen-community-1.0) and --license-file (its text)")
    if names and all_:
        raise ValueError("name the concepts or pass --all, not both")
    if not rec["shape"]:
        raise ValueError(f"{ckpt}'s shape is not recorded yet: serve it once first (an engine records it when it opens)")
    have = sorted(p.parent.name for p in models.profile_paths(ckpt)
                  if models.vector_path(ckpt, p.parent.name).exists())
    if names:
        missing = [n for n in names if n not in have]
        if missing:
            raise ValueError(f"no vector and profile on {ckpt} for {', '.join(missing)} (packable: {', '.join(have) or 'none'})")
    ships = shipped()
    names = list(dict.fromkeys(names)) if names else have if all_ else [n for n in have if n in ships]
    left_out = [n for n in have if n not in names]
    if not names:
        raise ValueError(f"no concept of {ckpt} has a vector and a profile ({models.model_dir(ckpt) / 'concepts'})" if not have
                         else f"none of {ckpt}'s concepts ships with metalscope: name the ones to pack, or --all "
                              f"(packable: {', '.join(have)})")
    out = Path(out_dir).expanduser()
    old = config.read_json(out / "manifest.json")
    if out.exists() and any(out.iterdir()) and not isinstance(old, dict):
        raise ValueError(f"{out} is not empty and holds no package (manifest.json): pack into a new or empty folder")
    for c in (old or {}).get("concepts") or []:
        if isinstance(c, dict) and isinstance(c.get("name"), str) and models.NAME_RE.fullmatch(c["name"]):
            shutil.rmtree(out / c["name"], ignore_errors=True)
    out.mkdir(parents=True, exist_ok=True)
    made_on, entries, readme, no_texts = [], [], [], []
    for name in names:
        dest = out / name
        texts = texts_dir(ckpt, name)                # the texts its vector was learned from
        if texts is None:
            no_texts.append(name)
        dest.mkdir(parents=True, exist_ok=True)
        for f in TEXTS if texts is not None else ():
            if (texts / f).is_file():
                shutil.copyfile(texts / f, dest / f)
        meta = config.read_json(dest / "concept.json")
        if isinstance(meta, dict) and isinstance(meta.get("learned"), dict) and "corpus" in meta["learned"]:
            meta["learned"].pop("corpus")              # where the packer's texts were, on the packer's disk
            config.atomic_write(dest / "concept.json", json.dumps(meta, indent=1, ensure_ascii=False))
        src, to = models.concept_dir(ckpt, name), dest / ckpt
        to.mkdir(parents=True, exist_ok=True)
        for f in _files(src):
            if f.suffix in SUFFIXES and f.name not in TEXTS:      # the texts beside it are packed once, above
                shutil.copyfile(f, to / f.name)
        prof = config.read_json(models.profile_path(ckpt, name), {})
        on = prof.get("measured_on") or {}
        if on.get("served"):
            made_on.append(dict(served=on["served"], engine=on.get("engine")))
        refs = []
        for served in models.calibrated_copies(ckpt, name):
            cal = calibration_of(served, name)
            if cal is None:                          # out of date: made on another profile
                continue
            ref = to / REFERENCE / served
            ref.mkdir(parents=True, exist_ok=True)
            for f in REFERENCE_FILES:
                p = models.calibration_dir(served, name) / f
                if p.is_file():
                    shutil.copyfile(p, ref / f)
            refs.append((served, cal))
            if not any(m["served"] == served for m in made_on):
                made_on.append(dict(served=served, engine=None))
        layer = reader_best(prof)[0].get("layer")
        entries.append(dict(name=name, steer_layer=layer))
        readme += _readme_concept(name, prof, texts, layer, refs)
    made_on = list({m["served"]: m for m in made_on}.values())
    manifest = dict(format=FORMAT, base_model=base_model, license=license, checkpoint=ckpt, shape=rec["shape"],
                    made_with=_version(), made=time.strftime("%Y-%m-%dT%H:%M:%S"), made_on=made_on, concepts=entries)
    if license_name:
        manifest["license_name"] = license_name
    config.atomic_write(out / "manifest.json", json.dumps(manifest, indent=1) + "\n")
    config.atomic_write(out / "README.md", _front_matter(manifest) + _readme(manifest, readme))
    if lic is not None:
        shutil.copyfile(lic, out / "LICENSE")
    else:
        config.atomic_write(out / "LICENSE", _license_note(manifest))
    return dict(manifest, left_out=left_out, no_texts=no_texts)


def _front_matter(m: dict) -> str:
    """The model card's YAML metadata (Hugging Face reads it): the base model, as an adapter of it, the licence,
    the library, tags. Strings quoted as JSON (valid YAML)."""
    q = json.dumps
    engines = sorted({ENGINE_TAGS[x["engine"]] for x in m["made_on"] if x.get("engine") in ENGINE_TAGS})
    lines = ["---", f"base_model: {q(m['base_model'])}", "base_model_relation: adapter", f"license: {q(m['license'])}"]
    if m.get("license_name"):
        lines += [f"license_name: {q(m['license_name'])}", "license_link: LICENSE"]
    lines += ["library_name: metalscope", "tags:", *(f"- {t}" for t in (*TAGS, *engines)), "---", ""]
    return "\n".join(lines) + "\n"


def _license_note(m: dict) -> str:
    """LICENSE when the packer gave no file: which licence, and where its text and the base model's are. No legal
    text of its own."""
    lic = m.get("license_name") or m["license"]
    return "\n".join([
        f"metalscope concepts for {m['base_model']}", "",
        f"Licence: {lic}.",
        "This file names the licence; it does not hold its text.",
        f"The vectors were learned on {m['base_model']}, so its licence applies to them too: "
        f"https://huggingface.co/{m['base_model']}", ""])


def _readme_concept(name: str, prof: dict, texts: Optional[Path], layer, refs: list) -> list[str]:
    """The concept's lines in the README; ``refs``: (served, its calibration). A calibration is how it did on the
    packer's copy: a reference, never a default dose."""
    from .concepts import texts_line
    lines = [f"### {name}", "", f"{prof.get('title') or name}: {prof.get('description') or '(no description)'}", ""]
    lines.append("- " + (texts_line(texts) if texts is not None else "texts: none on the packer's model"))
    lines.append(f"- steers at layer {layer}" if layer is not None else "- no steer layer: its sweep found no dose that moved the choice")
    if not refs:
        lines.append("- on the packer's copies: not calibrated in conversation")
    for served, cal in refs:
        lines.append(f"- on the packer's copy {served}: {cal.get('good')} of {cal.get('turns', 18)} replies good at dose "
                     f"{cal['default_dose']:g}, its best (a good one: style, coherence and usefulness 2 of 3); graded by "
                     f"{(cal.get('grader') or {}).get('model') or served}")
    return lines + [""]


def _readme(m: dict, concepts: list[str]) -> str:
    first = next((c["name"] for c in m["concepts"] if c.get("steer_layer") is not None), "NAME")
    copies = ", ".join(x["served"] + (f" ({x['engine']})" if x.get("engine") else "") for x in m["made_on"])
    return "\n".join([
        f"# metalscope concepts for {m['base_model']}", "",
        f"Steering vectors for metalscope, learned on {m['checkpoint']} ({models.shape_text(m['shape'])}) with "
        f"metalscope {m['made_with']}" + (f", measured on {copies}." if copies else "."),
        "Each concept's texts (the contrast pairs and the task) come with it, so you can learn it again on another model.",
        "The calibrations under `<concept>/<checkpoint>/reference/` show how each did on the packer's copy.",
        "They are references, not defaults: calibrate your own with `metalscope concept calibrate`.", "",
        "## Concepts", "", *concepts,
        "## Setup", "",
        f"1. Install metalscope with the share extra: {install('share')}.",
        "2. An engine with metalscope: oMLX with the hook (`metalscope omlx install`), or ds4 built with metalscope's "
        "patch (`metalscope ds4 install`).",
        f"3. A copy of {m['base_model']} served by it, at the shape above. Serve it once so metalscope records its shape.",
        "4. Optional: Pi with the metalscope extension (`metalscope pi install`) and the provider for that server.",
        "5. `metalscope on`, then one real chat with the served model (it measures what a dose means on your copy).",
        "6. `metalscope concept pull THIS_REPO[@REVISION] SERVED` (or the downloaded folder), where SERVED is your "
        "served model's name.",
        f"7. `metalscope concept calibrate {first} SERVED` finds your copy's dose; `/steer {first}` "
        "in Pi then uses it.",
        f"8. To try a dose by hand first: `/steer {first} DOSE`.", "",
        "## Licences", "",
        f"This package: {m.get('license_name') or m['license']} (LICENSE).",
        f"The vectors are derived from {m['base_model']}: its licence applies to them too.", ""])


# ---------------------------------------------------------------- pull

def _download(repo: str, revision: Optional[str], allow: list[str] = PACKAGE_FILES) -> Path:
    """A repo's snapshot folder at ``revision`` (None: its default branch), downloaded with huggingface_hub: only the
    files ``allow`` matches (``PACKAGE_FILES``, ``LENS_FILES``)."""
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        raise ValueError(f"pulling {repo} from Hugging Face needs huggingface_hub: {install('share')} "
                         "(or download it yourself and pull the folder)") from None
    return Path(snapshot_download(repo_id=repo, revision=revision, allow_patterns=allow))


def fetch(source: str, allow: list[str] = PACKAGE_FILES) -> tuple[Path, dict]:
    """A package's folder (or a lens's: ``allow``, what ``_download`` fetches) and where it came from: a local folder
    (``{folder}``), or a Hugging Face repo ``owner/name[@revision]`` downloaded at that revision (``{repo, revision,
    commit}``: revision as asked, None for the default branch; commit the snapshot's, its folder name in the download
    cache)."""
    d = Path(source).expanduser()
    if d.is_dir():
        return d.resolve(), dict(folder=str(d.resolve()))
    repo, at, revision = source.partition("@")
    if not HF_REPO.fullmatch(repo) or (at and (not REVISION.fullmatch(revision) or ".." in revision)):
        raise ValueError(f"{source} is neither a folder nor a Hugging Face repo (owner/name, or owner/name@revision)")
    d = _download(repo, revision or None, allow)
    return d, dict(repo=repo, revision=revision or None, commit=d.name)


def _roots(d: Path) -> tuple[Path, ...]:
    """Where links in the fetched folder ``d`` may lead (``_inside``): into ``d``, and for a Hugging Face cache snapshot
    (pulled from the hub, or given as a folder) into its repo's ../../blobs (blobs/ itself no link elsewhere) and the
    cache's own blobs/ beside the repos (huggingface_hub 1.x keeps large files there, the repo's blob a link to it),
    nothing else of the repo's cache folder."""
    repo = d.resolve().parent.parent
    blobs, shared = repo / "blobs", repo.parent / "blobs"
    if d.parent.name != "snapshots" or not blobs.is_dir() or blobs.resolve() != blobs:
        return (d.resolve(),)
    return (d.resolve(), blobs, *([shared] if shared.is_dir() and shared.resolve() == shared else []))


def read_manifest(d: Path) -> dict:
    m = config.read_json(d / "manifest.json")
    if not isinstance(m, dict):
        raise ValueError(f"{d} holds no package (manifest.json)")
    if m.get("format") != FORMAT:
        raise ValueError(f"{d}'s package is format {m.get('format')}; this metalscope reads format {FORMAT} (update it)")
    shape = m.get("shape")
    if not isinstance(shape, dict) or any(not isinstance(shape.get(k), int) for k in models.SHAPE_KEYS):
        raise ValueError(f"{d}'s manifest has no shape")
    _name(m.get("checkpoint"), "checkpoint")
    concepts = m.get("concepts")
    if not isinstance(concepts, list) or not concepts:
        raise ValueError(f"{d}'s manifest lists no concepts")
    for c in concepts:
        _name((c or {}).get("name") if isinstance(c, dict) else None, "concept")
    return m


def _controls(v) -> bool:
    """Whether a JSON value (or a text) holds a control character (``CONTROL``) in any string, keys included."""
    if isinstance(v, str):
        return bool(CONTROL.search(v))
    if isinstance(v, dict):
        return any(_controls(k) or _controls(x) for k, x in v.items())
    return isinstance(v, list) and any(_controls(x) for x in v)


def _check_package(d: Path, roots: tuple[Path, ...]) -> None:
    """Before anything of the package is read: every link in it stays inside it (``_inside``), and what pull prints
    as it is holds no control character (one could drive the terminal): file names, the manifest's strings, each
    concept's concept.json strings and texts (the profile's title and description: ``_check_profile``). Vocabulary
    tokens and model replies elsewhere (a profile's lens words, a ladder's broken replies) may hold any. ValueError
    naming the file."""
    for p in sorted(d.rglob("*")):
        rel = str(p.relative_to(d))
        if CONTROL.search(rel):
            raise ValueError(f"a file name in the package holds a control character: {rel!r}")
        if not _inside(p, roots):
            raise ValueError(f"the package's {rel} links outside it: copy the file into the package instead")
    for p in sorted({d / "manifest.json", *d.glob("*/concept.json"), *d.glob("*/*.txt")}):
        if not p.is_file():
            continue
        rel, text = str(p.relative_to(d)), p.read_text(errors="replace")   # universal newlines: CRLF is a newline
        try:
            value = text if p.suffix == ".txt" else json.loads(text)
        except ValueError:
            raise ValueError(f"the package's {rel} is not JSON") from None
        if _controls(value):
            raise ValueError(f"the package's {rel} holds a control character")


def _check_profile(p: Path, name: str, where: str) -> None:
    """The package's profile as the server lists it (``concepts.summarize``, what /scope/api/concepts runs on every
    profile of a checkpoint), title and description as text, and what ``concept show`` prints of it
    (``concepts.summary_lines``, its measured-on copy included) free of control characters: ValueError when it
    cannot be read so."""
    from .concepts import summarize, summary_lines
    prof = config.read_json(p)
    try:
        if not isinstance(prof, dict):
            raise ValueError("not a JSON object")
        if any(not isinstance(prof.get(k) or "", str) for k in ("title", "description")):
            raise ValueError("its title and description are text")
        if _controls([prof.get("title") or "", prof.get("description") or ""]):
            raise ValueError("its title or description holds a control character")
        summarize(dict(prof, concept=name, model=""))          # pull sets both
        if _controls(summary_lines(dict(prof, concept=name, model=""))):
            raise ValueError("what concept show prints of it holds a control character")
    except Exception as exc:
        raise ValueError(f"the package's {where} cannot be read ({str(exc) or type(exc).__name__})") from None


def tensors(p: Path) -> dict[str, tuple[str, list, int]]:
    """The tensors a safetensors file declares, ``{key: (dtype, shape, bytes)}``, from its header alone (no tensor
    loaded; vectors.safetensors_header). ValueError when it is not one."""
    return {k: (dtype, dims, end - start) for k, (dtype, dims, (start, end)) in safetensors_header(p)[1].items()}


def _check_layers(p: Path, where: str, key: str, what: str, shape: dict, whose: str, fits, need: str) -> dict:
    """A per-layer file's real tensors against a shape (models.SHAPE_KEYS, ``whose`` it is): safetensors (the one
    format read), keys ``<key>.<layer>`` with a layer the model has, each ``fits`` (its dims; ``need`` says what fits)
    in a float type that fills its bytes. ``tensors``'s table; ValueError (models.ShapeMismatch for the shape) naming
    what is wrong, ``what`` the file's kind (a vector, a lens)."""
    try:
        have = tensors(p)
    except (OSError, ValueError) as exc:
        raise ValueError(f"{where} is not a safetensors file ({exc}): metalscope reads safetensors only") from None
    if not have:
        raise ValueError(f"{where} holds no tensors")
    for k, (dtype, dims, nbytes) in sorted(have.items()):
        m = re.fullmatch(rf"{key}\.(0|[1-9][0-9]*)", k)      # ASCII, no leading zero: one key a layer
        if not m:
            raise ValueError(f"{where} holds a tensor {k!r}: {what} holds one per layer, {key}.<layer>")
        if int(m[1]) >= int(shape["n_layers"]):
            raise models.ShapeMismatch(f"{where} has {what} for layer {m[1]}; {whose} "
                                       f"({models.shape_text(shape)}) has {shape['n_layers']} layers")
        if not fits(dims):
            raise models.ShapeMismatch(f"{where}'s {k} is {' x '.join(map(str, dims)) or 'a scalar'}; {whose} "
                                       f"({models.shape_text(shape)}) needs {need}")
        if dtype not in DTYPES:
            raise ValueError(f"{where}'s {k} is {dtype}; {what} is {', '.join(DTYPES)}")
        if nbytes != math.prod(dims) * DTYPES[dtype]:
            raise ValueError(f"{where}'s {k} holds {nbytes} bytes, not the {math.prod(dims) * DTYPES[dtype]} its shape needs")
    return have


def check_vector(p: Path, shape: dict, where: str) -> None:
    """The vector file's real tensors against the package's shape (``_check_layers``): keys ``v.<layer>``, each
    [hc x d_model] wide in a float type load_vector reads."""
    width = int(shape["hc"]) * int(shape["d_model"])
    _check_layers(p, where, "v", "a vector", shape, "the manifest's shape", lambda dims: dims == [width], str(width))


def check_lens(p: Path, shape: dict, where: str, whose: str) -> list[int]:
    """The lens file's real tensors against the served model's shape (``_check_layers``): keys ``J.<layer>``, each
    [d_model, k x d_model] (k 1 for one stream, hc for hyper-connection streams, Inkling 2's at a visit: jlens). Its
    layers."""
    d = int(shape["d_model"])
    have = _check_layers(p, where, "J", "a lens", shape, whose,
                         lambda dims: len(dims) == 2 and dims[0] == d and dims[1] > 0 and dims[1] % d == 0,
                         f"{d} x a multiple of {d}")
    return sorted(int(k[2:]) for k in have)


def _from(package: Optional[str]) -> Optional[str]:
    """``source`` of ``source@revision``."""
    return package.rsplit("@", 1)[0] if isinstance(package, str) and "@" in package else None


def _recorded(served: str) -> dict:
    """``served``'s checkpoint record; ValueError when its shape is not recorded yet (what a pull checks against)."""
    name = config.short_name(served)
    rec = models.record(name)
    if not rec["shape"]:
        raise ValueError(f"{name}'s shape is not recorded yet: serve it once first (metalscope records it when an "
                         f"engine opens the model), then pull again")
    return rec


def check_shape(served: str, manifest: dict) -> dict:
    """``served``'s checkpoint record, when its shape is the package's: ValueError when it is not recorded yet,
    models.ShapeMismatch when it differs (the one refusal a package can't get past: its vectors can't steer)."""
    name = config.short_name(served)
    rec = _recorded(name)
    want = manifest["shape"]
    if any(int(rec["shape"][k]) != int(want[k]) for k in models.SHAPE_KEYS):
        raise models.ShapeMismatch(f"{name} is {models.shape_text(rec['shape'])}, the package is for "
                                   f"{models.shape_text(want)} ({manifest.get('base_model')}): not the same model")
    return rec


def checkpoint_for(served: str, manifest: dict) -> tuple[str, bool]:
    """The checkpoint a package lands under for ``served`` (its shape checked) and whether ``served`` was linked to it
    now: its own checkpoint when it is linked to one or holds data of its own, else the package's (created and linked
    here, models.link)."""
    name = config.short_name(served)
    ckpt, theirs = check_shape(name, manifest)["name"], manifest["checkpoint"]
    if ckpt != name or ckpt == theirs or models._holds_data(name) or models.checkpoint_of(theirs) != theirs:
        return ckpt, False
    return models.link(name, theirs)["name"], True


def pull(source: str, served: str) -> dict:
    """``concept pull SOURCE SERVED``: the package's concepts placed for ``served`` (see the module docstring).
    ``SOURCE`` is a folder or ``owner/name[@revision]``. Everything is checked before anything is written: a shape
    mismatch refuses (the manifest's, and each vector file's tensors), and so does a vector in another format.

    By name, on the user's checkpoint: what this package placed before is replaced by its newer version; a concept the
    model has already (its profile, else its vector, else its texts, from no package or another) is kept, never
    overwritten (``kept``: the user's, ``kept_other``: another package's). ``{checkpoint, linked, package, source,
    base_model, placed, kept, kept_other, unchanged, references: {concept:
    [(served, calibration)]}, layers: {concept: steer layer}}``."""
    from .concepts import texts_dir
    d, origin = fetch(source)
    roots = _roots(d)
    _check_package(d, roots)
    m = read_manifest(d)
    src = origin.get("repo") or origin["folder"]
    package = f"{src}@{origin.get('commit') or m.get('made') or ''}"
    theirs = m["checkpoint"]
    check_shape(served, m)
    for c in m["concepts"]:
        name = c["name"]
        pkg = d / name
        vec, prof = pkg / theirs / "vector.safetensors", pkg / theirs / "profile.json"
        if not vec.is_file() or not prof.is_file():
            raise ValueError(f"the package's {name} has no vector and profile under {name}/{theirs}/")
        # Texts there would land in the model's folder unchecked (_check_package checks <concept>/'s only).
        other = [f.name for f in _files(pkg / theirs, roots) if f.suffix not in SUFFIXES or f.name in TEXTS]
        if other:
            raise ValueError(f"the package's {name}/{theirs}/ holds {', '.join(other)}, which metalscope does not read")
        check_vector(vec, m["shape"], f"the package's {name}/{theirs}/vector.safetensors")
        if not isinstance(config.read_json(pkg / theirs / "vector.json", {}), dict):
            raise ValueError(f"the package's {name}/{theirs}/vector.json is not a JSON object")
        _check_profile(prof, name, f"{name}/{theirs}/profile.json")
    ckpt, linked = checkpoint_for(served, m)
    out = dict(checkpoint=ckpt, linked=linked, package=package, source=origin,
               base_model=m.get("base_model"), placed=[], kept=[], kept_other=[], unchanged=[], references={},
               layers={c["name"]: c.get("steer_layer") for c in m["concepts"]})
    with models._locked(ckpt):                   # one pull at a time on a checkpoint: each sees the other's whole
        for c in m["concepts"]:
            name, pkg = c["name"], d / c["name"]
            out["references"][name] = _references(pkg / theirs / REFERENCE)
            _unpart(models.concept_dir(ckpt, name))       # a pull killed part way gives back what it held
            mine = config.read_json(models.profile_path(ckpt, name))
            if not isinstance(mine, dict) and models.vector_path(ckpt, name).exists():
                mine = config.read_json(models.concept_dir(ckpt, name) / "vector.json")   # a vector without a profile
                mine = mine if isinstance(mine, dict) else {}
            if not isinstance(mine, dict) and texts_dir(ckpt, name) is not None:
                mine = {}                                # texts only (a run that never got a profile)
            if isinstance(mine, dict) and mine.get("package") == package:
                out["unchanged"].append(name)
                continue
            if isinstance(mine, dict) and _from(mine.get("package")) != src:     # never overwritten
                out["kept_other" if mine.get("package") else "kept"].append(name)
                continue
            _place(name, pkg, theirs, roots, ckpt, package, origin)
            out["placed"].append(name)
    return out


def _finite(v) -> bool:
    """Whether a JSON value holds no infinite or NaN number (Python's json reads them; the routes' JSON has none)."""
    if isinstance(v, float):
        return math.isfinite(v)
    if isinstance(v, dict):
        return all(map(_finite, v.values()))
    return not isinstance(v, list) or all(map(_finite, v))


def _check_lens_meta(meta, where: str) -> None:
    """A shared lens.json as its readers take it (jlens.candidates and status, the lens routes, ``jlens status``, Pi's
    /jlens): a JSON object, no control character in what they print, its texts text, ``n_prompts`` and heldout's
    scores numbers, ``heldout`` a table, no number anywhere infinite or NaN; each may be absent. ValueError naming
    the key."""
    if not isinstance(meta, dict):
        raise ValueError(f"{where} is not a JSON object")
    if _controls(meta):                          # jlens status prints it
        raise ValueError(f"{where} holds a control character")
    if not _finite(meta):
        raise ValueError(f"{where} holds a number that is infinite or not a number")
    number = lambda x: x is None or (isinstance(x, (int, float)) and not isinstance(x, bool))
    h = meta.get("heldout")
    bad = [*((k, "text") for k in ("source", "hf_model", "learned_for", "fitted") if not isinstance(meta.get(k), (str, type(None)))),
           *([("n_prompts", "a number")] if not number(meta.get("n_prompts")) else []),
           *([("heldout", "a table")] if not isinstance(h, (dict, type(None))) else []),
           *((f"heldout.{k}", "a number") for k in ("hit10", "logit_hit10") if isinstance(h, dict) and not number(h.get(k)))]
    if bad:
        raise ValueError(f"{where}'s {bad[0][0]} is not {bad[0][1]}")


def pull_lens(source: str, served: str) -> dict:
    """``jlens pull SOURCE SERVED``: a shared lens placed in ``served``'s checkpoint's lenses/<name>/ (jlens), whole or
    not at all (``_swap``). ``SOURCE`` is a folder or ``owner/name[@revision]`` holding a lens folder's two files
    (``LENS_FILES``; anything beside them is not read), named by the repo's or folder's name (``_lens_name``: a cache
    snapshot's folder by its repo's; a repo's name checked before it is downloaded). As ``pull``, everything is checked
    before anything is written: the file's real tensors against the served model's shape (``check_lens``), lens.json as
    its readers take it (``_check_lens_meta``), a file of that name where the lens's folder goes (kept, refused). Its
    lens.json is the packer's with ``checkpoint`` the user's (the packer's kept in ``fitted_on``), ``d_model`` and
    ``layers`` the file's, ``package`` and ``origin`` (fetch's; ``source`` is the lens's own description, kept), without
    what names the packer's own: ``fit`` (their fit job's, lens_fit_gpu.lens_target) and heldout's ``compared`` (a lens
    of theirs). A lens of that name there already: this commit's is left as it is, an earlier placement from the same
    repo or folder replaced (a folder's always: it has no commit), anything else (the user's own, another package's)
    refused. Which lens the model reads is not changed: when it read its checkpoint's only lens, by no choice, that lens
    is now its recorded choice. ``{checkpoint, lens, path, package, source, outcome: placed|replaced|unchanged, reads,
    was}``, ``reads`` whether it is the lens the model reads now (jlens.find_for), ``was`` the one it read before
    (None: the logit lens)."""
    from . import jlens
    repo = source.partition("@")[0]
    if not Path(source).expanduser().is_dir() and HF_REPO.fullmatch(repo):
        _lens_name(repo)
    d, origin = fetch(source, LENS_FILES)
    src = origin.get("repo") or origin["folder"]
    name = _lens_name(src)
    roots = _roots(d)
    for f in LENS_FILES:
        if not (d / f).is_file():
            raise ValueError(f"{src} holds no {f}: a shared lens is a lens folder's {' and '.join(LENS_FILES)}")
        if not _inside(d / f, roots):
            raise ValueError(f"{src}'s {f} links outside it: copy the file in instead")
    meta = config.read_json(d / "lens.json")
    _check_lens_meta(meta, f"{src}'s lens.json")
    rec = _recorded(served)
    ckpt = rec["name"]
    layers = check_lens(d / "lens.safetensors", rec["shape"], f"{name}/lens.safetensors", f"{ckpt}'s shape")
    package = f"{src}@{origin.get('commit') or ''}"
    dest = jlens.lenses_dir(ckpt) / name
    was = jlens.find_for(served)
    with models._locked(ckpt):
        if os.path.lexists(dest) and not dest.is_dir():
            raise ValueError(f"{ckpt} has a file named {name} where the lens goes ({dest}): it is kept; pull the lens "
                             "from a folder of another name, or remove the file")
        _unpart(dest)                            # a pull killed part way leaves the lens as it was
        mine = jlens.lens_meta(dest) if any((dest / f).exists() for f in LENS_FILES) else None
        if mine is not None and mine.get("package") != package and _from(mine.get("package")) != src:
            raise ValueError(f"{ckpt} has a lens named {name} already ("
                             f"{'from ' + str(mine['package']) if mine.get('package') else 'yours'}): it is kept; pull the "
                             "lens from a folder of another name")
        outcome = ("placed" if mine is None else "unchanged" if mine.get("package") == package and origin.get("commit")
                   else "replaced")
        if outcome != "unchanged":
            held = {k: v for k, v in meta["heldout"].items() if k != "compared"} if meta.get("heldout") else None
            ours = {k: v for k, v in meta.items() if k != "fit"}

            def fill(part: Path) -> None:
                shutil.copyfile(d / "lens.safetensors", part / "lens.safetensors")
                config.atomic_write(part / "lens.json", json.dumps(dict(
                    ours, checkpoint=ckpt, fitted_on=meta.get("checkpoint"), d_model=rec["shape"]["d_model"],
                    layers=layers, package=package, origin=origin, **({"heldout": held} if held is not None else {})),
                    indent=1))
            _swap(dest, fill)
    # Its only lens by no choice is no longer the only one: chosen now, so it keeps reading it. After the lock above:
    # the record's (models.update) is the same file's, and an flock taken twice by one process waits for itself.
    if was is not None and was != dest and not models.record(ckpt).get("lens"):
        models.update(ckpt, lens=was.name, jlens=was.name)
    return dict(checkpoint=ckpt, lens=name, path=str(dest), package=package, source=origin, outcome=outcome,
                reads=jlens.find_for(served) == dest, was=was.name if was is not None else None)


def _lens_name(src: str) -> str:
    """The lens a pull from ``src`` (a repo ``owner/name`` or a folder) places: the repo's or folder's name, a Hugging
    Face cache snapshot's (models--owner--name/snapshots/<commit>) its repo's, as a pull of the repo names it. A name
    that cannot name a lens (models.NAME_RE; jlens.LOGIT and jlens.JLENS taken) refused."""
    from . import jlens
    p = Path(src)
    hub = p.parent.name == "snapshots" and p.parent.parent.name.startswith("models--")
    name = p.parent.parent.name.removeprefix("models--").split("--", 1)[-1] if hub else p.name
    if not models.NAME_RE.fullmatch(name) or name in (jlens.LOGIT, jlens.JLENS):
        raise ValueError(f"{name!r} cannot name a lens (letters, digits, _ . -, at most 128; not {jlens.LOGIT} or "
                         f"{jlens.JLENS}): pull it from a folder of another name")
    return name


def _references(ref: Path) -> list[tuple[str, dict]]:
    out = []
    for p in sorted(ref.glob("*/calibration.json")) if ref.is_dir() else []:
        cal = config.read_json(p)
        if isinstance(cal, dict) and all(isinstance(cal.get(k), (int, float)) for k in ("default_dose", "good", "turns")):
            out.append((p.parent.name, cal))
    return out


def _place(name: str, pkg: Path, theirs: str, roots: tuple[Path, ...], ckpt: str, package: str, origin: dict) -> None:
    """The package's concept ``pkg`` (``_inside`` ``roots``) into ``name``'s folder for ``ckpt``: its texts, and the
    vector, profile and other files of ``pkg/theirs``, ``origin`` (fetch's) as their ``source`` (``_swap``). Run under
    the checkpoint's lock (pull)."""
    from .concepts import write_profile
    src = pkg / theirs

    def fill(part: Path) -> None:
        for f in [*(f for f in _files(pkg, roots) if f.name in TEXTS),
                  *(f for f in _files(src, roots) if f.name != "profile.json" and f.name not in TEXTS)]:
            shutil.copyfile(f, part / f.name)
        meta = config.read_json(part / "vector.json", {})
        config.atomic_write(part / "vector.json", json.dumps(dict(meta, package=package, source=origin), indent=1))
        prof = json.loads((src / "profile.json").read_text())
        on = dict(prof.get("measured_on") or {}, checkpoint=prof.get("model"))
        write_profile(dict(prof, concept=name, model=ckpt, measured_on=on, package=package, source=origin), part)
    _swap(models.concept_dir(ckpt, name), fill)


def _swap(dest: Path, fill) -> None:
    """The folder ``dest`` as ``fill`` writes it (into the dot folder it is given). The files there before that
    metalscope places (``_files``: an earlier placement, or stray files in a folder that held nothing of the user's)
    are replaced; everything else (a concept's served copies' folders, the user's calibrations, dotfiles) is carried
    across. Written into a dot folder beside it (store.PART), the old folder renamed aside and this one into place: a
    placement cut short leaves the folder as it was, or none with what the user had in the dot folder, which the next
    pull gives back (``_unpart``). Run under the checkpoint's lock."""
    part, old = _aside(dest)
    _unpart(dest)
    part.mkdir(parents=True)
    try:
        fill(part)
        placed = set(_files(dest))
        for p in [p for p in dest.iterdir() if p not in placed] if dest.is_dir() else []:
            os.rename(p, part / p.name)
        if dest.is_dir():
            os.rename(dest, old)
        os.rename(part, dest)
    except BaseException:
        _unpart(dest)
        raise
    shutil.rmtree(old, ignore_errors=True)


def _aside(dest: Path) -> tuple[Path, Path]:
    """``_swap``'s dot folders beside ``dest``: the one it builds, the one the old folder is renamed to."""
    return dest.parent / f".{dest.name}{store.PART}", dest.parent / f".{dest.name}.old"


def _unpart(dest: Path) -> None:
    """``_swap``'s dot folders beside ``dest`` removed: the old folder renamed back when the new one is not in place
    (it is the concept or lens until then), and what was carried across of the user's (anything ``_files`` does not
    name) given back to ``dest`` first."""
    part, old = _aside(dest)
    if old.is_dir() and not os.path.lexists(dest):
        os.rename(old, dest)
    if part.is_dir():
        placed = {p.name for p in _files(part)}
        for p in list(part.iterdir()):
            if p.name not in placed and not os.path.lexists(dest / p.name):
                dest.mkdir(parents=True, exist_ok=True)
                os.rename(p, dest / p.name)
        shutil.rmtree(part)
    shutil.rmtree(old, ignore_errors=True)


def source_text(origin: Optional[dict]) -> str:
    """Where a pulled vector came from, in a few words: 'owner/name at revision v1 (commit abc)', or the folder."""
    if not isinstance(origin, dict):
        return ""
    if origin.get("repo"):
        at = f" at revision {origin['revision']}" if origin.get("revision") else ""
        return f"{origin['repo']}{at} (commit {origin.get('commit')})"
    return str(origin.get("folder") or "")


def next_steps(out: dict, served: str) -> list[str]:
    """What to do after a pull, in lines: norms when the served copy has none, how each concept did on the packer's
    copies (the one with the most good replies at its default: a reference, not a dose to use), then the calibration
    that gives the user's own dose (for a concept with texts on the model: calibrating needs them)."""
    from .concepts import texts_dir
    name = config.short_name(served)
    lines = []
    if not models.norms_path(name).exists():
        lines.append(f"  {name} has no dose units yet: `metalscope on`, one real chat with it, then "
                     f"`metalscope vector norms {name}`")
    for c, refs in out["references"].items():
        if out["layers"].get(c) is None:
            lines.append(f"  {c} has no steer layer (its sweep found no dose that moved the choice)")
            continue
        top = max(refs, key=lambda x: x[1].get("good") or 0, default=None)
        lines.append(f"  {c}: on the packer's copy {top[0]}, {top[1].get('good')} of {top[1].get('turns', 18)} replies good "
                     f"at dose {top[1]['default_dose']:g}" if top else f"  {c}: not calibrated on the packer's copies")
    can = [c for c in out["references"] if texts_dir(out["checkpoint"], c) is not None]
    if can:
        lines.append(f"  calibrate your own: metalscope concept calibrate {can[0]} {name} (then /steer {can[0]} uses your dose)")
    first = next(iter(out["references"]), "NAME")
    lines.append(f"  to try a dose by hand first: /steer {first} DOSE")
    return lines
