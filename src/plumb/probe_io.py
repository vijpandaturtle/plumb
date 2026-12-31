"""Probe files: the weights as safetensors (or a torch file), and a small JSON saying what they read.

    {"model": "Qwen/Qwen2.5-0.5B", "revision": "main", "layer": 12, "pooling": "last", "threshold": 0.5}

`layer` counts the way Hugging Face's `output_hidden_states` does: 0 is the
embeddings, k is the output of block k, and the last one is after the final norm.

The weights file holds `weight` [d], and optionally `bias`, `mean` and `std`,
which default to 0, 0 and 1. A saved `nn.Linear(d, 1)` works as it is.

A torch file is a pickle inside. It is only ever opened with `weights_only=True`,
which builds tensors and nothing else, and only on torch 2.10 or later: before
that a crafted file could still run code (CVE-2025-32434, CVE-2026-24747).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import torch

from .probe import Probe

POOLINGS = ("last", "mean")
SAFE_TORCH = (2, 10)
MAX_PROBE_BYTES = 100 * 2**20
TORCH_SUFFIXES = (".pt", ".pth", ".bin")
MODEL_ID = re.compile(r"[A-Za-z0-9][\w.-]*(/[A-Za-z0-9][\w.-]*)?")
REVISION = re.compile(r"[A-Za-z0-9][\w./-]*")


@dataclass(frozen=True)
class ProbeSpec:
    """A probe and the activations it reads. A score at or above `threshold` is flagged."""

    probe: Probe
    model: str
    layer: int
    pooling: str = "last"
    revision: str = "main"
    threshold: float = 0.5

    def __post_init__(self):
        if not isinstance(self.model, str) or not self.model:
            raise ValueError("model must be a Hugging Face model id")
        if not isinstance(self.revision, str) or not REVISION.fullmatch(self.revision) or ".." in self.revision:
            raise ValueError("revision must be a branch, tag or commit")
        if type(self.layer) is not int or self.layer < 0:
            raise ValueError("layer must be a whole number, 0 or more")
        if self.pooling not in POOLINGS:
            raise ValueError(f"pooling must be one of {', '.join(POOLINGS)}")
        if type(self.threshold) not in (int, float) or not 0 <= self.threshold <= 1:
            raise ValueError("threshold must be between 0 and 1")

    @property
    def width(self) -> int:
        return len(self.probe.weight)


def make_probe(weight, bias=0.0, mean=0.0, std=1.0) -> Probe:
    """A Probe from tensors, lists or numbers, with every shape and value checked."""
    def vector(x, name):
        try:
            x = torch.as_tensor(x).detach().to(torch.float32, copy=True).cpu().flatten()
        except (TypeError, RuntimeError, ValueError):
            raise ValueError(f"probe {name} must be a flat list of numbers") from None
        if not torch.isfinite(x).all():
            raise ValueError(f"probe {name} contains NaN or infinite values")
        return x

    try:
        shape = tuple(torch.as_tensor(weight).shape)
    except (TypeError, RuntimeError, ValueError):
        raise ValueError("probe weight must be a flat list of numbers") from None
    if len(shape) > 2 or (len(shape) == 2 and shape[0] != 1):
        raise ValueError(f"probe weight must be [d] or [1, d], got {list(shape)}; plumb takes one-output linear probes")
    weight, bias, mean, std = (vector(x, n) for x, n in
                               ((weight, "weight"), (bias, "bias"), (mean, "mean"), (std, "std")))
    if not len(weight):
        raise ValueError("probe weight is empty")
    if len(bias) != 1:
        raise ValueError(f"probe bias must be a single number, got {len(bias)}")
    for name, x in (("mean", mean), ("std", std)):
        if len(x) not in (1, len(weight)):
            raise ValueError(f"probe {name} has {len(x)} values but the weight has {len(weight)}")
    if not (std > 0).all():
        raise ValueError("probe std must be above 0")
    return Probe(weight, bias, mean.expand(len(weight)).clone(), std.expand(len(weight)).clone())


def _read_tensors(path: Path) -> dict:
    if path.stat().st_size > MAX_PROBE_BYTES:
        raise ValueError(f"{path.name} is over {MAX_PROBE_BYTES // 2**20} MB, too big for a linear probe")
    if path.suffix == ".safetensors":
        from safetensors import SafetensorError
        from safetensors.torch import load
        try:
            return load(path.read_bytes())
        except SafetensorError as e:
            raise ValueError(f"{path.name} is not a valid safetensors file ({e})") from None
    if path.suffix not in TORCH_SUFFIXES:
        raise ValueError(f"{path.name}: a probe must be .safetensors, or a torch {', '.join(TORCH_SUFFIXES)} file")
    version = tuple(int(n) for n in re.findall(r"\d+", torch.__version__)[:2])
    if version < SAFE_TORCH:
        raise ValueError(f"opening a torch file safely needs torch 2.10 or later, this is {torch.__version__}; "
                         "upgrade, or save the probe as safetensors")
    try:
        tensors = torch.load(path, map_location="cpu", weights_only=True)
    except Exception:       # the message names torch's unsafe option as the fix, so it isn't passed on
        raise ValueError(f"{path.name} holds something other than plain tensors, so it wasn't loaded; "
                         "save a dict of tensors, or use safetensors") from None
    if isinstance(tensors, torch.Tensor):
        tensors = {"weight": tensors}
    if not isinstance(tensors, dict) or not all(isinstance(k, str) for k in tensors):
        raise ValueError(f"{path.name} must hold a dict of named tensors")
    return tensors


def read_metadata(path) -> dict:
    """The metadata JSON, keeping only the fields plumb uses."""
    try:
        meta = json.loads(Path(path).read_text(encoding="utf-8"))
    except ValueError:
        raise ValueError(f"{Path(path).name} is not valid JSON") from None
    if not isinstance(meta, dict):
        raise ValueError(f"{Path(path).name} must hold a JSON object")
    if missing := [k for k in ("model", "layer", "pooling") if meta.get(k) is None]:
        raise ValueError(f"{Path(path).name} is missing {', '.join(missing)}")
    return {k: meta[k] for k in ("model", "revision", "layer", "pooling", "threshold") if meta.get(k) is not None}


def load_probe(path, metadata=None) -> ProbeSpec:
    """Load a probe. `metadata` defaults to the JSON next to it with the same name."""
    path = Path(path)
    tensors = _read_tensors(path)
    found = {}
    for name in ("weight", "bias", "mean", "std"):
        keys = [k for k in tensors if k == name or k.endswith(f".{name}")]
        if len(keys) > 1:
            raise ValueError(f"{path.name} has more than one {name}: {', '.join(sorted(keys)[:5])}")
        if keys:
            found[name] = tensors[keys[0]]
    if "weight" not in found:
        raise ValueError(f"{path.name} has no tensor named weight")
    return ProbeSpec(make_probe(**found), **read_metadata(metadata or path.with_suffix(".json")))


def save_probe(spec: ProbeSpec, path) -> tuple[Path, Path]:
    """Write `path` (.safetensors) and its metadata next to it. Returns both paths."""
    from safetensors.torch import save_file
    path = Path(path)
    if path.suffix != ".safetensors":
        raise ValueError("save probes as .safetensors")
    p = spec.probe
    save_file({k: getattr(p, k).contiguous() for k in ("weight", "bias", "mean", "std")}, path)
    meta = path.with_suffix(".json")
    meta.write_text(json.dumps({k: getattr(spec, k) for k in ("model", "revision", "layer", "pooling", "threshold")},
                               indent=2) + "\n", encoding="utf-8")
    return path, meta


def hub_probes(repo_id: str, revision: str | None = None) -> list[str]:
    """The probe files in a Hugging Face repo, safetensors first."""
    from huggingface_hub import HfApi
    files = HfApi().list_repo_files(repo_id, revision=revision)
    return sorted((f for f in files if f.endswith((".safetensors", *TORCH_SUFFIXES))),
                  key=lambda f: (not f.endswith(".safetensors"), f))


def load_hub_probe(repo_id: str, filename: str | None = None, revision: str | None = None) -> ProbeSpec:
    """Load a probe from a Hugging Face repo, with `<same name>.json` or `metadata.json` beside it."""
    from huggingface_hub import HfApi, hf_hub_download
    info = HfApi().model_info(repo_id, revision=revision, files_metadata=True)
    sizes = {f.rfilename: f.size or 0 for f in info.siblings}
    if filename is None:
        probes = [f for f in sizes if f.endswith((".safetensors", *TORCH_SUFFIXES))]
        if len(probes) != 1:
            raise ValueError(f"{repo_id} has {len(probes)} probe files; name one of them")
        filename = probes[0]
    if filename not in sizes:
        raise ValueError(f"{repo_id} has no file {filename}")
    if sizes[filename] > MAX_PROBE_BYTES:
        raise ValueError(f"{filename} is over {MAX_PROBE_BYTES // 2**20} MB, too big for a linear probe")
    stem = Path(filename)
    choices = [str(stem.with_suffix(".json")), str(stem.with_name("metadata.json"))]
    meta = next((c for c in choices if c in sizes), None)
    if meta is None:
        raise ValueError(f"{repo_id} has no {' or '.join(choices)} next to {filename}")
    # Both files from the commit just listed, even if the branch moves in between.
    paths = [hf_hub_download(repo_id, f, revision=info.sha) for f in (filename, meta)]
    return load_probe(*paths)
