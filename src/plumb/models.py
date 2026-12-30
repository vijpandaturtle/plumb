"""Hugging Face models: what size they are, and their activations, token by token."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import torch

from .probe_io import MODEL_ID


@dataclass(frozen=True)
class ModelInfo:
    """A model pinned to one commit. Activations of layers 0 to `layers` are [tokens, hidden_size]."""

    model: str
    revision: str
    hidden_size: int
    layers: int


# The short list, with sizes so a probe can be checked even when a gated model's config can't be read.
SHORT_LIST = {
    "Qwen/Qwen2.5-0.5B": (896, 24),
    "Qwen/Qwen2.5-7B": (3584, 28),
    "meta-llama/Llama-3.1-8B": (4096, 32),
}
# Weights only as safetensors: no pickles, and none of the repo's own code.
FILES = ["*.json", "*.safetensors", "*.txt", "*.model", "*.jinja"]
MAX_TOKENS = 1024


@dataclass(frozen=True)
class Activation:
    """One text at one layer. Special tokens the tokenizer adds are kept, and count in the mean."""

    tokens: list[str]
    acts: torch.Tensor          # [tokens, d]
    truncated: bool             # the text ran past MAX_TOKENS, so its end was never read


def _size(config: dict) -> tuple[int, int]:
    config = config.get("text_config") or config
    width = next((config[k] for k in ("hidden_size", "n_embd", "d_model") if config.get(k)), None)
    layers = next((config[k] for k in ("num_hidden_layers", "n_layer", "num_layers") if config.get(k)), None)
    if not isinstance(width, int) or not isinstance(layers, int):
        raise ValueError("the model's config.json doesn't give its hidden size and number of layers")
    return width, layers


def describe(model: str, revision: str = "main", *, allow_local: bool = False) -> ModelInfo:
    """Look up a model's size, and pin a branch or tag to the commit it points at now.

    The commit matters: activations are cached by revision, and "main" can move.
    """
    if allow_local and Path(model).is_dir():
        folder, digest = Path(model), hashlib.sha256()
        for f in sorted(f for f in folder.iterdir() if f.suffix in (".json", ".safetensors")):
            digest.update(f.name.encode())
            with f.open("rb") as handle:
                digest.update(hashlib.file_digest(handle, "sha256").digest())
        return ModelInfo(model, digest.hexdigest()[:40], *_size(json.loads((folder / "config.json").read_text())))
    if not MODEL_ID.fullmatch(model) or ".." in model:
        raise ValueError(f"{model!r} is not a Hugging Face model id")

    from huggingface_hub import HfApi, hf_hub_download
    from huggingface_hub.errors import GatedRepoError, RepositoryNotFoundError, RevisionNotFoundError
    try:
        sha = revision if re.fullmatch(r"[0-9a-f]{40}", revision) else HfApi().model_info(model, revision=revision).sha
        config = json.loads(Path(hf_hub_download(model, "config.json", revision=sha)).read_text(encoding="utf-8"))
    except GatedRepoError:
        raise ValueError(f"{model} is gated: accept its license on Hugging Face, and give plumb a token "
                         "(HF_TOKEN here, or plumb deploy --with-hf-token for Modal)") from None
    except RevisionNotFoundError:
        raise ValueError(f"{model} has no revision {revision}") from None
    except RepositoryNotFoundError:
        raise ValueError(f"no model {model} on Hugging Face, or it is private") from None
    return ModelInfo(model, sha, *_size(config))


def check_fit(width: int, layer: int, info: ModelInfo) -> None:
    """Raise if a probe can't read this model."""
    if width != info.hidden_size:
        raise ValueError(f"the probe reads {width} features but {info.model} has a hidden size of {info.hidden_size}")
    if layer > info.layers:
        raise ValueError(f"layer {layer} is past the end of {info.model}, which has layers 0 to {info.layers}")


class Extractor:
    """A model held in memory, for reading activations."""

    def __init__(self, path: str, batch_size: int = 8):
        from transformers import AutoModel, AutoTokenizer
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.batch_size = batch_size
        self.tokenizer = AutoTokenizer.from_pretrained(path, trust_remote_code=False)
        self.model = AutoModel.from_pretrained(
            path, dtype=torch.bfloat16 if self.device == "cuda" else torch.float32,
            use_safetensors=True, trust_remote_code=False).to(self.device).eval()

    @torch.inference_mode()
    def run(self, texts: Sequence[str], layers: Sequence[int]) -> list[dict[int, Activation]]:
        """For each text, its activations at each layer."""
        full = [self.tokenizer(t, truncation=False)["input_ids"] for t in texts]
        if any(not ids for ids in full):
            raise ValueError("a text has no tokens")
        ids = [row[:MAX_TOKENS] for row in full]
        out: list[dict[int, Activation]] = [{} for _ in texts]
        by_length = sorted(range(len(texts)), key=lambda i: len(ids[i]))
        for start in range(0, len(texts), self.batch_size):
            batch = by_length[start:start + self.batch_size]
            longest = max(len(ids[i]) for i in batch)
            # Pad on the right: earlier tokens can't see it, so a text scores the same alone or in a batch.
            tokens = torch.tensor([ids[i] + [0] * (longest - len(ids[i])) for i in batch], device=self.device)
            mask = torch.tensor([[1] * len(ids[i]) + [0] * (longest - len(ids[i])) for i in batch], device=self.device)
            hidden = self.model(input_ids=tokens, attention_mask=mask, output_hidden_states=True,
                                use_cache=False).hidden_states
            for row, i in enumerate(batch):
                pieces = [self.tokenizer.decode([t]) for t in ids[i]]
                for layer in layers:
                    out[i][layer] = Activation(pieces, hidden[layer][row, :len(ids[i])].cpu().clone(),
                                               len(full[i]) > MAX_TOKENS)
        return out
