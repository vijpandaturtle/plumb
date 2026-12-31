"""The Modal app: a GPU class per model, one web endpoint, and check_probe as a function.

Deploy it with `plumb deploy`, which creates the secret it needs. Both GPU
classes and the endpoint scale to zero, so nothing runs between requests.

    request -> web (CPU) -- cached? --> score -> response
                  |                       ^
                  +-- missing --> GPU class, writes activations to the volume
"""

# No `from __future__ import annotations` here: modal.parameter() needs real types, not strings.
import os

import modal

from .models import FILES, describe
from .serve import ActivationCache, Scorer, web_app

APP = "plumb"
SECRET = "plumb"                    # holds PLUMB_API_KEY, and HF_TOKEN if you gave one
IDLE = 60                           # seconds before an idle container stops
WEIGHTS, ACTIVATIONS = "/weights", "/activations"

app = modal.App(APP)
weights = modal.Volume.from_name("plumb-weights", create_if_missing=True)
activations = modal.Volume.from_name("plumb-activations", create_if_missing=True)
secret = modal.Secret.from_name(SECRET, required_keys=["PLUMB_API_KEY"])

_base = modal.Image.debian_slim(python_version="3.12")
gpu_image = _base.uv_pip_install(
    "torch>=2.10,<3", "transformers>=5,<6", "safetensors>=0.5", "sentencepiece", "protobuf",
).add_local_python_source("plumb")
web_image = _base.uv_pip_install("torch>=2.10,<3", index_url="https://download.pytorch.org/whl/cpu").uv_pip_install(
    "numpy", "starlette>=0.40", "safetensors>=0.5", "huggingface_hub>=1",
).add_local_python_source("plumb")


def _gpu(kind: str = "L4") -> dict:
    # 24 GB holds an 8B model in bfloat16. One container per model, so a burst of requests queues, not multiplies.
    return dict(image=gpu_image, gpu=kind, volumes={WEIGHTS: weights, ACTIVATIONS: activations}, secrets=[secret],
                scaledown_window=IDLE, min_containers=0, max_containers=1, timeout=600, startup_timeout=1800)


class _Model:
    """Loads one model at one commit when its container starts, and keeps it until the container stops."""

    model_id: str
    revision: str = modal.parameter()

    @modal.enter()
    def load(self):
        from huggingface_hub import snapshot_download

        from .models import Extractor
        path = snapshot_download(self.model_id, revision=self.revision, cache_dir=WEIGHTS, allow_patterns=FILES)
        weights.commit()
        self.extractor = Extractor(path)

    @modal.method()
    def extract(self, info: dict, texts: list[str], layers: list[int]) -> None:
        from .backends import fill
        fill(self.extractor, ActivationCache(ACTIVATIONS), info, texts, layers)
        activations.commit()


@app.cls(**_gpu())
class Qwen05B(_Model):
    model_id = "Qwen/Qwen2.5-0.5B"


@app.cls(**_gpu())
class Qwen7B(_Model):
    model_id = "Qwen/Qwen2.5-7B"


@app.cls(**_gpu())
class Llama8B(_Model):
    model_id = "meta-llama/Llama-3.1-8B"


@app.cls(**_gpu(os.environ.get("PLUMB_GPU") or "L4"))
class AnyModel(_Model):
    """Any other model. Each one gets its own container."""

    model_id: str = modal.parameter()


CLASSES = {"Qwen/Qwen2.5-0.5B": Qwen05B, "Qwen/Qwen2.5-7B": Qwen7B, "meta-llama/Llama-3.1-8B": Llama8B}


def model_for(model: str, revision: str):
    """The class that runs this model, pinned to a commit."""
    if model in CLASSES:
        return CLASSES[model](revision=revision)
    return AnyModel(model_id=model, revision=revision)


def scorer() -> Scorer:
    def extract(info, texts, layers):
        model_for(info.model, info.revision).extract.remote(vars(info), texts, layers)

    return Scorer(ActivationCache(ACTIVATIONS), extract, describe, activations.reload)


# The endpoint waits while a GPU container starts, so its own timeout covers a first download.
@app.function(image=web_image, volumes={ACTIVATIONS: activations}, secrets=[secret], scaledown_window=IDLE,
              min_containers=0, max_containers=3, timeout=2400)
@modal.asgi_app()
def web():
    return web_app(scorer(), os.environ["PLUMB_API_KEY"])


@app.function(image=web_image, volumes={ACTIVATIONS: activations}, secrets=[secret], cpu=4, memory=8192,
              scaledown_window=IDLE, max_containers=1, timeout=4 * 3600)
def check(train, test, options: dict) -> dict:
    """Scorer.check, called by `plumb check` through your Modal account rather than the web endpoint."""
    from .backends import pack_check
    return pack_check(*scorer().check(train, test, **options))
