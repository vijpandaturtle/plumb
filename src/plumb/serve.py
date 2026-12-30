"""Scoring texts with a probe: the activation cache, the request format and the web endpoint.

Nothing here knows about Modal. `Scorer` is handed a function that runs the
model, which is a GPU container when deployed (modal_app.py) and a model in this
process otherwise (backends.py). Everything else runs on CPU, so scoring cached
texts with a new probe never touches the model.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import os
import struct
import tempfile
import time
from collections.abc import Callable, Sequence
from dataclasses import replace
from pathlib import Path

import torch

from .check import check_probe
from .models import MAX_TOKENS, Activation, ModelInfo, check_fit
from .models import describe as describe_model
from .probe_io import ProbeSpec, make_probe
from .report import Report

MAX_TEXTS = 32                  # per request
MAX_CHARS = 50_000              # per text
MAX_BODY = 8 * 2**20            # bytes per request
CACHE_FORMAT = 1                # raise it if the stored activations change meaning
REVISION_TTL = 600              # seconds before asking again where a branch points
log = logging.getLogger("plumb")


class ActivationCache:
    """Per-token activations on disk, by model, revision, layer and a hash of the text.

    Pooling isn't part of the key: every token is stored, so both poolings and the heatmap read one entry.
    """

    def __init__(self, root):
        self.root = Path(root)

    def path(self, info: ModelInfo, layer: int, text: str) -> Path:
        key = json.dumps([CACHE_FORMAT, MAX_TOKENS, info.model, info.revision, layer,
                          hashlib.sha256(text.encode()).hexdigest()])
        name = hashlib.sha256(key.encode()).hexdigest()
        return self.root / name[:2] / f"{name}.safetensors"

    def put(self, info: ModelInfo, layer: int, text: str, a: Activation) -> None:
        from safetensors.torch import save
        path = self.path(info, layer, text)
        path.parent.mkdir(parents=True, exist_ok=True)
        meta = {"tokens": json.dumps(a.tokens), "truncated": json.dumps(a.truncated)}
        # Written aside and renamed, so a reader never sees half an entry.
        fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(save({"acts": a.acts.contiguous()}, metadata=meta))
            os.replace(tmp, path)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise

    def get(self, info: ModelInfo, layer: int, text: str) -> Activation | None:
        from safetensors import SafetensorError
        from safetensors.torch import load
        try:
            # Read whole rather than mapped: a Modal Volume can't reload while one of its files is open.
            data = self.path(info, layer, text).read_bytes()
        except FileNotFoundError:
            return None
        try:
            size, = struct.unpack("<Q", data[:8])
            meta = json.loads(data[8:8 + size])["__metadata__"]
            return Activation(json.loads(meta["tokens"]), load(data)["acts"], json.loads(meta["truncated"]))
        except (SafetensorError, struct.error, ValueError, KeyError):
            return None                         # damaged: read the text again


def pool(acts: torch.Tensor, pooling: str) -> torch.Tensor:
    """One row [d] from per-token activations [tokens, d]."""
    return acts[-1].float() if pooling == "last" else acts.float().mean(0)


def score_one(spec: ProbeSpec, a: Activation) -> dict:
    """The probe's score on a text, and on each of its tokens, as probabilities.

    A token's score is the probe applied to that token alone. With mean pooling
    the text's logit is the average of the tokens'; with last-token pooling it is the last one's.
    """
    logit = spec.probe.logits(pool(a.acts, spec.pooling)[None])[0]
    return {
        "score": torch.sigmoid(logit).item(),
        "logit": logit.item(),
        "tokens": a.tokens,
        "token_scores": torch.sigmoid(spec.probe.logits(a.acts.float())).tolist(),
        "truncated": a.truncated,
    }


class Scorer:
    """Scores texts from cached activations, running the model only for what's missing.

    `extract(info, texts, layers)` must run the model and leave the activations in the cache.
    `refresh` is called afterwards, for a cache that another machine wrote to.
    """

    def __init__(self, cache: ActivationCache, extract: Callable[[ModelInfo, list[str], list[int]], None],
                 describe: Callable[[str, str], ModelInfo] = describe_model, refresh: Callable[[], None] = lambda: None):
        self.cache, self.extract, self.refresh = cache, extract, refresh
        self._describe = describe
        self._known: dict[tuple[str, str], tuple[float, ModelInfo]] = {}

    def describe(self, model: str, revision: str) -> ModelInfo:
        found = self._known.get((model, revision))
        if found is None or time.monotonic() - found[0] > REVISION_TTL:
            found = self._known[model, revision] = time.monotonic(), self._describe(model, revision)
        return found[1]

    def activations(self, info: ModelInfo, texts: Sequence[str], layers: Sequence[int]) -> list[dict[int, Activation]]:
        found = {}

        def read(wanted):
            for t in wanted:
                rows = {layer: self.cache.get(info, layer, t) for layer in layers}
                if all(rows.values()):
                    found[t] = rows
            return [t for t in wanted if t not in found]

        missing = read(dict.fromkeys(texts))
        if missing:                              # perhaps another container cached them since the last look
            self.refresh()
            missing = read(missing)
        if missing:
            self.extract(info, missing, list(layers))
            self.refresh()
            if read(missing):
                raise RuntimeError("the model ran but its activations didn't reach the cache")
        return [found[t] for t in texts]

    def score(self, spec: ProbeSpec, texts: Sequence[str]) -> dict:
        info = self.describe(spec.model, spec.revision)
        check_fit(spec.width, spec.layer, info)     # before paying for a GPU
        rows = self.activations(info, texts, [spec.layer])
        return {"model": info.model, "revision": info.revision, "layer": spec.layer, "pooling": spec.pooling,
                "results": [score_one(spec, r[spec.layer]) for r in rows]}

    def check(self, train: tuple[list[str], list[int]], test: tuple[list[str], list[int]], *, model: str,
              revision: str = "main", layers: Sequence[int] | None = None,
              pooling: str = "last") -> tuple[Report, ProbeSpec]:
        """check_probe on this model's activations. The report's `layer` is the model's layer number."""
        info = self.describe(model, revision)
        layers = list(range(1, info.layers + 1)) if layers is None else list(layers)
        if not layers or max(layers) > info.layers or min(layers) < 0:
            raise ValueError(f"layers must be between 0 and {info.layers}")

        def pooled(texts):
            out = []
            for i in range(0, len(texts), MAX_TEXTS):
                rows = self.activations(info, texts[i:i + MAX_TEXTS], layers)
                out.append(torch.stack([torch.stack([pool(r[la].acts, pooling) for r in rows]) for la in layers]))
            return torch.cat(out, 1)

        (texts, y), (test_texts, y_test) = train, test
        check_texts(texts), check_texts(test_texts)
        report = check_probe(pooled(texts), y, pooled(test_texts), y_test, train_texts=texts, test_texts=test_texts)
        layer = layers[report.layer]
        report = replace(report, layer=layer, probe=replace(report.probe, layer=layer))
        return report, ProbeSpec(report.probe, model, layer, pooling, info.revision)


def check_texts(texts) -> list[str]:
    if not isinstance(texts, list) or not texts or not all(isinstance(t, str) for t in texts):
        raise ValueError("texts must be a list of strings")
    for t in texts:
        if not t.strip():
            raise ValueError("texts can't be empty")
        if len(t) > MAX_CHARS:
            raise ValueError(f"a text is {len(t)} characters, over the limit of {MAX_CHARS}")
        t.encode()                               # lone surrogates can't be hashed or tokenized
    return texts


def parse_request(body) -> tuple[ProbeSpec, list[str]]:
    """Check a request. Raises ValueError saying what is wrong with it."""
    if not isinstance(body, dict):
        raise ValueError("the request must be a JSON object")
    allowed = {"texts", "model", "revision", "layer", "pooling", "probe"}
    if extra := sorted(map(str, body.keys() - allowed)):
        raise ValueError(f"unknown field {extra[0][:50]!r}")
    if missing := sorted({"texts", "model", "layer", "pooling", "probe"} - body.keys()):
        raise ValueError(f"missing {', '.join(missing)}")
    if isinstance(body["texts"], list) and len(body["texts"]) > MAX_TEXTS:
        raise ValueError(f"{len(body['texts'])} texts, over the limit of {MAX_TEXTS} per request")
    texts, weights = check_texts(body["texts"]), body["probe"]
    if not isinstance(weights, dict) or "weight" not in weights or weights.keys() - {"weight", "bias", "mean", "std"}:
        raise ValueError("probe must have weight, and optionally bias, mean and std")
    return ProbeSpec(make_probe(**weights), body["model"], body["layer"], body["pooling"],
                     body.get("revision", "main")), texts


def make_request(spec: ProbeSpec, texts: list[str]) -> dict:
    """What parse_request reads."""
    p = spec.probe
    return {"texts": texts, "model": spec.model, "revision": spec.revision, "layer": spec.layer,
            "pooling": spec.pooling, "probe": {k: getattr(p, k).tolist() for k in ("weight", "bias", "mean", "std")}}


def web_app(scorer: Scorer, key: str):
    """One route, POST /, needing `Authorization: Bearer <key>`."""
    from starlette.applications import Starlette
    from starlette.concurrency import run_in_threadpool
    from starlette.responses import JSONResponse
    from starlette.routing import Route
    if len(key) < 16:
        raise ValueError("the endpoint key is missing or too short")

    def error(status, message):
        return JSONResponse({"error": message}, status)

    async def score(request):
        given = request.headers.get("authorization", "")
        if not hmac.compare_digest(given.encode(), f"Bearer {key}".encode()):
            return error(401, "missing or wrong key")
        body = bytearray()
        async for chunk in request.stream():
            body += chunk
            if len(body) > MAX_BODY:
                return error(413, f"the request is over {MAX_BODY // 2**20} MB")
        try:
            spec, texts = parse_request(json.loads(body))
            return JSONResponse(await run_in_threadpool(scorer.score, spec, texts))
        except RecursionError:
            return error(400, "the request is nested too deeply")
        except ValueError as e:
            return error(400, str(e)[:500])
        except Exception as e:
            log.exception("scoring failed")
            return error(502, f"the model couldn't be run ({type(e).__name__}); see the app's logs")

    return Starlette(routes=[Route("/", score, methods=["POST"])])
