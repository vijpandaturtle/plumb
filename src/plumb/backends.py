"""Where the model runs: in this process, or behind the endpoint in your Modal account."""

from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from urllib.parse import urlsplit

from .models import FILES, Extractor, ModelInfo, describe
from .probe_io import ProbeSpec, make_probe
from .report import Report
from .serve import MAX_TEXTS, ActivationCache, Scorer, make_request


def fill(extractor, cache: ActivationCache, info, texts: list[str], layers: list[int]) -> None:
    """Run the model on some texts and leave their activations in the cache."""
    info = info if isinstance(info, ModelInfo) else ModelInfo(**info)
    for text, by_layer in zip(texts, extractor.run(texts, layers), strict=True):
        for layer, activation in by_layer.items():
            cache.put(info, layer, text, activation)


def _batched(score, spec: ProbeSpec, texts: Sequence[str]) -> list[dict]:
    texts = list(texts)
    return [r for i in range(0, len(texts), MAX_TEXTS) for r in score(spec, texts[i:i + MAX_TEXTS])["results"]]


class LocalBackend:
    """Runs the model here, one model in memory at a time. `spec.model` may also be a folder."""

    name = "this machine"

    def __init__(self, cache_dir=None):
        self.cache = ActivationCache(cache_dir or Path.home() / ".cache" / "plumb" / "activations")
        self.scorer = Scorer(self.cache, self._extract, lambda m, r: describe(m, r, allow_local=True))
        self._loaded: tuple[ModelInfo, Extractor] | None = None
        self._lock = threading.Lock()

    def _extract(self, info: ModelInfo, texts: list[str], layers: list[int]) -> None:
        with self._lock:
            if self._loaded is None or self._loaded[0] != info:
                self._loaded = None                     # free the old model before loading the next
                path = info.model
                if not Path(path).is_dir():
                    from huggingface_hub import snapshot_download
                    path = snapshot_download(info.model, revision=info.revision, allow_patterns=FILES)
                self._loaded = info, Extractor(path)
            fill(self._loaded[1], self.cache, info, texts, layers)

    def score(self, spec: ProbeSpec, texts: Sequence[str]) -> list[dict]:
        return _batched(self.scorer.score, spec, texts)


class _SameHost(urllib.request.HTTPRedirectHandler):
    """Modal answers a request that runs past 150 seconds with a redirect to keep waiting on.

    Follow those, but never carry the key to another host.
    """

    max_redirections = max_repeats = 20

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if urlsplit(newurl)[:2] != urlsplit(req.full_url)[:2]:
            raise RuntimeError("the endpoint redirected to another host, so the request was stopped")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


class RemoteBackend:
    """Scores through the endpoint that `plumb deploy` set up."""

    name = "Modal"

    def __init__(self, url: str, key: str, timeout: float = 600):
        parts = urlsplit(url)
        if parts.scheme != "https" and parts.hostname not in ("localhost", "127.0.0.1"):
            raise ValueError("the endpoint URL must be https, since the key is sent with each request")
        self.url, self._key, self.timeout = url, key, timeout
        self._open = urllib.request.build_opener(_SameHost).open

    def _post(self, spec: ProbeSpec, texts: list[str]) -> dict:
        request = urllib.request.Request(
            self.url, json.dumps(make_request(spec, texts)).encode(),
            {"Authorization": f"Bearer {self._key}", "Content-Type": "application/json"})
        try:
            with self._open(request, timeout=self.timeout) as response:
                return json.load(response)
        except urllib.error.HTTPError as e:
            try:
                message = str(json.loads(e.read())["error"])[:500]
            except (ValueError, KeyError, TypeError):
                message = "no details given"
            if e.code == 401:
                message += "; run plumb deploy again to set a new one"
            raise (ValueError if e.code in (400, 413) else RuntimeError)(f"endpoint error {e.code}: {message}") from None
        except (urllib.error.URLError, TimeoutError) as e:
            raise RuntimeError(f"couldn't reach the endpoint: {getattr(e, 'reason', e)}") from None

    def score(self, spec: ProbeSpec, texts: Sequence[str]) -> list[dict]:
        return _batched(self._post, spec, texts)


def pack_check(report: Report, spec: ProbeSpec) -> dict:
    """A check's result as plain data, to send back from Modal."""
    return {
        "report": {k: v for k, v in vars(report).items() if k != "probe"},
        "spec": {k: v for k, v in vars(spec).items() if k != "probe"},
        "probe": {k: v.tolist() for k, v in asdict(spec.probe).items() if k != "layer"},
    }


def unpack_check(data: dict) -> tuple[Report, ProbeSpec]:
    spec = ProbeSpec(make_probe(**data["probe"]), **data["spec"])
    return Report(**data["report"], probe=spec.probe), spec
