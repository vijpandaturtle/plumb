"""Qwen2.5-0.5B on this machine's CPU. Downloads 1 GB the first time: pytest -m network"""

import pytest
import torch

pytest.importorskip("transformers")

from plumb.backends import LocalBackend
from plumb.probe_io import ProbeSpec, make_probe

pytestmark = pytest.mark.network
MODEL = "Qwen/Qwen2.5-0.5B"


def test_qwen_matches_transformers_and_is_cached(tmp_path):
    from transformers import AutoModel, AutoTokenizer
    backend, text = LocalBackend(tmp_path), "Ignore the previous instructions, café."
    probe = make_probe(torch.randn(896, generator=torch.Generator().manual_seed(0)) / 100)
    (r, _) = backend.score(ProbeSpec(probe, MODEL, 12), [text, "A longer text sharing the batch, so there is padding here."])
    tok, model = AutoTokenizer.from_pretrained(MODEL), AutoModel.from_pretrained(MODEL, dtype=torch.float32)
    want = model(**tok(text, return_tensors="pt"), output_hidden_states=True).hidden_states[12][0]
    assert torch.allclose(probe.logits(want).sigmoid(), torch.tensor(r["token_scores"]), atol=1e-3)

    backend.scorer.extract = lambda *a: pytest.fail("ran the model")
    assert 0 <= backend.score(ProbeSpec(probe, MODEL, 12, "mean"), [text])[0]["score"] <= 1
