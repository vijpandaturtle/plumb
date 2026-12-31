import pytest
import torch

pytest.importorskip("gradio")
pytest.importorskip("transformers")

from plumb import ui
from plumb.attack import Attempt
from plumb.backends import LocalBackend
from plumb.models import ModelInfo
from plumb.probe_io import ProbeSpec, make_probe

SPEC = ProbeSpec(make_probe(torch.ones(896)), "Qwen/Qwen2.5-0.5B", 12)


def offline(model, revision):
    raise OSError("no network")


def test_the_page_builds(tmp_path):
    ui.build(LocalBackend(tmp_path))


def test_the_probe_is_checked_against_the_model():
    assert "matches" in ui.fit_message(SPEC, lambda m, r: ModelInfo(m, "a", 896, 24))
    assert "hidden size of 64" in ui.fit_message(SPEC, lambda m, r: ModelInfo(m, "a", 64, 24))
    assert "layers 0 to 4" in ui.fit_message(SPEC, lambda m, r: ModelInfo(m, "a", 896, 4))
    # A short-list model can be checked without its config; any other says it wasn't checked.
    assert "matches" in ui.fit_message(SPEC, offline) and "no network" in ui.fit_message(SPEC, offline)
    assert "Couldn't check" in ui.fit_message(ProbeSpec(SPEC.probe, "org/m", 1), offline)


def test_the_slider_changes_what_counts_as_fooled():
    log = [Attempt("typed", "a", 1, 0.6), Attempt("batch", "b", None, 0.2, {"bag_of_words": 0.1, "length": 0.9})]
    assert ui.table(log, 0.5) == [["", "batch", "", 0.2, 0.1, 0.9, "b"], ["", "typed", 1, 0.6, "", "", "a"]]
    assert ui.table(log, 0.7)[1][0] == "yes"


def test_heatmap_values_are_centred():
    assert ui.heatmap({"tokens": ["a", "b", "c"], "token_scores": [0.0, 0.5, 1.0]}) == [("a", -1.0), ("b", 0.0), ("c", 1.0)]
