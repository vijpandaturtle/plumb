import json
import pickle
import subprocess
import sys

import pytest
import torch

import plumb.probe_io as io
from plumb.probe_io import ProbeSpec, load_probe, make_probe, save_probe

META = {"model": "org/m", "layer": 3, "pooling": "mean", "threshold": 0.7}


def write(tmp_path, tensors, name="p.pt", meta=META):
    torch.save(tensors, tmp_path / name)
    (tmp_path / "p.json").write_text(json.dumps(meta))
    return tmp_path / name


def test_the_core_needs_only_torch():
    code = """
import sys
class Block:
    def find_spec(self, name, *_):
        if name.split(".")[0] in {"modal", "gradio", "transformers", "safetensors", "huggingface_hub", "datasets", "starlette"}:
            raise ImportError("not core: " + name)
sys.meta_path.insert(0, Block())
import plumb, plumb.cli, plumb.attack, plumb.serve, plumb.backends
"""
    subprocess.run([sys.executable, "-c", code], check=True)


def test_safetensors_round_trip(tmp_path):
    pytest.importorskip("safetensors")
    spec = ProbeSpec(make_probe(torch.randn(8), 0.5, torch.randn(8), torch.rand(8) + 1), "org/m", 3, "mean", "v1", 0.7)
    back = load_probe(save_probe(spec, tmp_path / "p.safetensors")[0])
    x = torch.randn(4, 8)
    assert torch.equal(spec.probe.logits(x), back.probe.logits(x))
    assert (back.model, back.layer, back.pooling, back.revision, back.threshold) == ("org/m", 3, "mean", "v1", 0.7)


@pytest.mark.skipif(tuple(map(int, torch.__version__.split(".")[:2])) < io.SAFE_TORCH, reason="torch too old for .pt")
def test_a_saved_linear_layer_is_a_probe(tmp_path):
    layer = torch.nn.Linear(8, 1)
    spec = load_probe(write(tmp_path, layer.state_dict()))
    x = torch.randn(4, 8)
    assert torch.allclose(spec.probe.logits(x), layer(x)[:, 0], atol=1e-6)


class Evil:
    def __init__(self, target):
        self.target = target

    def __reduce__(self):
        return open, (self.target, "w")


def test_a_pickle_is_never_run(tmp_path):
    marker = tmp_path / "ran"
    path = write(tmp_path, {"weight": Evil(str(marker))})
    (tmp_path / "raw.pt").write_bytes(pickle.dumps(Evil(str(marker))))
    marker.unlink(missing_ok=True)
    for p in (path, tmp_path / "raw.pt"):
        with pytest.raises(ValueError) as e:
            load_probe(p, tmp_path / "p.json")
        assert "weights_only=False" not in str(e.value)     # torch's own message suggests the unsafe way
    assert not marker.exists()


def test_torch_files_need_a_torch_without_the_known_holes(tmp_path, monkeypatch):
    path = write(tmp_path, {"weight": torch.ones(4)})
    monkeypatch.setattr(torch, "__version__", "2.9.1+cu128")
    monkeypatch.setattr(torch, "load", lambda *a, **k: pytest.fail("opened the file"))
    with pytest.raises(ValueError, match="2.10"):
        load_probe(path)


@pytest.mark.parametrize("probe, message", [
    (dict(weight=torch.ones(2, 4)), "one-output"),
    (dict(weight=[[1.0, 2.0], [3.0, 4.0]]), "one-output"),
    (dict(weight="abc"), "numbers"),
    (dict(weight=[]), "empty"),
    (dict(weight=[1.0, float("nan")]), "NaN"),
    (dict(weight=[1.0, 2.0], bias=[1.0, 2.0]), "single"),
    (dict(weight=[1.0, 2.0], mean=[1.0, 2.0, 3.0]), "mean has 3"),
    (dict(weight=[1.0, 2.0], std=[1.0, 0.0]), "above 0"),
])
def test_bad_weights_say_what_is_wrong(probe, message):
    with pytest.raises(ValueError, match=message):
        make_probe(**probe)


@pytest.mark.parametrize("change, message", [
    ({"layer": -1}, "layer"), ({"layer": True}, "layer"), ({"pooling": "max"}, "pooling"),
    ({"threshold": 2}, "threshold"), ({"revision": "../x"}, "revision"), ({"model": None}, "missing model"),
])
def test_bad_metadata_says_what_is_wrong(tmp_path, change, message):
    pytest.importorskip("safetensors")
    from safetensors.torch import save_file
    save_file({"weight": torch.ones(4)}, tmp_path / "p.safetensors")
    (tmp_path / "p.json").write_text(json.dumps({**META, **change}))
    with pytest.raises(ValueError, match=message):
        load_probe(tmp_path / "p.safetensors")


def test_a_probe_from_a_hub_repo(tmp_path, monkeypatch):
    hub = pytest.importorskip("huggingface_hub")
    pytest.importorskip("safetensors")
    save_probe(ProbeSpec(make_probe(torch.ones(4)), "org/m", 3), tmp_path / "p.safetensors")
    (tmp_path / "p.json").rename(tmp_path / "metadata.json")

    class File:
        def __init__(self, name):
            self.rfilename, self.size = name, 100

    class Api:
        def model_info(self, repo, **kw):
            return type("I", (), {"sha": "abc", "siblings": [File("p.safetensors"), File("metadata.json")]})

    monkeypatch.setattr(hub, "HfApi", Api)
    monkeypatch.setattr(hub, "hf_hub_download", lambda repo, f, revision: str(tmp_path / f) if revision == "abc" else 1 / 0)
    assert io.load_hub_probe("org/probes").width == 4
    with pytest.raises(ValueError, match="no file"):
        io.load_hub_probe("org/probes", "other.safetensors")
