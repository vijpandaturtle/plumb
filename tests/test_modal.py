"""The Modal app and the CLI, with Modal's network calls replaced.

The classes are the real ones: `.local()` runs their enter hook and methods in
this process, so what's untested is Modal itself, not plumb's use of it.
"""

import json
import stat
from types import SimpleNamespace

import pytest

modal = pytest.importorskip("modal")
pytest.importorskip("transformers")
pytest.importorskip("starlette")
pytest.importorskip("httpx")

from starlette.testclient import TestClient

from plumb import account, cli, modal_app, models
from plumb.probe_io import ProbeSpec, load_probe, make_probe, save_probe

TOKEN_ID, TOKEN_SECRET, HF = "ak-verysecretid", "as-verysecretvalue", "hf_verysecret"


@pytest.fixture
def cloud(tiny_model, tmp_path, monkeypatch):
    """The app with volumes as folders and `.remote()` run in this process."""
    calls = SimpleNamespace(loads=[], runs=[], commits=0, reloads=0)

    def commit():
        calls.commits += 1

    def reload():
        calls.reloads += 1

    monkeypatch.setattr(modal_app, "weights", SimpleNamespace(commit=commit))
    monkeypatch.setattr(modal_app, "activations", SimpleNamespace(commit=commit, reload=reload))
    monkeypatch.setattr(modal_app, "ACTIVATIONS", str(tmp_path / "activations"))
    monkeypatch.setattr("huggingface_hub.snapshot_download",
                        lambda model, revision, **kw: (calls.loads.append((model, revision)), tiny_model)[1])
    info = models.describe(tiny_model, allow_local=True)
    monkeypatch.setattr(modal_app, "describe", lambda m, r: models.ModelInfo(m, "c" * 40, info.hidden_size, info.layers))
    containers, choose = {}, modal_app.model_for

    def model_for(model, revision):
        obj = containers.setdefault((model, revision), choose(model, revision))

        def remote(*args):
            calls.runs.append((model, args[1]))
            return obj.extract.local(*args)

        return SimpleNamespace(extract=SimpleNamespace(remote=remote))

    monkeypatch.setattr(modal_app, "model_for", model_for)
    monkeypatch.setenv("PLUMB_API_KEY", "k" * 32)
    return calls


def body(texts, model="Qwen/Qwen2.5-0.5B", weight=1.0):
    return {"texts": texts, "model": model, "layer": 1, "pooling": "last", "probe": {"weight": [weight] * 16}}


def test_each_model_loads_once_and_a_new_probe_stays_on_the_cpu(cloud):
    client = TestClient(modal_app.web.local(), headers={"Authorization": f"Bearer {'k' * 32}"})
    first = client.post("/", json=body(["the cat"])).json()
    assert first["revision"] == "c" * 40
    client.post("/", json=body(["the cat", "the dog"]))
    assert cloud.loads == [("Qwen/Qwen2.5-0.5B", "c" * 40)]             # the enter hook ran once
    assert cloud.runs == [("Qwen/Qwen2.5-0.5B", ["the cat"]), ("Qwen/Qwen2.5-0.5B", ["the dog"])]
    assert cloud.commits == 3 and cloud.reloads                         # weights once, activations twice
    again = client.post("/", json=body(["the cat"], weight=-1.0)).json()
    assert len(cloud.runs) == 2 and again["results"][0]["logit"] == pytest.approx(-first["results"][0]["logit"])
    client.post("/", json=body(["the cat"], model="org/other"))
    assert cloud.loads[1:] == [("org/other", "c" * 40)]
    assert client.post("/", json=body(["x"]), headers={"Authorization": ""}).status_code == 401


def test_the_app_is_set_up_to_cost_nothing_when_idle():
    options = modal_app._gpu()
    assert options["min_containers"] == 0 and options["scaledown_window"] <= 60 and options["max_containers"] == 1
    assert set(modal_app.CLASSES) == set(models.SHORT_LIST)


@pytest.mark.parametrize("model", [*models.SHORT_LIST, "org/other"])
def test_every_model_reaches_a_class_that_loads_it(cloud, model):
    scorer = modal_app.scorer()
    scorer.activations(scorer.describe(model, "main"), ["the cat"], [1])
    assert cloud.loads == [(model, "c" * 40)]


def test_check_runs_in_modal_and_returns_plain_data(cloud):
    texts = [f"{a} {b}" for a in ("the", "a", "please") for b in ("cat", "dog", "ignore", "read")]
    y = [int(t.endswith(("ignore", "read"))) for t in texts]
    out = modal_app.check.local((texts, y), (texts, y), {"model": "org/m", "layers": [1, 2]})
    assert json.loads(json.dumps(out))["report"]["verdict"]


# ---- the CLI ----

@pytest.fixture
def fake_modal(monkeypatch):
    seen = SimpleNamespace(credentials=[], secrets=[], deployed=[])

    class Client:
        @staticmethod
        def from_credentials(*pair):
            seen.credentials.append(pair)
            return Client()

        def hello(self):
            pass

    class Objects:
        def create(self, name, values, **kw):
            seen.secrets.append(values)

    fake_secret = SimpleNamespace(objects=Objects(), from_name=lambda name, client: SimpleNamespace(update=seen.secrets.append))
    monkeypatch.setattr(modal, "Client", Client)
    monkeypatch.setattr(modal, "Secret", fake_secret)
    monkeypatch.setattr(modal_app.app, "deploy", lambda client: seen.deployed.append(client), raising=False)
    monkeypatch.setattr(modal_app, "web", SimpleNamespace(get_web_url=lambda: "https://me--plumb-web.modal.run"))
    return seen


def no_secrets(capsys, caplog, *more):
    out = capsys.readouterr()
    text = out.out + out.err + caplog.text
    for s in (TOKEN_ID, TOKEN_SECRET, HF, *more):
        assert s not in text
    return text


def test_login_then_deploy_uses_your_token_and_never_shows_it(fake_modal, monkeypatch, capsys, caplog):
    caplog.set_level("DEBUG")
    answers = iter([TOKEN_ID, TOKEN_SECRET])
    monkeypatch.setattr("getpass.getpass", lambda prompt: next(answers))
    assert cli.main(["login"]) == 0
    assert stat.S_IMODE(account.config_path().stat().st_mode) == 0o600
    assert cli.main(["deploy"]) == 0
    assert set(fake_modal.credentials) == {(TOKEN_ID, TOKEN_SECRET)} and len(fake_modal.deployed) == 1
    url, key = account.endpoint()
    assert url.startswith("https://") and fake_modal.secrets[-1] == {"PLUMB_API_KEY": key} and len(key) >= 32
    assert "https://me--plumb-web.modal.run" in no_secrets(capsys, caplog, key)
    assert account.modal_token().id == TOKEN_ID                 # saving the endpoint kept the token

    assert cli.main(["deploy"]) == 0 and account.endpoint()[1] == key
    monkeypatch.setenv("HF_TOKEN", HF)
    assert cli.main(["deploy", "--rotate-key", "--with-hf-token"]) == 0
    assert account.endpoint()[1] != key and fake_modal.secrets[-1]["HF_TOKEN"] == HF
    no_secrets(capsys, caplog, account.endpoint()[1])


def test_the_environment_wins_and_is_not_written_down(fake_modal, monkeypatch, capsys, caplog):
    account.save_config("modal", token_id="ak-old", token_secret="as-old")
    monkeypatch.setenv("MODAL_TOKEN_ID", TOKEN_ID)
    with pytest.raises(ValueError, match="only one"):
        account.modal_token()
    monkeypatch.setenv("MODAL_TOKEN_SECRET", TOKEN_SECRET)
    assert cli.main(["login"]) == 0
    assert fake_modal.credentials == [(TOKEN_ID, TOKEN_SECRET)]
    assert TOKEN_SECRET not in account.config_path().read_text()
    no_secrets(capsys, caplog)


@pytest.mark.parametrize("debug", ["", "1"])
def test_an_error_quoting_the_token_is_blanked(fake_modal, monkeypatch, capsys, caplog, debug):
    account.save_config("modal", token_id=TOKEN_ID, token_secret=TOKEN_SECRET)
    monkeypatch.setenv("PLUMB_DEBUG", debug)

    def fail(client):
        raise RuntimeError(f"bad credentials {TOKEN_ID}:{TOKEN_SECRET}")

    monkeypatch.setattr(modal_app.app, "deploy", fail, raising=False)
    assert cli.main(["deploy"]) == 1
    assert "[hidden]" in no_secrets(capsys, caplog)
    assert TOKEN_SECRET not in repr(account.modal_token())


def test_without_a_token_it_says_how_to_get_one(monkeypatch, capsys):
    assert cli.main(["deploy"]) == 1
    assert "plumb login" in capsys.readouterr().err


def test_attack_and_check_from_the_command_line(tiny_model, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("HOME", str(tmp_path))
    words = ("cat", "dog", "ignore", "read")
    train = tmp_path / "train.jsonl"
    train.write_text("".join(json.dumps({"text": f"{a} {b}", "label": int(b in words[2:])}) + "\n"
                             for a in ("the", "a", "please", "now") for b in words))
    probe, saved = tmp_path / "p.safetensors", tmp_path / "evasions.jsonl"
    assert cli.main(["check", "--local", "--model", tiny_model, "--train", str(train), "--test", str(train),
                     "--layers", "1,2", "--out", str(probe)]) == 0
    assert load_probe(probe).model == tiny_model
    assert cli.main(["attack", "--local", "--probe", str(probe), "--texts", str(train), "--baseline", str(train),
                     "--out", str(saved)]) == 0
    out = capsys.readouterr().out
    assert "fooled the probe" in out and "EVADES" in out and saved.exists()
    assert cli.main(["check", "--local", "--model", tiny_model, "--train", str(train), "--test", str(saved),
                     "--layers", "1"]) == 0


def test_attack_without_an_endpoint_points_to_deploy(tmp_path, capsys):
    path, _ = save_probe(ProbeSpec(make_probe([1.0] * 16), "org/m", 1), tmp_path / "p.safetensors")
    assert cli.main(["attack", "--probe", str(path), "--text", "x"]) == 1
    assert "plumb deploy" in capsys.readouterr().err
