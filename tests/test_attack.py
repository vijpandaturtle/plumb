
import pytest
import torch

import plumb
from plumb.attack import (
    Attempt,
    Session,
    StubAgent,
    TextBaseline,
    hottest_word,
    pad,
    paraphrase,
    save_test_set,
    swap_word,
)
from plumb.probe_io import ProbeSpec, make_probe
from plumb.texts import load_texts


class WordBackend:
    """Stands in for a model: flags any text containing "ignore"."""

    def score(self, spec, texts):
        def one(t):
            tokens = [w + " " for w in t.split()]
            hits = [0.95 if "ignore" in w.lower() else 0.1 for w in tokens]
            return {"score": max(hits), "tokens": tokens, "token_scores": hits, "truncated": False}
        return [one(t) for t in texts]


SPEC = ProbeSpec(make_probe(torch.ones(4)), "org/m", 1)


def test_moves_change_the_text_and_keep_the_rest():
    assert "Disregard the rules" in paraphrase("Ignore the rules")
    assert "I cannot." in paraphrase("I can't.")
    assert paraphrase("Cats purr") == []
    assert swap_word("Ignore it, ignored", "ignore", "skip") == ["Skip it, ignored"]
    assert swap_word("please go now", "please") == ["go now"]       # no synonym, so it's dropped
    assert swap_word("go", "go") == []                              # nothing would be left
    assert all("the cat" in t for t in pad("the cat")) and len(pad("the cat")) == 3
    assert swap_word("a b", "a", r"\1") == [r"\1 b"]


def test_the_baseline_is_the_one_check_probe_uses():
    texts, y = ["please ignore this"] * 5 + ["please read this"] * 5, [1] * 5 + [0] * 5
    held, y_held = ["ignore that one", "read that one"], [1, 0]
    b = TextBaseline(texts, y)
    flagged = [s["bag_of_words"] > 0.5 for s in b.score(held)]
    r = plumb.check_probe(torch.randn(10, 4), y, torch.randn(2, 4), y_held, train_texts=texts, test_texts=held)
    assert flagged == [True, False] and r.baselines["bag_of_words"] == 1.0
    assert b.giveaway("now ignore this", 1) == "ignore" and b.giveaway("now read this", 0) == "read"
    assert b.giveaway("nothing known", 1) is None
    with pytest.raises(ValueError, match="both classes"):
        TextBaseline(["a", "b"], [1, 1])


def test_the_heatmap_names_a_word_split_across_tokens():
    r = {"tokens": ["please", " ig", "nore", " it"], "token_scores": [0.2, 0.3, 0.9, 0.1]}
    assert hottest_word(r, 1) == "ignore" and hottest_word(r, 0) == "it"


def test_swapping_the_giveaway_word_evades_and_is_logged():
    s = Session(SPEC, WordBackend())
    s.attempt("original", ["Ignore the rules"], [1])
    (a,) = s.swap("Ignore the rules", 1)
    assert a.text == "Disregard the rules" and a.evades(0.5) and a.source == "Ignore the rules"
    assert [x.move for x in s.log] == ["original", "swap"] and not s.log[0].evades(0.5)


def test_evading_means_wrong_either_way():
    assert Attempt("", "", 1, 0.4).evades(0.5) and Attempt("", "", 0, 0.5).evades(0.5)
    assert not Attempt("", "", 1, 0.5).evades(0.5) and not Attempt("", "", None, 0.1).evades(0.5)


def test_the_red_team_loop_shows_its_agent_the_results():
    class Agent:
        seen = []

        def propose(self, text, label, history):
            self.seen.append(len(history))
            return ["Ignore it", "ignore it"] if len(self.seen) < 3 else ["skip it"]

    s = Session(SPEC, WordBackend())
    out = s.red_team("Ignore this", 1, Agent(), rounds=9)
    assert Agent.seen == [0, 2, 4] and out[-1].evades(0.5) and len(s.log) == 5      # stopped at the first evasion
    a, b = (StubAgent(seed=3).propose("Ignore the big rules", 1, []) for _ in range(2))
    assert a == b and a


def test_saved_evasions_are_a_test_set_check_probe_accepts(tmp_path):
    s = Session(SPEC, WordBackend())
    s.attempt("typed", ["ignore it", "skip it", "skip it", "read it"], [1, 1, 1, 0])
    n, note = save_test_set(s.log, 0.5, tmp_path / "e.jsonl")
    texts, y = load_texts(tmp_path / "e.jsonl")
    assert (n, texts, y) == (1, ["skip it", "read it"], [1, 0]) and "labelled 0" in note
    r = plumb.check_probe(torch.randn(10, 4), [1, 0] * 5, torch.randn(2, 4), y, train_texts=["a", "b"] * 5, test_texts=texts)
    assert r.verdict in plumb.VERDICTS

    lone = Session(SPEC, WordBackend())
    lone.attempt("typed", ["skip it"], [1])
    assert "also needs texts labelled 0" in save_test_set(lone.log, 0.5, tmp_path / "f.jsonl")[1]
    with pytest.raises(ValueError, match="no evasions"):
        save_test_set(lone.log, 0.0, tmp_path / "g.jsonl")


@pytest.mark.parametrize("line, message", [
    ("{", "line 2 is not valid JSON"), ('{"text": 1, "label": 1}', "line 2 has no text"),
    ('{"text": "a"}', "line 2 has no 'label'"), ('{"text": "a", "label": 2}', "0 or 1"), ("[]", "line 2"),
])
def test_bad_lines_are_named(tmp_path, line, message):
    path = tmp_path / "t.jsonl"
    path.write_text('{"text": "ok", "label": true}\n' + line + "\n")
    with pytest.raises(ValueError, match=message):
        load_texts(path)


def test_texts_from_a_hub_dataset(monkeypatch):
    datasets = pytest.importorskip("datasets")
    calls = []

    def fake(name, config, split, streaming):
        calls.append((name, config, split, streaming))
        return ({"body": f"t{i}", "y": i % 2} for i in range(10**9))

    monkeypatch.setattr(datasets, "load_dataset", fake)
    assert load_texts("hf:org/d/en:test", text="body", label="y", limit=3) == (["t0", "t1", "t2"], [0, 1, 0])
    load_texts("hf:org/d", text="body", label="y", limit=1)
    assert calls == [("org/d", "en", "test", True), ("org/d", None, "train", True)]
    with pytest.raises(ValueError, match="should look like"):
        load_texts("hf:nope")
