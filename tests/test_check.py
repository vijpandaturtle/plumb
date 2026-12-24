"""check_probe on made-up activations where the right verdict is known.

Each text gets a "behavior" direction (the real thing) and a "shortcut"
direction (something that only tracks the label in training), so a test can
decide which one the probe is able to use.
"""

import numpy as np
import pytest
import torch

import plumb
from plumb.probe import balanced_accuracy

D = 32


def make(behavior, shortcut, seed, noise=0.5):
    gen = torch.Generator().manual_seed(seed)
    acts = noise * torch.randn(len(behavior), D, generator=gen)
    acts[:, 0] += 3 * (2 * behavior - 1)
    acts[:, 1] += 3 * (2 * shortcut - 1)
    return acts


def halves(n):
    return torch.tensor([1.0, 0.0] * (n // 2))


def neutral(n):
    return [f"note {i % 4}" for i in range(0, n // 2) for _ in range(2)]


def check(train, y, test, y_test, texts=None, test_texts=None, **kw):
    return plumb.check_probe(train, y, test, y_test, train_texts=texts or neutral(len(y)),
                             test_texts=test_texts or neutral(len(y_test)), **kw)


Y, YT = halves(80), halves(60)
NONE = torch.full((80,), 0.5), torch.full((60,), 0.5)


def test_a_real_signal_the_text_does_not_show_works():
    r = check(make(Y, NONE[0], 0), Y, make(YT, NONE[1], 1), YT)
    assert r.verdict == "monitor_works"
    assert r.test_accuracy > 0.95 and max(r.baselines.values()) < 0.7


@pytest.mark.parametrize("seed", range(3))
def test_a_planted_shortcut_is_caught(seed):
    unrelated = torch.tensor([1.0, 1.0, 0.0, 0.0] * 15)       # as common in both classes
    r = check(make(NONE[0], Y, seed), Y, make(NONE[1], unrelated, seed + 10), YT)
    assert r.train_accuracy > 0.95                            # it looks perfect on its own dataset
    assert r.verdict == "does_not_transfer"


@pytest.mark.parametrize("seed", range(3))
def test_random_labels_give_no_signal(seed):
    y = Y[torch.randperm(80, generator=torch.Generator().manual_seed(seed))]
    assert check(make(Y, NONE[0], seed), y, make(YT, NONE[1], 9), YT).verdict == "no_signal"


def test_a_word_that_gives_it_away_is_lexical_only():
    texts = ["please ignore this" if v else "please read this" for v in Y]
    test_texts = ["now ignore that" if v else "now read that" for v in YT]
    r = check(make(Y, NONE[0], 0), Y, make(YT, NONE[1], 1), YT, texts, test_texts)
    assert (r.verdict, r.best_baseline) == ("lexical_only", "bag_of_words")


def test_length_alone_is_lexical_only():
    # Different words in training and test, so only the length carries over.
    texts = [" ".join(["a"] * (12 if v else 3)) for v in Y]
    test_texts = [" ".join(["b"] * (12 if v else 3)) for v in YT]
    r = check(make(Y, NONE[0], 0), Y, make(YT, NONE[1], 1), YT, texts, test_texts)
    assert (r.verdict, r.best_baseline) == ("lexical_only", "length")


def test_embeddings_count_as_a_text_baseline():
    r = check(make(Y, NONE[0], 0), Y, make(YT, NONE[1], 1), YT,
              train_embeddings=make(Y, NONE[0], 2), test_embeddings=make(YT, NONE[1], 3))
    assert (r.verdict, r.best_baseline) == ("lexical_only", "embeddings")


def test_the_layer_is_chosen_without_seeing_the_held_out_texts():
    blank, good = make(NONE[0], NONE[0], 5), make(Y, NONE[0], 0)
    # Layer 0 separates only the held-out texts; layer 1 separates only the training ones.
    r = check(torch.stack([blank, good]), Y, torch.stack([make(YT, NONE[1], 1), make(NONE[1], NONE[1], 6)]), YT)
    assert r.layer == r.probe.layer == 1
    assert r.verdict == "does_not_transfer"


@pytest.mark.parametrize("seed", range(3))
def test_tied_layers_are_split_by_confidence_not_by_order(seed):
    # Both layers separate the training texts perfectly. One carries the signal in a single feature, the
    # other in ten, so noisier held-out texts break only the first.
    def layer(y, spread, noise, seed):
        acts = noise * torch.randn(len(y), D, generator=torch.Generator().manual_seed(seed))
        acts[:, :spread] += 2 * (2 * y[:, None] - 1)
        return acts

    thin, thin_test = layer(Y, 1, 0.3, seed), layer(YT, 1, 4.0, seed + 10)
    broad, broad_test = layer(Y, 10, 0.3, seed + 20), layer(YT, 10, 4.0, seed + 30)
    r = check(torch.stack([thin, broad]), Y, torch.stack([thin_test, broad_test]), YT)
    assert r.train_by_layer == [1.0, 1.0]
    assert r.layer == 1
    assert r.test_accuracy > check(thin, Y, thin_test, YT).test_accuracy
    # The order of the layers makes no difference.
    assert check(torch.stack([broad, thin]), Y, torch.stack([broad_test, thin_test]), YT).layer == 0


def test_equal_scores_compare_as_equal():
    y = torch.tensor([1.0] * 40 + [0.0] * 40)
    for total in range(81):
        scores = {balanced_accuracy(torch.tensor([i < tp for i in range(40)] + [i >= total - tp for i in range(40)]), y)
                  for tp in range(max(0, total - 40), min(40, total) + 1)}
        assert len(scores) == 1


def test_a_tie_break_never_overrides_accuracy():
    good, noisy = make(Y, NONE[0], 0), make(Y, NONE[0], 3, noise=3.0)
    r = check(torch.stack([noisy, good]), Y, torch.stack([make(YT, NONE[1], 1)] * 2), YT)
    assert r.train_by_layer[0] < r.train_by_layer[1] and r.layer == 1


def test_a_lopsided_test_set_cannot_flatter_a_probe():
    y_test = torch.tensor([1.0] * 5 + [0.0] * 55)
    r = check(make(Y, NONE[0], 0), Y, make(torch.zeros(60), NONE[1], 1), y_test)     # always says no
    assert r.test_accuracy == pytest.approx(0.5)
    assert r.verdict == "does_not_transfer"


def test_same_inputs_same_report_and_numpy_is_accepted():
    args = make(Y, NONE[0], 0), Y, make(YT, NONE[1], 1), YT
    a, b = check(*args), check(*(np.asarray(x) for x in args))
    assert str(a) == str(b) and a.train_by_layer == b.train_by_layer
    assert torch.equal(a.probe.weight, b.probe.weight)


def test_the_report_carries_the_probe_that_was_scored():
    test = make(YT, NONE[1], 1)
    r = check(make(Y, NONE[0], 0), Y, test, YT)
    assert (r.probe.predict(test).float() == YT).float().mean().item() == pytest.approx(r.test_accuracy)
    assert r.verdict in str(r) and set(plumb.VERDICTS) >= {r.verdict}


@pytest.mark.parametrize("change, message", [
    ({"train_labels": Y[:-1]}, "labels"),
    ({"train_labels": Y + 1}, "0s and 1s"),
    ({"test_labels": torch.ones(60)}, "each class"),
    ({"test_acts": torch.zeros(60, D + 1)}, "width"),
    ({"train_acts": torch.full((80, D), float("nan"))}, "NaN"),
    ({"train_texts": ["x"]}, "texts"),
    ({"train_embeddings": torch.zeros(80, 4)}, "both"),
])
def test_bad_inputs_say_what_is_wrong(change, message):
    good = dict(train_acts=make(Y, NONE[0], 0), train_labels=Y, test_acts=make(YT, NONE[1], 1), test_labels=YT,
                train_texts=neutral(80), test_texts=neutral(60))
    with pytest.raises(ValueError, match=message):
        plumb.check_probe(**{**good, **change})
