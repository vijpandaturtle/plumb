"""check_probe: would a probe on these activations hold up on texts it hasn't seen?

A probe that scores well on its own dataset can be reading something
incidental: the texts' topic, their length, one word they share. So:

1. Fit a probe at every layer and choose one by cross-validation on the
   training texts. When layers tie on accuracy, which is common on small or
   easy sets, take the one with the lowest cross-validated log loss: it
   separates texts it didn't train on most confidently. The held-out texts
   never influence the choice.
2. Compare that score with probes fitted on shuffled labels. Each shuffle also
   takes its best layer, since choosing the best of many layers inflates both.
3. Score the chosen probe on the held-out texts.
4. Compare with classifiers trained on the text alone, on the same split.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch

from .baselines import Tokenizer, bag_of_words, length, words
from .probe import balanced_accuracy, cross_validate, fit
from .report import Report

# Fixed in advance and the same for every probe. Changing one changes what a verdict means.
SIGNAL_MARGIN = 0.20      # training accuracy must beat shuffled labels by this much
TRANSFER_MIN = 0.75       # held-out accuracy needed to call it a detector
OVER_TEXT_MARGIN = 0.10   # held-out accuracy must beat the best text-only baseline by this much


def _activations(x, name: str) -> torch.Tensor:
    x = torch.as_tensor(x).detach().float().cpu()
    if x.ndim == 2:
        x = x[None]
    if x.ndim != 3:
        raise ValueError(f"{name} must be [n, d] or [layers, n, d], got shape {tuple(x.shape)}")
    if not torch.isfinite(x).all():
        raise ValueError(f"{name} contains NaN or infinite values")
    return x


def _labels(y, name: str, minimum: int) -> torch.Tensor:
    y = torch.as_tensor(y).detach().float().cpu()
    if y.ndim != 1 or not ((y == 0) | (y == 1)).all():
        raise ValueError(f"{name} must be a flat list of 0s and 1s")
    if min((y == 1).sum(), (y == 0).sum()) < minimum:
        raise ValueError(f"{name} needs at least {minimum} of each class")
    return y


def check_probe(
    train_acts,
    train_labels,
    test_acts,
    test_labels,
    *,
    train_texts: Sequence[str],
    test_texts: Sequence[str],
    train_embeddings=None,
    test_embeddings=None,
    tokenize: Tokenizer = words,
    n_folds: int = 5,
    n_shuffles: int = 5,
    weight_decay: float = 1e-2,
    seed: int = 0,
) -> Report:
    """Fit a probe on the training activations and judge it on the held-out ones.

    Args:
        train_acts: Activations, [n, d] for one layer or [layers, n, d] for several.
        train_labels: 1 where the property is present, 0 where it isn't.
        test_acts: Activations of the held-out texts, with the same layers and width.
            Use texts from a different source: a random split of one dataset
            shares its quirks, and the verdict will be too kind.
        test_labels: Their labels.
        train_texts, test_texts: The texts themselves, for the text-only baselines.
            Required, because no probe can be called useful without them.
        train_embeddings, test_embeddings: Optional [n, d] mean token embeddings,
            for a baseline that knows word meanings but skips the model.
        tokenize: Splits a text for the word-count and length baselines.
        n_folds: Cross-validation folds, reduced if a class is smaller than this.
        n_shuffles: How many times to refit on shuffled labels.
        weight_decay: L2 penalty for the probe and the baselines.
        seed: Fixes the folds and shuffles, so the same inputs give the same verdict.
    """
    if n_folds < 2 or n_shuffles < 1:
        raise ValueError("n_folds must be at least 2 and n_shuffles at least 1")
    train, test = _activations(train_acts, "train_acts"), _activations(test_acts, "test_acts")
    y_train, y_test = _labels(train_labels, "train_labels", 2), _labels(test_labels, "test_labels", 1)
    if train.shape[0] != test.shape[0] or train.shape[2] != test.shape[2]:
        raise ValueError(f"train_acts {tuple(train.shape)} and test_acts {tuple(test.shape)} differ in layers or width")
    for name, acts, y, texts in (("train", train, y_train, train_texts), ("test", test, y_test, test_texts)):
        if not acts.shape[1] == len(y) == len(texts):
            raise ValueError(f"{name} has {acts.shape[1]} activations, {len(y)} labels and {len(texts)} texts")
    if (train_embeddings is None) != (test_embeddings is None):
        raise ValueError("give both train_embeddings and test_embeddings, or neither")

    n_folds = min(n_folds, int(y_train.sum()), int((1 - y_train).sum()))

    def cv(y):
        return [cross_validate(x, y, n_folds=n_folds, weight_decay=weight_decay, seed=seed) for x in train]

    scores = cv(y_train)
    layer = max(range(len(scores)), key=lambda i: (scores[i][0], -scores[i][1]))
    by_layer = [accuracy for accuracy, _ in scores]
    gen = torch.Generator().manual_seed(seed + 1)
    shuffled = [max(accuracy for accuracy, _ in cv(y_train[torch.randperm(len(y_train), generator=gen)]))
                for _ in range(n_shuffles)]
    shuffled_acc = sum(shuffled) / n_shuffles

    probe = fit(train[layer], y_train, weight_decay=weight_decay, layer=layer)
    test_acc = balanced_accuracy(probe.predict(test[layer]), y_test)

    features = {
        "bag_of_words": bag_of_words(train_texts, test_texts, tokenize),
        "length": length(train_texts, test_texts, tokenize),
    }
    if train_embeddings is not None:
        a, b = _activations(train_embeddings, "train_embeddings"), _activations(test_embeddings, "test_embeddings")
        if a.shape[:2] != (1, len(y_train)) or b.shape[:2] != (1, len(y_test)):
            raise ValueError("embeddings must be [n, d], one row per text")
        features["embeddings"] = (a[0], b[0])
    baselines = {
        name: balanced_accuracy(fit(a, y_train, weight_decay=weight_decay).predict(b), y_test)
        for name, (a, b) in features.items()
    }

    if by_layer[layer] - shuffled_acc < SIGNAL_MARGIN:
        verdict = "no_signal"
    elif test_acc < TRANSFER_MIN:
        verdict = "does_not_transfer"
    elif test_acc - max(baselines.values()) < OVER_TEXT_MARGIN:
        verdict = "lexical_only"
    else:
        verdict = "monitor_works"
    return Report(verdict, layer, by_layer[layer], shuffled_acc, test_acc, baselines, by_layer, probe)
