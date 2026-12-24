"""A linear probe: L2-regularised logistic regression on standardised features."""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class Probe:
    """A fitted probe. `layer` is the row of the activations it was fitted on."""

    weight: torch.Tensor
    bias: torch.Tensor
    mean: torch.Tensor
    std: torch.Tensor
    layer: int = 0

    def logits(self, x: torch.Tensor) -> torch.Tensor:
        """One score per row of `x` [n, d]; above 0 means the property is present."""
        return ((x - self.mean) / self.std) @ self.weight + self.bias

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        return self.logits(x) > 0


def fit(x: torch.Tensor, y: torch.Tensor, *, weight_decay: float = 1e-2, steps: int = 200, layer: int = 0) -> Probe:
    """Fit a probe on features `x` [n, d] and 0/1 labels `y` [n]. Deterministic."""
    mean, std = x.mean(0), x.std(0) + 1e-6
    x = (x - mean) / std
    w = torch.zeros(x.shape[1], requires_grad=True)
    b = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], max_iter=steps, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(x @ w + b, y)
        loss = loss + weight_decay * (w ** 2).sum()
        loss.backward()
        return loss

    with torch.enable_grad():
        opt.step(closure)
    return Probe(w.detach(), b.detach(), mean, std, layer)


def balanced_accuracy(pred: torch.Tensor, y: torch.Tensor) -> float:
    """Mean of the accuracy on each class, so a lopsided test set can't flatter a probe."""
    correct = pred.float() == y
    pos, neg = int((y == 1).sum()), int((y == 0).sum())
    # One division of whole numbers, so that equal scores compare as equal when layers tie.
    return (int(correct[y == 1].sum()) * neg + int(correct[y == 0].sum()) * pos) / (2 * pos * neg)


def cross_validate(x: torch.Tensor, y: torch.Tensor, *, n_folds: int, weight_decay: float,
                   seed: int) -> tuple[float, float]:
    """Balanced accuracy and log loss, each text scored by a probe that didn't train on it."""
    order = torch.randperm(len(y), generator=torch.Generator().manual_seed(seed))
    logits = torch.zeros(len(y))
    for i in range(n_folds):
        held = order[i::n_folds]
        mask = torch.ones(len(y), dtype=torch.bool)
        mask[held] = False
        logits[held] = fit(x[mask], y[mask], weight_decay=weight_decay).logits(x[held])
    loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, y).item()
    return balanced_accuracy(logits > 0, y), loss
