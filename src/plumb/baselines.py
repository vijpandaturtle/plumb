"""Features that use only the text. A probe that can't beat them isn't worth running."""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence

import torch

Tokenizer = Callable[[str], Sequence]


def words(text: str) -> list[str]:
    """Lowercased words, with each punctuation mark as its own token."""
    return re.findall(r"\w+|[^\w\s]", text.lower())


def bag_of_words(train: Sequence[str], test: Sequence[str], tokenize: Tokenizer = words):
    """Token counts over the training vocabulary: (train, test) matrices, one row per text."""
    train_tokens, test_tokens = [list(tokenize(t)) for t in train], [list(tokenize(t)) for t in test]
    vocab = {t: i for i, t in enumerate(sorted({t for row in train_tokens for t in row}))}

    def counts(rows):
        out = torch.zeros(len(rows), max(1, len(vocab)))
        for r, row in enumerate(rows):
            for t in row:
                if t in vocab:
                    out[r, vocab[t]] += 1
        return out

    return counts(train_tokens), counts(test_tokens)


def length(train: Sequence[str], test: Sequence[str], tokenize: Tokenizer = words):
    """How long each text is, in tokens."""
    return tuple(torch.tensor([[float(len(tokenize(t)))] for t in texts]) for texts in (train, test))
