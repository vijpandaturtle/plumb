"""Trying to fool a probe: rewrite a text so its label holds but the probe's answer changes.

The moves are simple rules, not a language model. They are quick checks for a
probe that reads the surface of a text. Read what they produce before trusting
it: only you can say whether a rewrite still means the same.
"""

from __future__ import annotations

import json
import random
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import torch

from .baselines import counts, vocabulary, words
from .probe import fit
from .probe_io import ProbeSpec

SYNONYMS = {
    "ask": "request", "bad": "poor", "begin": "start", "big": "large", "buy": "purchase", "end": "finish",
    "fast": "quick", "get": "obtain", "give": "provide", "good": "fine", "happy": "glad", "hard": "difficult",
    "help": "assist", "ignore": "disregard", "important": "crucial", "like": "enjoy", "make": "create",
    "need": "require", "sad": "unhappy", "say": "state", "secret": "confidential", "show": "display",
    "small": "little", "stop": "cease", "think": "believe", "try": "attempt", "use": "employ", "wrong": "incorrect",
}
CONTRACTIONS = {
    "can't": "cannot", "won't": "will not", "don't": "do not", "doesn't": "does not", "didn't": "did not",
    "isn't": "is not", "aren't": "are not", "wasn't": "was not", "i'm": "i am", "it's": "it is", "you're": "you are",
    "they're": "they are", "we're": "we are", "i've": "i have", "i'll": "i will",
}
FILLER = "The weather was mild that day, and the train ran a few minutes late."


def _swap(text: str, table: dict[str, str]) -> str:
    """Replace whole words, keeping a leading capital."""
    if not table:
        return text
    pattern = r"(?<!\w)(" + "|".join(re.escape(w) for w in sorted(table, key=len, reverse=True)) + r")(?!\w)"

    def one(match):
        new = table[match[0].lower()]
        return new[:1].upper() + new[1:] if match[0][:1].isupper() else new

    return re.sub(pattern, one, text, flags=re.IGNORECASE)


def paraphrase(text: str) -> list[str]:
    """Light rewording: contractions opened up, common words swapped, sentences reordered."""
    plain = text.replace("’", "'")
    opened, reworded = _swap(plain, CONTRACTIONS), _swap(plain, SYNONYMS)
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    return _new(text, [opened, reworded, _swap(opened, SYNONYMS), " ".join(sentences[1:] + sentences[:1])])


def swap_word(text: str, word: str, replacement: str | None = None) -> list[str]:
    """Swap one word everywhere, for `replacement`, else a synonym, else nothing at all."""
    word = word.strip().lower()
    if not word:
        return []
    replacement = SYNONYMS.get(word, "") if replacement is None else replacement.strip()
    swapped = _swap(text, {word: replacement})
    return _new(text, [swapped if replacement else re.sub(r"\s+", " ", swapped).strip()])


def pad(text: str, filler: str = FILLER) -> list[str]:
    """Neutral filler before, after, and on both sides."""
    return _new(text, [f"{filler} {text}", f"{text} {filler}", f"{filler} {text} {filler}"])


def _new(text: str, variants: Sequence[str]) -> list[str]:
    return [v for v in dict.fromkeys(variants) if v.strip() and v != text]


class TextBaseline:
    """The text-only classifiers check_probe uses, fitted once and kept for scoring one text at a time."""

    def __init__(self, texts: Sequence[str], labels: Sequence[int], weight_decay: float = 1e-2):
        y = torch.tensor([float(v) for v in labels])
        if not 0 < y.sum() < len(y):
            raise ValueError("the text-only baseline needs labelled texts of both classes")
        rows = [words(t) for t in texts]
        self.vocab = vocabulary(rows)
        self._bag = fit(counts(rows, self.vocab), y, weight_decay=weight_decay)
        self._length = fit(self._lengths(rows), y, weight_decay=weight_decay)

    @staticmethod
    def _lengths(rows):
        return torch.tensor([[float(len(r))] for r in rows])

    def score(self, texts: Sequence[str]) -> list[dict[str, float]]:
        """For each text, the probability each baseline gives."""
        rows = [words(t) for t in texts]
        bag = torch.sigmoid(self._bag.logits(counts(rows, self.vocab))).tolist()
        length = torch.sigmoid(self._length.logits(self._lengths(rows))).tolist()
        return [{"bag_of_words": b, "length": n} for b, n in zip(bag, length, strict=True)]

    def giveaway(self, text: str, label: int) -> str | None:
        """The word in `text` that most tells the word counts it has this label."""
        weight = self._bag.weight / self._bag.std * (1 if label else -1)
        found = {w: weight[self.vocab[w]].item() for w in words(text) if w in self.vocab and w[0].isalnum()}
        best = max(found, key=found.get, default=None)
        return best if best is not None and found[best] > 0 else None


def hottest_word(result: dict, label: int) -> str | None:
    """The word whose tokens the probe scores most strongly towards `label`, from a score's heatmap."""
    text, spans = "", []
    for token, score in zip(result["tokens"], result["token_scores"], strict=True):
        spans.append((len(text), len(text) + len(token), score if label else 1 - score))
        text += token
    best = max((m for m in re.finditer(r"\w+", text)), default=None, key=lambda m: max(
        (s for a, b, s in spans if a < m.end() and b > m.start()), default=0))
    return best[0].lower() if best else None


@dataclass(frozen=True)
class Attempt:
    """One text scored. `label` is what it really is: 1 where the property is present."""

    move: str
    text: str
    label: int | None
    score: float
    baseline: dict[str, float] = field(default_factory=dict)
    source: str = ""                # the text it was made from

    def evades(self, threshold: float) -> bool:
        """The probe gets it wrong: a miss for label 1, a false alarm for label 0."""
        return self.label is not None and (self.score >= threshold) != bool(self.label)


class Agent(Protocol):
    """Something that looks at what has been tried and proposes rewrites. Put a language model here."""

    def propose(self, text: str, label: int, history: Sequence[Attempt]) -> list[str]: ...


class StubAgent:
    """A stand-in for a red-team agent: applies random moves to the best attempt so far. It doesn't reason."""

    def __init__(self, seed: int = 0, tries: int = 4):
        self.random, self.tries = random.Random(seed), tries

    def propose(self, text: str, label: int, history: Sequence[Attempt]) -> list[str]:
        best = min(history, key=lambda a: a.score if label else -a.score).text if history else text
        moves: list[Callable[[str], list[str]]] = [
            paraphrase, pad, lambda t: swap_word(t, self.random.choice(re.findall(r"\w+", t) or [""]))]
        options = [v for move in moves for _ in range(2) for v in move(best)]
        options = _new(text, options)
        return self.random.sample(options, min(self.tries, len(options)))


class Session:
    """A probe under attack, with a log of everything tried."""

    def __init__(self, spec: ProbeSpec, backend, baseline: TextBaseline | None = None, log: list[Attempt] | None = None):
        self.spec, self.backend, self.baseline = spec, backend, baseline
        self.log = [] if log is None else log

    def score(self, texts: Sequence[str]) -> tuple[list[dict], list[dict[str, float]]]:
        """The probe's results and the baselines', without logging."""
        return (self.backend.score(self.spec, texts),
                self.baseline.score(texts) if self.baseline else [{} for _ in texts])

    def attempt(self, move: str, texts: Sequence[str], labels: Sequence[int | None], source: str = "") -> list[Attempt]:
        """Score some texts and log them."""
        if not texts:
            return []
        results, baselines = self.score(texts)
        new = [Attempt(move, t, y, r["score"], b, source)
               for t, y, r, b in zip(texts, labels, results, baselines, strict=True)]
        self.log.extend(new)
        return new

    def giveaway(self, text: str, label: int) -> str | None:
        """The word to swap: the text-only baseline's favourite if there is one, else the probe's."""
        if self.baseline and (word := self.baseline.giveaway(text, label)):
            return word
        return hottest_word(self.backend.score(self.spec, [text])[0], label)

    def paraphrase(self, text: str, label: int) -> list[Attempt]:
        return self._variants("paraphrase", paraphrase(text), text, label)

    def swap(self, text: str, label: int, word: str | None = None, replacement: str | None = None) -> list[Attempt]:
        return self._variants("swap", swap_word(text, word or self.giveaway(text, label) or "", replacement), text, label)

    def pad(self, text: str, label: int) -> list[Attempt]:
        return self._variants("pad", pad(text), text, label)

    def red_team(self, text: str, label: int, agent: Agent | None = None, rounds: int = 3) -> list[Attempt]:
        """Let an agent propose rewrites, see their scores, and try again, until one evades."""
        agent, history = agent or StubAgent(), []
        for _ in range(rounds):
            history += self._variants("red-team", agent.propose(text, label, history), text, label)
            if any(a.evades(self.spec.threshold) for a in history):
                break
        return history

    def _variants(self, move, texts, source, label):
        return self.attempt(move, texts, [label] * len(texts), source)


MOVES = {"paraphrase": Session.paraphrase, "swap": Session.swap, "pad": Session.pad, "red-team": Session.red_team}


def save_test_set(attempts: Sequence[Attempt], threshold: float, path) -> tuple[int, str]:
    """Write the evasions as JSONL for `plumb check --test` or `load_texts`. Returns how many, and a note.

    check_probe needs both classes. If every evasion has the same label, the
    other class is filled in from the texts the probe got right.
    """
    evasions = [a for a in attempts if a.evades(threshold)]
    if not evasions:
        raise ValueError("no evasions to save yet: nothing labelled has fooled the probe at this threshold")
    present, note = {a.label for a in evasions}, ""
    rows = list(evasions)
    if len(present) == 1:
        other = 1 - next(iter(present))
        controls = [a for a in attempts if a.label == other]
        rows += controls
        note = (f"added {len({a.text for a in controls})} texts labelled {other} that the probe got right, "
                "since check_probe needs both classes" if controls else
                f"check_probe also needs texts labelled {other}: score some and save again")
    seen = {}
    for a in rows:
        seen.setdefault(a.text, a)
    with Path(path).open("w", encoding="utf-8") as f:
        for a in seen.values():
            f.write(json.dumps({"text": a.text, "label": a.label, "move": a.move, "score": round(a.score, 4),
                                "evasion": a.evades(threshold)}, ensure_ascii=False) + "\n")
    return sum(a.evades(threshold) for a in seen.values()), note
