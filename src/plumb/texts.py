"""Labelled texts from a JSONL file or a Hugging Face dataset."""

from __future__ import annotations

import json
import re
from collections.abc import Iterable
from itertools import islice
from pathlib import Path

LIMIT = 2000        # texts read from one source, unless asked for more
_HUB = re.compile(r"hf:([\w.-]+/[\w.-]+)(?:/([\w.-]+))?(?::([\w.-]+))?")


def _label(value) -> int | None:
    if value is None:
        return None
    if value in (0, 1, "0", "1"):       # True and False are 1 and 0
        return int(value)
    raise ValueError(f"label must be 0 or 1, got {value!r:.40}")


def _jsonl(path: Path) -> Iterable[tuple[str, dict]]:
    with path.open(encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            if line.strip():
                try:
                    yield f"{path.name} line {n}", json.loads(line)
                except ValueError:
                    raise ValueError(f"{path.name} line {n} is not valid JSON") from None


def _hub(spec: str) -> Iterable[tuple[str, dict]]:
    match = _HUB.fullmatch(spec)
    if not match:
        raise ValueError(f"{spec!r} should look like hf:org/name, hf:org/name:split or hf:org/name/config:split")
    name, config, split = match.groups()
    from datasets import load_dataset  # version 5 runs no dataset code and reads no pickles
    rows = load_dataset(name, config, split=split or "train", streaming=True)
    return ((f"{name} row {n}", row) for n, row in enumerate(rows))


def load_texts(source, *, text: str = "text", label: str = "label", limit: int = LIMIT,
               labelled: bool = True) -> tuple[list[str], list[int | None]]:
    """(texts, labels) from a .jsonl path or `hf:org/name[/config][:split]`.

    `text` and `label` name the fields. With `labelled=False` a missing label comes back as None.
    """
    source = str(source)
    rows = _hub(source) if source.startswith("hf:") else _jsonl(Path(source))
    texts, labels = [], []
    for where, row in islice(rows, limit):
        if not isinstance(row, dict) or not isinstance(row.get(text), str) or not row[text].strip():
            raise ValueError(f"{where} has no text in {text!r}")
        try:
            y = _label(row.get(label))
        except ValueError as e:
            raise ValueError(f"{where}: {e}") from None
        if y is None and labelled:
            raise ValueError(f"{where} has no {label!r}")
        texts.append(row[text])
        labels.append(y)
    if not texts:
        raise ValueError(f"{source} has no texts")
    return texts, labels
