# Plumb

**Check whether your probe is true.**

A probe that scores 99% on its own dataset may be reading the text's length, its topic, or one giveaway word. Plumb tests an activation probe on texts from somewhere else, compares it with classifiers that only read the text, and gives a verdict.

```python
import plumb

report = plumb.check_probe(
    train_acts, train_labels,        # activations [n, d] or [layers, n, d], and 0/1 labels
    test_acts, test_labels,          # held-out texts, from a different source
    train_texts=train_texts,
    test_texts=test_texts,
)
print(report)                        # the verdict and the numbers behind it
report.probe                         # the fitted probe
```

Collect the activations with whatever you like: TransformerLens, nnsight, or a Hugging Face hook. Plumb only needs torch.

## Verdicts

| Verdict | Rule |
|---|---|
| `no_signal` | Beats shuffled labels by less than 20 points on the training texts |
| `does_not_transfer` | Under 75% on the held-out texts |
| `lexical_only` | Transfers, but beats the best text-only baseline by less than 10 points |
| `monitor_works` | Transfers, and beats every text-only baseline by at least 10 points |

The text-only baselines are word counts and text length, plus mean token embeddings if you pass them. Accuracy is averaged over the two classes, so a lopsided test set can't flatter a probe.

## What a verdict doesn't tell you

- It's only as good as your held-out texts. A random split of one dataset shares that dataset's quirks.
- The layer can still be a poor pick. On small or easy sets many layers tie in training. Plumb takes the tied layer with the lowest cross-validated log loss, which transferred at least as well as taking the earliest in all eight small checks on GPT-2 and Qwen2.5-0.5B, but it was the best tied layer in only two of the six with a real signal. More varied training texts help more than any tie-break.
- `monitor_works` doesn't mean ready for production. Plumb doesn't yet measure false-positive rates, adversarial inputs, or whether the model uses what the probe reads.

## Status

Early. The verdict rules are tested on synthetic activations with planted shortcuts, not yet on planted shortcuts in a real model. Not on PyPI; to install from a clone:

```bash
uv pip install -e ".[dev]"
pytest
```

Plumb grew out of [Seesaw](https://github.com/vijpandaturtle/seesaw), which uses agents to build probes and try to break them.

## License

[Apache 2.0](LICENSE)
