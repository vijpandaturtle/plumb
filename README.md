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

## Try to fool your probe

Plumb can also run the model for you, on your own [Modal](https://modal.com) account or on this machine, and rewrite texts until the probe gets one wrong.

```bash
uv pip install -e ".[modal,ui]"      # the core still needs only torch
plumb login                          # or set MODAL_TOKEN_ID and MODAL_TOKEN_SECRET
plumb deploy                         # add --with-hf-token for Llama, using your HF_TOKEN

plumb check --model Qwen/Qwen2.5-0.5B --train train.jsonl --test held_out.jsonl --out probe.safetensors
plumb attack --probe probe.safetensors --texts held_out.jsonl --baseline train.jsonl --out evasions.jsonl
plumb check --model Qwen/Qwen2.5-0.5B --train train.jsonl --test evasions.jsonl
plumb ui                             # the same attacks in the browser, with a token heatmap
```

Add `--local` to `check`, `attack` or `ui` to skip Modal; small models run fine on a CPU. Texts are JSONL with `text` and a 0/1 `label`, or `hf:org/dataset:split`.

**Probe files.** The weights are safetensors holding `weight` [d] and optionally `bias`, `mean` and `std`, with a JSON of the same name beside them:

```json
{"model": "Qwen/Qwen2.5-0.5B", "revision": "main", "layer": 12, "pooling": "last", "threshold": 0.5}
```

`layer` counts like Hugging Face's `output_hidden_states`: 0 is the embeddings. `pooling` is `last` or `mean`, over every token including special ones, on the plain text with no chat template. A torch file works too, but it is a pickle inside, so Plumb only opens one with `weights_only=True`, on torch 2.10 or later.

**Cost.** Each model gets its own GPU container, which stops after 60 idle seconds. Activations are cached in your account, so scoring the same texts with a new probe uses only a CPU. The cache holds your texts' tokens and is never cleaned up; to clear it, run `modal volume delete plumb-activations`, then `plumb deploy` again.

**Endpoint.** `POST` `texts` (32 at most), `model`, `revision`, `layer`, `pooling` and `probe` to the URL that `plumb deploy` prints, with `Authorization: Bearer <key>`. Your token and the endpoint's key are in `~/.config/plumb/config.toml`, readable only by you.

The attack moves are simple rules, and the red-team agent is a stub to replace with your own (`plumb.attack.Agent`). Read the evasions before you test on them: a rewrite that changed the meaning needs its label fixed. They were picked for fooling one probe, so accuracy on them shows how it fails, not how often.

## What a verdict doesn't tell you

- It's only as good as your held-out texts. A random split of one dataset shares that dataset's quirks.
- The layer can still be a poor pick. On small or easy sets many layers tie in training. Plumb takes the tied layer with the lowest cross-validated log loss, which transferred at least as well as taking the earliest in all eight small checks on GPT-2 and Qwen2.5-0.5B, but it was the best tied layer in only two of the six with a real signal. More varied training texts help more than any tie-break.
- `monitor_works` doesn't mean ready for production. Plumb doesn't yet measure false-positive rates, adversarial inputs, or whether the model uses what the probe reads.

## Status

Early. The verdict rules are tested on synthetic activations with planted shortcuts, not yet on planted shortcuts in a real model. The Modal backend is tested with Modal mocked, not yet on a real deployment. Not on PyPI; to install from a clone:

```bash
uv pip install -e ".[dev]"
pytest
```

Plumb grew out of [Seesaw](https://github.com/vijpandaturtle/seesaw), which uses agents to build probes and try to break them.

## License

[Apache 2.0](LICENSE)
