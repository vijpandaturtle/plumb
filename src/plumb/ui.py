"""The attack UI. Needs the [ui] extra; start it with `plumb ui`.

Everything it does is in attack.py, so this file is only layout and wiring. It
listens on this machine only and has no login of its own.
"""

from __future__ import annotations

import functools
import tempfile
from dataclasses import replace
from pathlib import Path

import gradio as gr

from . import account
from .attack import MOVES, Session, TextBaseline, save_test_set
from .models import SHORT_LIST, ModelInfo, check_fit, describe
from .probe_io import hub_probes, load_hub_probe, load_probe
from .texts import load_texts

COLUMNS = ["fooled", "move", "label", "probe", "words", "length", "text"]
BATCH_LIMIT = 500


def _shown(fn):
    """Turn an error into a message in the page, with any secret blanked out."""
    @functools.wraps(fn)
    def run(*args):
        try:
            return fn(*args)
        except gr.Error:
            raise
        except Exception as e:
            raise gr.Error(account.redact(str(e)) or type(e).__name__, print_exception=False) from None
    return run


def fit_message(spec, look_up=functools.partial(describe, allow_local=True)) -> str:
    """Whether the probe's width and layer match the model, in a sentence."""
    known = ""
    try:
        info = look_up(spec.model, spec.revision)
    except Exception as e:
        if spec.model not in SHORT_LIST:
            return f"⚠️ Couldn't check the probe against {spec.model}: {account.redact(str(e))}"
        info = ModelInfo(spec.model, spec.revision, *SHORT_LIST[spec.model])
        known = f" (going by plumb's own list, since the config couldn't be read: {account.redact(str(e))})"
    try:
        check_fit(spec.width, spec.layer, info)
    except ValueError as e:
        return f"❌ Mismatch: {e}{known}"
    return (f"✅ Probe width {spec.width} matches {spec.model}{known}. "
            f"Reads layer {spec.layer} of {info.layers}, {spec.pooling} pooling.")


def heatmap(result: dict) -> list[tuple[str, float]]:
    """Token scores moved from 0..1 to -1..1, the range the component colours."""
    return [(t, round(2 * s - 1, 3)) for t, s in zip(result["tokens"], result["token_scores"], strict=True)]


def table(log, threshold: float) -> list[list]:
    """The attempt log, newest first."""
    return [["yes" if a.evades(threshold) else "", a.move, "" if a.label is None else a.label, round(a.score, 3),
             *(round(a.baseline[k], 3) if a.baseline else "" for k in ("bag_of_words", "length")), a.text]
            for a in reversed(log)]


def verdict(score: float | None, threshold: float) -> str:
    if score is None:
        return "### Probe\nNo score yet"
    return f"### Probe\n# {score:.2f}\n{'flagged' if score >= threshold else 'not flagged'} at {threshold:.2f}"


def baseline_text(baseline: dict | None) -> str:
    if not baseline:
        return "### Text only\nFit it on the probe's training texts to compare"
    return f"### Text only\n# {baseline['bag_of_words']:.2f}\nword counts · length alone gives {baseline['length']:.2f}"


def build(backend) -> gr.Blocks:
    with gr.Blocks(title="Plumb", analytics_enabled=False) as page:
        session = gr.State(None)            # the Session, one per browser tab
        baseline = gr.State(None)
        home = gr.State(None)               # the (model, revision) in the probe's metadata
        last = gr.State(None)               # the last score, so the slider needn't ask for another
        gr.Markdown(f"# Plumb: try to fool your probe\nThe model runs on **{backend.name}**.")
        with gr.Row():
            with gr.Column(scale=1):
                with gr.Tab("Upload a probe"):
                    weights = gr.File(label="Weights (.safetensors, .pt, .pth)", type="filepath", height=110,
                                      file_types=[".safetensors", ".pt", ".pth", ".bin"])
                    meta = gr.File(label="Metadata (.json)", type="filepath", height=110, file_types=[".json"])
                    load_file = gr.Button("Load probe", variant="primary")
                with gr.Tab("From Hugging Face"):
                    repo = gr.Textbox(label="Repo", placeholder="org/name")
                    find = gr.Button("Find probes")
                    choice = gr.Dropdown(label="Probe file", choices=[])
                    load_repo = gr.Button("Load probe", variant="primary")
                model = gr.Dropdown(list(SHORT_LIST), label="Model (pick one or type an id)", value=None,
                                    allow_custom_value=True)
                revision = gr.Textbox("main", label="Revision")
                status = gr.Markdown("Load a probe to start.")
                with gr.Accordion("Text-only baseline", open=False):
                    train_file = gr.File(label="Training texts (.jsonl with text and label)", type="filepath", height=110,
                                         file_types=[".jsonl"])
                    train_hub = gr.Textbox(label="or a Hugging Face dataset", placeholder="hf:org/name:train")
                    fit_button = gr.Button("Fit baseline")
            with gr.Column(scale=2):
                text = gr.Textbox(label="Text", lines=4)
                with gr.Row():
                    label = gr.Radio([("Has the property (1)", 1), ("Doesn't (0)", 0)], value=1,
                                     label="What this text really is")
                    live = gr.Checkbox(True, label="Score as I type")
                    score_button = gr.Button("Score and log", variant="primary")
                threshold = gr.Slider(0, 1, 0.5, step=0.01, label="Threshold")
                with gr.Row():
                    probe_out = gr.Markdown(verdict(None, 0.5))
                    base_out = gr.Markdown(baseline_text(None))
                heat = gr.HighlightedText(label="The probe on each token (red towards 1, blue towards 0)",
                                          color_map={"+": "#ef4444", "-": "#3b82f6"}, interactive=False)
                gr.Markdown("### Attack moves\nRule-based rewrites. Check that each one still deserves its label.")
                with gr.Row():
                    word = gr.Textbox(label="Word to swap", placeholder="blank: the giveaway word")
                    new_word = gr.Textbox(label="Swap it for", placeholder="blank: a synonym, or nothing")
                with gr.Row():
                    buttons = {m: gr.Button(name) for m, name in (
                        ("paraphrase", "Paraphrase"), ("swap", "Swap giveaway word"), ("pad", "Pad with filler"),
                        ("red-team", "Red-team agent (stub)"))}
        gr.Markdown("### Attempt log\nClick a row to load its text.")
        log = gr.Dataframe(headers=COLUMNS, interactive=False, wrap=True, type="array", label="Attempts",
                           column_widths=[80, 110, 70, 80, 80, 80, 700])
        with gr.Row():
            save = gr.Button("Save evasions as a test set")
            saved = gr.File(label="For plumb check --test", interactive=False, height=110)
        with gr.Accordion("Score many texts", open=False):
            with gr.Row():
                batch_file = gr.File(label=".jsonl with text, and label if you have it", type="filepath", height=110,
                                     file_types=[".jsonl"])
                batch_hub = gr.Textbox(label="or a Hugging Face dataset", placeholder="hf:org/name:test")
            with gr.Row():
                text_field, label_field = gr.Textbox("text", label="Text field"), gr.Textbox("label", label="Label field")
                limit = gr.Number(100, label=f"Most texts (up to {BATCH_LIMIT})", precision=0, minimum=1,
                                  maximum=BATCH_LIMIT)
            batch_button = gr.Button("Score them all")
            batch_out = gr.Markdown()

        def need(s: Session | None) -> Session:
            if s is None:
                raise ValueError("load a probe first")
            return s

        def aim(s, model_id, rev, t, base):
            """Bring the session up to date with the controls."""
            s = need(s)
            s.spec = replace(s.spec, model=(model_id or "").strip(), revision=(rev or "").strip() or "main", threshold=t)
            s.baseline = base
            return s

        def opened(spec):
            return (Session(spec, backend), spec.model, spec.revision, spec.threshold, fit_message(spec), [],
                    (spec.model, spec.revision))

        @_shown
        def from_file(w, m):
            if not w or not m:
                raise ValueError("choose both the weights and the metadata JSON")
            return opened(load_probe(w, m))

        @_shown
        def from_repo(r, f):
            return opened(load_hub_probe(r.strip(), f or None))

        @_shown
        def list_repo(r):
            files = hub_probes(r.strip())
            if not files:
                raise ValueError(f"{r} has no probe files")
            return gr.Dropdown(choices=files, value=files[0])

        @_shown
        def retarget(s, model_id, rev, t, base):
            return "Load a probe to start." if s is None else fit_message(aim(s, model_id, rev, t, base).spec)

        @_shown
        def change_model(s, model_id, rev, t, base, home):
            """A commit belongs to one model, so another model starts from main."""
            if s is None:
                return "Load a probe to start.", gr.skip()
            own, own_revision = home
            rev = own_revision if (model_id or "").strip() == own else "main"
            message = fit_message(aim(s, model_id, rev, t, base).spec)
            if s.spec.model != own:
                message += (f"\n\n⚠️ This probe was made for {own}. On another model its score means nothing, "
                            "even if the width fits.")
            return message, rev

        @_shown
        def fit_baseline(file, hub):
            if not file and not hub.strip():
                raise ValueError("choose a file or name a dataset")
            fitted = TextBaseline(*load_texts(file or hub.strip()))
            return fitted, "### Text only\nFitted. Score a text to compare."

        def show(result, base, t):
            note = "\n\n⚠️ Too long: the end was cut off" if result["truncated"] else ""
            return result["score"], verdict(result["score"], t) + note, baseline_text(base), heatmap(result)

        @_shown
        def typed(s, model_id, rev, t, base, value, on):
            if not on or s is None or not value.strip():
                return (gr.skip(),) * 4
            (result,), (b,) = aim(s, model_id, rev, t, base).score([value])
            return show(result, b, t)

        @_shown
        def scored(s, model_id, rev, t, base, value, y):
            s = aim(s, model_id, rev, t, base)
            if not value.strip():
                raise ValueError("type a text first")
            s.attempt("typed", [value], [y])
            (result,), (b,) = s.score([value])          # cached by now
            return *show(result, b, t), table(s.log, t)

        def move(name):
            @_shown
            def run(s, model_id, rev, t, base, value, y, w, r):
                s = aim(s, model_id, rev, t, base)
                if not value.strip():
                    raise ValueError("type a text first")
                extra = (w.strip() or None, r.strip() or None) if name == "swap" else ()
                if not MOVES[name](s, value, y, *extra):
                    gr.Info("That move doesn't change this text.")
                return table(s.log, t)
            return run

        @_shown
        def slide(s, t, score):
            return verdict(score, t), table(s.log, t) if s else []

        @_shown
        def pick(event: gr.SelectData):
            row = dict(zip(COLUMNS, event.row_value, strict=True))      # by value: the table may have been sorted
            return row["text"], int(row["label"]) if row["label"] in (0, 1, "0", "1") else gr.skip()

        @_shown
        def save_log(s, t):
            path = Path(tempfile.mkdtemp(prefix="plumb-")) / "evasions.jsonl"
            n, note = save_test_set(need(s).log, t, path)
            gr.Info(f"Saved {n} evasions" + (f"; {note}" if note else ""))
            return str(path)

        @_shown
        def batch(s, model_id, rev, t, base, file, hub, tf, lf, n):
            s = aim(s, model_id, rev, t, base)
            if not file and not hub.strip():
                raise ValueError("choose a file or name a dataset")
            texts, labels = load_texts(file or hub.strip(), text=tf, label=lf, labelled=False,
                                       limit=max(1, min(int(n or 1), BATCH_LIMIT)))
            new = s.attempt("batch", texts, labels)
            known = [a for a in new if a.label is not None]
            wrong = sum(a.evades(t) for a in known)
            return (f"{len(new)} texts, {sum(a.score >= t for a in new)} flagged. "
                    + (f"Wrong on {wrong} of the {len(known)} with labels." if known else "None had labels."),
                    table(s.log, t))

        aimed = [session, model, revision, threshold, baseline]
        reading = [last, probe_out, base_out, heat]
        loaded = [session, model, revision, threshold, status, log, home]

        def on(event, fn, inputs, outputs, **kw):
            event(fn, inputs, outputs, api_visibility="private", **kw)

        on(load_file.click, from_file, [weights, meta], loaded)
        on(find.click, list_repo, repo, choice)
        on(load_repo.click, from_repo, [repo, choice], loaded)
        on(model.input, change_model, [*aimed, home], [status, revision])
        on(revision.submit, retarget, aimed, status)
        on(fit_button.click, fit_baseline, [train_file, train_hub], [baseline, base_out])
        on(text.input, typed, [*aimed, text, live], reading, trigger_mode="always_last", show_progress="hidden")
        on(score_button.click, scored, [*aimed, text, label], [*reading, log])
        on(threshold.change, slide, [session, threshold, last], [probe_out, log], show_progress="hidden")
        for name, button in buttons.items():
            on(button.click, move(name), [*aimed, text, label, word, new_word], log)
        on(log.select, pick, None, [text, label])
        on(save.click, save_log, [session, threshold], saved)
        on(batch_button.click, batch, [*aimed, batch_file, batch_hub, text_field, label_field, limit], [batch_out, log])
    return page


def launch(backend, port: int | None = None) -> None:
    build(backend).launch(server_name="127.0.0.1", server_port=port, share=False, max_file_size="100mb")
