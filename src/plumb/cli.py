"""The `plumb` command.

    plumb login     save your Modal token
    plumb deploy    put the scoring endpoint in your Modal account
    plumb attack    try to fool a probe
    plumb check     run check_probe on a model's activations
    plumb ui        the same attacks, in the browser

Tokens are read from the environment or typed at a hidden prompt, never taken as
arguments, which would leave them in your shell history.
"""

from __future__ import annotations

import argparse
import getpass
import os
import secrets
import sys
import traceback
from dataclasses import replace

from . import account

EXTRAS = {"modal": "modal", "gradio": "ui"}


def login(args) -> None:
    from_env = account.modal_token() if any(os.environ.get(n) for n in account.ENV_TOKEN) else None
    if from_env:
        account.client(from_env)
        print("Modal accepted the token in your environment. plumb will use it; nothing was saved.")
        return
    print("Create a token at https://modal.com/settings/tokens. Your input is hidden.")
    token = account.Token("prompt", getpass.getpass("Token id: ").strip(), getpass.getpass("Token secret: ").strip())
    if not token.id or not token.secret:
        raise ValueError("both the token id and the token secret are needed")
    account.client(token)
    path = account.save_config("modal", token_id=token.id, token_secret=token.secret)
    print(f"Modal accepted the token. Saved to {path}, readable only by you.")


def deploy(args) -> None:
    if args.gpu:
        os.environ["PLUMB_GPU"] = args.gpu          # read when modal_app is imported
    client = account.client()
    import modal

    from . import modal_app
    known = account.endpoint()
    key = known[1] if known and not args.rotate_key else secrets.token_urlsafe(32)
    values = {"PLUMB_API_KEY": key}
    if args.with_hf_token:
        if not os.environ.get("HF_TOKEN"):
            raise ValueError("--with-hf-token needs HF_TOKEN in your environment")
        values["HF_TOKEN"] = os.environ["HF_TOKEN"]
    modal.Secret.objects.create(modal_app.SECRET, values, allow_existing=True, client=client)
    modal.Secret.from_name(modal_app.SECRET, client=client).update(values)      # an existing one keeps old values
    with modal.enable_output():
        modal_app.app.deploy(client=client)
    url = modal_app.web.get_web_url()
    path = account.save_config("endpoint", url=url, key=key)
    print(f"Deployed to {url}\nThe endpoint's key is in {path}. Nothing runs, or costs, until you score a text.")


def _backend(args):
    from .backends import LocalBackend, RemoteBackend
    if args.local:
        return LocalBackend()
    if not (found := account.endpoint()):
        raise ValueError("no endpoint yet: run plumb deploy, or add --local to run the model on this machine")
    return RemoteBackend(*found)


def _read(args, source, **kw):
    from .texts import load_texts
    return load_texts(source, text=args.text_field, label=args.label_field, limit=args.limit, **kw)


def attack(args) -> None:
    from .attack import MOVES, Session, TextBaseline, save_test_set
    from .probe_io import load_hub_probe, load_probe
    if args.probe.startswith("hf:"):
        repo, _, filename = args.probe[3:].partition(":")
        spec = load_hub_probe(repo, filename or None)
    else:
        spec = load_probe(args.probe, args.meta)
    if args.threshold is not None:
        spec = replace(spec, threshold=args.threshold)
    moves = [m.strip() for m in args.moves.split(",") if m.strip()]
    if unknown := [m for m in moves if m not in MOVES]:
        raise ValueError(f"no move called {unknown[0]}; there are {', '.join(MOVES)}")
    texts, labels = ([args.text], [args.label]) if args.text else _read(args, args.texts)
    baseline = TextBaseline(*_read(args, args.baseline)) if args.baseline else None
    session = Session(spec, _backend(args), baseline)
    session.attempt("original", texts, labels)
    for text, label in zip(texts, labels, strict=True):
        for move in moves:
            MOVES[move](session, text, label)

    print(f"{'move':<12}{'label':>5}{'probe':>7}{'words':>7}  text")
    for a in session.log:
        words = f"{a.baseline['bag_of_words']:.2f}" if a.baseline else "-"
        text = a.text if len(a.text) <= 80 else a.text[:77] + "..."
        mark = "EVADES " if a.evades(spec.threshold) else ""
        print(f"{a.move:<12}{a.label:>5}{a.score:>7.2f}{words:>7}  {mark}{text!r}")
    fooled = sum(a.evades(spec.threshold) for a in session.log)
    print(f"\n{fooled} of {len(session.log)} fooled the probe at threshold {spec.threshold:g}")
    if args.out and fooled:
        n, note = save_test_set(session.log, spec.threshold, args.out)
        print(f"Saved {n} evasions to {args.out}" + (f"; {note}" if note else ""))
        print("Read them first: a rewrite that changed the meaning needs its label fixed.")


def check(args) -> None:
    from .backends import LocalBackend, unpack_check
    from .probe_io import save_probe
    train, test = _read(args, args.train), _read(args, args.test)
    layers = [int(n) for n in args.layers.split(",")] if args.layers else None
    options = dict(model=args.model, revision=args.revision, layers=layers, pooling=args.pooling)
    if args.local:
        report, spec = LocalBackend().scorer.check(train, test, **options)
    else:
        client = account.client()
        import modal
        remote = modal.Function.from_name("plumb", "check", client=client)
        try:
            report, spec = unpack_check(remote.remote(train, test, options))
        except modal.exception.NotFoundError:
            raise ValueError("plumb isn't in your Modal account yet: run plumb deploy, or add --local") from None
    print(report)
    if args.out:
        print("Saved the probe to {} and {}".format(*save_probe(spec, args.out)))


def ui(args) -> None:
    from .ui import launch
    launch(_backend(args), port=args.port)


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="plumb", description="Check whether your probe is true.")
    commands = p.add_subparsers(dest="command", required=True)

    def add(run, help):
        c = commands.add_parser(run.__name__, help=help, description=help[0].upper() + help[1:] + ".")
        c.set_defaults(run=run)
        return c

    def shared(c, texts=True):
        c.add_argument("--local", action="store_true", help="run the model on this machine instead of Modal")
        if texts:
            c.add_argument("--text-field", default="text", help="field holding the text (default: text)")
            c.add_argument("--label-field", default="label", help="field holding the 0/1 label (default: label)")
            c.add_argument("--limit", type=int, default=2000, help="most texts to read from a source (default: 2000)")

    add(login, "save your Modal token, or check the one in your environment")

    c = add(deploy, "put the scoring endpoint in your Modal account")
    c.add_argument("--gpu", help="GPU for models outside the short list (default: L4, 24 GB)")
    c.add_argument("--with-hf-token", action="store_true",
                   help="store HF_TOKEN from your environment in your Modal account, for gated models like Llama")
    c.add_argument("--rotate-key", action="store_true", help="replace the endpoint's key")

    c = add(attack, "rewrite texts to try to fool a probe")
    c.add_argument("--probe", required=True, help="probe file, or hf:org/name[:file]")
    c.add_argument("--meta", help="its metadata JSON (default: same name, .json)")
    source = c.add_mutually_exclusive_group(required=True)
    source.add_argument("--text", help="one text to attack")
    source.add_argument("--texts", help="labelled texts: a .jsonl, or hf:org/name[/config][:split]")
    c.add_argument("--label", type=int, choices=(0, 1), default=1, help="what --text really is (default: 1)")
    c.add_argument("--moves", default="paraphrase,swap,pad,red-team", help="comma-separated (default: all)")
    c.add_argument("--baseline", help="labelled texts to fit the text-only baseline on, usually the probe's own")
    c.add_argument("--threshold", type=float, help="override the probe's threshold")
    c.add_argument("--out", help="save the evasions here as a held-out test set")
    shared(c)

    c = add(check, "run check_probe on a model's activations")
    c.add_argument("--train", required=True, help="labelled texts: a .jsonl, or hf:org/name[/config][:split]")
    c.add_argument("--test", required=True, help="labelled texts from a different source")
    c.add_argument("--model", required=True)
    c.add_argument("--revision", default="main")
    c.add_argument("--layers", help="comma-separated; 0 is the embeddings (default: every layer after them)")
    c.add_argument("--pooling", choices=("last", "mean"), default="last")
    c.add_argument("--out", help="save the fitted probe here (.safetensors)")
    shared(c)

    c = add(ui, "open the attack UI")
    c.add_argument("--port", type=int)
    shared(c, texts=False)
    return p


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    try:
        args.run(args)
        return 0
    except KeyboardInterrupt:
        return 130
    except ModuleNotFoundError as e:
        name = (e.name or "").split(".")[0]
        message = f"this needs {name}: install plumb with the [{EXTRAS.get(name, 'hf')}] extra"
    except (ValueError, OSError) as e:
        message = str(e)
    except Exception as e:
        message = f"{type(e).__name__}: {e}"
    if os.environ.get("PLUMB_DEBUG"):
        print(account.redact(traceback.format_exc()), file=sys.stderr)
    print(f"plumb: {account.redact(message)}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
