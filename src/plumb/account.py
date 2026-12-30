"""Your Modal token and endpoint key: where they are kept, and keeping them out of any output.

The token comes from MODAL_TOKEN_ID and MODAL_TOKEN_SECRET, else plumb's config
file, else whatever Modal itself is set up with. The config file is readable
only by you. Nothing here is ever printed, and `redact` guards error messages.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

ENV_TOKEN = ("MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET")
ENV_ENDPOINT = ("PLUMB_ENDPOINT_URL", "PLUMB_ENDPOINT_KEY")


@dataclass(frozen=True)
class Token:
    source: str
    id: str = field(repr=False)
    secret: str = field(repr=False)


def config_path() -> Path:
    if path := os.environ.get("PLUMB_CONFIG"):
        return Path(path)
    return Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config") / "plumb" / "config.toml"


def read_config() -> dict[str, dict[str, str]]:
    try:
        text = config_path().read_text(encoding="utf-8")
    except FileNotFoundError:
        return {}
    try:
        return tomllib.loads(text)
    except tomllib.TOMLDecodeError:              # its message could quote the file
        raise ValueError(f"{config_path()} is not valid TOML") from None


def save_config(section: str, **values: str) -> Path:
    """Replace one section of the config file, readable only by its owner from the moment it exists."""
    config, path = read_config(), config_path()
    config[section] = values
    lines = []
    for name, entries in config.items():
        lines += [f"[{name}]", *(f"{k} = {json.dumps(v)}" for k, v in entries.items()), ""]
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent)     # mkstemp makes it 0600
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    return path


def _pair(names: tuple[str, str], section: str, keys: tuple[str, str]) -> tuple[str, str, str] | None:
    """(source, first, second) from the environment, else the config file. Half a pair is an error."""
    env = [os.environ.get(n, "").strip() for n in names]
    saved = [str(read_config().get(section, {}).get(k, "")).strip() for k in keys]
    for source, pair, labels in (("environment", env, names), (str(config_path()), saved, keys)):
        if all(pair):
            return source, *pair
        if any(pair):
            raise ValueError(f"{source} has only one of {' and '.join(labels)}; set both or neither")
    return None


def modal_token() -> Token | None:
    """Your Modal token, or None to leave it to Modal's own setup."""
    found = _pair(ENV_TOKEN, "modal", ("token_id", "token_secret"))
    return Token(*found) if found else None


def endpoint() -> tuple[str, str] | None:
    """(url, key) of the deployed endpoint."""
    found = _pair(ENV_ENDPOINT, "endpoint", ("url", "key"))
    return found[1:] if found else None


def client(token: Token | None = None):
    """A Modal client for your account, already checked against the server."""
    import modal
    token = token or modal_token()
    if token is None and not Path(modal.config.user_config_path).exists():
        raise ValueError("no Modal token: run plumb login, or set MODAL_TOKEN_ID and MODAL_TOKEN_SECRET")
    try:
        made = modal.Client.from_credentials(token.id, token.secret) if token else modal.Client.from_env()
        made.hello()
        return made
    except modal.exception.AuthError:
        raise ValueError("Modal refused the token") from None


def redact(text: str) -> str:
    """Blank out every secret plumb knows, for error messages from other libraries."""
    secrets = [os.environ.get(n, "") for n in (*ENV_TOKEN, "PLUMB_ENDPOINT_KEY", "PLUMB_API_KEY", "HF_TOKEN")]
    try:
        config = read_config()
        secrets += [str(v) for section, keys in (("modal", ("token_id", "token_secret")), ("endpoint", ("key",)))
                    for k, v in config.get(section, {}).items() if k in keys]
    except (ValueError, OSError, AttributeError):
        pass
    if "modal" in sys.modules:                  # the token may have come from Modal's own config file
        config = sys.modules["modal"].config.config
        secrets += [config[k] or "" for k in ("token_id", "token_secret")]
    for s in sorted({s.strip() for s in secrets}, key=len, reverse=True):
        if len(s) >= 4:
            text = text.replace(s, "[hidden]")
    return text
