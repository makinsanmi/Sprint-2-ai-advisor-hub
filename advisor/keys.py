"""API key management: per-user keys encrypted at rest (Fernet / AES-128-CBC + HMAC),
masked display, live validation, and resolution order  user key  >  .env key.

The encryption key comes from APP_SECRET_KEY; if unset, one is generated once and
stored in data/secret.key (keep that file private and out of git).
"""

from __future__ import annotations

import base64
import hashlib
import os
from functools import lru_cache

import requests
from cryptography.fernet import Fernet, InvalidToken

from . import db
from .config import settings
from .providers import PROVIDERS, get_api_key
from .security import ValidationError


@lru_cache(maxsize=1)
def _fernet() -> Fernet:
    secret = settings.app_secret_key
    if not secret:
        path = settings.data_dir / "secret.key"
        settings.data_dir.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            path.write_bytes(Fernet.generate_key())
            try:
                os.chmod(path, 0o600)
            except OSError:
                pass
        return Fernet(path.read_bytes().strip())
    try:
        return Fernet(secret.encode())
    except ValueError:  # any passphrase -> derive a valid Fernet key
        return Fernet(base64.urlsafe_b64encode(hashlib.sha256(secret.encode()).digest()))


def mask(key: str) -> str:
    return f"{key[:6]}…{key[-4:]}" if len(key) > 12 else "••••"


def validate_format(provider: str, key: str) -> str:
    if provider not in PROVIDERS or not PROVIDERS[provider].needs_key:
        raise ValidationError(f"Provider '{provider}' does not use an API key.")
    key = (key or "").strip()
    p = PROVIDERS[provider]
    if len(key) < 12 or len(key) > 300 or any(c.isspace() for c in key):
        raise ValidationError(f"That does not look like a valid {p.label} key.")
    if p.key_prefix and not key.startswith(p.key_prefix):
        raise ValidationError(f"{p.label} keys start with '{p.key_prefix}'.")
    return key


def store_key(user_id: int, provider: str, key: str) -> None:
    key = validate_format(provider, key)
    token = _fernet().encrypt(key.encode())
    t = db.now()
    with db.tx() as conn:
        conn.execute(
            "INSERT INTO api_keys (user_id, provider, ciphertext, last4, created_at, updated_at) VALUES (?,?,?,?,?,?) "
            "ON CONFLICT(user_id, provider) DO UPDATE SET ciphertext=excluded.ciphertext, last4=excluded.last4, "
            "updated_at=excluded.updated_at, last_validated=NULL, valid=NULL",
            (user_id, provider, token, key[-4:], t, t))


def get_user_key(user_id: int | None, provider: str) -> str | None:
    if user_id is None:
        return None
    row = db.query_one("SELECT ciphertext FROM api_keys WHERE user_id = ? AND provider = ?", (user_id, provider))
    if not row:
        return None
    try:
        return _fernet().decrypt(row["ciphertext"]).decode()
    except InvalidToken:
        return None  # secret changed: key unreadable, user must re-enter it


def delete_key(user_id: int, provider: str) -> None:
    with db.tx() as conn:
        conn.execute("DELETE FROM api_keys WHERE user_id = ? AND provider = ?", (user_id, provider))


def list_keys(user_id: int) -> list[dict]:
    rows = db.query("SELECT provider, last4, updated_at, last_validated, valid FROM api_keys WHERE user_id = ?",
                    (user_id,))
    return [{**r, "masked": f"••••{r['last4']}"} for r in rows]


def resolve_key(user_id: int | None, provider: str) -> str | None:
    """Key to use for a request: the user's own key first, then the server's .env key."""
    return get_user_key(user_id, provider) or (get_api_key(provider) or None)


def key_source(user_id: int | None, provider: str) -> str:
    if get_user_key(user_id, provider):
        return "your key"
    if not PROVIDERS[provider].needs_key:
        return "no key needed"
    return "server key (.env)" if get_api_key(provider) else "missing"


_CHECKS = {
    "openai": ("https://api.openai.com/v1/models", lambda k: {"Authorization": f"Bearer {k}"}),
    "openrouter": ("https://openrouter.ai/api/v1/key", lambda k: {"Authorization": f"Bearer {k}"}),
    "anthropic": ("https://api.anthropic.com/v1/models",
                  lambda k: {"x-api-key": k, "anthropic-version": "2023-06-01"}),
    "google": ("https://generativelanguage.googleapis.com/v1beta/models", lambda k: {"x-goog-api-key": k}),
}


def validate_live(user_id: int, provider: str) -> tuple[bool, str]:
    """Cheap authenticated request (lists models) — no tokens are spent."""
    key = get_user_key(user_id, provider)
    if not key:
        return False, "No key stored."
    url, headers = _CHECKS[provider]
    try:
        r = requests.get(url, headers=headers(key), timeout=15)
        ok = r.status_code == 200
        msg = "Key works ✅" if ok else f"Rejected by provider (HTTP {r.status_code})"
    except requests.RequestException as exc:
        ok, msg = False, f"Could not reach provider: {type(exc).__name__}"
    with db.tx() as conn:
        conn.execute("UPDATE api_keys SET last_validated = ?, valid = ? WHERE user_id = ? AND provider = ?",
                     (db.now(), int(ok), user_id, provider))
    return ok, msg
