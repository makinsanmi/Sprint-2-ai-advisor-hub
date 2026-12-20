"""User accounts: registration, login (bcrypt), roles, lockout, profile preferences.

The first account created becomes the admin. Passwords are SHA-256 pre-hashed then
bcrypt-hashed (avoids bcrypt's 72-byte limit); plaintext is never stored or logged.
"""

from __future__ import annotations

import base64
import hashlib
import re
from dataclasses import dataclass, field

import bcrypt

from . import db
from .security import ValidationError

USERNAME_RE = re.compile(r"^[a-z0-9][a-z0-9_.-]{2,31}$")
MAX_FAILED = 5
LOCK_WINDOW_S = 15 * 60

DEFAULT_PREFS = {
    "language": "auto",            # "auto" = reply in the language the user writes in
    "default_persona": "career",
    "default_model": "",           # empty = app default
    "response_style": "balanced",  # concise | balanced | detailed
    "expertise": "intermediate",   # beginner | intermediate | expert
    "about_me": "",                # free-text context used to personalise answers
}


@dataclass
class User:
    id: int
    username: str
    display_name: str
    role: str
    prefs: dict = field(default_factory=dict)
    quota_per_day: int | None = None
    budget_per_day: float | None = None

    @property
    def is_admin(self) -> bool:
        return self.role == "admin"


def _prehash(password: str) -> bytes:
    return base64.b64encode(hashlib.sha256(password.encode("utf-8")).digest())


def hash_password(password: str) -> str:
    return bcrypt.hashpw(_prehash(password), bcrypt.gensalt(rounds=12)).decode("ascii")


def verify_password(password: str, hashed: str) -> bool:
    try:
        return bcrypt.checkpw(_prehash(password), hashed.encode("ascii"))
    except ValueError:
        return False


def validate_password(password: str) -> None:
    if len(password) < 8:
        raise ValidationError("Password must be at least 8 characters.")
    if not re.search(r"[A-Za-z]", password) or not re.search(r"\d", password):
        raise ValidationError("Password must contain at least one letter and one number.")
    if len(password) > 256:
        raise ValidationError("Password is too long.")


def _row_to_user(row: dict) -> User:
    prefs = {**DEFAULT_PREFS, **db.loads(row.get("prefs"))}
    return User(id=row["id"], username=row["username"], display_name=row["display_name"], role=row["role"],
                prefs=prefs, quota_per_day=row.get("quota_per_day"), budget_per_day=row.get("budget_per_day"))


def user_count() -> int:
    return db.query_one("SELECT COUNT(*) AS n FROM users")["n"]


def register(username: str, password: str, display_name: str = "") -> User:
    username = (username or "").strip().lower()
    if not USERNAME_RE.match(username):
        raise ValidationError("Username: 3–32 characters, lowercase letters, numbers, '.', '_' or '-'.")
    validate_password(password)
    display_name = (display_name or username).strip()[:60]
    if db.query_one("SELECT id FROM users WHERE username = ?", (username,)):
        raise ValidationError("That username is taken.")
    role = "admin" if user_count() == 0 else "user"
    with db.tx() as conn:
        cur = conn.execute(
            "INSERT INTO users (username, display_name, password_hash, role, prefs, created_at) VALUES (?,?,?,?,?,?)",
            (username, display_name, hash_password(password), role, db.dumps(DEFAULT_PREFS), db.now()))
        uid = cur.lastrowid
    return get_user(uid)


def _recent_failures(username: str) -> int:
    row = db.query_one("SELECT COUNT(*) AS n FROM events WHERE kind = 'login_failed' AND ts > ? "
                       "AND json_extract(detail, '$.username') = ?", (db.now() - LOCK_WINDOW_S, username))
    return row["n"] if row else 0


def login(username: str, password: str) -> User:
    from .observability import log_event

    username = (username or "").strip().lower()
    if _recent_failures(username) >= MAX_FAILED:
        raise ValidationError("Too many failed attempts. Try again in 15 minutes.")
    row = db.query_one("SELECT * FROM users WHERE username = ?", (username,))
    if not row or row["disabled"] or not verify_password(password or "", row["password_hash"]):
        log_event("login_failed", status="error", detail={"username": username})
        raise ValidationError("Invalid username or password.")
    with db.tx() as conn:
        conn.execute("UPDATE users SET last_login = ? WHERE id = ?", (db.now(), row["id"]))
    log_event("login", user_id=row["id"], status="ok")
    return _row_to_user(row)


def get_user(user_id: int) -> User | None:
    row = db.query_one("SELECT * FROM users WHERE id = ?", (user_id,))
    return _row_to_user(row) if row else None


def update_prefs(user_id: int, **prefs) -> User:
    user = get_user(user_id)
    merged = {**user.prefs, **{k: v for k, v in prefs.items() if k in DEFAULT_PREFS}}
    merged["about_me"] = str(merged.get("about_me", ""))[:1000]
    with db.tx() as conn:
        conn.execute("UPDATE users SET prefs = ? WHERE id = ?", (db.dumps(merged), user_id))
    return get_user(user_id)


def update_display_name(user_id: int, name: str) -> None:
    with db.tx() as conn:
        conn.execute("UPDATE users SET display_name = ? WHERE id = ?", ((name or "").strip()[:60] or "user", user_id))


def change_password(user_id: int, old: str, new: str) -> None:
    row = db.query_one("SELECT password_hash FROM users WHERE id = ?", (user_id,))
    if not row or not verify_password(old, row["password_hash"]):
        raise ValidationError("Current password is incorrect.")
    validate_password(new)
    with db.tx() as conn:
        conn.execute("UPDATE users SET password_hash = ? WHERE id = ?", (hash_password(new), user_id))


# ---- admin -------------------------------------------------------------------
def list_users() -> list[dict]:
    return db.query("SELECT id, username, display_name, role, disabled, quota_per_day, budget_per_day, "
                    "created_at, last_login FROM users ORDER BY id")


def set_role(user_id: int, role: str) -> None:
    if role not in {"admin", "user"}:
        raise ValidationError("Role must be 'admin' or 'user'.")
    with db.tx() as conn:
        conn.execute("UPDATE users SET role = ? WHERE id = ?", (role, user_id))


def set_limits(user_id: int, quota_per_day: int | None, budget_per_day: float | None) -> None:
    with db.tx() as conn:
        conn.execute("UPDATE users SET quota_per_day = ?, budget_per_day = ? WHERE id = ?",
                     (quota_per_day, budget_per_day, user_id))


def set_disabled(user_id: int, disabled: bool) -> None:
    with db.tx() as conn:
        conn.execute("UPDATE users SET disabled = ? WHERE id = ?", (int(disabled), user_id))


def get_or_create_local_user() -> User:
    """Single-user mode (AUTH_REQUIRED=false): a built-in 'local' admin account."""
    row = db.query_one("SELECT * FROM users WHERE username = 'local'")
    if row:
        return _row_to_user(row)
    import secrets

    with db.tx() as conn:
        conn.execute("INSERT INTO users (username, display_name, password_hash, role, prefs, created_at) "
                     "VALUES ('local', 'Local user', ?, 'admin', ?, ?)",
                     (hash_password(secrets.token_urlsafe(24)), db.dumps(DEFAULT_PREFS), db.now()))
    return _row_to_user(db.query_one("SELECT * FROM users WHERE username = 'local'"))
