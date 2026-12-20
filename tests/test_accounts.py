"""Authentication, API key management (encryption), per-user rate limits and budgets."""

import pytest

from advisor import auth, db, keys, quotas
from advisor.observability import log_event
from advisor.security import ValidationError


def test_first_user_is_admin_and_passwords_are_hashed(user):
    assert user.role == "admin"
    other = auth.register("second", "anotherpw9")
    assert other.role == "user"
    row = db.query_one("SELECT password_hash FROM users WHERE username = 'tester'")
    assert "passw0rd123" not in row["password_hash"] and row["password_hash"].startswith("$2")


@pytest.mark.parametrize("username,password", [("ab", "passw0rd123"), ("Bad Name", "passw0rd123"),
                                               ("valid_name", "short1"), ("valid_name", "lettersonly")])
def test_registration_validation(username, password):
    with pytest.raises(ValidationError):
        auth.register(username, password)


def test_login_and_lockout(user):
    assert auth.login("TESTER", "passw0rd123").id == user.id          # usernames are case-insensitive
    for _ in range(auth.MAX_FAILED):
        with pytest.raises(ValidationError, match="Invalid"):
            auth.login("tester", "wrong")
    with pytest.raises(ValidationError, match="Too many"):
        auth.login("tester", "passw0rd123")                            # locked even with the right password


def test_prefs_and_password_change(user):
    u = auth.update_prefs(user.id, language="es", expertise="expert", bogus="ignored")
    assert u.prefs["language"] == "es" and u.prefs["expertise"] == "expert" and "bogus" not in u.prefs
    auth.change_password(user.id, "passw0rd123", "newpassw0rd")
    assert auth.login("tester", "newpassw0rd")
    with pytest.raises(ValidationError):
        auth.change_password(user.id, "wrong", "whatever123")


def test_api_keys_encrypted_masked_and_resolved(user, monkeypatch):
    with pytest.raises(ValidationError):
        keys.store_key(user.id, "anthropic", "sk-wrongprefix-123456")
    keys.store_key(user.id, "openai", "sk-test1234567890abcd")
    raw = db.query_one("SELECT ciphertext FROM api_keys")["ciphertext"]
    assert b"sk-test" not in raw                                        # encrypted at rest
    assert keys.list_keys(user.id)[0]["masked"] == "••••abcd"
    assert keys.resolve_key(user.id, "openai") == "sk-test1234567890abcd"
    monkeypatch.setenv("OPENAI_API_KEY", "sk-server-key-000000")
    assert keys.resolve_key(user.id, "openai") == "sk-test1234567890abcd"   # user key wins
    assert keys.key_source(None, "openai") == "server key (.env)"
    keys.delete_key(user.id, "openai")
    assert keys.resolve_key(user.id, "openai") == "sk-server-key-000000"


def test_quotas(user):
    auth.set_limits(user.id, 3, 1.0)
    u = auth.get_user(user.id)
    quotas.check(u)
    for _ in range(3):
        log_event("chat", user_id=u.id, cost_usd=0.1)
    with pytest.raises(ValidationError, match="Daily limit"):
        quotas.check(u)
    auth.set_limits(user.id, 100, 0.25)
    with pytest.raises(ValidationError, match="budget"):
        quotas.check(auth.get_user(user.id))
