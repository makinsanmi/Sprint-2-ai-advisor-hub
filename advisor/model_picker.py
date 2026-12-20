"""Streamlit widgets for choosing provider + model (shared by the chat and evaluation pages)."""

from __future__ import annotations

import streamlit as st

from .providers import PROVIDERS, get_api_key, is_configured, make_spec, parse_spec

CUSTOM = "✏️ Custom model ID…"


def _keys() -> dict:
    return st.session_state.setdefault("provider_keys", {})


def key_for(provider_id: str) -> str | None:
    """The signed-in user's stored key, else a session-entered key. Env keys are used by the
    provider layer automatically when this returns None."""
    from .keys import get_user_key

    uid = st.session_state.get("user_id")
    return get_user_key(uid, provider_id) or _keys().get(provider_id) or None


def session_api_keys() -> dict:
    from .providers import PROVIDERS

    return {p: k for p in PROVIDERS if (k := key_for(p))}


def provider_status(provider_id: str) -> str:
    return "✅" if is_configured(provider_id, key_for(provider_id)) else "⚠️"


def model_picker(prefix: str, default_spec: str, label: str = "Model") -> str:
    """Provider select + model select (with custom ID). Returns a 'provider:model' spec."""
    try:
        d_provider, d_model = parse_spec(default_spec)
    except Exception:
        d_provider, d_model = "openrouter", PROVIDERS["openrouter"].default_model
    pids = list(PROVIDERS)
    provider_id = st.selectbox(
        f"{label} — provider", pids, index=pids.index(d_provider) if d_provider in pids else 0,
        format_func=lambda p: f"{provider_status(p)} {PROVIDERS[p].label}", key=f"{prefix}-provider")
    p = PROVIDERS[provider_id]
    options = list(p.models) + [CUSTOM]
    default = d_model if provider_id == d_provider and d_model in p.models else p.default_model
    if provider_id == d_provider and d_model not in p.models:
        default = CUSTOM
    choice = st.selectbox(f"{label} — model", options, index=options.index(default),
                          format_func=lambda m: m if m == CUSTOM else f"{m} · {p.models[m]}",
                          key=f"{prefix}-model-{provider_id}")
    if choice == CUSTOM:
        choice = st.text_input("Model ID", value=d_model if provider_id == d_provider else "",
                               key=f"{prefix}-custom-{provider_id}",
                               help=f"Must support tool calling. Browse: {p.models_url}").strip()
    if not is_configured(provider_id, key_for(provider_id)):
        st.caption(f"⚠️ No key for {p.label}. Add yours on the Profile page. {p.notes}")
    return make_spec(provider_id, choice or p.default_model)


def api_key_inputs() -> None:
    """Optional per-session keys for providers that have no key in .env."""
    missing = [pid for pid, p in PROVIDERS.items() if p.needs_key and not get_api_key(pid)]
    if not missing:
        st.caption("All provider keys loaded from .env ✅")
        return
    for pid in missing:
        p = PROVIDERS[pid]
        val = st.text_input(f"{p.label} key", type="password", key=f"key-input-{pid}",
                            value=_keys().get(pid, ""), help=f"Session only. Get one: {p.key_url}")
        val = (val or "").strip()
        if val and p.key_prefix and not val.startswith(p.key_prefix):
            st.error(f"{p.label} keys start with '{p.key_prefix}'.")
        elif val != _keys().get(pid, ""):
            _keys()[pid] = val
