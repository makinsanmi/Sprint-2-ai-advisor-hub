"""Who is signed in (Streamlit session state) + small helpers used by every page."""

from __future__ import annotations

import streamlit as st

from . import auth
from .config import settings


def current_user() -> auth.User | None:
    if not settings.auth_required:
        if "user_id" not in st.session_state:
            st.session_state["user_id"] = auth.get_or_create_local_user().id
    uid = st.session_state.get("user_id")
    return auth.get_user(uid) if uid else None


def sign_in(user: auth.User) -> None:
    for k in list(st.session_state.keys()):      # fresh state for the new user
        del st.session_state[k]
    st.session_state["user_id"] = user.id


def sign_out() -> None:
    for k in list(st.session_state.keys()):
        del st.session_state[k]


def require_user() -> auth.User:
    user = current_user()
    if not user:
        st.stop()
    return user


def require_admin() -> auth.User:
    user = require_user()
    if not user.is_admin:
        st.error("This page is for administrators.")
        st.stop()
    return user
