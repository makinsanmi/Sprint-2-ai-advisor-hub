"""Sign in / create account."""

import streamlit as st

from advisor import auth, session
from advisor.config import settings
from advisor.security import ValidationError
from advisor.ui import inject_css

inject_css("#4F46E5")
st.markdown("""<style>[data-testid="stSidebar"]{display:none;}</style>""", unsafe_allow_html=True)

_, mid, _ = st.columns([1, 1.25, 1])
with mid:
    st.markdown("""<div class="hero"><h1>🧠 AI Advisor Hub</h1>
<p>Specialist AI assistants with cited answers, live data tools and your own knowledge bases.</p></div>""",
                unsafe_allow_html=True)
    first_run = auth.user_count() == 0
    tabs = st.tabs(["Sign in", "Create account"] if settings.allow_registration or first_run else ["Sign in"])
    with tabs[0]:
        if first_run:
            st.info("No accounts yet — create the first one in **Create account**. It becomes the administrator.")
        with st.form("login", border=False):
            username = st.text_input("Username", autocomplete="username")
            password = st.text_input("Password", type="password", autocomplete="current-password")
            if st.form_submit_button("Sign in", type="primary", use_container_width=True):
                try:
                    session.sign_in(auth.login(username, password))
                    st.rerun()
                except ValidationError as exc:
                    st.error(str(exc))
    if len(tabs) > 1:
        with tabs[1]:
            with st.form("register", border=False):
                name = st.text_input("Display name", max_chars=60)
                username_r = st.text_input("Username", help="3–32 characters: lowercase letters, numbers, . _ -")
                pw1 = st.text_input("Password", type="password", help="At least 8 characters with a letter and a number")
                pw2 = st.text_input("Confirm password", type="password")
                if st.form_submit_button("Create account", type="primary", use_container_width=True):
                    try:
                        if pw1 != pw2:
                            raise ValidationError("Passwords do not match.")
                        user = auth.register(username_r, pw1, name)
                        session.sign_in(user)
                        st.rerun()
                    except ValidationError as exc:
                        st.error(str(exc))
    st.caption("Passwords are stored as salted bcrypt hashes. API keys you add later are encrypted at rest.")
