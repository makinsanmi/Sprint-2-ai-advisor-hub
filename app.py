"""AI Advisor Hub — entry point: authentication gate, background services, navigation.

Run:  streamlit run app.py
"""

import html

import streamlit as st

st.set_page_config(page_title="AI Advisor Hub", page_icon="🧠", layout="wide")

from advisor import i18n, kb_sync, session  # noqa: E402
from advisor.config import settings  # noqa: E402


@st.cache_resource(show_spinner=False)
def background_services():
    """Started once per server process: automatic knowledge-base sync (folder watch + feeds)."""
    return {"kb_scheduler": kb_sync.start_scheduler()}


background_services()
user = session.current_user()

if not user:
    page = st.navigation([st.Page("views/login.py", title="Sign in", icon="🔐", default=True)])
else:
    lang = i18n.ui_lang(user.prefs.get("language"))
    pages = {
        "Assistants": [
            st.Page("views/chat.py", title="Advisor chat", icon="💬", default=True),
            st.Page("views/history.py", title=i18n.t("history", lang), icon="🗂️"),
            st.Page("views/help.py", title="Help & guide", icon="❓"),
        ],
        "Insights": [
            st.Page("views/rag_explorer.py", title="RAG explorer", icon="🔬"),
            st.Page("views/evaluation.py", title="RAG evaluation", icon="📊"),
            st.Page("views/analytics.py", title="Analytics", icon="📈"),
            st.Page("views/security_lab.py", title="Security lab", icon="🛡️"),
        ],
        "Account": [st.Page("views/profile.py", title="Profile & API keys", icon="👤")],
    }
    page = st.navigation(pages)
    with st.sidebar:
        role = " · admin" if user.is_admin else ""
        st.markdown(f'<div class="user-box">👤 <b>{html.escape(user.display_name)}</b>{role}</div>', unsafe_allow_html=True)
        if settings.auth_required and st.button(i18n.t("sign_out", lang), key="sign-out", use_container_width=True):
            session.sign_out()
            st.rerun()
page.run()
