"""Help & guide: quick tour, an AI guide that answers questions about the app, and a searchable FAQ."""

from __future__ import annotations

import re

import streamlit as st

from advisor import chat_service, knowledge, session
from advisor.agent import build_agent, friendly_error, stream_agent
from advisor.chat_render import render_sources
from advisor.citations import style_citations
from advisor.config import settings
from advisor.keys import resolve_key
from advisor.personas import GUIDE, GUIDE_DIR_NAME
from advisor.providers import is_configured, parse_spec
from advisor.ui import inject_css

user = session.require_user()
inject_css(GUIDE.color)
GUIDE_FILE = settings.knowledge_base_dir / GUIDE_DIR_NAME / "user_guide.md"
st.markdown("""<div class="hero"><h1>❓ Help & guide</h1>
<p>Take the quick tour, ask the App Guide anything about using AI Advisor Hub, or search the FAQ.</p></div>""",
            unsafe_allow_html=True)

tab_tour, tab_ask, tab_faq = st.tabs(["🧭 Quick tour", "💬 Ask the guide", "📖 FAQ"])

# --------------------------------------------------------------------------- #
with tab_tour:
    steps = [
        ("1", "Pick an assistant", "Choose Career, Tech docs, Finance, Health or Legal in the chat sidebar.",
         "views/chat.py", "Open chat"),
        ("2", "Ask or click a starter", "Type a question or click an example. Watch the tool cards and progress line.",
         "views/chat.py", "Ask a question"),
        ("3", "Check the sources", "Numbers like [2] are citations. Open 📎 Sources and 🔬 How this answer was retrieved.",
         "views/rag_explorer.py", "Explore retrieval"),
        ("4", "Rate the answer", "Use 👍/👎 under each answer — it feeds the A/B test of retrieval strategies.",
         "views/analytics.py", "See analytics"),
        ("5", "Find past chats", "Everything is saved. Search, continue or export as PDF, CSV, JSON or Markdown.",
         "views/history.py", "Open history"),
        ("6", "Personalise", "Set your language, answer style, expertise, default model and your own API keys.",
         "views/profile.py", "Open profile"),
    ]
    for i in range(0, len(steps), 3):
        cols = st.columns(3)
        for col, (n, title, text, page, cta) in zip(cols, steps[i:i + 3]):
            with col.container(border=True):
                st.markdown(f"**{n}. {title}**")
                st.caption(text)
                st.page_link(page, label=f"{cta} →")
    st.info("Tip: the App Guide tab answers questions like *“How do I export as PDF?”* or *“What does the shield "
            "icon on a tool card mean?”*")

# --------------------------------------------------------------------------- #
with tab_ask:
    try:
        if knowledge.collection_stats(GUIDE.collection)["chunks"] == 0 and GUIDE_FILE.exists():
            with st.spinner("Preparing the guide…"):
                knowledge.add_documents(GUIDE.collection, knowledge.load_file(GUIDE_FILE))
    except Exception as exc:
        st.error(f"Guide knowledge base unavailable: {exc}")
    model = user.prefs.get("default_model") or settings.llm_model
    key = resolve_key(user.id, parse_spec(model)[0])
    if not is_configured(parse_spec(model)[0], key):
        st.warning("The guide needs an AI model key — add one on the Profile page. The FAQ tab works without one.")
    msgs = st.session_state.setdefault("guide_msgs", [])
    lc = st.session_state.setdefault("guide_lc", [])
    if not msgs:
        cols = st.columns(2)
        for i, s in enumerate(GUIDE.starters):
            if cols[i % 2].button(s, key=f"gs-{i}", use_container_width=True):
                st.session_state["guide_pending"] = s
                st.rerun()
    for m in msgs:
        with st.chat_message(m["role"], avatar="🧑" if m["role"] == "user" else GUIDE.icon):
            st.markdown(style_citations(m["content"], {c["n"] for c in m.get("citations", [])}))
            render_sources(m.get("citations", []), m["content"])
    q = st.chat_input("Ask how to use the app…", max_chars=1000) or st.session_state.pop("guide_pending", None)
    if q:
        try:   # same input pipeline as the chat: validation, quotas, injection shield, PII redaction
            q = chat_service.prepare(user, GUIDE.id, q, guard_mode="off").text
        except chat_service.TurnBlocked as exc:
            st.error(str(exc))
            st.stop()
        msgs.append({"role": "user", "content": q})
        with st.chat_message("user", avatar="🧑"):
            st.markdown(q)
        with st.chat_message("assistant", avatar=GUIDE.icon):
            ph, answer, citations = st.empty(), "", []
            try:
                agent = build_agent(GUIDE, model=model, api_key=key, fallback="")
                for ev in stream_agent(agent, lc, q):
                    if ev.kind == "token":
                        answer += ev.text
                        ph.markdown(answer + " ▌")
                    elif ev.kind == "error":
                        answer += f"\n\n⚠️ {ev.text}"
                    elif ev.kind == "done":
                        lc[:] = ev.messages or lc
                        citations = [c.as_dict() for c in ev.context.citations] if ev.context else []
            except Exception as exc:
                answer = f"⚠️ {friendly_error(exc)}"
        msgs.append({"role": "assistant", "content": answer, "citations": citations})
        st.rerun()
    if msgs and st.button("🧹 Clear guide chat"):
        st.session_state["guide_msgs"], st.session_state["guide_lc"] = [], []
        st.rerun()

# --------------------------------------------------------------------------- #
with tab_faq:
    text = GUIDE_FILE.read_text(encoding="utf-8") if GUIDE_FILE.exists() else ""
    sections = [(m.group(1).strip(), m.group(2).strip())
                for m in re.finditer(r"^## (.+?)\n(.*?)(?=^## |\Z)", text, re.M | re.S)]
    term = st.text_input("Search the FAQ", placeholder="e.g. export, API key, citation, language")
    shown = [(t, b) for t, b in sections if not term or term.lower() in (t + b).lower()]
    st.caption(f"{len(shown)} of {len(sections)} topics")
    for title, body in shown:
        with st.expander(title, expanded=bool(term) and len(shown) <= 3):
            st.markdown(body)
