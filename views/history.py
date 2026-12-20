"""Conversation history: search, open, rename, archive, delete, export."""

from __future__ import annotations

import datetime as dt

import pandas as pd
import streamlit as st

from advisor import export, history, session
from advisor.chat_render import render_assistant_message
from advisor.personas import PERSONAS
from advisor.ui import inject_css

user = session.require_user()
inject_css("#4F46E5")
st.markdown("""<div class="hero"><h1>🗂️ Conversation history</h1>
<p>Every conversation is saved to your account. Search, reopen with full context, rename, export or delete.</p></div>""",
            unsafe_allow_html=True)

c1, c2, c3 = st.columns([2, 3, 1])
pf = c1.selectbox("Assistant", ["all", *PERSONAS],
                  format_func=lambda p: "All assistants" if p == "all" else f"{PERSONAS[p].icon} {PERSONAS[p].name}")
q = c2.text_input("Search titles and messages", placeholder="e.g. NVDA, résumé, FRCP")
archived = c3.toggle("Archived", value=False)
convs = history.list_for_user(user.id, None if pf == "all" else pf, q or None, limit=500, include_archived=archived)
if archived:
    convs = [c for c in convs if c["archived"]]

if not convs:
    st.info("No conversations yet." if not q else "No conversations match your search.")
    st.stop()

table = pd.DataFrame([{
    "Title": c["title"], "Assistant": PERSONAS[c["persona"]].name if c["persona"] in PERSONAS else c["persona"],
    "Messages": c["n_messages"], "Model": c.get("model") or "",
    "Updated": dt.datetime.fromtimestamp(c["updated_at"]).strftime("%Y-%m-%d %H:%M"), "id": c["id"]} for c in convs])
st.caption(f"{len(convs)} conversation(s). Select a row to view it.")
event = st.dataframe(table.drop(columns=["id"]), hide_index=True, use_container_width=True,
                     on_select="rerun", selection_mode="single-row", key="hist-table")
rows = event.selection.rows if event and event.selection else []
if not rows:
    st.stop()

conv = convs[rows[0]]
persona = PERSONAS.get(conv["persona"])
msgs = history.messages(conv["id"])
st.divider()
h1, h2 = st.columns([3, 2])
with h1:
    new_title = st.text_input("Title", value=conv["title"], key=f"title-{conv['id']}")
    if new_title != conv["title"] and st.button("💾 Rename"):
        history.rename(conv["id"], user.id, new_title)
        st.rerun()
with h2:
    a, b, c = st.columns(3)
    if a.button("💬 Continue", type="primary", use_container_width=True, disabled=persona is None):
        st.session_state.setdefault("active_conv", {})[conv["persona"]] = conv["id"]
        st.session_state["persona_radio"] = conv["persona"]
        st.switch_page("views/chat.py")
    if b.button("📦 Unarchive" if conv["archived"] else "📦 Archive", use_container_width=True):
        history.set_archived(conv["id"], user.id, not conv["archived"])
        st.rerun()
    with c.popover("🗑️ Delete", use_container_width=True):
        st.write("Delete this conversation permanently?")
        if st.button("Yes, delete", type="primary"):
            history.delete(conv["id"], user.id)
            st.session_state.get("active_conv", {}).pop(conv["persona"], None)
            st.rerun()

st.markdown("**Export**")
ecols = st.columns(4)
for col, fmt in zip(ecols, ["pdf", "csv", "json", "md"]):
    data, fname, mime = export.export(fmt, conv, persona.name if persona else conv["persona"], msgs,
                                      persona.disclaimer if persona else "", user.display_name)
    col.download_button(f"⬇️ {fmt.upper() if fmt != 'md' else 'Markdown'}", data, file_name=fname, mime=mime,
                        use_container_width=True, key=f"dl-{fmt}-{conv['id']}")

st.divider()
for m in msgs:
    with st.chat_message(m["role"], avatar="🧑" if m["role"] == "user" else (persona.icon if persona else "🤖")):
        if m["role"] == "user" or persona is None:
            st.markdown(m["content"])
        else:
            render_assistant_message(persona, m, f"h-{conv['id']}-{m['idx']}")
