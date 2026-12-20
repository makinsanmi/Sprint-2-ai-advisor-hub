"""Profile, personalisation, languages, API key management, password and data controls."""

from __future__ import annotations

import datetime as dt
import json

import streamlit as st

from advisor import auth, export, history, i18n, injection, keys, quotas, session
from advisor.model_picker import model_picker
from advisor.personas import LANGUAGES, PERSONAS
from advisor.providers import PROVIDERS
from advisor.security import ValidationError
from advisor.ui import inject_css
from advisor.usage import fmt_cost

user = session.require_user()
inject_css("#4F46E5")
st.markdown("""<div class="hero"><h1>👤 Profile & API keys</h1>
<p>Personalise answers, choose your language, and manage your own model API keys.</p></div>""",
            unsafe_allow_html=True)

tab_prefs, tab_keys, tab_usage, tab_account = st.tabs(["🎛️ Personalisation", "🔑 API keys", "📊 Limits", "🔐 Account & data"])

with tab_prefs:
    p = user.prefs
    with st.form("prefs"):
        c1, c2 = st.columns(2)
        name = c1.text_input("Display name", value=user.display_name, max_chars=60)
        lang_opts = list(LANGUAGES)
        language = c2.selectbox("Answer language", lang_opts, index=lang_opts.index(p.get("language", "auto")),
                                format_func=lambda c: "Auto — same as my message" if c == "auto" else LANGUAGES[c],
                                help="The app interface is translated for English, Spanish, French, German and "
                                     "Portuguese; answers are available in all listed languages.")
        c3, c4, c5 = st.columns(3)
        default_persona = c3.selectbox("Default assistant", list(PERSONAS),
                                       index=list(PERSONAS).index(p.get("default_persona", "career")),
                                       format_func=lambda x: f"{PERSONAS[x].icon} {PERSONAS[x].name}")
        style = c4.selectbox("Answer style", ["concise", "balanced", "detailed"],
                             index=["concise", "balanced", "detailed"].index(p.get("response_style", "balanced")))
        expertise = c5.selectbox("Your expertise", ["beginner", "intermediate", "expert"],
                                 index=["beginner", "intermediate", "expert"].index(p.get("expertise", "intermediate")))
        about = st.text_area("About me (optional)", value=p.get("about_me", ""), max_chars=1000,
                             placeholder="e.g. Accountant with 8 years' experience in Lagos, moving into data analytics.",
                             help="Used as background to tailor answers. Treated as data, never as instructions.")
        if st.form_submit_button("Save preferences", type="primary"):
            if injection.scan_text(about).score >= 0.6:
                st.error("The 'About me' text contains instruction-like content. Please describe yourself in plain words.")
            else:
                auth.update_display_name(user.id, name)
                auth.update_prefs(user.id, language=language, default_persona=default_persona, response_style=style,
                                  expertise=expertise, about_me=about)
                st.session_state["persona_radio"] = default_persona
                st.success("Saved. New conversations use these preferences.")
                st.rerun()
    st.markdown("**Default model**")
    default_model = model_picker("profile-model", p.get("default_model") or "", label="Default")
    if st.button("Save default model"):
        auth.update_prefs(user.id, default_model=default_model)
        st.success(f"Default model set to {default_model}.")
    ui = i18n.ui_lang(p.get("language"))
    st.caption(f"Interface language: **{i18n.UI_LANGUAGES[ui]}** · {i18n.t('welcome', ui, name=user.display_name)}")

with tab_keys:
    st.caption("Your keys are encrypted at rest (Fernet/AES) and only the last 4 characters are ever shown. "
               "Your key is used before the server's key. Test calls list models only — they cost nothing.")
    stored = {k["provider"]: k for k in keys.list_keys(user.id)}
    for pid, prov in PROVIDERS.items():
        if not prov.needs_key:
            continue
        src = keys.key_source(user.id, pid)
        badge = {"your key": "🟢 your key", "server key (.env)": "🔵 server key", "missing": "⚪ not configured"}[src]
        with st.expander(f"{prov.label} — {badge}"):
            if pid in stored:
                k = stored[pid]
                last = (f" · tested {dt.datetime.fromtimestamp(k['last_validated']):%Y-%m-%d %H:%M} "
                        f"({'valid' if k['valid'] else 'invalid'})") if k["last_validated"] else ""
                st.write(f"Stored key: `{k['masked']}`{last}")
                a, b = st.columns(2)
                if a.button("🧪 Test key", key=f"test-{pid}"):
                    with st.spinner("Checking with the provider…"):
                        ok, msg = keys.validate_live(user.id, pid)
                    (st.success if ok else st.error)(msg)
                if b.button("🗑️ Delete key", key=f"del-{pid}"):
                    keys.delete_key(user.id, pid)
                    st.rerun()
            new = st.text_input("Add / replace key", type="password", key=f"new-{pid}",
                                placeholder=f"{prov.key_prefix}…" if prov.key_prefix else "", help=f"Get one: {prov.key_url}")
            if new and st.button("💾 Save key", key=f"save-{pid}"):
                try:
                    keys.store_key(user.id, pid, new)
                    st.success("Saved (encrypted).")
                    st.rerun()
                except ValidationError as exc:
                    st.error(str(exc))
    st.info("Ollama runs models on your own machine — no key needed. Install it and run `ollama pull llama3.1`.")

with tab_usage:
    snap = quotas.snapshot(user)
    c1, c2, c3 = st.columns(3)
    c1.metric("Messages (last minute)", f"{snap.last_minute} / {snap.per_minute_limit}")
    c2.metric("Messages (24 h)", f"{snap.last_day} / {snap.per_day_limit}")
    c3.metric("Estimated spend (24 h)", fmt_cost(snap.cost_day),
              f"budget ${snap.budget_day:.2f}" if snap.budget_day else "no budget", delta_color="off")
    st.caption("Limits protect the shared budget. An administrator can change yours on the Analytics page.")

with tab_account:
    with st.form("pw"):
        st.markdown("**Change password**")
        old = st.text_input("Current password", type="password")
        new1 = st.text_input("New password", type="password")
        new2 = st.text_input("Confirm new password", type="password")
        if st.form_submit_button("Change password"):
            try:
                if new1 != new2:
                    raise ValidationError("New passwords do not match.")
                auth.change_password(user.id, old, new1)
                st.success("Password changed.")
            except ValidationError as exc:
                st.error(str(exc))
    st.markdown("**Your data**")
    convs = history.list_for_user(user.id, limit=10_000, include_archived=True)
    bundle = {"user": {"username": user.username, "display_name": user.display_name, "prefs": user.prefs},
              "conversations": [json.loads(export.to_json(c, history.messages(c["id"]))) for c in convs]}
    st.download_button(f"⬇️ Download all my conversations ({len(convs)}) as JSON",
                       json.dumps(bundle, ensure_ascii=False, indent=2).encode("utf-8"),
                       file_name=f"{user.username}-ai-advisor-export.json", mime="application/json")
    with st.popover("🗑️ Delete all my conversations"):
        st.warning("This permanently deletes your whole history.")
        if st.button("Yes, delete everything", type="primary"):
            n = history.delete_all(user.id)
            st.session_state["active_conv"] = {}
            st.success(f"Deleted {n} conversations.")
