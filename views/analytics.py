"""Analytics & monitoring dashboard: usage, cost, quality, A/B tests, tools, security,
system health, logs and (admin) user limits."""

from __future__ import annotations

import datetime as dt
import json

import altair as alt
import pandas as pd
import streamlit as st

from advisor import analytics, auth, db, experiments, kb_sync, mcp_client, observability, session
from advisor.personas import PERSONAS
from advisor.ui import SERIES_COLORS, inject_css
from advisor.usage import fmt_cost

user = session.require_user()
inject_css("#059669")
st.markdown("""<div class="hero"><h1>📈 Analytics & monitoring</h1>
<p>Usage, cost, answer quality, A/B tests of retrieval strategies, tools, security and system health.</p></div>""",
            unsafe_allow_html=True)

c1, c2 = st.columns([1, 1])
periods = {"Last 24 hours": 1, "Last 7 days": 7, "Last 30 days": 30, "All time": 3650}
period = c1.selectbox("Period", list(periods), index=1)
scope_all = c2.toggle("All users", value=user.is_admin, disabled=not user.is_admin,
                      help="Administrators can see everyone; others see their own usage.")
since = dt.datetime.now().timestamp() - periods[period] * 86400
uid = None if (scope_all and user.is_admin) else user.id

INK, MUTED, GRID = "#0F172A", "#475569", "#E2E8F0"


def finish(ch, h=240):
    return ch.properties(height=h).configure_view(strokeWidth=0).configure_axis(
        labelColor=MUTED, titleColor=MUTED, gridColor=GRID, domain=False).configure_legend(orient="top", title=None)


def line(df, x, y, title, fmt=",.0f"):
    st.markdown(f"**{title}**")
    ch = alt.Chart(df).mark_line(point=alt.OverlayMarkDef(size=50), strokeWidth=2, color=SERIES_COLORS[0]).encode(
        x=alt.X(f"{x}:T", title=None), y=alt.Y(f"{y}:Q", title=None),
        tooltip=[alt.Tooltip(f"{x}:T"), alt.Tooltip(f"{y}:Q", format=fmt)])
    st.altair_chart(finish(ch), use_container_width=True)


def hbar(df, cat, val, title, color=0, fmt=","):
    st.markdown(f"**{title}**")
    ch = alt.Chart(df).mark_bar(cornerRadiusEnd=4, color=SERIES_COLORS[color]).encode(
        y=alt.Y(f"{cat}:N", sort="-x", title=None), x=alt.X(f"{val}:Q", title=None),
        tooltip=[alt.Tooltip(f"{cat}:N"), alt.Tooltip(f"{val}:Q", format=fmt)])
    txt = ch.mark_text(align="left", dx=4, color=INK).encode(text=alt.Text(f"{val}:Q", format=fmt))
    st.altair_chart(finish(ch + txt, max(140, 28 * len(df))), use_container_width=True)


k = analytics.kpis(uid, since)
cols = st.columns(6)
cols[0].metric("Messages", f"{k['messages']:,}")
cols[1].metric("Conversations", f"{k['conversations']:,}")
cols[2].metric("Tokens", f"{k['tokens']:,}")
cols[3].metric("Est. cost", fmt_cost(k["cost_usd"]))
cols[4].metric("Avg response", f"{k['avg_latency_s']:.1f}s")
cols[5].metric("👍 rate", f"{k['satisfaction']:.0%}" if k["satisfaction"] is not None else "—",
               f"{k['ratings']} ratings", delta_color="off")

tabs = ["📊 Usage & cost", "⭐ Quality & A/B tests", "🔧 Tools & models", "🛡️ Security", "🌍 Languages"]
if user.is_admin:
    tabs += ["🩺 System health", "👥 Users & limits"]
t = st.tabs(tabs)

with t[0]:
    d = analytics.daily(uid, since)
    if d.empty:
        st.info("No usage in this period yet.")
    else:
        a, b = st.columns(2)
        with a:
            line(d, "day", "messages", "Messages per day")
        with b:
            line(d, "day", "cost_usd", "Estimated cost per day (USD)", ",.4f")
        a, b = st.columns(2)
        with a:
            tok = d.melt(id_vars="day", value_vars=["input_tokens", "output_tokens"], var_name="kind", value_name="tokens")
            st.markdown("**Tokens per day**")
            ch = alt.Chart(tok).mark_bar(cornerRadiusEnd=3).encode(
                x=alt.X("day:T", title=None), y=alt.Y("tokens:Q", title=None, stack=True),
                color=alt.Color("kind:N", scale=alt.Scale(domain=["input_tokens", "output_tokens"],
                                                          range=SERIES_COLORS[:2])),
                tooltip=["day:T", "kind:N", alt.Tooltip("tokens:Q", format=",")])
            st.altair_chart(finish(ch), use_container_width=True)
        with b:
            lat = d.melt(id_vars="day", value_vars=["p50_latency_ms", "p95_latency_ms"], var_name="pct", value_name="ms")
            st.markdown("**Response time (p50 / p95, ms)**")
            ch = alt.Chart(lat).mark_line(point=True, strokeWidth=2).encode(
                x=alt.X("day:T", title=None), y=alt.Y("ms:Q", title=None),
                color=alt.Color("pct:N", scale=alt.Scale(domain=["p50_latency_ms", "p95_latency_ms"],
                                                         range=SERIES_COLORS[:2])),
                tooltip=["day:T", "pct:N", alt.Tooltip("ms:Q", format=",.0f")])
            st.altair_chart(finish(ch), use_container_width=True)
        bp = analytics.by(uid, since, "persona")
        bp["persona"] = bp["persona"].map(lambda p: PERSONAS[p].name if p in PERSONAS else p)
        a, b = st.columns(2)
        with a:
            hbar(bp, "persona", "messages", "Messages by assistant")
        with b:
            hbar(bp, "persona", "cost_usd", "Cost by assistant (USD)", 1, ",.4f")

with t[1]:
    fb = pd.DataFrame(db.query("SELECT persona, model, ab_arm, rating FROM feedback WHERE ts >= ?"
                               + ("" if uid is None else " AND user_id = ?"), (since,) if uid is None else (since, uid)))
    if fb.empty:
        st.info("No ratings yet — use 👍/👎 under answers.")
    else:
        g = fb.groupby("persona")["rating"].agg(up=lambda s: int((s > 0).sum()), n="count").reset_index()
        g["satisfaction"] = g["up"] / g["n"]
        g["persona"] = g["persona"].map(lambda p: PERSONAS[p].name if p in PERSONAS else p)
        hbar(g, "persona", "satisfaction", "Share of 👍 by assistant", 2, ".0%")
    st.divider()
    st.markdown("#### 🧪 A/B test: retrieval strategies")
    st.caption("Each user is assigned to one strategy (stable hash of the user id). Answers log their strategy; "
               "ratings are compared with a two-proportion z-test. Offline comparison: RAG evaluation page.")
    if user.is_admin:
        with st.form("ab"):
            on = st.toggle("Experiment running", value=experiments.is_enabled())
            arms = st.multiselect("Strategies (arms)", list(experiments.STRATEGIES), default=experiments.arms(),
                                  format_func=lambda a: experiments.STRATEGIES[a]["label"])
            if st.form_submit_button("Save experiment settings"):
                experiments.configure(on, arms)
                st.success("Saved.")
                st.rerun()
    else:
        st.write(f"Experiment is **{'running' if experiments.is_enabled() else 'off'}** · your arm: "
                 f"`{experiments.assign_arm(user.id) or 'none'}`")
    res = experiments.results(since)
    if not res["arms"]:
        st.info("No answers have been served under an A/B arm in this period.")
    else:
        df = pd.DataFrame(res["arms"])
        st.dataframe(df, hide_index=True, use_container_width=True, column_config={
            "satisfaction": st.column_config.ProgressColumn("👍 rate", format="percent", min_value=0, max_value=1),
            "avg_cost_usd": st.column_config.NumberColumn("avg cost", format="$%.5f")})
        sat = df.dropna(subset=["satisfaction"])
        if not sat.empty:
            hbar(sat, "label", "satisfaction", "Satisfaction by strategy", 0, ".0%")
        test = res["test"]
        if test:
            verdict = "statistically significant (p < 0.05)" if test["significant"] else "not yet significant"
            st.markdown(f"**{experiments.STRATEGIES.get(test['leader'], {}).get('label', test['leader'])}** leads "
                        f"**{experiments.STRATEGIES.get(test['runner_up'], {}).get('label', test['runner_up'])}**: "
                        f"z = {test['z']}, p = {test['p_value']} → {verdict}.")
            if not test["significant"]:
                st.caption(f"Aim for ≥ {test['min_ratings_hint']} ratings per arm before deciding.")

with t[2]:
    tl = analytics.tools(uid, since)
    if tl.empty:
        st.info("No tool calls yet.")
    else:
        a, b = st.columns([3, 2])
        with a:
            hbar(tl, "tool_name", "calls", "Tool calls")
        with b:
            st.markdown("**Reliability**")
            tl["error rate"] = (tl["errors"] + tl["blocked"]) / tl["calls"]
            st.dataframe(tl, hide_index=True, use_container_width=True, column_config={
                "error rate": st.column_config.ProgressColumn(format="percent", min_value=0, max_value=1)})
    bm = analytics.by(uid, since, "model")
    if not bm.empty:
        st.markdown("**Models**")
        st.dataframe(bm, hide_index=True, use_container_width=True,
                     column_config={"cost_usd": st.column_config.NumberColumn(format="$%.4f")})

with t[3]:
    se = analytics.security_events(uid, since)
    if se.empty:
        st.info("No security events in this period. 🎉")
    else:
        totals = se.groupby("kind")["count"].sum().reset_index()
        labels = {"injection_blocked": "Injection blocked", "guardrail_blocked": "Guardrail refusal",
                  "pii_redacted": "PII redacted", "blocked": "Validation / limit", "login_failed": "Failed login"}
        totals["kind"] = totals["kind"].map(lambda k: labels.get(k, k))
        hbar(totals, "kind", "count", "Security events", 3)
        st.dataframe(se, hide_index=True, use_container_width=True)

with t[4]:
    lg = analytics.languages(uid, since)
    if lg.empty:
        st.info("No messages yet.")
    else:
        from advisor.i18n import language_name

        lg["language"] = lg["language"].map(lambda c: language_name(c) if c != "unknown" else "unknown / short")
        hbar(lg, "language", "messages", "Message languages (auto-detected)", 4)

if user.is_admin:
    with t[5]:
        st.markdown("**Health checks**")
        hc = pd.DataFrame(observability.health_checks())
        hc["status"] = hc["status"].map({"ok": "✅ ok", "warn": "⚠️ warn", "fail": "❌ fail"})
        st.dataframe(hc, hide_index=True, use_container_width=True)
        a, b = st.columns(2)
        with a:
            st.markdown("**MCP servers**")
            if st.button("🔄 Reconnect MCP servers"):
                with st.spinner("Connecting…"):
                    mcp_client.refresh_all()
            ms = mcp_client.mcp_status()
            if ms:
                st.dataframe(pd.DataFrame([{"server": m["name"], "ok": m["ok"], "tools": ", ".join(m.get("tools", [])),
                                            "error": m.get("error", "")} for m in ms]),
                             hide_index=True, use_container_width=True)
            else:
                st.caption("No MCP servers enabled (see mcp_servers.json).")
        with b:
            st.markdown("**Knowledge-base sync**")
            if st.button("🔄 Sync all knowledge bases now"):
                with st.spinner("Syncing folders, URLs and feeds…"):
                    reps = [r for r in kb_sync.sync_all(remote=True) if r is not None]
                for r in reps:
                    st.caption(f"{PERSONAS[r.persona].name}: {r.summary()}")
            rows = []
            for pid in PERSONAS:
                for r in kb_sync.status(pid):
                    rows.append({"assistant": PERSONAS[pid].name, "source": r["source"][:60], "kind": r["kind"],
                                 "status": r["status"], "chunks": r["chunks"],
                                 "last changed": dt.datetime.fromtimestamp(r["last_changed"]).strftime("%Y-%m-%d %H:%M")
                                 if r["last_changed"] else ""})
            st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True, height=240)
        st.markdown("**Recent errors and blocks**")
        err = analytics.recent_errors(100)
        if not err.empty:
            err["time"] = pd.to_datetime(err["ts"], unit="s")
            err["detail"] = err["detail"].map(lambda d: json.dumps(db.loads(d))[:160])
            st.dataframe(err.drop(columns=["ts"]), hide_index=True, use_container_width=True, height=220)
        st.markdown("**Application log (newest first)**")
        level = st.multiselect("Levels", ["INFO", "WARNING", "ERROR"], default=["WARNING", "ERROR"])
        logs = [r for r in observability.tail_log(400) if r.get("level") in level]
        st.dataframe(pd.DataFrame(logs), hide_index=True, use_container_width=True, height=240)
        st.caption("Logs: logs/app.log (JSON lines, rotating). Set LANGSMITH_TRACING=true + LANGSMITH_API_KEY to "
                   "also send full LangChain traces to LangSmith.")

    with t[6]:
        users = pd.DataFrame(auth.list_users())
        users["last_login"] = users["last_login"].map(lambda x: dt.datetime.fromtimestamp(x).strftime("%Y-%m-%d %H:%M") if x else "")
        st.dataframe(users.drop(columns=["created_at"]), hide_index=True, use_container_width=True)
        st.markdown("**Edit a user**")
        sel = st.selectbox("User", users["id"].tolist(),
                           format_func=lambda i: users.set_index("id").loc[i, "username"])
        row = users.set_index("id").loc[sel]
        with st.form("limits"):
            a, b, c, d = st.columns(4)
            role = a.selectbox("Role", ["user", "admin"], index=["user", "admin"].index(row["role"]))
            quota = b.number_input("Messages / day (0 = default)", 0, 100000,
                                   int(row["quota_per_day"]) if pd.notna(row["quota_per_day"]) else 0)
            budget = c.number_input("Budget USD / day (0 = default)", 0.0, 10000.0,
                                    float(row["budget_per_day"]) if pd.notna(row["budget_per_day"]) else 0.0, 0.5)
            disabled = d.toggle("Disabled", value=bool(row["disabled"]))
            if st.form_submit_button("Save", type="primary"):
                if sel == user.id and (role != "admin" or disabled):
                    st.error("You cannot remove your own admin role or disable yourself.")
                else:
                    auth.set_role(sel, role)
                    auth.set_limits(sel, quota or None, budget or None)
                    auth.set_disabled(sel, disabled)
                    st.success("Saved.")
                    st.rerun()
