"""Rendering of saved chat messages: tool cards + charts, inline citations and a
sources list, the RAG-process visualisation, token/cost line and feedback buttons."""

from __future__ import annotations

import html
import json
import re

import altair as alt
import pandas as pd
import streamlit as st

from . import experiments, tool_charts
from .citations import cited_numbers, style_citations
from .personas import Persona, tool_label
from .ui import SERIES_COLORS
from .usage import fmt_cost

KIND_ICON = {"kb": "📚", "web": "🌐", "tool": "🛠️", "mcp": "🔌"}
MODE_NAMES = {"similarity": "Vector similarity", "mmr": "MMR (diverse)", "keyword": "BM25 keyword",
              "hybrid": "Hybrid (vector + BM25, RRF)"}


# --------------------------------------------------------------------------- #
# Tool cards (with result visualisation)
# --------------------------------------------------------------------------- #
def render_tool_card(persona: Persona, call: dict, key: str) -> None:
    status = call.get("status", "ok")
    icon = {"ok": "✅", "error": "⚠️", "blocked": "🛡️"}.get(status, "🔧")
    label = tool_label(persona, call["name"]) if "__" not in call["name"] else f"MCP · {call['name']}"
    ms = f" · {call['latency_ms'] / 1000:.1f}s" if call.get("latency_ms") else ""
    with st.status(f"{icon} {label}{ms}", state="error" if status != "ok" else "complete", expanded=False):
        art = call.get("artifact")
        if art and art.get("chart") and status == "ok" and call["name"] != "search_knowledge_base":
            tool_charts.render(art, key)
        if call.get("args"):
            st.caption("Input")
            st.code(json.dumps(call["args"], indent=2, ensure_ascii=False)[:1500], language="json")
        st.caption("Result")
        st.text((call.get("output") or "")[:3000])


def has_chart(call: dict) -> bool:
    art = call.get("artifact")
    return bool(art and art.get("chart") and call.get("status", "ok") == "ok"
                and call["name"] != "search_knowledge_base")


# --------------------------------------------------------------------------- #
# Citations
# --------------------------------------------------------------------------- #
def render_sources(citations: list[dict], answer: str) -> None:
    if not citations:
        return
    used = cited_numbers(answer)
    by_n = {c["n"]: c for c in citations}
    cited = sorted((by_n[n] for n in used if n in by_n), key=lambda c: c["n"])
    other = [c for c in citations if c["n"] not in used]
    title = f"📎 Sources — {len(cited)} cited" + (f", {len(other)} also consulted" if other else "")
    with st.expander(title, expanded=bool(cited)):
        for c in cited + other:
            icon = KIND_ICON.get(c.get("kind"), "•")
            muted = "" if c in cited else "opacity:.6;"
            link = (f' <a href="{html.escape(c["url"], quote=True)}" target="_blank" rel="noopener noreferrer">'
                    f'{html.escape(c["url"][:70])}</a>') if c.get("url") else ""
            score = f' <small>relevance {c["score"]:.2f}</small>' if c.get("score") is not None else ""
            flat = re.sub(r"\s+", " ", re.sub(r"(^|\n)\s*#+\s*", r"\1", c.get("snippet") or ""))  # no md headings
            snippet = html.escape(flat[:260]).replace("*", "&#42;").replace("_", "&#95;")
            st.markdown(f'<div class="src-card" style="{muted}"><b>[{c["n"]}] {icon} {html.escape(c["label"])}</b>'
                        f'{score}{link}<br><span style="color:#475569">{snippet}</span></div>',
                        unsafe_allow_html=True)
        if other:
            st.caption("Faded = retrieved or returned by a tool but not cited in the answer.")


# --------------------------------------------------------------------------- #
# RAG process visualisation
# --------------------------------------------------------------------------- #
def _step(col, title: str, value: str, detail: str) -> None:
    col.markdown(f'<div class="rag-step"><div class="rag-step-t">{title}</div><div class="rag-step-v">{value}</div>'
                 f'<div class="rag-step-d">{detail}</div></div>', unsafe_allow_html=True)


def render_rag_trace(trace: dict, key: str, citations: list[dict] | None = None) -> None:
    cands = trace.get("candidates", [])
    sel = [c for c in cands if c["decision"] == "selected"]
    tm = trace.get("timings_ms", {})
    mode = trace.get("mode", "similarity")
    st.markdown(f"**Query:** “{trace.get('query', '')}”  ·  **Strategy:** {MODE_NAMES.get(mode, mode)}"
                + (f" · A/B arm `{trace['strategy']}`" if trace.get("strategy") not in (None, "default") else ""))
    cols = st.columns(6)
    _step(cols[0], "1 · Embed query", f"{tm.get('embed', 0):.0f} ms", f"{len(trace.get('query_tokens', []))} keywords")
    _step(cols[1], "2 · Vector search", f"{sum(1 for c in cands if c.get('vector_rank'))}",
          f"of {trace.get('n_chunks', 0):,} chunks · {tm.get('vector', 0):.0f} ms" if mode != "keyword" else "skipped")
    _step(cols[2], "3 · Keyword (BM25)", f"{sum(1 for c in cands if c.get('bm25_rank'))}",
          f"{tm.get('keyword', 0):.0f} ms" if mode in {"keyword", "hybrid"} else "not used")
    _step(cols[3], "4 · Rank / fuse", MODE_NAMES.get(mode, mode).split(" (")[0],
          f"α={trace.get('alpha', 0.5):.2f}" if mode == "hybrid" else "")
    _step(cols[4], "5 · Filter", f"{len(sel)} kept", f"top-k={trace.get('k')} · min rel {trace.get('threshold', 0):.2f}")
    nums = sorted({c["n"] for c in (citations or []) if c.get("kind") == "kb"})
    _step(cols[5], "6 · To the LLM", f"{len(sel)} passages",
          ("numbered " + ", ".join(f"[{n}]" for n in nums[:6])) if nums else "fenced as untrusted data")
    if not cands:
        st.caption("No candidates (empty knowledge base?).")
        return
    top = cands[:12]
    rows = []
    for c in top:
        name = f"#{c['final_rank']} {c['source'][:28]}" + (f" p.{c['page']}" if c.get("page") else "")
        rows.append({"passage": name, "score": c["vector_score"], "signal": "Vector similarity",
                     "decision": c["decision"], "snippet": c["snippet"][:140]})
        if c.get("bm25_score") is not None:
            rows.append({"passage": name, "score": c["bm25_score"], "signal": "BM25 (normalised)",
                         "decision": c["decision"], "snippet": c["snippet"][:140]})
    df = pd.DataFrame(rows)
    signals = list(dict.fromkeys(df["signal"]))
    chart = alt.Chart(df).mark_bar(cornerRadiusEnd=3).encode(
        y=alt.Y("passage:N", sort=None, title=None, axis=alt.Axis(labelLimit=240, labelOverlap=False)),
        x=alt.X("score:Q", scale=alt.Scale(domain=[0, 1]), title="Score (0–1)"),
        yOffset=alt.YOffset("signal:N", sort=signals),
        color=alt.Color("signal:N", sort=signals, scale=alt.Scale(domain=signals, range=SERIES_COLORS[:len(signals)]),
                        legend=alt.Legend(orient="top", title=None)),
        opacity=alt.condition("datum.decision == 'selected'", alt.value(1.0), alt.value(0.3)),
        tooltip=["passage:N", "signal:N", alt.Tooltip("score:Q", format=".3f"), "decision:N", "snippet:N"],
    ).properties(height=max(200, (40 if len(signals) > 1 else 30) * len(top)))
    rule = alt.Chart(pd.DataFrame({"t": [trace.get("threshold", 0)]})).mark_rule(strokeDash=[4, 3], color="#DC2626").encode(x="t:Q")
    st.altair_chart((chart + rule).configure_view(strokeWidth=0).configure_axis(labelColor="#475569", gridColor="#E2E8F0"),
                    use_container_width=True)
    st.caption("Faded bars were not passed to the model. Red dashed line = minimum relevance threshold.")
    table = pd.DataFrame([{k: c.get(k) for k in ("final_rank", "decision", "source", "page", "vector_score",
                                                     "bm25_score", "fused", "snippet")} for c in cands])
    with st.popover("All candidates (table)"):
        st.dataframe(table, hide_index=True, use_container_width=True)


# --------------------------------------------------------------------------- #
# Whole message
# --------------------------------------------------------------------------- #
def render_assistant_message(persona: Persona, m: dict, key: str, feedback_cb=None) -> None:
    for note in m.get("notices", []):
        if note:
            st.warning(note) if note.startswith(("🚨", "⚠️", "⚖️", "🔑")) else st.caption(note)
    tools = m.get("tools", [])
    for i, call in enumerate(tools):
        render_tool_card(persona, call, f"{key}-t{i}")
    valid = {c["n"] for c in m.get("citations", [])}
    st.markdown(style_citations(m["content"], valid))
    charts = [c for c in tools if has_chart(c)]
    if charts:
        with st.expander(f"📊 Charts from tool results ({len(charts)})", expanded=True):
            for i, call in enumerate(charts):
                tool_charts.render(call["artifact"], f"{key}-c{i}")
    render_sources(m.get("citations", []), m["content"])
    traces = m.get("rag_traces") or []
    if traces:
        with st.expander(f"🔬 How this answer was retrieved — {len(traces)} knowledge-base search"
                         f"{'es' if len(traces) > 1 else ''}"):
            for i, tr in enumerate(traces):
                if i:
                    st.divider()
                render_rag_trace(tr, f"{key}-r{i}", m.get("citations"))
    for issue in m.get("output_issues") or []:
        st.caption(f"🛡️ Output guard: {issue}")
    u = m.get("usage") or {}
    bits = []
    if m.get("model"):
        bits.append(f"🤖 {m['model']}")
    if u:
        bits.append(f"🔢 {u.get('input_tokens', 0):,} in / {u.get('output_tokens', 0):,} out tokens")
        bits.append(f"💲 {fmt_cost(u.get('cost_usd'))}")
    if m.get("latency_ms"):
        bits.append(f"⏱ {m['latency_ms'] / 1000:.1f}s")
    if m.get("ab_arm"):
        bits.append(f"🧪 {experiments.STRATEGIES.get(m['ab_arm'], {}).get('label', m['ab_arm'])}")
    c1, c2 = st.columns([5, 1])
    if bits:
        c1.caption(" · ".join(bits))
    if feedback_cb is not None and not m.get("error"):
        with c2:
            val = st.feedback("thumbs", key=f"fb-{key}")
            if val is not None:
                feedback_cb(1 if val == 1 else -1)
