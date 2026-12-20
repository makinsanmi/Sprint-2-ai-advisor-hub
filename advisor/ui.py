"""Styling + small rendering helpers for the Streamlit UI."""

from __future__ import annotations

import html
import json

import streamlit as st

from .personas import Persona


def inject_css(accent: str) -> None:
    st.markdown(
        f"""
<style>
:root {{ --accent: {accent}; }}
.block-container {{ padding-top: 3.2rem; max-width: 1100px; }}
[data-testid="stSidebar"] div.stButton button, [data-testid="stSidebar"] div.stDownloadButton button,
[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] button {{
    background:#1E293B; border:1px solid #334155; }}
[data-testid="stSidebar"] div.stButton button:hover, [data-testid="stSidebar"] div.stDownloadButton button:hover {{
    border-color: var(--accent); background:#273449; }}
[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] {{ background:#1E293B; border:1px dashed #475569; }}
[data-testid="stSidebar"] [data-testid="stMetricValue"] {{ font-size: 1.6rem; }}
[data-testid="stSidebar"] {{ background: linear-gradient(180deg,#0F172A 0%,#1E293B 100%); }}
[data-testid="stSidebar"] * {{ color: #E2E8F0; }}
[data-testid="stSidebar"] [data-baseweb="tag"] {{ background: var(--accent); }}
[data-testid="stSidebar"] code {{ background:#334155; color:#E2E8F0; }}
[data-testid="stSidebar"] [data-testid="stPopover"] button {{ background:#1E293B; border:1px solid #334155; }}
[data-testid="stSidebar"] hr {{ border-color: #334155; }}
.brand {{ font-size: 1.35rem; font-weight: 800; letter-spacing: -.02em; margin-bottom: .2rem; }}
.brand span {{ background: linear-gradient(90deg,#60A5FA,#A78BFA); -webkit-background-clip: text;
              -webkit-text-fill-color: transparent; }}
.brand-sub {{ font-size: .78rem; opacity: .7; margin-bottom: 1rem; }}
.hero {{ border-radius: 18px; padding: 1.4rem 1.6rem; color: white; margin-bottom: 1rem;
         background: linear-gradient(135deg, var(--accent) 0%, #0F172A 140%);
         box-shadow: 0 10px 30px -12px var(--accent); }}
.hero h1 {{ font-size: 1.7rem; margin: 0; color: white; }}
.hero p {{ margin: .35rem 0 0; opacity: .92; }}
.pipeline {{ display:flex; flex-wrap:wrap; gap:.4rem; margin-top:.9rem; }}
.pipeline span {{ background: rgba(255,255,255,.16); border:1px solid rgba(255,255,255,.25);
                  padding:.18rem .6rem; border-radius:999px; font-size:.75rem; }}
.disclaimer {{ background:#FFF7ED; border:1px solid #FED7AA; color:#9A3412; border-radius:12px;
               padding:.55rem .9rem; font-size:.83rem; margin-bottom: 1rem; }}
.tool-chip {{ display:inline-block; background:#EEF2FF; color:#3730A3; border:1px solid #C7D2FE;
              border-radius:999px; padding:.1rem .55rem; font-size:.75rem; margin:0 .3rem .3rem 0; }}
.src-card {{ border-left: 3px solid var(--accent); background:#F8FAFC; border-radius:8px;
             padding:.45rem .7rem; margin-bottom:.4rem; font-size:.82rem; }}
.src-card b {{ color:#0F172A; }} .src-card small {{ color:#64748B; }}
div.stButton > button {{ border-radius: 12px; }}
.st-key-starters div.stButton button > div {{ width:100%; justify-content:flex-start; }}
.st-key-starters div.stButton button p {{ white-space: normal; text-align:left; }}
.st-key-starters div.stButton button {{ justify-content:flex-start; text-align:left; height: 100%; min-height: 4.2rem; width:100%;
    background:white; border:1px solid #E2E8F0; box-shadow: 0 1px 2px rgba(0,0,0,.04); }}
.st-key-starters div.stButton button:hover {{ border-color: var(--accent); color: var(--accent); }}
[data-testid="stChatMessage"] {{ border-radius: 14px; }}
.progress-line {{ display:flex; align-items:center; gap:.55rem; font-size:.88rem; color:#334155;
                  background:#F1F5F9; border:1px solid #E2E8F0; border-radius:10px; padding:.45rem .8rem;
                  margin-bottom:.5rem; }}
.progress-line .dot {{ width:.6rem; height:.6rem; border-radius:50%; background:var(--accent);
                       animation: pulse 1s ease-in-out infinite; }}
@keyframes pulse {{ 0%,100% {{ opacity:.25; transform:scale(.8); }} 50% {{ opacity:1; transform:scale(1.15); }} }}
.web-src a {{ font-size:.82rem; }}
.rag-step {{ background:#F8FAFC; border:1px solid #E2E8F0; border-radius:10px; padding:.45rem .55rem; height:100%; }}
.rag-step-t {{ font-size:.72rem; color:#475569; font-weight:600; }}
.rag-step-v {{ font-size:1.05rem; font-weight:700; color:#0F172A; }}
.rag-step-d {{ font-size:.72rem; color:#64748B; }}
.user-box {{ font-size:.82rem; opacity:.85; margin-bottom:.4rem; }}
</style>""",
        unsafe_allow_html=True,
    )


def hero(p: Persona, tool_names: list[str]) -> None:
    chips = "".join(f"<span>{html.escape(n)}</span>" for n in tool_names)
    st.markdown(
        f"""<div class="hero"><h1>{p.icon} {html.escape(p.name)}</h1>
<p>{html.escape(p.tagline)}</p><div class="pipeline">{chips}</div></div>""",
        unsafe_allow_html=True,
    )
    if p.disclaimer:
        st.markdown(f'<div class="disclaimer">ⓘ {html.escape(p.disclaimer)}</div>', unsafe_allow_html=True)


def render_tool_call(call: dict, expanded: bool = False) -> None:
    state = "error" if call.get("output", "").startswith("[") and "failed" in call.get("output", "")[:60] else "complete"
    if call.get("output", "").startswith("[BLOCKED"):
        state = "error"
    with st.status(f"🔧 {call['label']}", state=state, expanded=expanded):
        if call.get("args"):
            st.caption("Input")
            st.code(json.dumps(call["args"], indent=2, ensure_ascii=False), language="json")
        st.caption("Result")
        out = call.get("output", "")
        st.text(out[:3000] + ("\n…(truncated)" if len(out) > 3000 else ""))


def render_sources(sources: list[dict]) -> None:
    if not sources:
        return
    with st.expander(f"📚 {len(sources)} knowledge-base passages used"):
        for i, s in enumerate(sources, 1):
            st.markdown(
                f'<div class="src-card"><b>{i}. {html.escape(s["label"])}</b> '
                f'<small>relevance {s["score"]:.2f}</small><br>{html.escape(s["snippet"])}</div>',
                unsafe_allow_html=True,
            )


def render_web_sources(urls: list[str]) -> None:
    if not urls:
        return
    with st.expander(f"🌐 {len(urls)} web / API sources consulted"):
        for u in urls:
            st.markdown(f'<div class="web-src">• <a href="{html.escape(u, quote=True)}" target="_blank" '
                        f'rel="noopener noreferrer">{html.escape(u[:110])}</a></div>', unsafe_allow_html=True)


def transcript_markdown(p: Persona, messages: list[dict]) -> str:
    lines = [f"# {p.icon} {p.name} — conversation\n"]
    for m in messages:
        who = "**You**" if m["role"] == "user" else f"**{p.name}**"
        lines.append(f"{who}:\n\n{m['content']}\n")
        if m.get("tools"):
            lines.append("_Tools used: " + ", ".join(t["name"] for t in m["tools"]) + "_\n")
    if p.disclaimer:
        lines.append(f"\n---\n_{p.disclaimer}_")
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Charts (validated categorical palette, fixed slot order; always paired with a table)
# --------------------------------------------------------------------------- #
SERIES_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]


def metric_bar_chart(long_df, metric_col: str, value_col: str, series_col: str, series_order: list[str],
                     height: int = 300):
    """Grouped bars: one group per metric, one bar per series (model/persona/config), scale 0..1."""
    import altair as alt

    series_order = series_order[:8]
    colors = SERIES_COLORS[: len(series_order)]
    multi = len(series_order) > 1
    base = alt.Chart(long_df).encode(
        x=alt.X(f"{metric_col}:N", title=None, sort=None, axis=alt.Axis(labelAngle=0, labelLimit=140)),
        y=alt.Y(f"{value_col}:Q", title=None, scale=alt.Scale(domain=[0, 1]),
                axis=alt.Axis(format="%", grid=True, gridColor="#E2E8F0", domain=False, tickCount=5)),
        tooltip=[alt.Tooltip(f"{series_col}:N", title=series_col.title()),
                 alt.Tooltip(f"{metric_col}:N", title="Metric"),
                 alt.Tooltip(f"{value_col}:Q", title="Score", format=".1%")],
    )
    bars = base.mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4, stroke="#ffffff", strokeWidth=2).encode(
        color=alt.Color(f"{series_col}:N", sort=series_order,
                        scale=alt.Scale(domain=series_order, range=colors),
                        legend=alt.Legend(orient="top", title=None) if multi else None),
        xOffset=alt.XOffset(f"{series_col}:N", sort=series_order),
    )
    return (bars.properties(height=height)
                .configure_view(strokeWidth=0)
                .configure_axis(labelColor="#475569", labelFontSize=12))
