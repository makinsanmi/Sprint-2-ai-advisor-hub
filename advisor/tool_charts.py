"""Render tool artifacts (advisor/tools/viz.py) as interactive Altair charts in Streamlit."""

from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from .ui import SERIES_COLORS

INK, MUTED, GRID = "#0F172A", "#475569", "#E2E8F0"
GOOD, WARN, BAD = "#059669", "#D97706", "#DC2626"


def _finish(chart, height: int = 260):
    return (chart.properties(height=height)
                 .configure_view(strokeWidth=0)
                 .configure_axis(labelColor=MUTED, titleColor=MUTED, gridColor=GRID, domain=False, labelFontSize=11)
                 .configure_legend(orient="top", title=None, labelColor=MUTED))


def _line(a: dict):
    df = pd.DataFrame(a["data"])
    series = list(dict.fromkeys(df[a["series"]]))[:8]
    x_type = a.get("x_type", "T")
    hover = alt.selection_point(fields=[a["x"]], nearest=True, on="pointerover", empty=False)
    base = alt.Chart(df).encode(
        x=alt.X(f"{a['x']}:{x_type}", title=None),
        color=alt.Color(f"{a['series']}:N", sort=series, scale=alt.Scale(domain=series,
                                                                          range=SERIES_COLORS[:len(series)])))
    lines = base.mark_line(strokeWidth=2).encode(y=alt.Y(f"{a['y']}:Q", title=a.get("y_title"),
                                                         scale=alt.Scale(zero=False)))
    pts = base.mark_point(size=60, filled=True).encode(
        y=f"{a['y']}:Q", opacity=alt.condition(hover, alt.value(1), alt.value(0)),
        tooltip=[alt.Tooltip(f"{a['x']}:{x_type}", title=a["x"].title()), alt.Tooltip(f"{a['series']}:N"),
                 alt.Tooltip(f"{a['y']}:Q", format=",.2f")]).add_params(hover)
    rule = base.mark_rule(color=GRID).encode(opacity=alt.condition(hover, alt.value(1), alt.value(0))).transform_filter(hover)
    return _finish(alt.layer(lines, pts, rule))


def _bar(a: dict):
    df = pd.DataFrame(a["data"])
    chart = alt.Chart(df).mark_bar(cornerRadiusEnd=4, color=SERIES_COLORS[0]).encode(
        y=alt.Y("label:N", sort="-x", title=None), x=alt.X("value:Q", title=a.get("y_title")),
        tooltip=[alt.Tooltip("label:N", title="Item"), alt.Tooltip("value:Q", format=",")])
    text = chart.mark_text(align="left", dx=4, color=INK).encode(text=alt.Text("value:Q", format=","))
    return _finish(chart + text, height=max(160, 24 * len(df)))


def _heatmap(a: dict):
    df = pd.DataFrame(a["data"])
    base = alt.Chart(df).encode(x=alt.X("a:N", title=None), y=alt.Y("b:N", title=None))
    rect = base.mark_rect(cornerRadius=3).encode(
        color=alt.Color("value:Q", scale=alt.Scale(domain=[-1, 0, 1], range=["#e34948", "#f1f5f9", "#2a78d6"]),
                        legend=alt.Legend(title="ρ")),
        tooltip=[alt.Tooltip("a:N"), alt.Tooltip("b:N"), alt.Tooltip("value:Q", format=".2f")])
    text = base.mark_text(fontSize=12).encode(text=alt.Text("value:Q", format=".2f"),
                                              color=alt.condition("abs(datum.value) > 0.6", alt.value("white"),
                                                                  alt.value(INK)))
    n = df["a"].nunique()
    return _finish(rect + text, height=max(160, 40 * n))


def _gauge(a: dict):
    bands = pd.DataFrame(a["bands"])
    palette = [GOOD, WARN, BAD, "#7C3AED"] if len(bands) == 4 else [SERIES_COLORS[0], "#86b6ef", "#cde2fb"]
    if a["title"].startswith("BMI"):
        palette = ["#86b6ef", GOOD, WARN, BAD]
    bands["color"] = palette[: len(bands)]
    lo, hi = a["min"], a["max"]
    val = min(max(a["value"], lo), hi)
    band = alt.Chart(bands).mark_bar(height=22, cornerRadius=3).encode(
        x=alt.X("start:Q", scale=alt.Scale(domain=[lo, hi]), title=a.get("unit") or None), x2="end:Q",
        color=alt.Color("color:N", scale=None), tooltip=["label:N", "start:Q", "end:Q"])
    lab = alt.Chart(bands).mark_text(dy=-20, color=MUTED, fontSize=11).encode(
        x=alt.X("mid:Q"), text="label:N").transform_calculate(mid="(datum.start + datum.end) / 2")
    marker = alt.Chart(pd.DataFrame({"v": [val], "t": [f"{a['value']:,.2f}"]})).mark_tick(
        color=INK, thickness=4, size=40).encode(x="v:Q", tooltip=[alt.Tooltip("t:N", title="Value")])
    vtext = alt.Chart(pd.DataFrame({"v": [val], "t": [f"{a['value']:,.1f}"]})).mark_text(
        dy=26, fontWeight="bold", color=INK).encode(x="v:Q", text="t:N")
    return _finish(band + lab + marker + vtext, height=90)


def _timeline(a: dict):
    df = pd.DataFrame(a["data"])
    colors = {"start": SERIES_COLORS[0], "skip": WARN, "due": BAD}
    df["color"] = df["kind"].map(colors)
    line = alt.Chart(df).mark_rule(color=GRID, strokeWidth=3).encode(x="min(date):T", x2="max(date):T")
    pts = alt.Chart(df).mark_point(filled=True, size=220).encode(
        x=alt.X("date:T", title=None), color=alt.Color("color:N", scale=None),
        tooltip=[alt.Tooltip("date:T", format="%a %d %b %Y"), "label:N"])
    txt = alt.Chart(df).mark_text(dy=-18, fontSize=11, color=INK).encode(x="date:T", text="label:N")
    date_txt = alt.Chart(df).mark_text(dy=20, fontSize=11, color=MUTED).encode(
        x="date:T", text=alt.Text("date:T", format="%d %b"))
    return _finish(line + pts + txt + date_txt, height=110)


def render(artifact: dict | None, key: str = "") -> None:
    if not isinstance(artifact, dict) or "chart" not in artifact:
        return
    kind = artifact["chart"]
    if kind == "multi":
        for i, sub in enumerate(artifact.get("charts", [])):
            render(sub, f"{key}-{i}")
        return
    st.markdown(f"**{artifact.get('title', '')}**")
    try:
        if kind == "line":
            st.altair_chart(_line(artifact), use_container_width=True)
        elif kind == "bar":
            st.altair_chart(_bar(artifact), use_container_width=True)
        elif kind == "heatmap":
            st.altair_chart(_heatmap(artifact), use_container_width=True)
        elif kind == "gauge":
            st.altair_chart(_gauge(artifact), use_container_width=True)
        elif kind == "timeline":
            st.altair_chart(_timeline(artifact), use_container_width=True)
        elif kind == "table":
            df = pd.DataFrame(artifact["data"])
            cfg = {artifact["link_column"]: st.column_config.LinkColumn(display_text="open")} \
                if artifact.get("link_column") in df else None
            st.dataframe(df, hide_index=True, use_container_width=True, column_config=cfg)
        elif kind == "keywords":
            c1, c2 = st.columns([1, 3])
            c1.metric("Match score", f"{artifact['score']:.0f}/100")
            c1.progress(min(artifact["score"] / 100, 1.0))
            c2.markdown("✅ **Covered:** " + (", ".join(f"`{k}`" for k in artifact["matched"]) or "—"))
            c2.markdown("➕ **Missing:** " + (", ".join(f"`{k}`" for k in artifact["missing"]) or "—"))
    except Exception as exc:  # a broken chart must never break the chat
        st.caption(f"(chart unavailable: {type(exc).__name__})")
