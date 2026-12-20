"""Chart-ready "artifacts" returned by tools alongside their text.

The text goes to the LLM; the artifact goes only to the UI, which draws it
(advisor/tool_charts.py). Every artifact: {"chart": <kind>, "title": str, ...}.
Kinds: line, bar, heatmap, table, gauge, timeline, keywords.
"""

from __future__ import annotations

import datetime as dt

import pandas as pd


def _downsample(df: pd.DataFrame, max_points: int = 260) -> pd.DataFrame:
    if len(df) <= max_points:
        return df
    step = max(1, len(df) // max_points)
    return pd.concat([df.iloc[::step], df.iloc[[-1]]]).drop_duplicates()


def price_chart(ticker: str, close: pd.Series) -> dict:
    df = pd.DataFrame({"Close": close})
    for n in (20, 50, 200):
        if len(close) >= n:
            df[f"SMA {n}"] = close.rolling(n).mean()
    df = _downsample(df.dropna(subset=["Close"]))
    records = []
    for idx, row in df.iterrows():
        d = pd.Timestamp(idx).strftime("%Y-%m-%d")
        for col, val in row.items():
            if pd.notna(val):
                records.append({"date": d, "series": col, "value": round(float(val), 4)})
    return {"chart": "line", "title": f"{ticker} price and moving averages", "x": "date", "y": "value",
            "series": "series", "data": records, "y_title": "Price"}


def growth_chart(data: pd.DataFrame) -> dict:
    norm = data.apply(lambda s: s / s.dropna().iloc[0] * 100 if s.dropna().size else s)
    norm = _downsample(norm.dropna(how="all"))
    records = [{"date": pd.Timestamp(i).strftime("%Y-%m-%d"), "series": c, "value": round(float(v), 3)}
               for i, row in norm.iterrows() for c, v in row.items() if pd.notna(v)]
    return {"chart": "line", "title": "Growth of 100 invested", "x": "date", "y": "value", "series": "series",
            "data": records, "y_title": "Value (start = 100)"}


def correlation_heatmap(corr: pd.DataFrame) -> dict:
    records = [{"a": a, "b": b, "value": round(float(corr.loc[a, b]), 2)}
               for a in corr.index for b in corr.columns if pd.notna(corr.loc[a, b])]
    return {"chart": "heatmap", "title": "Return correlation (1 = move together)", "data": records}


def projection_chart(initial: float, monthly: float, annual_return_pct: float, years: int,
                     inflation_pct: float, project) -> dict:
    records = []
    for y in range(0, years + 1):
        p = project(initial, monthly, annual_return_pct, y, inflation_pct) if y else {
            "future_value": initial, "contributed": initial, "real_value": initial}
        records += [{"year": y, "series": "Projected value", "value": round(p["future_value"], 2)},
                    {"year": y, "series": "In today's money", "value": round(p["real_value"], 2)},
                    {"year": y, "series": "Total contributed", "value": round(p["contributed"], 2)}]
    return {"chart": "line", "title": "Projected growth", "x": "year", "y": "value", "series": "series",
            "data": records, "y_title": "Amount", "x_type": "Q"}


def bar_chart(title: str, labels: list[str], values: list[float], x_title: str = "", y_title: str = "") -> dict:
    return {"chart": "bar", "title": title, "data": [{"label": lab, "value": v} for lab, v in zip(labels, values)],
            "x_title": x_title, "y_title": y_title}


def table(title: str, rows: list[dict], link_column: str | None = None) -> dict:
    return {"chart": "table", "title": title, "data": rows, "link_column": link_column}


def gauge(title: str, value: float, bands: list[tuple[float, float, str]], unit: str = "",
          lo: float | None = None, hi: float | None = None) -> dict:
    """bands: (start, end, label) in the same unit as value."""
    return {"chart": "gauge", "title": title, "value": value, "unit": unit,
            "bands": [{"start": a, "end": b, "label": lab} for a, b, lab in bands],
            "min": bands[0][0] if lo is None else lo, "max": bands[-1][1] if hi is None else hi}


def timeline(title: str, events: list[tuple[dt.date, str, str]]) -> dict:
    """events: (date, label, kind) with kind in start | skip | due."""
    return {"chart": "timeline", "title": title,
            "data": [{"date": d.isoformat(), "label": lab, "kind": k} for d, lab, k in events]}


def keywords(title: str, score: float, matched: list[str], missing: list[str]) -> dict:
    return {"chart": "keywords", "title": title, "score": round(score, 1), "matched": matched, "missing": missing}
