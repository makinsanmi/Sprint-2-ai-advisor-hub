"""Analytics queries for the dashboard (scoped to one user, or all users for admins)."""

from __future__ import annotations

import pandas as pd

from . import db


def _scope(user_id: int | None, since: float, alias: str = "") -> tuple[str, list]:
    col = f"{alias}." if alias else ""
    sql, params = f" {col}ts >= ?", [since]
    if user_id is not None:
        sql += f" AND {col}user_id = ?"
        params.append(user_id)
    return sql, params


def events_df(user_id: int | None, since: float, kinds: tuple[str, ...] | None = None) -> pd.DataFrame:
    where, params = _scope(user_id, since)
    if kinds:
        where += f" AND kind IN ({','.join('?' * len(kinds))})"
        params += list(kinds)
    rows = db.query(f"SELECT * FROM events WHERE {where} ORDER BY ts", tuple(params))
    df = pd.DataFrame(rows)
    if not df.empty:
        df["time"] = pd.to_datetime(df["ts"], unit="s")
        df["day"] = df["time"].dt.floor("D")
    return df


def kpis(user_id: int | None, since: float) -> dict:
    where, params = _scope(user_id, since)
    chat = db.query_one(
        f"SELECT COUNT(*) AS n, COALESCE(SUM(cost_usd),0) AS cost, COALESCE(SUM(input_tokens),0) AS tin, "
        f"COALESCE(SUM(output_tokens),0) AS tout, AVG(latency_ms) AS lat, SUM(status='error') AS errors, "
        f"COUNT(DISTINCT user_id) AS users, COUNT(DISTINCT conversation_id) AS convs "
        f"FROM events WHERE kind='chat' AND {where}", tuple(params))
    blocked = db.query_one(f"SELECT COUNT(*) AS n FROM events WHERE status='blocked' AND {where}", tuple(params))
    fwhere, fparams = _scope(user_id, since)
    fb = db.query_one(f"SELECT SUM(rating>0) AS up, COUNT(*) AS n FROM feedback WHERE {fwhere}", tuple(fparams))
    n = chat["n"] or 0
    return {
        "messages": n, "conversations": chat["convs"] or 0, "users": chat["users"] or 0,
        "cost_usd": float(chat["cost"] or 0), "tokens": int((chat["tin"] or 0) + (chat["tout"] or 0)),
        "avg_latency_s": (chat["lat"] or 0) / 1000, "error_rate": (chat["errors"] or 0) / n if n else 0.0,
        "blocked": blocked["n"] or 0,
        "satisfaction": (fb["up"] or 0) / fb["n"] if fb and fb["n"] else None, "ratings": fb["n"] if fb else 0,
    }


def daily(user_id: int | None, since: float) -> pd.DataFrame:
    df = events_df(user_id, since, ("chat",))
    if df.empty:
        return df
    return (df.groupby("day").agg(messages=("id", "count"), cost_usd=("cost_usd", "sum"),
                                  input_tokens=("input_tokens", "sum"), output_tokens=("output_tokens", "sum"),
                                  p50_latency_ms=("latency_ms", "median"),
                                  p95_latency_ms=("latency_ms", lambda s: s.quantile(0.95)))
              .reset_index())


def by(user_id: int | None, since: float, column: str) -> pd.DataFrame:
    df = events_df(user_id, since, ("chat",))
    if df.empty:
        return df
    df[column] = df[column].fillna("(none)")
    return (df.groupby(column).agg(messages=("id", "count"), cost_usd=("cost_usd", "sum"),
                                   tokens=("output_tokens", lambda s: int(s.fillna(0).sum())),
                                   avg_latency_s=("latency_ms", lambda s: round(s.mean() / 1000, 2)),
                                   errors=("status", lambda s: int((s == "error").sum())))
              .reset_index().sort_values("messages", ascending=False))


def tools(user_id: int | None, since: float) -> pd.DataFrame:
    df = events_df(user_id, since, ("tool",))
    if df.empty:
        return df
    return (df.groupby("tool_name").agg(calls=("id", "count"),
                                        errors=("status", lambda s: int((s == "error").sum())),
                                        blocked=("status", lambda s: int((s == "blocked").sum())),
                                        avg_latency_ms=("latency_ms", lambda s: round(s.mean(), 0)))
              .reset_index().sort_values("calls", ascending=False))


def security_events(user_id: int | None, since: float) -> pd.DataFrame:
    df = events_df(user_id, since, ("blocked", "injection_blocked", "guardrail_blocked", "pii_redacted",
                                    "login_failed"))
    if df.empty:
        return df
    return df.groupby(["day", "kind"]).size().reset_index(name="count")


def languages(user_id: int | None, since: float) -> pd.DataFrame:
    df = events_df(user_id, since, ("chat",))
    if df.empty:
        return df
    df["language"] = df["detail"].map(lambda d: (db.loads(d).get("language") or "unknown"))
    return df.groupby("language").size().reset_index(name="messages").sort_values("messages", ascending=False)


def recent_errors(limit: int = 50) -> pd.DataFrame:
    return pd.DataFrame(db.query(
        "SELECT ts, kind, status, user_id, persona, model, tool_name, detail FROM events "
        "WHERE status IN ('error','blocked') ORDER BY ts DESC LIMIT ?", (limit,)))
