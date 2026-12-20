"""Legal Research tools: CourtListener case law, Federal Register, deadline math."""

from __future__ import annotations

import datetime as dt
import re

from langchain_core.tools import tool

from ..config import settings
from ..security import ValidationError
from . import viz
from .common import clamp_int, http_get_json, require_text, tool_error, truncate


@tool
def search_case_law(query: str, court: str = "", filed_after: str = "", max_results: int = 6) -> str:
    """Search US court opinions (CourtListener / Free Law Project, millions of
    federal and state decisions). Returns case names, courts, dates, citations,
    a snippet and a link to the full opinion.

    Args:
        query: Keywords or legal question, e.g. "fair use transformative software".
            Supports quotes and AND/OR.
        court: Optional CourtListener court id(s), space separated, e.g. "scotus",
            "ca9", "cand nysd". Leave empty for all courts.
        filed_after: Optional date YYYY-MM-DD.
        max_results: 1-10.
    """
    try:
        query = require_text(query, "query")
        if court and not re.fullmatch(r"[a-z0-9 ]{2,80}", court.strip().lower()):
            raise ValidationError("court must be CourtListener ids like 'scotus' or 'ca9 cand'")
        if filed_after:
            dt.date.fromisoformat(filed_after)
        max_results = clamp_int(max_results, 1, 10, "max_results")
    except Exception as exc:
        return tool_error("search_case_law", exc)
    court = court.strip().lower()
    params = {"q": query, "type": "o", "order_by": "score desc"}
    if court:
        params["court"] = court
    if filed_after:
        params["filed_after"] = filed_after
    headers = {"Authorization": f"Token {settings.courtlistener_token}"} if settings.courtlistener_token else {}
    try:
        d = http_get_json("https://www.courtlistener.com/api/rest/v4/search/", params=params, headers=headers)
    except Exception as exc:
        return tool_error("search_case_law", exc)
    results = d.get("results", [])[: max(1, min(int(max_results), 10))]
    if not results:
        return "No opinions found. Try broader keywords."
    lines = [f"{d.get('count', len(results)):,} opinions match; top {len(results)}:"]
    for r in results:
        snippet = ""
        if r.get("opinions"):
            snippet = re.sub(r"<[^>]+>", "", r["opinions"][0].get("snippet") or "")
        cites = ", ".join(r.get("citation") or []) or "no reporter citation"
        lines.append(
            f"- {r.get('caseName')} | {r.get('court')} | filed {r.get('dateFiled')} | {cites} | "
            f"cited by {r.get('citeCount', 0)} later opinions\n"
            f"  {truncate(snippet, 300)}\n  https://www.courtlistener.com{r.get('absolute_url', '')}"
        )
    return "\n".join(lines)


@tool
def search_federal_register(query: str, doc_type: str = "", max_results: int = 6) -> str:
    """Search the US Federal Register for federal rules, proposed rules, notices
    and presidential documents (official daily journal of the US government).

    Args:
        query: e.g. "artificial intelligence", "overtime exemption salary threshold".
        doc_type: Optional: RULE, PRORULE (proposed), NOTICE or PRESDOCU.
        max_results: 1-10.
    """
    try:
        query = require_text(query, "query")
        if doc_type and doc_type.upper() not in {"RULE", "PRORULE", "NOTICE", "PRESDOCU"}:
            raise ValidationError("doc_type must be RULE, PRORULE, NOTICE or PRESDOCU")
    except Exception as exc:
        return tool_error("search_federal_register", exc)
    params = {"conditions[term]": query, "order": "relevance",
              "per_page": max(1, min(int(max_results), 10))}
    if doc_type:
        params["conditions[type][]"] = doc_type.upper()
    try:
        d = http_get_json("https://www.federalregister.gov/api/v1/documents.json", params=params)
    except Exception as exc:
        return tool_error("search_federal_register", exc)
    res = d.get("results", [])
    if not res:
        return "No Federal Register documents found."
    return "\n".join(
        f"- [{r.get('type')}] {r.get('title')} — {', '.join(a.get('name', '') for a in r.get('agencies', [])[:2])} "
        f"(published {r.get('publication_date')})\n  {truncate(r.get('abstract') or '', 300)}\n  {r.get('html_url')}"
        for r in res
    )


# ---- Deadline calculator ------------------------------------------------- #
def _nth_weekday(year: int, month: int, weekday: int, n: int) -> dt.date:
    d = dt.date(year, month, 1)
    d += dt.timedelta(days=(weekday - d.weekday()) % 7)
    return d + dt.timedelta(weeks=n - 1)


def _last_weekday(year: int, month: int, weekday: int) -> dt.date:
    d = dt.date(year, month + 1, 1) - dt.timedelta(days=1) if month < 12 else dt.date(year, 12, 31)
    return d - dt.timedelta(days=(d.weekday() - weekday) % 7)


def us_federal_holidays(year: int) -> dict[dt.date, str]:
    """Observed US federal holidays (5 U.S.C. 6103), weekend-shifted."""
    fixed = {(1, 1): "New Year's Day", (6, 19): "Juneteenth", (7, 4): "Independence Day",
             (11, 11): "Veterans Day", (12, 25): "Christmas Day"}
    hol: dict[dt.date, str] = {}
    for (m, d), name in fixed.items():
        day = dt.date(year, m, d)
        if day.weekday() == 5:
            day -= dt.timedelta(days=1)
        elif day.weekday() == 6:
            day += dt.timedelta(days=1)
        hol[day] = name
    hol[_nth_weekday(year, 1, 0, 3)] = "Martin Luther King Jr. Day"
    hol[_nth_weekday(year, 2, 0, 3)] = "Washington's Birthday"
    hol[_last_weekday(year, 5, 0)] = "Memorial Day"
    hol[_nth_weekday(year, 9, 0, 1)] = "Labor Day"
    hol[_nth_weekday(year, 10, 0, 2)] = "Columbus Day"
    hol[_nth_weekday(year, 11, 3, 4)] = "Thanksgiving Day"
    return hol


def compute_deadline(start: dt.date, days: int, business_days: bool) -> tuple[dt.date, list[str]]:
    """FRCP 6(a)-style: exclude the trigger day; if the last day is a weekend or
    legal holiday, roll forward to the next day that is not."""
    notes: list[str] = []
    holidays: dict[dt.date, str] = {}
    for y in range(start.year, start.year + 3):
        holidays.update(us_federal_holidays(y))

    def is_off(d: dt.date) -> bool:
        return d.weekday() >= 5 or d in holidays

    cur = start
    if business_days:
        remaining = days
        while remaining > 0:
            cur += dt.timedelta(days=1)
            if not is_off(cur):
                remaining -= 1
            elif cur in holidays:
                notes.append(f"skipped holiday {cur} ({holidays[cur]})")
    else:
        cur = start + dt.timedelta(days=days)
    while is_off(cur):
        notes.append(f"{cur} is a {'holiday: ' + holidays[cur] if cur in holidays else 'weekend'} → rolled forward")
        cur += dt.timedelta(days=1)
    return cur, notes


@tool(response_format="content_and_artifact")
def calculate_legal_deadline(start_date: str, days: int, business_days: bool = False) -> tuple[str, dict | None]:
    """Compute a filing/response deadline from a trigger date using the US federal
    counting rule (FRCP 6(a)): exclude the trigger day, count calendar or business
    days, and roll forward past weekends and US federal holidays.

    Args:
        start_date: Trigger date YYYY-MM-DD (e.g. date of service).
        days: Number of days in the period, e.g. 21, 30, 90.
        business_days: True to count only business days.
    """
    try:
        start = dt.date.fromisoformat(start_date.strip())
        if not 1900 <= start.year <= 2100:
            raise ValidationError("start_date year must be between 1900 and 2100")
        days = int(days)
        if not 1 <= days <= 3650:
            raise ValidationError("days must be between 1 and 3650")
        due, notes = compute_deadline(start, days, business_days)
    except Exception as exc:
        return tool_error("calculate_legal_deadline", exc), None
    events = [(start, "Trigger date (day 0, excluded)", "start")]
    for n in notes:
        m = re.search(r"(\d{4}-\d{2}-\d{2})", n)
        if m:
            label = n.split("(")[-1].rstrip(")") if "holiday" in n and "(" in n else (
                "holiday" if "holiday" in n else "weekend")
            events.append((dt.date.fromisoformat(m.group(1)), f"Skipped: {label.replace(' → rolled forward', '')}",
                           "skip"))
    events.append((due, "Deadline", "due"))
    art = viz.timeline(f"{days} {'business' if business_days else 'calendar'} days from {start:%d %b %Y}", events)
    return (f"Trigger: {start:%a %d %b %Y} + {days} {'business' if business_days else 'calendar'} days\n"
            f"Deadline: {due:%A, %d %B %Y}\n" + ("\n".join(notes) + "\n" if notes else "") +
            "Verify against the governing rules: state courts, local rules, service method "
            "(e.g. +3 days for mail under FRCP 6(d)) and court orders can change the result."), art
