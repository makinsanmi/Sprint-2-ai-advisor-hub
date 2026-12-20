"""Tools shared by every persona."""

from __future__ import annotations

import ast
import datetime as dt
import math
import operator
from typing import Any

import requests
from langchain_core.tools import BaseTool, tool

from .. import knowledge, run_context
from ..config import settings
from ..security import ValidationError, fence_untrusted, validate_url


# --------------------------------------------------------------------------- #
# Small HTTP helper used by all tools
# --------------------------------------------------------------------------- #
def http_get_json(url: str, params: dict | None = None, headers: dict | None = None) -> Any:
    h = {"User-Agent": settings.user_agent, "Accept": "application/json"}
    h.update(headers or {})
    resp = requests.get(url, params=params, headers=h, timeout=settings.http_timeout)
    resp.raise_for_status()
    return resp.json()


def truncate(text: str, limit: int = 1200) -> str:
    text = (text or "").strip()
    return text if len(text) <= limit else text[:limit].rsplit(" ", 1)[0] + " …"


def require_text(value: str, name: str, max_len: int = 300) -> str:
    """Validate a free-text tool argument coming from the LLM."""
    value = (value or "").strip()
    if not value:
        raise ValidationError(f"'{name}' must not be empty")
    if len(value) > max_len:
        raise ValidationError(f"'{name}' is longer than {max_len} characters")
    return value


def clamp_int(value, low: int, high: int, name: str) -> int:
    try:
        v = int(value)
    except (TypeError, ValueError) as exc:
        raise ValidationError(f"'{name}' must be an integer") from exc
    return max(low, min(v, high))


def tool_error(name: str, exc: Exception) -> str:
    """Return errors as text so the LLM can recover instead of crashing the agent."""
    return f"[{name} failed: {type(exc).__name__}: {exc}]. Try different input or another tool."


# --------------------------------------------------------------------------- #
# RAG retriever tool (one per persona collection)
# --------------------------------------------------------------------------- #
def make_knowledge_base_tool(collection: str, description: str) -> BaseTool:
    @tool(
        "search_knowledge_base",
        description=description,
        response_format="content_and_artifact",
    )
    def search_knowledge_base(query: str) -> tuple[str, dict]:
        """Search the curated knowledge base.

        Args:
            query: A focused natural-language search query.
        """
        ctx = run_context.current()
        strategy = (ctx.strategy if ctx else {}) or {}
        try:
            query = require_text(query, "query", 500)
            result = knowledge.search_with_trace(collection, query, k=strategy.get("k"), mode=strategy.get("mode"))
        except Exception as exc:
            return tool_error("search_knowledge_base", exc), {"sources": []}
        result.trace["strategy"] = strategy.get("name", result.trace["mode"])
        if ctx:
            ctx.rag_traces.append(result.trace)
        if not result.hits:
            return ("No sufficiently relevant passages in the knowledge base. "
                    "Say so, then consider web_search or a domain tool."), {"sources": [], "trace": result.trace}
        blocks, sources = [], []
        for doc, score in result.hits:
            src = doc.metadata.get("source", "unknown")
            page = doc.metadata.get("page")
            label = f"{src}" + (f", p.{page}" if page else "")
            url = src if str(src).startswith("http") else None
            n = run_context.cite("kb", label, url=url, snippet=truncate(doc.page_content, 300),
                                 score=round(float(score), 3), tool="search_knowledge_base")
            tag = f"[{n}]" if n else "[KB]"
            blocks.append(f"{tag} (source: {label}; relevance {score:.2f})\n{doc.page_content}")
            sources.append({"n": n, "label": label, "score": round(float(score), 3),
                            "snippet": truncate(doc.page_content, 300)})
        return (fence_untrusted("\n\n---\n\n".join(blocks), "knowledge_base"),
                {"sources": sources, "trace": result.trace})

    return search_knowledge_base


# --------------------------------------------------------------------------- #
# Web tools
# --------------------------------------------------------------------------- #
@tool
def web_search(query: str, max_results: int = 5) -> str:
    """Search the public web (DuckDuckGo) for current information, news or sources
    that are not in the knowledge base. Returns titles, URLs and snippets.

    Args:
        query: Search query.
        max_results: Number of results (1-10).
    """
    try:
        from ddgs import DDGS

        query = require_text(query, "query")
        results = DDGS().text(query, max_results=clamp_int(max_results, 1, 10, "max_results"))
    except Exception as exc:
        return tool_error("web_search", exc)
    if not results:
        return "No web results found."
    lines = []
    for i, res in enumerate(results, 1):
        n = run_context.cite("web", res.get("title") or res.get("href", "web result"), url=res.get("href"),
                             snippet=truncate(res.get("body", ""), 300), tool="web_search")
        lines.append(f"[{n or i}] {res.get('title')}\n   URL: {res.get('href')}\n   {truncate(res.get('body', ''), 300)}")
    return fence_untrusted("\n\n".join(lines), "web_search")


@tool
def fetch_webpage(url: str, max_chars: int = 8000) -> str:
    """Download a web page and return its readable text. Use to read documentation
    pages, articles, statutes or reports found via web_search.

    Args:
        url: Full http(s) URL.
        max_chars: Maximum characters of text to return.
    """
    try:
        url = validate_url(url)   # SSRF protection: no localhost / private IPs
        docs = knowledge.load_url(url)
    except Exception as exc:
        return tool_error("fetch_webpage", exc)
    if not docs:
        return "The page had no readable text."
    text = "\n\n".join(d.page_content for d in docs)
    title = docs[0].metadata.get("title") or url
    n = run_context.cite("web", title, url=url, snippet=truncate(text, 300), tool="fetch_webpage")
    if n:
        text = f"[{n}] {title} ({url})\n\n" + text
    return fence_untrusted(truncate(text, clamp_int(max_chars, 500, 20000, "max_chars")), url)


# --------------------------------------------------------------------------- #
# Calculator (safe — no eval of arbitrary code)
# --------------------------------------------------------------------------- #
_OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod,
    ast.Pow: operator.pow, ast.USub: operator.neg, ast.UAdd: operator.pos,
}
_FUNCS = {name: getattr(math, name) for name in (
    "sqrt", "log", "log10", "exp", "sin", "cos", "tan", "ceil", "floor", "fabs")}
_FUNCS.update({"abs": abs, "round": round, "min": min, "max": max})
_CONSTS = {"pi": math.pi, "e": math.e}


def safe_eval(expression: str) -> float:
    def _ev(node):
        if isinstance(node, ast.Expression):
            return _ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            left, right = _ev(node.left), _ev(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 1000:
                raise ValueError("exponent too large")
            return _OPS[type(node.op)](left, right)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](_ev(node.operand))
        if isinstance(node, ast.Name) and node.id in _CONSTS:
            return _CONSTS[node.id]
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCS:
            return _FUNCS[node.func.id](*[_ev(a) for a in node.args])
        raise ValueError(f"Unsupported expression element: {ast.dump(node)[:60]}")

    return _ev(ast.parse(expression.replace("^", "**"), mode="eval"))


@tool
def calculator(expression: str) -> str:
    """Evaluate a math expression exactly (use instead of mental math).
    Supports + - * / // % ** ( ), sqrt, log, log10, exp, round, min, max, abs, pi, e.

    Args:
        expression: e.g. "(85000 * 1.04 ** 5) - 85000"
    """
    try:
        expression = require_text(expression, "expression", 200)
        value = safe_eval(expression)
    except Exception as exc:
        return tool_error("calculator", exc)
    return f"{expression} = {value:,.6g}" if isinstance(value, float) else f"{expression} = {value:,}"


@tool
def get_current_date() -> str:
    """Return today's date and weekday. Use for anything time-sensitive."""
    today = dt.date.today()
    return f"Today is {today:%A, %d %B %Y} (ISO {today.isoformat()})."
