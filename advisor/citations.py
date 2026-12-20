"""Source citations for tool results (agent middleware) + rendering helpers.

Knowledge-base passages, web results and fetched pages are numbered by their tools.
This middleware numbers every *other* tool result (stock quotes, FDA labels, case law,
MCP tools…) so the model can cite live data the same way: "...up 40% [3]".
"""

from __future__ import annotations

import re
from typing import Callable

from langchain_core.messages import ToolMessage

from . import run_context

_URL = re.compile(r"https?://[^\s<>\"')\]]+")
CITATION_RE = re.compile(r"\[(\d{1,3})\]")

# tool -> (human label, source URL from args)
TOOL_SOURCES: dict[str, tuple[str, Callable[[dict], str | None]]] = {
    "get_stock_quote": ("Yahoo Finance quote", lambda a: f"https://finance.yahoo.com/quote/{a.get('ticker', '')}"),
    "analyze_price_trend": ("Yahoo Finance price history", lambda a: f"https://finance.yahoo.com/quote/{a.get('ticker', '')}/history"),
    "compare_assets": ("Yahoo Finance price history", lambda a: "https://finance.yahoo.com"),
    "get_market_news": ("Yahoo Finance news", lambda a: f"https://finance.yahoo.com/quote/{a.get('ticker', '')}/news"),
    "investment_projection": ("Investment projection (computed)", lambda a: None),
    "search_jobs": ("Remotive live job postings", lambda a: "https://remotive.com/remote-jobs"),
    "match_resume_to_job": ("Résumé ↔ job keyword analysis (computed)", lambda a: None),
    "get_package_info": ("Package registry", lambda a: (f"https://www.npmjs.com/package/{a.get('name', '')}"
                                                        if str(a.get("ecosystem", "")).lower() == "npm"
                                                        else f"https://pypi.org/project/{a.get('name', '')}/")),
    "search_stackoverflow": ("Stack Overflow", lambda a: None),
    "get_github_repo_info": ("GitHub repository", lambda a: f"https://github.com/{a.get('repo', '')}"),
    "add_docs_to_knowledge_base": ("Indexed documentation", lambda a: a.get("url")),
    "lookup_health_topic": ("MedlinePlus (NIH)", lambda a: None),
    "lookup_drug_label": ("FDA drug label (openFDA)", lambda a: "https://open.fda.gov/apis/drug/label/"),
    "drug_adverse_event_stats": ("FDA adverse event reports (FAERS)", lambda a: "https://open.fda.gov/apis/drug/event/"),
    "search_medical_literature": ("PubMed", lambda a: None),
    "health_metrics_calculator": ("BMI / BMR calculation", lambda a: None),
    "search_case_law": ("CourtListener case law", lambda a: None),
    "search_federal_register": ("Federal Register", lambda a: None),
    "calculate_legal_deadline": ("FRCP 6(a) deadline calculation", lambda a: "https://www.law.cornell.edu/rules/frcp/rule_6"),
}
SELF_CITING = {"search_knowledge_base", "web_search", "fetch_webpage", "calculator", "get_current_date"}


def _summary(args: dict) -> str:
    parts = [f"{v}" for k, v in (args or {}).items() if isinstance(v, (str, int, float)) and str(v).strip()
             and k not in {"resume_text", "job_description", "max_results", "limit"}]
    s = ", ".join(parts)[:60]
    return f" ({s})" if s else ""


def citation_middleware():
    from langchain.agents.middleware import wrap_tool_call

    @wrap_tool_call
    def cite_tool_results(request, handler):
        result = handler(request)
        name = request.tool_call["name"]
        if not isinstance(result, ToolMessage) or name in SELF_CITING:
            return result
        content = str(result.content)
        if content.startswith("[") and ("failed" in content[:100] or content.startswith("[BLOCKED")):
            return result
        args = request.tool_call.get("args") or {}
        label, url_fn = TOOL_SOURCES.get(name, (f"MCP tool: {name}" if "__" in name or name.startswith("mcp")
                                                else name.replace("_", " ").title(), lambda a: None))
        url = url_fn(args)
        if not url:
            m = _URL.search(content)
            url = m.group(0).rstrip(".,;") if m else None
        n = run_context.cite("mcp" if label.startswith("MCP") else "tool", label + _summary(args), url=url,
                             snippet=content[:300], tool=name)
        if not n:
            return result
        return ToolMessage(content=f"[{n}] Source: {label}{_summary(args)}\n{content}",
                           tool_call_id=result.tool_call_id, name=result.name, artifact=result.artifact,
                           status=result.status)

    return cite_tool_results


def cited_numbers(answer: str) -> list[int]:
    seen: list[int] = []
    for m in CITATION_RE.finditer(answer or ""):
        n = int(m.group(1))
        if n not in seen:
            seen.append(n)
    return seen


def style_citations(answer: str, valid: set[int]) -> str:
    """Make [n] markers stand out in the rendered Markdown (only numbers that exist)."""
    return CITATION_RE.sub(lambda m: f":blue[**\\[{m.group(1)}\\]**]" if int(m.group(1)) in valid else m.group(0),
                           answer or "")
