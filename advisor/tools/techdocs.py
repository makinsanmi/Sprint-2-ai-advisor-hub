"""Technical Documentation Assistant tools."""

from __future__ import annotations

import html
import re

from langchain_core.tools import tool

from .. import knowledge
from ..config import settings
from ..security import ValidationError
from .common import clamp_int, http_get_json, require_text, tool_error, truncate

_PKG_RE = re.compile(r"^(@[a-z0-9][a-z0-9._-]*/)?[A-Za-z0-9][A-Za-z0-9._-]{0,213}$")
_REPO_RE = re.compile(r"^[A-Za-z0-9-]{1,39}/[A-Za-z0-9._-]{1,100}$")


@tool
def get_package_info(name: str, ecosystem: str = "pypi") -> str:
    """Look up a library's LATEST version, release date, summary, license,
    homepage/docs links and recent versions from PyPI or npm. Use this before
    giving install commands or version-specific advice.

    Args:
        name: Package name, e.g. "langchain", "fastapi", "react".
        ecosystem: "pypi" (Python) or "npm" (JavaScript/TypeScript).
    """
    try:
        name = (name or "").strip()
        if not _PKG_RE.match(name):
            raise ValidationError(f"'{name}' is not a valid package name")
        if ecosystem.lower() not in {"pypi", "npm"}:
            raise ValidationError("ecosystem must be 'pypi' or 'npm'")
        if ecosystem.lower() == "npm":
            d = http_get_json(f"https://registry.npmjs.org/{name}")
            latest = d.get("dist-tags", {}).get("latest")
            times = d.get("time", {})
            recent = sorted(
                (v for v in d.get("versions", {}) if v in times),
                key=lambda v: times[v], reverse=True,
            )[:8]
            return (
                f"npm package: {name}\nLatest: {latest} (published {times.get(latest, '')[:10]})\n"
                f"Description: {d.get('description', '')}\nLicense: {d.get('license', '')}\n"
                f"Homepage: {d.get('homepage', '')}\nRecent versions: {', '.join(recent)}\n"
                f"Install: npm install {name}"
            )
        d = http_get_json(f"https://pypi.org/pypi/{name}/json")
        info = d["info"]
        releases = d.get("releases", {})
        dated = [(v, files[0]["upload_time"][:10]) for v, files in releases.items() if files]
        dated.sort(key=lambda x: x[1], reverse=True)
        latest_files = releases.get(info["version"]) or [{}]
        urls = info.get("project_urls") or {}
        return (
            f"PyPI package: {info['name']}\nLatest: {info['version']} "
            f"(released {latest_files[0].get('upload_time', '')[:10]})\n"
            f"Summary: {info.get('summary', '')}\nRequires Python: {info.get('requires_python') or 'n/a'}\n"
            f"License: {truncate(info.get('license') or '', 80) or 'see project'}\n"
            f"Links: " + ", ".join(f"{k}: {v}" for k, v in list(urls.items())[:6]) + "\n"
            f"Recent versions: {', '.join(f'{v} ({t})' for v, t in dated[:8])}\n"
            f"Install: pip install {info['name']}"
        )
    except Exception as exc:
        return tool_error("get_package_info", exc)


@tool
def search_stackoverflow(query: str, max_results: int = 5) -> str:
    """Search Stack Overflow for real-world solutions to an error or how-to
    question. Returns question titles, scores, whether answered, and links.

    Args:
        query: Error message or question, e.g. "streamlit session_state reset on rerun".
        max_results: 1-10.
    """
    try:
        query = require_text(query, "query")
        d = http_get_json(
            "https://api.stackexchange.com/2.3/search/advanced",
            params={"order": "desc", "sort": "relevance", "q": query, "site": "stackoverflow",
                    "pagesize": clamp_int(max_results, 1, 10, "max_results"), "filter": "default"},
        )
    except Exception as exc:
        return tool_error("search_stackoverflow", exc)
    items = d.get("items", [])
    if not items:
        return "No Stack Overflow results."
    return "\n".join(
        f"- [{it.get('score', 0)} votes, {'answered ✓' if it.get('is_answered') else 'unanswered'}] "
        f"{html.unescape(it.get('title', ''))}\n  tags: {', '.join(it.get('tags', []))}\n  {it.get('link')}"
        for it in items
    )


@tool
def get_github_repo_info(repo: str) -> str:
    """Get a GitHub repository's health: stars, open issues, last commit date,
    latest release and its notes. Use to judge if a library is maintained or
    to see what changed in the newest release.

    Args:
        repo: "owner/name", e.g. "streamlit/streamlit", or a github.com URL.
    """
    repo = re.sub(r"^https?://github\.com/", "", repo.strip()).strip("/")
    headers = {"Accept": "application/vnd.github+json"}
    if settings.github_token:
        headers["Authorization"] = f"Bearer {settings.github_token}"
    try:
        if not _REPO_RE.match(repo):
            raise ValidationError(f"'{repo}' is not in 'owner/name' form")
        r = http_get_json(f"https://api.github.com/repos/{repo}", headers=headers)
        out = (
            f"{r['full_name']}: {r.get('description') or ''}\n"
            f"Stars: {r.get('stargazers_count'):,} | Forks: {r.get('forks_count'):,} | "
            f"Open issues+PRs: {r.get('open_issues_count'):,}\n"
            f"Last push: {r.get('pushed_at', '')[:10]} | License: {(r.get('license') or {}).get('spdx_id')}\n"
            f"Homepage/docs: {r.get('homepage') or '—'}"
        )
        try:
            rel = http_get_json(f"https://api.github.com/repos/{repo}/releases/latest", headers=headers)
            out += (f"\nLatest release: {rel.get('tag_name')} ({rel.get('published_at', '')[:10]})\n"
                    f"Release notes: {truncate(rel.get('body') or '', 1500)}")
        except Exception:
            out += "\nNo GitHub releases published."
        return out
    except Exception as exc:
        return tool_error("get_github_repo_info", exc)


def make_add_docs_tool(collection: str):
    @tool
    def add_docs_to_knowledge_base(url: str) -> str:
        """Fetch an official documentation page (or PDF) and index it into the
        knowledge base so future questions can be answered from it. Use when the
        user asks you to 'learn' or 'remember' a docs page.

        Args:
            url: Documentation URL.
        """
        report = knowledge.ingest_urls(collection, [url])
        if report.errors:
            return f"Could not index: {report.errors[0]}"
        return f"Indexed {url} into the knowledge base ({report.chunks} chunks)."

    return add_docs_to_knowledge_base
