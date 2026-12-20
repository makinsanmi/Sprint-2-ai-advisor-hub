"""Career Consultant tools: live job search + résumé/job-description matching."""

from __future__ import annotations

import re
from collections import Counter

from langchain_core.tools import tool

from ..security import ValidationError
from . import viz
from .common import clamp_int, http_get_json, require_text, tool_error, truncate

_STOPWORDS = set("""
a about above after again against all also am an and any are as at be because been before being
below between both but by can could did do does doing down during each etc few for from further
had has have having he her here hers him his how i if in into is it its itself just me more most
my no nor not now of off on once only or other our ours out over own same she should so some
such than that the their them then there these they this those through to too under until up
very was we were what when where which while who whom why will with would you your yours
ability able across work working job role team teams candidate candidates experience years year
including strong excellent good great new using use within well must required requirements
preferred plus etc responsibilities responsible knowledge skills skill understanding company
opportunity opportunities environment ensure help support provide join looking seeking ideal
""".split())

_PHRASES = [
    "machine learning", "deep learning", "data analysis", "data science", "project management",
    "product management", "stakeholder management", "cloud computing", "natural language processing",
    "computer vision", "business intelligence", "power bi", "user experience", "ci/cd",
    "rest api", "rest apis", "unit testing", "agile", "scrum", "a/b testing", "financial modeling",
    "supply chain", "customer success", "digital marketing", "public speaking", "large language models",
    "prompt engineering", "data engineering", "data visualization", "cyber security", "cybersecurity",
]


def _terms(text: str) -> Counter:
    text = text.lower()
    found: Counter = Counter()
    for phrase in _PHRASES:
        n = text.count(phrase)
        if n:
            found[phrase] += n
            text = text.replace(phrase, " ")
    for tok in re.findall(r"[a-z][a-z0-9+#.\-/]{1,30}", text):
        tok = tok.strip(".-/")
        if len(tok) > 2 and tok not in _STOPWORDS and not tok.isdigit():
            found[tok] += 1
    return found


@tool(response_format="content_and_artifact")
def search_jobs(query: str, limit: int = 8) -> tuple[str, dict | None]:
    """Search LIVE remote job postings (Remotive job board) to show current demand,
    real titles, companies, required skills and (when published) salaries.

    Args:
        query: Role or skill, e.g. "data analyst", "python", "product manager".
        limit: Number of postings to return (1-20).
    """
    try:
        query = require_text(query, "query", 100)
        data = http_get_json(
            "https://remotive.com/api/remote-jobs",
            params={"search": query, "limit": clamp_int(limit, 1, 20, "limit")},
        )
    except Exception as exc:
        return tool_error("search_jobs", exc), None
    jobs = data.get("jobs", [])
    if not jobs:
        return f"No current remote postings found for '{query}'. Try a broader term.", None
    lines = [f"{data.get('job-count', len(jobs))} matching remote postings (showing {len(jobs)}):"]
    for j in jobs:
        lines.append(
            f"- {j.get('title')} @ {j.get('company_name')} | {j.get('job_type', '')} | "
            f"location: {j.get('candidate_required_location') or 'any'} | "
            f"salary: {j.get('salary') or 'not listed'} | posted {str(j.get('publication_date', ''))[:10]}\n"
            f"  tags: {', '.join(j.get('tags', [])[:10]) or '—'}\n  {j.get('url')}"
        )
    rows = [{"Title": j.get("title"), "Company": j.get("company_name"), "Type": j.get("job_type", ""),
             "Location": j.get("candidate_required_location") or "any", "Salary": j.get("salary") or "—",
             "Posted": str(j.get("publication_date", ""))[:10], "Link": j.get("url")} for j in jobs]
    tag_counts: dict[str, int] = {}
    for j in jobs:
        for tg in j.get("tags", [])[:15]:
            tag_counts[tg] = tag_counts.get(tg, 0) + 1
    top = sorted(tag_counts.items(), key=lambda kv: -kv[1])[:12]
    art = {"chart": "multi", "title": f"Live postings for '{query}'",
           "charts": [viz.table(f"{len(jobs)} postings", rows, link_column="Link"),
                      viz.bar_chart("Most requested skills in these postings", [k for k, _ in top],
                                    [v for _, v in top], y_title="Postings")]}
    return "\n".join(lines), art


@tool(response_format="content_and_artifact")
def match_resume_to_job(resume_text: str, job_description: str) -> tuple[str, dict | None]:
    """ATS-style keyword match between a résumé and a job description.
    Returns a match score, keywords the résumé already covers, and the most
    important missing keywords to add (only if the candidate truly has them).

    Args:
        resume_text: Plain text of the résumé or a list of the candidate's skills.
        job_description: Plain text of the job posting.
    """
    try:
        resume_text = require_text(resume_text, "resume_text", 20000)
        job_description = require_text(job_description, "job_description", 20000)
        if len(job_description.split()) < 15:
            raise ValidationError("job_description needs at least ~15 words")
        jd, cv = _terms(job_description), _terms(resume_text)
        important = [t for t, _ in jd.most_common(40)]
        if not important:
            return "The job description is too short to analyse.", None
        matched = [t for t in important if t in cv]
        missing = [t for t in important if t not in cv]
        weight_total = sum(jd[t] for t in important)
        score = 100 * sum(jd[t] for t in matched) / weight_total
    except Exception as exc:
        return tool_error("match_resume_to_job", exc), None
    verdict = ("strong" if score >= 70 else "moderate" if score >= 45 else "weak")
    return (
        f"Keyword match score: {score:.0f}/100 ({verdict} match)\n"
        f"Covered ({len(matched)}): {', '.join(matched) or '—'}\n"
        f"Missing, most important first ({len(missing)}): {', '.join(missing[:20]) or '—'}\n"
        f"Note: scores keyword overlap only; tailor wording honestly to real experience.\n"
        f"JD excerpt analysed: {truncate(job_description, 200)}"
    ), viz.keywords(f"Résumé match: {score:.0f}/100 ({verdict})", score, matched, missing[:20])
