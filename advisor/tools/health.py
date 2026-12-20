"""Healthcare Information tools — verified public sources only:
openFDA (US FDA drug labels & adverse-event reports), NLM MedlinePlus, PubMed."""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET

import requests
from langchain_core.tools import tool

from ..config import settings
from ..security import ValidationError
from . import viz
from .common import clamp_int, http_get_json, require_text, tool_error, truncate

_DRUG_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 \-/().,']{1,79}$")


def clean_drug(name: str) -> str:
    name = (name or "").strip()
    if not _DRUG_RE.match(name):
        raise ValidationError(f"'{name}' is not a valid medicine name")
    return name.replace('"', "")

_LABEL_FIELDS = [
    ("boxed_warning", "⚠️ BOXED WARNING"),
    ("indications_and_usage", "Indications"),
    ("dosage_and_administration", "Dosage & administration"),
    ("contraindications", "Contraindications"),
    ("warnings_and_cautions", "Warnings & precautions"),
    ("warnings", "Warnings"),
    ("drug_interactions", "Drug interactions"),
    ("adverse_reactions", "Adverse reactions"),
    ("pregnancy", "Pregnancy"),
]


def _fda_params(extra: dict) -> dict:
    if settings.openfda_api_key:
        extra["api_key"] = settings.openfda_api_key
    return extra


@tool
def lookup_drug_label(drug_name: str) -> str:
    """Official FDA drug label (openFDA) for a medicine: indications, dosage,
    contraindications, warnings, interactions, side effects, boxed warnings.

    Args:
        drug_name: Generic or brand name, e.g. "metformin", "Lipitor".
    """
    try:
        q = clean_drug(drug_name)
        d = http_get_json(
            "https://api.fda.gov/drug/label.json",
            params=_fda_params({"search": f'openfda.generic_name:"{q}" OR openfda.brand_name:"{q}"',
                                "limit": 1}),
        )
    except requests.HTTPError as exc:
        if exc.response is not None and exc.response.status_code == 404:
            return f"No FDA label found for '{drug_name}'. Check spelling or try the generic name."
        return tool_error("lookup_drug_label", exc)
    except Exception as exc:
        return tool_error("lookup_drug_label", exc)
    r = d["results"][0]
    of = r.get("openfda", {})
    parts = [f"FDA label — brand: {', '.join(of.get('brand_name', [])[:3])} | "
             f"generic: {', '.join(of.get('generic_name', [])[:3])} | "
             f"manufacturer: {', '.join(of.get('manufacturer_name', [])[:2])} | "
             f"route: {', '.join(of.get('route', []))}"]
    for key, title in _LABEL_FIELDS:
        if r.get(key):
            parts.append(f"## {title}\n{truncate(' '.join(r[key]), 900)}")
    parts.append(f"Source: openFDA drug label, effective {r.get('effective_time', 'n/a')} "
                 f"(https://open.fda.gov/apis/drug/label/)")
    return "\n\n".join(parts)


@tool(response_format="content_and_artifact")
def drug_adverse_event_stats(drug_name: str) -> tuple[str, dict | None]:
    """Most frequently REPORTED adverse reactions for a drug from the FDA Adverse
    Event Reporting System (FAERS). Counts are reports, not proven causation or rates.

    Args:
        drug_name: Generic or brand name.
    """
    try:
        q = clean_drug(drug_name).upper()
        d = http_get_json(
            "https://api.fda.gov/drug/event.json",
            params=_fda_params({"search": f'patient.drug.medicinalproduct:"{q}"',
                                "count": "patient.reaction.reactionmeddrapt.exact", "limit": 15}),
        )
    except Exception as exc:
        return tool_error("drug_adverse_event_stats", exc), None
    rows = d.get("results", [])
    if not rows:
        return "No FAERS reports found.", None
    lines = [f"{i}. {r['term'].title()} — {r['count']:,} reports" for i, r in enumerate(rows, 1)]
    art = viz.bar_chart(f"Most-reported reactions for {drug_name} (FAERS)", [r["term"].title() for r in rows],
                        [r["count"] for r in rows], y_title="Reports")
    return ("Top reported reactions in FAERS for " + drug_name + ":\n" + "\n".join(lines) +
            "\nCaveat: voluntary reports; they do not establish that the drug caused the event."), art


@tool
def lookup_health_topic(topic: str) -> str:
    """Plain-language overview of a condition, symptom, test or wellness topic
    from MedlinePlus (US National Library of Medicine).

    Args:
        topic: e.g. "type 2 diabetes", "migraine", "high cholesterol".
    """
    try:
        topic = require_text(topic, "topic", 150)
        resp = requests.get(
            "https://wsearch.nlm.nih.gov/ws/query",
            params={"db": "healthTopics", "term": topic, "retmax": 3},
            headers={"User-Agent": settings.user_agent}, timeout=settings.http_timeout,
        )
        resp.raise_for_status()
        root = ET.fromstring(resp.content)
    except Exception as exc:
        return tool_error("lookup_health_topic", exc)
    out = []
    for doc in root.iter("document"):
        fields: dict[str, str] = {}
        for c in doc.findall("content"):
            text = re.sub(r"<[^>]+>", " ", "".join(c.itertext()))
            fields.setdefault(c.get("name"), re.sub(r"\s+", " ", text).strip())
        out.append(f"### {fields.get('title', 'Untitled')}\nURL: {doc.get('url')}\n"
                   f"{truncate(fields.get('FullSummary') or fields.get('snippet', ''), 1500)}")
    return "\n\n".join(out) or f"No MedlinePlus topic found for '{topic}'."


@tool
def search_medical_literature(query: str, max_results: int = 5) -> str:
    """Search PubMed for peer-reviewed studies, reviews and guidelines.
    Returns titles, journals, dates and links. Prefer reviews/meta-analyses.

    Args:
        query: e.g. "metformin cardiovascular outcomes meta-analysis".
        max_results: 1-10.
    """
    base = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
    key = {"api_key": settings.ncbi_api_key} if settings.ncbi_api_key else {}
    try:
        query = require_text(query, "query")
        max_results = clamp_int(max_results, 1, 10, "max_results")
        ids = http_get_json(f"{base}/esearch.fcgi", params={
            "db": "pubmed", "term": query, "retmode": "json", "sort": "relevance",
            "retmax": max(1, min(int(max_results), 10)), **key,
        })["esearchresult"]["idlist"]
        if not ids:
            return "No PubMed results."
        summ = http_get_json(f"{base}/esummary.fcgi", params={
            "db": "pubmed", "id": ",".join(ids), "retmode": "json", **key})["result"]
    except Exception as exc:
        return tool_error("search_medical_literature", exc)
    lines = []
    for pmid in ids:
        s = summ.get(pmid, {})
        types = ", ".join(s.get("pubtype", [])[:2])
        lines.append(f"- {s.get('title')} — {s.get('fulljournalname') or s.get('source')} "
                     f"({s.get('pubdate', '')}) [{types}]\n  https://pubmed.ncbi.nlm.nih.gov/{pmid}/")
    return "\n".join(lines)


@tool(response_format="content_and_artifact")
def health_metrics_calculator(weight_kg: float, height_cm: float, age: int | None = None,
                              sex: str | None = None) -> str:
    """Compute BMI (+ WHO category) and, if age and sex are given, resting
    energy needs (Mifflin-St Jeor BMR).

    Args:
        weight_kg: Weight in kilograms.
        height_cm: Height in centimetres.
        age: Age in years (optional).
        sex: "male" or "female" (optional).
    """
    try:
        if not 2 <= weight_kg <= 400 or not 40 <= height_cm <= 260:
            raise ValidationError("weight must be 2-400 kg and height 40-260 cm")
        if age is not None and not 2 <= age <= 120:
            raise ValidationError("age must be 2-120")
        bmi = weight_kg / (height_cm / 100) ** 2
    except Exception as exc:
        return tool_error("health_metrics_calculator", exc), None
    cat = ("underweight" if bmi < 18.5 else "healthy range" if bmi < 25 else
           "overweight" if bmi < 30 else "obesity")
    out = f"BMI: {bmi:.1f} kg/m² ({cat}, WHO adult categories). BMI does not measure body composition."
    if age and sex and sex.lower()[0] in "mf":
        bmr = 10 * weight_kg + 6.25 * height_cm - 5 * age + (5 if sex.lower()[0] == "m" else -161)
        out += (f"\nEstimated BMR: {bmr:,.0f} kcal/day. Daily needs ≈ BMR × activity factor "
                f"(1.2 sedentary → 1.9 very active): {bmr * 1.2:,.0f}–{bmr * 1.9:,.0f} kcal.")
    art = viz.gauge("BMI (WHO adult categories)", round(bmi, 1),
                    [(12, 18.5, "underweight"), (18.5, 25, "healthy"), (25, 30, "overweight"), (30, 45, "obesity")],
                    unit="kg/m²")
    return out, art
