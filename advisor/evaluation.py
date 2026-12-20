"""RAG evaluation.

Three levels, from free to thorough:

1. Retrieval metrics (no LLM, no API key, seconds):
     hit_rate@k        - did any top-k chunk come from the expected source document?
     mrr               - 1 / rank of the first chunk from an expected source
     context_precision - share of top-k chunks that come from expected sources
     key_fact_recall   - share of the gold "key facts" present in the retrieved text
2. Generation + LLM-as-judge (any provider; compare several generator models):
     faithfulness      - share of the answer's claims supported by the retrieved context
     answer_relevancy  - does the answer address the question? (0..1)
     answer_correctness- agreement with the reference answer (0..1)
3. RAGAS (industry-standard metrics, uses the judge model + our embeddings):
     faithfulness, answer_relevancy, context_precision, context_recall, factual_correctness

Datasets: eval/datasets/<persona>.jsonl with question / reference / reference_sources / key_facts.
"""

from __future__ import annotations

import json
import re
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import pandas as pd

from . import knowledge
from .config import PROJECT_ROOT, settings
from .personas import PERSONAS
from .providers import build_chat_model

DATASET_DIR = PROJECT_ROOT / "eval" / "datasets"
RESULTS_DIR = PROJECT_ROOT / "eval" / "results"
Progress = Callable[[float, str], None]


def _noop(_f: float, _m: str) -> None:
    pass


def load_dataset(persona_id: str) -> list[dict]:
    path = DATASET_DIR / f"{persona_id}.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def available_datasets() -> list[str]:
    return [pid for pid in PERSONAS if (DATASET_DIR / f"{pid}.jsonl").exists()]


# --------------------------------------------------------------------------- #
# 1. Retrieval metrics
# --------------------------------------------------------------------------- #
def retrieval_metrics(item: dict, hits: list[tuple]) -> dict:
    expected = set(item.get("reference_sources", []))
    sources = [d.metadata.get("source") for d, _ in hits]
    text = " ".join(d.page_content for d, _ in hits).lower()
    relevant = [s in expected for s in sources]
    first = next((i for i, r in enumerate(relevant) if r), None)
    facts = item.get("key_facts", [])
    return {
        "hit_rate": float(any(relevant)),
        "mrr": 0.0 if first is None else 1.0 / (first + 1),
        "context_precision": sum(relevant) / len(relevant) if relevant else 0.0,
        "key_fact_recall": (sum(f.lower() in text for f in facts) / len(facts)) if facts else float("nan"),
        "n_retrieved": len(hits),
    }


def evaluate_retrieval(persona_id: str, k: int | None = None, mode: str | None = None,
                       progress: Progress = _noop, min_relevance: float | None = None) -> pd.DataFrame:
    persona = PERSONAS[persona_id]
    rows = []
    data = load_dataset(persona_id)
    for i, item in enumerate(data):
        progress(i / max(len(data), 1), f"Retrieving for: {item['question'][:60]}")
        hits = knowledge.search(persona.collection, item["question"], k=k, mode=mode, min_relevance=min_relevance)
        rows.append({"persona": persona_id, "question": item["question"],
                     "retrieval_mode": mode or settings.retrieval_mode, "k": k or settings.retrieval_k,
                     **retrieval_metrics(item, hits),
                     "retrieved_sources": ", ".join(str(d.metadata.get("source")) for d, _ in hits)})
    progress(1.0, "Retrieval evaluation done")
    return pd.DataFrame(rows)


def compare_retrieval_configs(persona_ids: list[str], ks=(3, 5, 8), modes=("similarity", "mmr"),
                              progress: Progress = _noop, min_relevance: float | None = None) -> pd.DataFrame:
    """Grid over k and retrieval mode -> mean metrics per configuration."""
    frames, combos = [], [(k, m) for k in ks for m in modes]
    for j, (k, m) in enumerate(combos):
        progress(j / len(combos), f"Config k={k}, mode={m}")
        for pid in persona_ids:
            frames.append(evaluate_retrieval(pid, k=k, mode=m, min_relevance=min_relevance))
    progress(1.0, "Done")
    df = pd.concat(frames, ignore_index=True)
    return (df.groupby(["retrieval_mode", "k"])[["hit_rate", "mrr", "context_precision", "key_fact_recall"]]
              .mean().round(3).reset_index())


# --------------------------------------------------------------------------- #
# 2. Generation + LLM-as-judge
# --------------------------------------------------------------------------- #
RAG_PROMPT = """You are the {name}. Answer the QUESTION using ONLY the numbered CONTEXT passages.
If the context does not contain the answer, say "I don't know based on the knowledge base."
Be concise (2-5 sentences) and cite passages like [1], [2].

CONTEXT:
{context}

QUESTION: {question}
ANSWER:"""

JUDGE_PROMPT = """You are an impartial evaluator of a retrieval-augmented QA system.

QUESTION: {question}

RETRIEVED CONTEXT:
{context}

REFERENCE ANSWER (ground truth): {reference}

SYSTEM ANSWER: {answer}

Tasks:
1. Split the SYSTEM ANSWER into its factual claims (ignore citations and hedges). For each claim decide
   whether it is directly supported by the RETRIEVED CONTEXT.
2. answer_relevancy: 0-1, how directly and completely the SYSTEM ANSWER addresses the QUESTION.
3. answer_correctness: 0-1, how well the SYSTEM ANSWER agrees with the REFERENCE ANSWER
   (1 = all key points correct, 0 = wrong or missing). Saying "I don't know" scores 0 here.

Return ONLY JSON:
{{"claims": [{{"claim": "...", "supported": true}}], "answer_relevancy": 0.0, "answer_correctness": 0.0, "reasoning": "one sentence"}}"""


def _text(msg) -> str:
    c = msg.content
    return c if isinstance(c, str) else "".join(b.get("text", "") for b in c if isinstance(b, dict))


def _parse_json(raw: str) -> dict:
    m = re.search(r"\{.*\}", raw, re.S)
    if not m:
        raise ValueError(f"judge did not return JSON: {raw[:120]}")
    return json.loads(m.group(0))


def format_context(hits: list[tuple]) -> str:
    return "\n\n".join(f"[{i}] ({d.metadata.get('source')}) {d.page_content}" for i, (d, _) in enumerate(hits, 1))


def generate_answer(persona_id: str, question: str, hits: list[tuple], llm) -> str:
    prompt = RAG_PROMPT.format(name=PERSONAS[persona_id].name, context=format_context(hits) or "(no passages)",
                               question=question)
    return _text(llm.invoke(prompt)).strip()


def judge_answer(question: str, hits: list[tuple], reference: str, answer: str, judge) -> dict:
    raw = _text(judge.invoke(JUDGE_PROMPT.format(question=question, context=format_context(hits) or "(none)",
                                                 reference=reference, answer=answer)))
    v = _parse_json(raw)
    claims = v.get("claims") or []
    supported = sum(bool(c.get("supported")) for c in claims)
    return {
        "faithfulness": supported / len(claims) if claims else 1.0,
        "answer_relevancy": float(v.get("answer_relevancy", 0)),
        "answer_correctness": float(v.get("answer_correctness", 0)),
        "judge_reasoning": str(v.get("reasoning", ""))[:300],
    }


@dataclass
class EvalConfig:
    persona_ids: list[str]
    generator_models: list[str]
    judge_model: str | None = None
    use_ragas: bool = False
    k: int | None = None
    mode: str | None = None
    api_keys: dict | None = None           # provider -> key overrides (from the UI)
    max_questions: int | None = None
    min_relevance: float | None = None


def _key(spec: str, api_keys: dict | None) -> str | None:
    if not api_keys:
        return None
    return api_keys.get(spec.split(":", 1)[0])


def evaluate_rag(cfg: EvalConfig, progress: Progress = _noop) -> pd.DataFrame:
    """Full RAG evaluation: retrieve -> generate (per model) -> judge (+ optional RAGAS)."""
    judge_spec = cfg.judge_model or settings.eval_judge_model or settings.llm_model
    judge = build_chat_model(judge_spec, temperature=0.0, api_key=_key(judge_spec, cfg.api_keys),
                             streaming=False, max_tokens=1500)
    generators = {m: build_chat_model(m, temperature=0.0, api_key=_key(m, cfg.api_keys),
                                      streaming=False, max_tokens=800) for m in cfg.generator_models}
    work = [(pid, item) for pid in cfg.persona_ids for item in load_dataset(pid)[: cfg.max_questions]]
    total = max(len(work) * len(generators), 1)
    rows, done = [], 0
    for pid, item in work:
        hits = knowledge.search(PERSONAS[pid].collection, item["question"], k=cfg.k, mode=cfg.mode,
                                min_relevance=cfg.min_relevance)
        base = {"persona": pid, "question": item["question"], "reference": item["reference"],
                **retrieval_metrics(item, hits),
                "contexts": [d.page_content for d, _ in hits]}
        for spec, llm in generators.items():
            progress(done / total, f"[{spec}] {item['question'][:55]}")
            row = {**base, "model": spec}
            t0 = time.perf_counter()
            try:
                row["answer"] = generate_answer(pid, item["question"], hits, llm)
                row["latency_s"] = round(time.perf_counter() - t0, 2)
                row.update(judge_answer(item["question"], hits, item["reference"], row["answer"], judge))
            except Exception as exc:
                row["error"] = f"{type(exc).__name__}: {str(exc)[:200]}"
            rows.append(row)
            done += 1
    df = pd.DataFrame(rows)
    if cfg.use_ragas and not df.empty and "answer" in df:
        progress(0.95, "Running RAGAS metrics…")
        df = df.join(ragas_scores(df, judge_spec, _key(judge_spec, cfg.api_keys)))
    progress(1.0, "Evaluation complete")
    return df


# --------------------------------------------------------------------------- #
# 3. RAGAS
# --------------------------------------------------------------------------- #
RAGAS_COLUMNS = {
    "faithfulness": "ragas_faithfulness",
    "answer_relevancy": "ragas_answer_relevancy",
    "llm_context_precision_with_reference": "ragas_context_precision",
    "context_recall": "ragas_context_recall",
    "factual_correctness(mode=f1)": "ragas_factual_correctness",
    "factual_correctness": "ragas_factual_correctness",
}


def ragas_scores(df: pd.DataFrame, judge_spec: str, api_key: str | None = None) -> pd.DataFrame:
    """Score rows with RAGAS. Returns a frame of ragas_* columns aligned to df.index."""
    try:
        from ragas import EvaluationDataset, SingleTurnSample, evaluate
        from ragas.embeddings import LangchainEmbeddingsWrapper
        from ragas.llms import LangchainLLMWrapper
        from ragas.metrics import (FactualCorrectness, Faithfulness, LLMContextPrecisionWithReference,
                                   LLMContextRecall, ResponseRelevancy)
    except ImportError as exc:
        raise RuntimeError("RAGAS is not installed: pip install ragas") from exc

    ok = df[df.get("answer").notna()] if "answer" in df else df.iloc[0:0]
    samples = [SingleTurnSample(user_input=r.question, retrieved_contexts=list(r.contexts) or [""],
                                response=r.answer, reference=r.reference) for r in ok.itertuples()]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        llm = LangchainLLMWrapper(build_chat_model(judge_spec, temperature=0.0, api_key=api_key,
                                                   streaming=False, max_tokens=2000))
        emb = LangchainEmbeddingsWrapper(knowledge.get_embeddings())
        result = evaluate(
            EvaluationDataset(samples=samples),
            metrics=[Faithfulness(), ResponseRelevancy(), LLMContextPrecisionWithReference(),
                     LLMContextRecall(), FactualCorrectness()],
            llm=llm, embeddings=emb, show_progress=False, raise_exceptions=False,
        )
    scores = result.to_pandas()
    keep = {c: RAGAS_COLUMNS[c] for c in scores.columns if c in RAGAS_COLUMNS}
    out = scores[list(keep)].rename(columns=keep)
    out.index = ok.index
    return out


# --------------------------------------------------------------------------- #
# Summaries + persistence
# --------------------------------------------------------------------------- #
METRIC_COLUMNS = ["hit_rate", "mrr", "context_precision", "key_fact_recall", "faithfulness",
                  "answer_relevancy", "answer_correctness", "ragas_faithfulness", "ragas_answer_relevancy",
                  "ragas_context_precision", "ragas_context_recall", "ragas_factual_correctness", "latency_s"]


def summarize(df: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    cols = [c for c in METRIC_COLUMNS if c in df]
    if df.empty or not cols:
        return pd.DataFrame()
    out = df.groupby(by)[cols].mean(numeric_only=True).round(3)
    out["n"] = df.groupby(by).size()
    if "error" in df:
        out["errors"] = df.groupby(by)["error"].apply(lambda s: s.notna().sum())
    return out.reset_index()


def save_results(df: pd.DataFrame, name: str, summary: pd.DataFrame | None = None) -> Path:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    stem = RESULTS_DIR / f"{time.strftime('%Y%m%d-%H%M%S')}_{re.sub(r'[^a-z0-9_-]+', '-', name.lower())}"
    df.to_csv(f"{stem}.csv", index=False)
    if summary is not None and not summary.empty:
        Path(f"{stem}_summary.csv").write_text(summary.to_csv(index=False), encoding="utf-8")
    return Path(f"{stem}.csv")
