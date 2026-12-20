"""Evaluate the RAG system.

Examples (run from the project root with the venv active):
  # 1) Retrieval only — free, offline, seconds
  python scripts/evaluate_rag.py --level retrieval
  # 2) Compare retrieval configurations (k x similarity/MMR)
  python scripts/evaluate_rag.py --level retrieval --compare
  # 3) Generation + LLM-as-judge, comparing two models (one judge)
  python scripts/evaluate_rag.py --level judge --models openai:gpt-4o-mini anthropic:claude-sonnet-5-5 \
         --judge openrouter:anthropic/claude-sonnet-4.5
  # 4) Add RAGAS metrics
  python scripts/evaluate_rag.py --level ragas --persona finance --models openai:gpt-4o-mini

Results are written to eval/results/ (per-question CSV + summary CSV).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd  # noqa: E402

from advisor import evaluation, knowledge  # noqa: E402
from advisor.config import settings  # noqa: E402
from advisor.personas import PERSONAS  # noqa: E402


def progress(frac: float, msg: str) -> None:
    print(f"\r[{frac:5.0%}] {msg[:90]:<90}", end="", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--level", choices=["retrieval", "judge", "ragas"], default="retrieval")
    ap.add_argument("--persona", choices=evaluation.available_datasets(), help="default: all")
    ap.add_argument("--models", nargs="+", default=[settings.llm_model], help="generator model specs")
    ap.add_argument("--judge", default=None, help="judge model spec (default: EVAL_JUDGE_MODEL or LLM_MODEL)")
    ap.add_argument("--k", type=int, default=None)
    ap.add_argument("--mode", choices=["similarity", "mmr"], default=None)
    ap.add_argument("--min-relevance", type=float, default=None)
    ap.add_argument("--max-questions", type=int, default=None)
    ap.add_argument("--compare", action="store_true", help="grid over k and retrieval mode")
    args = ap.parse_args()
    personas = [args.persona] if args.persona else evaluation.available_datasets()

    # make sure each collection is indexed
    for pid in personas:
        if knowledge.collection_stats(PERSONAS[pid].collection)["chunks"] == 0:
            print(f"Indexing knowledge_base/{pid} …")
            knowledge.ingest_directory(PERSONAS[pid].collection, settings.knowledge_base_dir / pid)

    if args.level == "retrieval":
        if args.compare:
            table = evaluation.compare_retrieval_configs(personas, progress=progress,
                                                         min_relevance=args.min_relevance)
            print("\n\n" + table.to_string(index=False))
            print("\nSaved", evaluation.save_results(table, "retrieval-compare"))
            return
        df = pd.concat([evaluation.evaluate_retrieval(p, args.k, args.mode, progress, args.min_relevance)
                        for p in personas], ignore_index=True)
        summary = evaluation.summarize(df, ["persona"])
    else:
        cfg = evaluation.EvalConfig(persona_ids=personas, generator_models=args.models, judge_model=args.judge,
                                    use_ragas=args.level == "ragas", k=args.k, mode=args.mode,
                                    max_questions=args.max_questions, min_relevance=args.min_relevance)
        df = evaluation.evaluate_rag(cfg, progress)
        summary = evaluation.summarize(df, ["model"])
        if "error" in df and df["error"].notna().any():
            print("\n\nErrors:", df["error"].dropna().unique()[:5])
    print("\n\n" + summary.to_string(index=False))
    print("\nSaved", evaluation.save_results(df.drop(columns=["contexts"], errors="ignore"), args.level, summary))


if __name__ == "__main__":
    main()
