"""RAG evaluation: datasets, retrieval metrics, and the generate->judge pipeline (fake LLM)."""

import itertools

from langchain_core.documents import Document
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

from advisor import evaluation, knowledge
from advisor.config import settings
from advisor.personas import PERSONAS


def _index(pids):
    for pid in pids:
        knowledge.ingest_directory(PERSONAS[pid].collection, settings.knowledge_base_dir / pid)


def test_datasets_are_well_formed_and_grounded():
    assert set(evaluation.available_datasets()) == set(PERSONAS)
    for pid in PERSONAS:
        for item in evaluation.load_dataset(pid):
            assert {"question", "reference", "reference_sources", "key_facts"} <= set(item)
            text = " ".join((settings.knowledge_base_dir / pid / s).read_text(encoding="utf-8").lower()
                            for s in item["reference_sources"])
            assert all(f.lower() in text for f in item["key_facts"]), item["question"]


def test_retrieval_metrics_math():
    item = {"reference_sources": ["a.md"], "key_facts": ["alpha", "beta"]}
    hits = [(Document(page_content="nothing", metadata={"source": "b.md"}), 0.9),
            (Document(page_content="alpha here", metadata={"source": "a.md"}), 0.8)]
    m = evaluation.retrieval_metrics(item, hits)
    assert m["hit_rate"] == 1 and m["mrr"] == 0.5 and m["context_precision"] == 0.5 and m["key_fact_recall"] == 0.5


def test_retrieval_eval_runs_on_real_datasets():
    _index(["finance", "legal"])
    df = evaluation.evaluate_retrieval("finance")
    assert len(df) == len(evaluation.load_dataset("finance"))
    assert df["hit_rate"].mean() >= 0.8                 # single-document KB: retrieval must find it
    grid = evaluation.compare_retrieval_configs(["legal"], ks=(2, 5), modes=("similarity", "mmr"))
    assert len(grid) == 4 and {"hit_rate", "key_fact_recall"} <= set(grid.columns)


def test_generate_and_judge_pipeline(monkeypatch):
    _index(["legal"])
    judge_json = ('{"claims": [{"claim": "21 days", "supported": true}, {"claim": "x", "supported": false}],'
                  ' "answer_relevancy": 0.9, "answer_correctness": 0.8, "reasoning": "ok"}')
    monkeypatch.setattr(evaluation, "build_chat_model",
                        lambda *a, **k: GenericFakeChatModel(messages=itertools.repeat(AIMessage(content=judge_json))))
    cfg = evaluation.EvalConfig(persona_ids=["legal"], generator_models=["openai:a", "anthropic:b"],
                                judge_model="openai:j", max_questions=2)
    df = evaluation.evaluate_rag(cfg)
    assert len(df) == 4 and set(df["model"]) == {"openai:a", "anthropic:b"}
    assert df["faithfulness"].eq(0.5).all() and df["answer_correctness"].eq(0.8).all()
    summary = evaluation.summarize(df, ["model"])
    assert set(summary["model"]) == {"openai:a", "anthropic:b"} and (summary["n"] == 2).all()
