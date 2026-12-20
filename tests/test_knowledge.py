"""RAG pipeline test: ingest the starter docs and retrieve from them."""

from advisor import knowledge
from advisor.config import settings
from advisor.personas import PERSONAS


def test_ingest_and_search_each_persona():
    for pid, p in PERSONAS.items():
        rep = knowledge.ingest_directory(p.collection, settings.knowledge_base_dir / pid)
        assert rep.files >= 1 and rep.chunks >= 1 and not rep.errors, (pid, rep)
        hits = knowledge.search(p.collection, "skills", k=3)
        assert hits and all(0 <= s <= 1.0001 for _, s in hits)


def test_reingest_is_idempotent():
    p = PERSONAS["career"]
    folder = settings.knowledge_base_dir / "career"
    knowledge.ingest_directory(p.collection, folder)
    n1 = knowledge.collection_stats(p.collection)["chunks"]
    knowledge.ingest_directory(p.collection, folder)
    assert knowledge.collection_stats(p.collection)["chunks"] == n1


def test_kb_tool_returns_sources_artifact():
    p = PERSONAS["legal"]
    knowledge.ingest_directory(p.collection, settings.knowledge_base_dir / "legal")
    tool = p.tools()[0]
    msg = tool.invoke({"type": "tool_call", "id": "1", "name": tool.name,
                       "args": {"query": "deadline computation"}})
    assert "(source: legal_research_methodology.md" in msg.content
    assert msg.artifact["sources"][0]["label"].endswith(".md")
    assert msg.artifact["trace"]["candidates"]          # RAG trace for the visualisation


def test_delete_source():
    p = PERSONAS["finance"]
    knowledge.ingest_directory(p.collection, settings.knowledge_base_dir / "finance")
    knowledge.delete_source(p.collection, "investing_principles.md")
    assert knowledge.collection_stats(p.collection)["chunks"] == 0
