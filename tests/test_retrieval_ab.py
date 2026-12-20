"""Hybrid search, retrieval traces (RAG visualisation), citations, A/B testing, usage/cost."""


import pytest
from langchain.agents import create_agent
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

from advisor import experiments, knowledge, usage
from advisor.agent import stream_agent
from advisor.citations import citation_middleware, cited_numbers, style_citations
from advisor.config import settings
from advisor.personas import PERSONAS


def _index(pid):
    knowledge.ingest_directory(PERSONAS[pid].collection, settings.knowledge_base_dir / pid)


@pytest.mark.parametrize("mode", ["similarity", "mmr", "keyword", "hybrid"])
def test_all_modes_return_traced_results(mode):
    _index("legal")
    r = knowledge.search_with_trace("kb_legal", "FRCP 12 answer 21 days after service", k=3, mode=mode)
    assert 1 <= len(r.hits) <= 3
    t = r.trace
    assert t["mode"] == mode and t["timings_ms"]["total"] >= 0 and t["candidates"]
    assert sum(c["decision"] == "selected" for c in t["candidates"]) == len(r.hits)
    if mode in {"keyword", "hybrid"}:
        assert any(c.get("bm25_rank") for c in t["candidates"])
    if mode == "keyword":
        assert all(c.get("vector_rank") is None for c in t["candidates"])


def test_hybrid_finds_exact_keyword_passage():
    _index("legal")
    hits = knowledge.search("kb_legal", "510 U.S. 569 Campbell Acuff-Rose", k=2, mode="hybrid")
    assert "Campbell v. Acuff-Rose" in hits[0][0].page_content


def test_threshold_drops_weak_matches_but_keeps_strong_keyword_hits():
    _index("legal")
    t = knowledge.search_with_trace("kb_legal", "FRCP deadline", k=5, mode="hybrid", min_relevance=0.99).trace
    kept = [c for c in t["candidates"] if c["decision"] == "selected"]
    assert kept and all(c["bm25_rank"] <= 3 for c in kept)
    assert any(c["decision"].startswith("below relevance") for c in t["candidates"])


def test_bm25_index_refreshes_after_ingest():
    _index("legal")
    before = knowledge.search("kb_legal", "zyxquux", k=3, mode="keyword")
    from langchain_core.documents import Document

    knowledge.add_documents("kb_legal", [Document(page_content="The zyxquux doctrine.", metadata={"source": "n.md"})])
    after = knowledge.search("kb_legal", "zyxquux", k=3, mode="keyword")
    assert not before and after and after[0][0].metadata["source"] == "n.md"


class _Fake(GenericFakeChatModel):
    def bind_tools(self, tools, **kw):
        return self


def test_citations_and_tool_artifacts_through_agent():
    _index("finance")
    p = PERSONAS["finance"]
    script = iter([
        AIMessage(content="", tool_calls=[
            {"name": "search_knowledge_base", "id": "c1", "args": {"query": "expense ratios fees"}},
            {"name": "investment_projection", "id": "c2",
             "args": {"initial": 1000, "monthly_contribution": 100, "annual_return_pct": 6, "years": 10}}]),
        AIMessage(content="Fees compound [1] and the plan reaches about $18k [6]."),
    ])
    agent = create_agent(_Fake(messages=script, disable_streaming=True), tools=p.tools(),
                         middleware=[citation_middleware()])
    events = list(stream_agent(agent, [], "plan?", strategy=experiments.strategy_for("hybrid")))
    ctx = events[-1].context
    kinds = [c.kind for c in ctx.citations]
    assert "kb" in kinds and "tool" in kinds
    tool_cit = [c for c in ctx.citations if c.kind == "tool"][0]
    assert tool_cit.label.startswith("Investment projection")
    ends = {e.tool_name: e for e in events if e.kind == "tool_end"}
    assert ends["investment_projection"].text.startswith(f"[{tool_cit.n}] Source:")
    assert ends["investment_projection"].artifact["chart"] == "line"           # chart data for the UI
    assert ctx.rag_traces[0]["mode"] == "hybrid" and ctx.rag_traces[0]["strategy"] == "hybrid"


def test_citation_helpers():
    assert cited_numbers("a [2] b [1] c [2] d [99]") == [2, 1, 99]
    styled = style_citations("x [1] y [7]", {1})
    assert "\\[1\\]" in styled and "[7]" in styled and "\\[7\\]" not in styled


def test_ab_assignment_and_stats(user):

    experiments.configure(True, ["similarity", "hybrid"])
    arms = {experiments.assign_arm(i) for i in range(1, 60)}
    assert arms == {"similarity", "hybrid"}
    assert experiments.assign_arm(7) == experiments.assign_arm(7)            # stable per user
    experiments.configure(False, ["similarity", "hybrid"])
    assert experiments.assign_arm(7) is None
    z, p = experiments.two_proportion_z(45, 50, 30, 50)
    assert z > 3 and p < 0.001
    assert experiments.two_proportion_z(0, 0, 1, 2) == (0.0, 1.0)
    from advisor.observability import log_event

    for i in range(4):
        log_event("chat", user_id=user.id, ab_arm="hybrid", latency_ms=100, cost_usd=0.01)
        log_event("chat", user_id=user.id, ab_arm="similarity", latency_ms=200, cost_usd=0.02)
        experiments.record_feedback(user.id, f"h{i}", 0, 1, "career", "m", "hybrid")
        experiments.record_feedback(user.id, f"s{i}", 0, 1 if i == 0 else -1, "career", "m", "similarity")
    experiments.record_feedback(user.id, "h0", 0, -1, "career", "m", "hybrid")   # re-rating updates, not duplicates
    res = experiments.results()
    by = {r["arm"]: r for r in res["arms"]}
    assert by["hybrid"]["rated"] == 4 and by["hybrid"]["thumbs_up"] == 3 and by["similarity"]["thumbs_up"] == 1
    assert res["test"]["leader"] == "hybrid"


def test_usage_and_cost():
    msgs = [AIMessage("a", usage_metadata={"input_tokens": 1000, "output_tokens": 500, "total_tokens": 1500}),
            AIMessage("b", usage_metadata={"input_tokens": 2000, "output_tokens": 100, "total_tokens": 2100})]
    u = usage.from_messages(msgs, "anthropic:claude-sonnet-5-5")
    assert (u.input_tokens, u.output_tokens, u.calls) == (3000, 600, 2)
    assert abs(u.cost_usd - (3000 * 2 + 600 * 10) / 1e6) < 1e-12
    assert usage.cost("ollama:llama3.1", 10**6, 10**6) == 0.0
    assert usage.cost("openrouter:x/y:free", 10**6, 10**6) == 0.0
    assert usage.cost("openai:unknown-model", 1, 1) is None
    assert usage.fmt_cost(None) == "price unknown"
