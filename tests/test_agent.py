"""End-to-end agent loop with a scripted fake LLM: model -> tool call -> tool
result -> final answer, checking the UI event stream (no API key needed)."""

from langchain.agents import create_agent
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

from advisor import knowledge
from advisor.agent import stream_agent
from advisor.config import settings
from advisor.personas import PERSONAS


class ToolCapableFake(GenericFakeChatModel):
    def bind_tools(self, tools, **kwargs):
        return self


def test_agent_calls_kb_tool_and_streams_answer():
    p = PERSONAS["career"]
    knowledge.ingest_directory(p.collection, settings.knowledge_base_dir / "career")
    script = iter([
        AIMessage(content="", tool_calls=[{"name": "search_knowledge_base", "id": "call_1",
                                           "args": {"query": "fastest growing skills"}}]),
        AIMessage(content="Analytical thinking tops the list [KB1]."),
    ])
    agent = create_agent(ToolCapableFake(messages=script, disable_streaming=True), tools=p.tools(),
                         system_prompt=p.full_system_prompt())
    events = list(stream_agent(agent, [], "What skills are growing?"))
    kinds = [e.kind for e in events]
    assert "tool_start" in kinds and "tool_end" in kinds and kinds[-1] == "done"
    tool_end = next(e for e in events if e.kind == "tool_end")
    assert "[1]" in tool_end.text and tool_end.artifact["sources"][0]["n"] == 1
    answer = "".join(e.text for e in events if e.kind == "token")
    assert "Analytical thinking" in answer
    assert len(events[-1].messages) == 4  # human, ai(tool call), tool, ai(answer)
    ctx = events[-1].context
    assert ctx.citations and ctx.citations[0].kind == "kb"        # numbered citations collected
    assert ctx.rag_traces and ctx.rag_traces[0]["query"] == "fastest growing skills"
    assert len(events[-1].new_messages) == 4
