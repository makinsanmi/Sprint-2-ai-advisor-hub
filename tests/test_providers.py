"""Multi-model support: spec parsing and model construction for every provider (offline)."""

import pytest
from langchain_anthropic import ChatAnthropic
from langchain_openai import ChatOpenAI

from advisor import providers as pv


def test_parse_spec():
    assert pv.parse_spec("openai:gpt-4o-mini") == ("openai", "gpt-4o-mini")
    assert pv.parse_spec("openrouter:meta-llama/llama-3.3-70b-instruct:free") == (
        "openrouter", "meta-llama/llama-3.3-70b-instruct:free")
    assert pv.parse_spec("anthropic/claude-sonnet-4.5") == ("openrouter", "anthropic/claude-sonnet-4.5")
    with pytest.raises(pv.ConfigurationError):
        pv.parse_spec("gpt-4o")


def test_missing_key_is_clear(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(pv.ConfigurationError, match="OPENAI_API_KEY"):
        pv.build_chat_model("openai:gpt-4o-mini")


def test_each_provider_builds():
    m = pv.build_chat_model("openrouter:openai/gpt-4o-mini", api_key="sk-or-x")
    assert isinstance(m, ChatOpenAI) and "openrouter.ai" in str(m.openai_api_base)
    assert isinstance(pv.build_chat_model("openai:gpt-4o", api_key="sk-x"), ChatOpenAI)
    a = pv.build_chat_model("anthropic:claude-opus-5-5", api_key="sk-ant-x")
    assert isinstance(a, ChatAnthropic) and a.temperature is None    # Claude 5.x: no sampling params
    assert pv.build_chat_model("google:gemini-2.5-flash", api_key="g-x").__class__.__name__ == "ChatGoogleGenerativeAI"
    assert pv.build_chat_model("ollama:llama3.1").__class__.__name__ == "ChatOllama"


def test_reasoning_models_skip_temperature():
    m = pv.build_chat_model("openai:gpt-5-mini", api_key="sk-x", temperature=0.7)
    assert m.temperature is None
    m = pv.build_chat_model("openai:gpt-4o-mini", api_key="sk-x", temperature=0.7)
    assert m.temperature == 0.7


def test_agent_with_fallback_builds():
    from advisor.agent import build_agent
    from advisor.personas import PERSONAS

    agent = build_agent(PERSONAS["finance"], model="openai:gpt-4o-mini", api_key="sk-x",
                        fallback="anthropic:claude-haiku-5-5", fallback_api_key="sk-ant-x")
    assert "model" in agent.get_graph().nodes
