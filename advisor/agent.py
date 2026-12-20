"""The LLM box of the architecture: a LangChain tool-calling agent.

Any provider in advisor/providers.py can power it (OpenRouter, OpenAI,
Anthropic, Google Gemini, local Ollama), with an optional automatic
fallback model. Security middleware wraps every tool call.

Flow per user message:
    Chatbot UI -> agent (LLM) -> decides which tools to call
               -> [tool policy check] -> search_knowledge_base / live APIs
               -> LLM reads results -> final grounded answer -> [output guard] -> UI
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterator

from langchain.agents import create_agent
from langchain.agents.middleware import ModelFallbackMiddleware, ToolCallLimitMiddleware
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage, HumanMessage, ToolMessage
from langgraph.errors import GraphRecursionError

from .config import settings
from . import run_context
from .citations import citation_middleware
from .injection import tool_policy_middleware
from .personas import Persona
from .providers import ConfigurationError, build_chat_model

__all__ = ["ConfigurationError", "build_agent", "build_llm", "friendly_error", "stream_agent"]


def build_llm(model: str | None = None, temperature: float | None = None, api_key: str | None = None):
    return build_chat_model(model or settings.llm_model, temperature=temperature, api_key=api_key)


def build_agent(persona: Persona, model: str | None = None, temperature: float | None = None,
                api_key: str | None = None, fallback: str | None = None, fallback_api_key: str | None = None,
                profile: dict | None = None, extra_tools: list | None = None):
    """Create the agent. Middleware order = outermost first:
    tool policy (security) -> citation numbering -> tool-call cap -> model fallback."""
    middleware = [
        tool_policy_middleware(),                                            # injection-safe tool use
        citation_middleware(),                                               # number every tool result [n]
        ToolCallLimitMiddleware(run_limit=settings.max_tool_calls_per_turn),  # cost / loop guard
    ]
    fallback = settings.fallback_model if fallback is None else fallback
    if fallback:
        middleware.append(ModelFallbackMiddleware(
            build_chat_model(fallback, temperature=temperature, api_key=fallback_api_key)))
    return create_agent(
        model=build_llm(model, temperature, api_key),
        tools=[*persona.tools(), *(extra_tools or [])],
        system_prompt=persona.full_system_prompt(profile),
        middleware=middleware,
    )


# --------------------------------------------------------------------------- #
# Error handling: turn SDK exceptions into actionable messages
# --------------------------------------------------------------------------- #
def friendly_error(exc: Exception) -> str:
    """Map OpenAI / Anthropic / Google / Ollama SDK errors to actionable messages."""
    if isinstance(exc, ConfigurationError):
        return str(exc)
    if isinstance(exc, GraphRecursionError):
        return (f"The assistant needed more than {settings.max_agent_steps} steps and was stopped "
                "to protect your budget. Try a narrower question.")
    name = type(exc).__name__
    status = getattr(exc, "status_code", None) or getattr(getattr(exc, "response", None), "status_code", None)
    msg = str(getattr(exc, "message", exc))[:300]
    if status == 401 or name == "AuthenticationError":
        return "The model provider rejected the API key (401). Check the key for this provider in your .env file."
    if status == 402:
        return "The account is out of credits (402). Top up with the provider (e.g. openrouter.ai/settings/credits)."
    if status == 403 or name == "PermissionDeniedError":
        return "The provider denied the request (403) — the model may not be enabled for your account or region."
    if status == 404 or name == "NotFoundError":
        return ("Model not found (404). Check the model ID, and that it supports tool calling. "
                "Pick another model under ⚙️ Model settings.")
    if status == 429 or name in {"RateLimitError", "ResourceExhausted"}:
        return "Rate limit reached (429). Wait a minute and retry, set a FALLBACK_MODEL, or pick another model."
    if status in {500, 502, 503, 504, 529} or name in {"InternalServerError", "OverloadedError", "ServiceUnavailable"}:
        return f"The provider is temporarily unavailable ({status or name}). Retry shortly or set a FALLBACK_MODEL."
    if status == 400 or name == "BadRequestError":
        return f"The request was rejected (400): {msg}"
    if "Timeout" in name:
        return f"The model did not answer within {settings.llm_timeout_s}s. Retry or choose a faster model."
    if "Connect" in name or "Connection" in name:
        return ("Could not reach the model provider. Check your internet connection (or that Ollama is running "
                "with `ollama serve`) and retry.")
    if status:
        return f"The provider returned HTTP {status}: {msg}"
    return f"Unexpected error ({name}): {msg}"


# --------------------------------------------------------------------------- #
# Streaming: translate LangGraph events into simple UI events
# --------------------------------------------------------------------------- #
@dataclass
class AgentEvent:
    kind: str                 # "token" | "tool_start" | "tool_end" | "done" | "error"
    text: str = ""
    tool_name: str = ""
    tool_call_id: str = ""
    tool_args: dict | None = None
    artifact: Any = None
    messages: list[BaseMessage] | None = None
    new_messages: list[BaseMessage] | None = None
    context: run_context.RunContext | None = None


def _chunk_text(chunk: AIMessage) -> str:
    content = chunk.content
    if isinstance(content, str):
        return content
    return "".join(b.get("text", "") for b in content
                   if isinstance(b, dict) and b.get("type") == "text")


def stream_agent(agent, history: list[BaseMessage], user_text: str,
                 strategy: dict | None = None) -> Iterator[AgentEvent]:
    """Run the agent and yield UI events. `history` is the LangChain message list from
    previous turns (follow-ups keep context). `strategy` selects the retrieval strategy
    (A/B testing). The final "done" event carries the run context: citations, RAG traces."""
    ctx = run_context.start(strategy)
    inputs = {"messages": [*history, HumanMessage(user_text)]}
    config = {"recursion_limit": settings.max_agent_steps * 2 + 1}   # model + tool step per loop
    final_messages: list[BaseMessage] | None = None
    seen_calls: set[str] = set()
    try:
        for mode, data in agent.stream(inputs, config=config,
                                       stream_mode=["messages", "updates", "values"]):
            if mode == "messages":
                chunk, meta = data
                if isinstance(chunk, (AIMessageChunk, AIMessage)) and meta.get("langgraph_node") == "model":
                    text = _chunk_text(chunk)
                    if text:
                        yield AgentEvent("token", text=text)
            elif mode == "updates":
                for _node, update in data.items():
                    msgs = update.get("messages", []) if isinstance(update, dict) else []
                    for msg in msgs:
                        if isinstance(msg, AIMessage):
                            if msg.response_metadata.get("finish_reason") == "content_filter":
                                yield AgentEvent("error", text="The model provider's safety filter blocked this response.")
                            for tc in msg.tool_calls:
                                if tc["id"] in seen_calls:
                                    continue
                                seen_calls.add(tc["id"])
                                yield AgentEvent("tool_start", tool_name=tc["name"],
                                                 tool_call_id=tc["id"], tool_args=tc["args"])
                        elif isinstance(msg, ToolMessage):
                            yield AgentEvent("tool_end", tool_name=msg.name or "",
                                             tool_call_id=msg.tool_call_id,
                                             text=str(msg.content), artifact=msg.artifact)
            elif mode == "values":
                final_messages = data.get("messages")
    except Exception as exc:  # surface API/auth/network errors in the UI
        yield AgentEvent("error", text=friendly_error(exc), context=ctx)
        return
    new = (final_messages or [])[len(history):]
    yield AgentEvent("done", messages=final_messages, new_messages=new, context=ctx)
