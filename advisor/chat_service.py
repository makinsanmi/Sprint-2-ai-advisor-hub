"""One chat turn, end to end, independent of the UI:

  validate -> quotas -> injection shield (+ LLM guard) -> guardrails -> PII redaction
  -> agent stream (citations, RAG traces, tool artifacts) -> output guard
  -> usage & cost -> events/logging -> conversation history
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Iterator

from . import experiments, history, i18n, injection, quotas, security, usage
from .agent import AgentEvent, stream_agent
from .auth import User
from .config import settings
from .observability import log_event
from .personas import PERSONAS
from .providers import ConfigurationError


@dataclass
class PreparedTurn:
    text: str                       # cleaned + PII-redacted text sent to the model
    notices: list[str] = field(default_factory=list)
    guard_banner: str = ""          # alert banner (not blocked)
    language: str | None = None
    shield: injection.InjectionReport | None = None


class TurnBlocked(Exception):
    """Raised when a message is refused before reaching the model (reason is user-safe)."""


def prepare(user: User, persona_id: str, raw_text: str, guard_mode: str | None = None,
            guard_model: str | None = None, guard_key: str | None = None) -> PreparedTurn:
    try:
        text = security.validate_user_message(raw_text)
        quotas.check(user)
    except security.ValidationError as exc:
        log_event("blocked", user_id=user.id, persona=persona_id, status="blocked", detail={"reason": str(exc)[:200]})
        raise TurnBlocked(str(exc)) from exc
    shield = injection.InjectionReport()
    if settings.block_prompt_injection:
        shield = injection.check_user_input(text, api_key=guard_key, guard_mode=guard_mode, guard_model=guard_model)
        if shield.llm_verdict:
            log_event("guard", user_id=user.id, persona=persona_id, model=shield.llm_verdict.get("model"),
                      status="error" if shield.llm_verdict.get("injection") is None else "ok",
                      detail={"verdict": shield.llm_verdict.get("injection")})
        if shield.blocked:
            reason = (shield.llm_verdict or {}).get("reason") or ", ".join(shield.categories)
            log_event("injection_blocked", user_id=user.id, persona=persona_id, status="blocked",
                      detail={"score": shield.score, "categories": shield.categories})
            raise TurnBlocked("🛡️ This message looks like a prompt-injection or jailbreak attempt "
                              f"({reason}), so it was not sent. Please rephrase your question.")
    guard = security.check_guardrails(persona_id, text)
    if guard.blocked:
        log_event("guardrail_blocked", user_id=user.id, persona=persona_id, status="blocked")
        raise TurnBlocked(guard.message)
    red = security.redact_pii(text) if settings.redact_pii else security.RedactionResult(text)
    notices = []
    if shield.categories or (shield.llm_verdict and shield.llm_verdict.get("injection") is not None):
        notices.append(f"🛡️ Security check passed — {shield.summary()}")
    if red.redacted:
        notices.append(f"🔒 Privacy: redacted {red.summary()} before sending to the AI model.")
        log_event("pii_redacted", user_id=user.id, persona=persona_id, detail=red.counts)
    return PreparedTurn(text=red.text, notices=notices, guard_banner=guard.message or "",
                        language=i18n.detect_language(red.text), shield=shield)


@dataclass
class TurnResult:
    answer: str = ""
    tools: list[dict] = field(default_factory=list)
    citations: list[dict] = field(default_factory=list)
    rag_traces: list[dict] = field(default_factory=list)
    usage: dict = field(default_factory=dict)
    latency_ms: float = 0.0
    error: str | None = None
    output_issues: list[str] = field(default_factory=list)
    message_idx: int | None = None


def run(agent, user: User, persona_id: str, conversation_id: str, lc_history: list, turn: PreparedTurn,
        model: str, ab_arm: str | None) -> Iterator[tuple[AgentEvent | None, TurnResult]]:
    """Yields (event, partial_result) while streaming; the final yield has event=None."""
    persona = PERSONAS[persona_id]
    res = TurnResult()
    started: dict[str, float] = {}
    t0 = time.perf_counter()
    system_prompt = persona.full_system_prompt()
    new_messages = []
    ctx = None
    for ev in stream_agent(agent, lc_history, turn.text, strategy=experiments.strategy_for(ab_arm)):
        if ev.kind == "token":
            res.answer += ev.text
        elif ev.kind == "tool_start":
            started[ev.tool_call_id] = time.perf_counter()
            res.tools.append({"id": ev.tool_call_id, "name": ev.tool_name, "args": ev.tool_args, "output": ""})
            if res.answer and not res.answer.endswith("\n\n"):
                res.answer += "\n\n"
        elif ev.kind == "tool_end":
            ms = (time.perf_counter() - started.get(ev.tool_call_id, time.perf_counter())) * 1000
            status = ("blocked" if ev.text.startswith("[BLOCKED") else
                      "error" if ev.text.startswith("[") and "failed" in ev.text[:100] else "ok")
            for t in res.tools:
                if t["id"] == ev.tool_call_id:
                    t.update(output=ev.text[:6000], status=status, latency_ms=round(ms, 1),
                             artifact=ev.artifact if isinstance(ev.artifact, dict) else None)
            log_event("tool", user_id=user.id, conversation_id=conversation_id, persona=persona_id,
                      tool_name=ev.tool_name, status=status, latency_ms=round(ms, 1), ab_arm=ab_arm)
        elif ev.kind == "error":
            res.error = ev.text
            ctx = ev.context or ctx
        elif ev.kind == "done":
            new_messages = ev.new_messages or []
            ctx = ev.context
            lc_history[:] = ev.messages or lc_history
        yield ev, res

    out = injection.check_output(res.answer, system_prompt)      # Layer 6: output guard
    res.answer, res.output_issues = out.text, out.issues
    res.latency_ms = round((time.perf_counter() - t0) * 1000, 1)
    u = usage.from_messages(new_messages, model)
    if u.calls == 0 and res.answer:                               # provider reported nothing: estimate
        u = usage.Usage(usage.estimate_tokens(turn.text), usage.estimate_tokens(res.answer), 1,
                        usage.cost(model, usage.estimate_tokens(turn.text), usage.estimate_tokens(res.answer)))
    res.usage = u.as_dict()
    if ctx:
        res.citations = [c.as_dict() for c in ctx.citations]
        res.rag_traces = ctx.rag_traces
    log_event("chat", user_id=user.id, conversation_id=conversation_id, persona=persona_id, model=model,
              ab_arm=ab_arm, status="error" if res.error else "ok", latency_ms=res.latency_ms,
              input_tokens=u.input_tokens, output_tokens=u.output_tokens, cost_usd=u.cost_usd,
              detail={"tools": [t["name"] for t in res.tools], "citations": len(res.citations),
                      "language": turn.language, "error": (res.error or "")[:200],
                      "output_issues": res.output_issues})
    meta = {"tools": [{k: v for k, v in t.items() if k != "id"} for t in res.tools], "citations": res.citations,
            "rag_traces": res.rag_traces, "usage": res.usage, "model": model, "ab_arm": ab_arm,
            "latency_ms": res.latency_ms, "error": res.error, "output_issues": res.output_issues,
            "notices": ([turn.guard_banner] if turn.guard_banner else [])}
    content = res.answer if not res.error else (res.answer + "\n\n" if res.answer else "") + f"⚠️ **Error:** {res.error}"
    res.message_idx = history.append(conversation_id, "assistant", content, meta)
    if not res.error:
        history.save_lc_state(conversation_id, lc_history)
    yield None, res


def start_conversation(user: User, persona_id: str, first_text: str, model: str, ab_arm: str | None,
                       language: str | None) -> str:
    return history.create(user.id, persona_id, first_text, model=model, ab_arm=ab_arm, language=language)


__all__ = ["ConfigurationError", "PreparedTurn", "TurnBlocked", "TurnResult", "prepare", "run",
           "start_conversation"]
