"""Token usage and cost.

Tokens come from LangChain's standard `usage_metadata` on every AI message (OpenAI,
OpenRouter, Anthropic, Gemini and Ollama all report it). Cost = tokens x price from
pricing.json (USD per 1M tokens) — an estimate; your provider's invoice is authoritative.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache

from langchain_core.messages import AIMessage, BaseMessage

from .config import PROJECT_ROOT


@lru_cache(maxsize=1)
def price_table() -> dict[str, tuple[float, float]]:
    path = PROJECT_ROOT / "pricing.json"
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raw = {}
    return {k: (float(v[0]), float(v[1])) for k, v in raw.items() if not k.startswith("_")}


def price_for(spec: str) -> tuple[float, float] | None:
    table = price_table()
    if spec in table:
        return table[spec]
    provider = spec.split(":", 1)[0]
    if f"{provider}:*" in table:
        return table[f"{provider}:*"]
    if spec.endswith(":free") and "*:free" in table:
        return table["*:free"]
    return None


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    calls: int = 0
    cost_usd: float | None = 0.0

    def add(self, other: "Usage") -> "Usage":
        cost = None if (self.cost_usd is None or other.cost_usd is None) else self.cost_usd + other.cost_usd
        return Usage(self.input_tokens + other.input_tokens, self.output_tokens + other.output_tokens,
                     self.calls + other.calls, cost)

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    def as_dict(self) -> dict:
        return {"input_tokens": self.input_tokens, "output_tokens": self.output_tokens, "calls": self.calls,
                "cost_usd": round(self.cost_usd, 6) if self.cost_usd is not None else None}


def cost(spec: str, input_tokens: int, output_tokens: int) -> float | None:
    p = price_for(spec)
    if p is None:
        return None
    return input_tokens / 1e6 * p[0] + output_tokens / 1e6 * p[1]


def from_messages(messages: list[BaseMessage], spec: str) -> Usage:
    """Sum usage over the AI messages of one turn."""
    u = Usage()
    for m in messages:
        if isinstance(m, AIMessage) and getattr(m, "usage_metadata", None):
            md = m.usage_metadata
            u.input_tokens += int(md.get("input_tokens") or 0)
            u.output_tokens += int(md.get("output_tokens") or 0)
            u.calls += 1
    u.cost_usd = cost(spec, u.input_tokens, u.output_tokens)
    return u


def estimate_tokens(text: str) -> int:
    """Rough fallback (~4 characters per token) when a provider reports nothing."""
    return max(1, len(text or "") // 4)


def fmt_cost(c: float | None) -> str:
    if c is None:
        return "price unknown"
    return f"${c:.4f}" if c < 1 else f"${c:,.2f}"
