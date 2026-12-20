"""Per-request context shared by the agent's tools while one answer is produced.

* citations  - every knowledge-base passage, web result and tool result gets a
               number [n]; the model cites those numbers inline and the UI lists them
* rag_traces - step-by-step retrieval traces for the RAG visualisation
* strategy   - the retrieval strategy for this request (A/B testing arm)
* tool_artifacts - chart-ready data returned by tools (tool-result visualisation)

Stored in a ContextVar so tools (which may run in worker threads, with the context
copied) all see the same mutable object.
"""

from __future__ import annotations

import contextvars
import threading
from dataclasses import dataclass, field


@dataclass
class Citation:
    n: int
    kind: str                 # kb | web | tool | mcp
    label: str
    url: str | None = None
    snippet: str = ""
    score: float | None = None
    tool: str | None = None

    def as_dict(self) -> dict:
        return {k: v for k, v in self.__dict__.items() if v not in (None, "")}


@dataclass
class RunContext:
    strategy: dict = field(default_factory=dict)       # {"name", "mode", "k"}
    citations: list[Citation] = field(default_factory=list)
    rag_traces: list[dict] = field(default_factory=list)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def cite(self, kind: str, label: str, url: str | None = None, snippet: str = "",
             score: float | None = None, tool: str | None = None) -> int:
        with self._lock:
            key = (label, url, snippet[:80])
            for c in self.citations:
                if (c.label, c.url, c.snippet[:80]) == key:
                    return c.n
            n = len(self.citations) + 1
            self.citations.append(Citation(n, kind, label, url, snippet[:400], score, tool))
            return n


_current: contextvars.ContextVar[RunContext | None] = contextvars.ContextVar("advisor_run_context", default=None)


def start(strategy: dict | None = None) -> RunContext:
    ctx = RunContext(strategy=strategy or {})
    _current.set(ctx)
    return ctx


def current() -> RunContext | None:
    return _current.get()


def cite(kind: str, label: str, **kw) -> int | None:
    ctx = _current.get()
    return ctx.cite(kind, label, **kw) if ctx else None
