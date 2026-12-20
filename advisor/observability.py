"""Logging & monitoring.

* Structured JSON logs  -> logs/app.log (rotating, 5 x 5 MB) + console
* Events table          -> every chat turn, tool call, login, block, error, sync
                           (powers the analytics dashboard and per-user quotas)
* Health checks         -> vector DB, database, providers, MCP servers, disk
* Optional tracing      -> set LANGSMITH_TRACING=true + LANGSMITH_API_KEY to send
                           LangChain traces to LangSmith (no code change needed)
"""

from __future__ import annotations

import json
import logging
import shutil
import time
from contextlib import contextmanager
from logging.handlers import RotatingFileHandler
from typing import Any

from . import db
from .config import settings

_configured = False


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {"ts": round(record.created, 3), "level": record.levelname, "logger": record.name,
                   "msg": record.getMessage()}
        for k in ("event", "user_id", "persona", "model", "tool", "latency_ms", "status"):
            if hasattr(record, k):
                payload[k] = getattr(record, k)
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False, default=str)


def get_logger(name: str = "advisor") -> logging.Logger:
    global _configured
    logger = logging.getLogger(name)
    if not _configured:
        root = logging.getLogger("advisor")
        root.setLevel(settings.log_level.upper())
        try:
            settings.log_dir.mkdir(parents=True, exist_ok=True)
            fh = RotatingFileHandler(settings.log_dir / "app.log", maxBytes=5_000_000, backupCount=5,
                                     encoding="utf-8")
            fh.setFormatter(JsonFormatter())
            root.addHandler(fh)
        except OSError:
            pass
        root.propagate = False
        _configured = True
    return logger


log = get_logger("advisor")

# never log these (secrets / raw personal data)
_REDACT_KEYS = {"password", "api_key", "key", "token", "secret"}


def _clean(detail: dict | None) -> dict:
    return {k: ("[redacted]" if k.lower() in _REDACT_KEYS else v) for k, v in (detail or {}).items()}


def log_event(kind: str, *, user_id: int | None = None, conversation_id: str | None = None,
              persona: str | None = None, status: str | None = None, model: str | None = None,
              tool_name: str | None = None, ab_arm: str | None = None, latency_ms: float | None = None,
              input_tokens: int | None = None, output_tokens: int | None = None, cost_usd: float | None = None,
              detail: dict | None = None) -> None:
    """Write an event row + a structured log line. Never raises (monitoring must not break the app)."""
    detail = _clean(detail)
    try:
        with db.tx() as conn:
            conn.execute(
                "INSERT INTO events (ts, user_id, conversation_id, persona, kind, status, model, tool_name, ab_arm, "
                "latency_ms, input_tokens, output_tokens, cost_usd, detail) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (db.now(), user_id, conversation_id, persona, kind, status, model, tool_name, ab_arm, latency_ms,
                 input_tokens, output_tokens, cost_usd, db.dumps(detail)))
    except Exception as exc:  # pragma: no cover - logging must never crash the app
        log.warning("event write failed: %s", exc)
    level = logging.WARNING if status in {"error", "blocked"} else logging.INFO
    log.log(level, kind, extra={"event": kind, "user_id": user_id, "persona": persona, "model": model,
                                "tool": tool_name, "latency_ms": latency_ms, "status": status})


@contextmanager
def timer():
    t = {"start": time.perf_counter(), "ms": 0.0}
    try:
        yield t
    finally:
        t["ms"] = round((time.perf_counter() - t["start"]) * 1000, 1)


# --------------------------------------------------------------------------- #
# Health checks
# --------------------------------------------------------------------------- #
def health_checks() -> list[dict[str, Any]]:
    from . import knowledge
    from .providers import PROVIDERS, is_configured

    checks: list[dict[str, Any]] = []

    def add(name, ok, detail):
        checks.append({"check": name, "status": "ok" if ok else ("warn" if ok is None else "fail"), "detail": detail})

    try:
        n = db.query_one("SELECT COUNT(*) AS n FROM events")["n"]
        add("Database", True, f"{db.db_path().name} · {n:,} events")
    except Exception as exc:
        add("Database", False, str(exc))
    try:
        from .personas import PERSONAS

        total = sum(knowledge.collection_stats(p.collection)["chunks"] for p in PERSONAS.values())
        add("Vector database", True, f"{total:,} chunks across {len(PERSONAS)} collections")
    except Exception as exc:
        add("Vector database", False, str(exc))
    configured = [p for p in PROVIDERS if PROVIDERS[p].needs_key and is_configured(p)]
    add("LLM providers", True if configured else None,
        f"server keys: {', '.join(configured) or 'none (users add their own keys)'} · ollama: local, if running")
    try:
        from .mcp_client import mcp_status

        st = mcp_status()
        if st:
            bad = [s for s in st if not s["ok"]]
            add("MCP servers", None if bad else True,
                "; ".join(f"{s['name']}: {'ok' if s['ok'] else s['error']}" for s in st))
    except Exception as exc:
        add("MCP servers", None, str(exc))
    usage = shutil.disk_usage(settings.data_dir if settings.data_dir.exists() else ".")
    free_gb = usage.free / 1e9
    add("Disk space", free_gb > 1 or None, f"{free_gb:,.1f} GB free")
    recent_err = db.query_one("SELECT COUNT(*) AS n FROM events WHERE status = 'error' AND ts > ?",
                              (db.now() - 3600,))["n"]
    add("Errors (last hour)", recent_err < 10 or None, f"{recent_err} error events")
    return checks


def tail_log(lines: int = 200) -> list[dict]:
    path = settings.log_dir / "app.log"
    if not path.exists():
        return []
    out = []
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines()[-lines:]:
        try:
            out.append(json.loads(line))
        except ValueError:
            continue
    return out[::-1]
