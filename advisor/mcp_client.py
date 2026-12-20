"""Use tools from remote (or local) MCP servers inside the assistants.

Servers are configured in mcp_servers.json. Tools are discovered once (cached, with
a timeout), renamed "<server>__<tool>", wrapped so the synchronous agent can call
these async tools, and their outputs are fenced as untrusted content (they come from
a third party). Failures never break the app: the server is just reported as down.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import json
import re
import time
from typing import Any

from langchain_core.tools import BaseTool, StructuredTool

from .config import settings
from .injection import fence_untrusted
from .observability import log

_cache: dict[str, tuple[float, list[BaseTool]]] = {}
_status: dict[str, dict] = {}
TTL_S = 600
LOAD_TIMEOUT_S = 15
CALL_TIMEOUT_S = 60


def load_config() -> dict[str, dict]:
    try:
        raw = json.loads(settings.mcp_servers_file.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return {k: v for k, v in (raw.get("servers") or {}).items() if isinstance(v, dict)}


def _connection(cfg: dict) -> dict:
    t = cfg.get("transport", "streamable_http")
    if t == "stdio":
        return {"transport": "stdio", "command": cfg["command"], "args": cfg.get("args", [])}
    conn = {"transport": t, "url": cfg["url"]}
    if cfg.get("headers"):
        conn["headers"] = cfg["headers"]
    return conn


def _run_async(coro_factory, timeout: float):
    """Run a coroutine to completion from sync code, in a private event loop/thread."""
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(lambda: asyncio.run(coro_factory())).result(timeout=timeout)


def _root_cause(exc: BaseException) -> BaseException:
    """MCP/anyio errors arrive wrapped in ExceptionGroups; report the real cause."""
    while getattr(exc, "exceptions", None):
        exc = exc.exceptions[0]
    return exc


def _safe_name(server: str, tool: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_-]", "_", f"{server}__{tool}")[:64]


def _wrap(server: str, tool: BaseTool) -> BaseTool:
    name = _safe_name(server, tool.name)

    def call(**kwargs: Any) -> str:
        try:
            out = _run_async(lambda: tool.ainvoke(kwargs), CALL_TIMEOUT_S)
        except Exception as exc:
            exc = _root_cause(exc)
            return f"[{name} failed: {type(exc).__name__}: {str(exc)[:200]}]. Try another tool."
        text = out if isinstance(out, str) else (
            "\n".join(getattr(b, "text", None) or (b.get("text", "") if isinstance(b, dict) else str(b)) for b in out)
            if isinstance(out, (list, tuple)) else str(out))
        return fence_untrusted(text[:12000], f"mcp:{server}")

    return StructuredTool.from_function(
        func=call, name=name, args_schema=tool.args_schema,
        description=f"[MCP server '{server}'] {tool.description or ''}"[:1024])


def tools_for_server(server: str, cfg: dict, force: bool = False) -> list[BaseTool]:
    cached = _cache.get(server)
    if cached and not force and time.time() - cached[0] < TTL_S:
        return cached[1]
    from langchain_mcp_adapters.client import MultiServerMCPClient

    t0 = time.perf_counter()
    try:
        client = MultiServerMCPClient({server: _connection(cfg)})
        raw = _run_async(lambda: client.get_tools(server_name=server), LOAD_TIMEOUT_S)
        tools = [_wrap(server, t) for t in raw]
        _status[server] = {"name": server, "ok": True, "tools": [t.name for t in tools], "error": "",
                           "latency_ms": round((time.perf_counter() - t0) * 1000), "checked": time.time()}
    except Exception as exc:
        exc = _root_cause(exc)
        tools = []
        _status[server] = {"name": server, "ok": False, "tools": [], "checked": time.time(),
                           "error": f"{type(exc).__name__}: {str(exc)[:160]}",
                           "latency_ms": round((time.perf_counter() - t0) * 1000)}
        log.warning("MCP server %s unavailable: %s", server, exc)
    _cache[server] = (time.time(), tools)
    return tools


def tools_for_persona(persona_id: str) -> list[BaseTool]:
    if not settings.mcp_enabled:
        return []
    out: list[BaseTool] = []
    for server, cfg in load_config().items():
        if cfg.get("enabled") and persona_id in cfg.get("personas", []):
            out += tools_for_server(server, cfg)
    return out


def mcp_status() -> list[dict]:
    enabled = {k: v for k, v in load_config().items() if v.get("enabled")}
    return [_status.get(k, {"name": k, "ok": False, "tools": [], "error": "not checked yet"}) for k in enabled]


def refresh_all() -> list[dict]:
    for server, cfg in load_config().items():
        if cfg.get("enabled"):
            tools_for_server(server, cfg, force=True)
    return mcp_status()
