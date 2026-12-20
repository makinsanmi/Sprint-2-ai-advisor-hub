"""Serve the AI Advisor Hub tools over MCP, so any MCP client (Claude Desktop, Cursor,
VS Code, another agent — or this app itself) can use them.

    python -m mcp_servers.advisor_mcp --domain finance                      # stdio (for desktop clients)
    python -m mcp_servers.advisor_mcp --domain all --transport streamable-http --port 8765
                                                                            # http://127.0.0.1:8765/mcp

Domains: career, techdocs, finance, health, legal, all. Each domain server exposes that
assistant's domain tools plus a search over its knowledge base. Shared utilities
(web search, page fetch, calculator) are included with --with-shared.
"""

from __future__ import annotations

import argparse
import functools
import inspect
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mcp.server.fastmcp import FastMCP  # noqa: E402

from advisor.personas import PERSONAS  # noqa: E402

SHARED = {"web_search", "fetch_webpage", "calculator", "get_current_date"}
WRITE_TOOLS = {"add_docs_to_knowledge_base"}   # modify state: off unless --allow-writes


def _as_mcp_function(lc_tool, name: str):
    """LangChain tool -> plain function with the same signature, returning text only
    (content_and_artifact tools drop their chart artifact for MCP clients)."""
    fn = lc_tool.func

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        out = fn(*args, **kwargs)
        return out[0] if isinstance(out, tuple) else out

    wrapper.__signature__ = inspect.signature(fn).replace(return_annotation=str)
    wrapper.__name__ = name
    return wrapper


def build_server(domain: str, with_shared: bool = False, host: str = "127.0.0.1", port: int = 8765,
                 allow_writes: bool = False) -> FastMCP:
    domains = list(PERSONAS) if domain == "all" else [domain]
    mcp = FastMCP(f"advisor-{domain}", host=host, port=port,
                  instructions=("Tools from AI Advisor Hub: " + ", ".join(PERSONAS[d].name for d in domains)
                                + ". Results come from live public APIs and curated knowledge bases."))
    added: set[str] = set()
    for d in domains:
        persona = PERSONAS[d]
        for t in persona.tools():
            name = f"search_{d}_knowledge_base" if t.name == "search_knowledge_base" else t.name
            if (t.name in SHARED and not with_shared) or (t.name in WRITE_TOOLS and not allow_writes) or name in added:
                continue
            desc = t.description if t.name != "search_knowledge_base" else (
                f"Search the {persona.name}'s curated knowledge base. " + persona.kb_description)
            mcp.add_tool(_as_mcp_function(t, name), name=name, description=desc, structured_output=False)
            added.add(name)
    return mcp


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--domain", default="all", choices=["all", *PERSONAS])
    ap.add_argument("--transport", default="stdio", choices=["stdio", "streamable-http", "sse"])
    ap.add_argument("--host", default="127.0.0.1", help="bind address for HTTP (keep 127.0.0.1 unless proxied)")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--with-shared", action="store_true", help="also expose web search, fetch, calculator, date")
    ap.add_argument("--allow-writes", action="store_true", help="also expose tools that modify the knowledge base")
    args = ap.parse_args()
    build_server(args.domain, args.with_shared, args.host, args.port, args.allow_writes).run(transport=args.transport)


if __name__ == "__main__":
    main()
