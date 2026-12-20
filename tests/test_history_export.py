"""Conversation history persistence and export formats."""

import csv
import io
import json

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from advisor import export, history

MSGS = [
    {"role": "user", "content": "Analyse NVDA — résumé 🚀", "created_at": 1795374013},
    {"role": "assistant", "content": "## Short answer\nNVDA is **up 40%** [1].\n\n| Metric | Value |\n|---|---|\n| CAGR | 40% |",
     "citations": [{"n": 1, "kind": "tool", "label": "Yahoo Finance quote", "url": "https://finance.yahoo.com/quote/NVDA"}],
     "tools": [{"name": "get_stock_quote", "args": {"ticker": "NVDA"}, "output": "ok"}],
     "usage": {"input_tokens": 1200, "output_tokens": 300, "cost_usd": 0.0123}, "model": "openai:gpt-4o-mini"},
]


def test_history_roundtrip(user):
    cid = history.create(user.id, "finance", "Analyse NVDA's trend " * 10)
    for m in MSGS:
        history.append(cid, m["role"], m["content"], {k: v for k, v in m.items() if k not in {"role", "content"}})
    lc = [HumanMessage("hi"), AIMessage("", tool_calls=[{"name": "x", "id": "1", "args": {}}]),
          ToolMessage("r", tool_call_id="1", name="x"), AIMessage("done")]
    history.save_lc_state(cid, lc)
    assert [type(m).__name__ for m in history.load_lc_state(cid)] == ["HumanMessage", "AIMessage", "ToolMessage",
                                                                      "AIMessage"]
    conv = history.get(cid, user.id)
    assert conv["title"].endswith("…") and len(conv["title"]) <= 60
    msgs = history.messages(cid)
    assert msgs[1]["citations"][0]["n"] == 1 and msgs[1]["usage"]["output_tokens"] == 300
    assert history.list_for_user(user.id, search="CAGR")[0]["id"] == cid      # searches message bodies
    assert history.list_for_user(user.id, persona="legal") == []
    history.rename(cid, user.id, "NVDA review")
    history.set_archived(cid, user.id, True)
    assert history.list_for_user(user.id) == []
    assert history.list_for_user(user.id, include_archived=True)[0]["title"] == "NVDA review"
    history.delete(cid, user.id)
    assert history.list_for_user(user.id, include_archived=True) == []


def test_history_ownership(user):
    from advisor import auth

    other = auth.register("mallory", "passw0rd456")
    cid = history.create(user.id, "career", "mine")
    import pytest

    from advisor.security import ValidationError
    with pytest.raises(ValidationError):
        history.get(cid, other.id)


def test_exports():
    conv = {"id": "c1", "title": "NVDA analysis", "persona": "finance"}
    pdf, name, mime = export.export("pdf", conv, "Financial Advisor", MSGS, "Not advice.", "Tester")
    assert pdf.startswith(b"%PDF") and name == "nvda-analysis.pdf" and mime == "application/pdf"
    data = json.loads(export.export("json", conv, "Financial Advisor", MSGS)[0])
    assert data["messages"][1]["citations"][0]["url"].startswith("https://") and data["conversation"]["title"]
    rows = list(csv.reader(io.StringIO(export.export("csv", conv, "Financial Advisor", MSGS)[0].decode("utf-8-sig"))))
    assert rows[0][:3] == ["index", "timestamp", "role"] and rows[2][7] == "0.0123" and "[1] Yahoo" in rows[2][9]
    md = export.export("md", conv, "Financial Advisor", MSGS, "Not advice.")[0].decode("utf-8")
    assert "**Sources**" in md and "Not advice." in md
