"""Conversation history: every chat is saved per user and per assistant, can be
searched, renamed, resumed (full LangChain context restored) and deleted."""

from __future__ import annotations

import uuid

from langchain_core.messages import BaseMessage, messages_from_dict, messages_to_dict

from . import db
from .security import ValidationError


def _title_from(text: str) -> str:
    text = " ".join((text or "").split())
    return (text[:57] + "…") if len(text) > 58 else (text or "New conversation")


def create(user_id: int, persona: str, first_message: str = "", model: str | None = None,
           ab_arm: str | None = None, language: str | None = None) -> str:
    cid = uuid.uuid4().hex
    t = db.now()
    with db.tx() as conn:
        conn.execute("INSERT INTO conversations (id, user_id, persona, title, model, ab_arm, language, created_at, "
                     "updated_at) VALUES (?,?,?,?,?,?,?,?,?)",
                     (cid, user_id, persona, _title_from(first_message), model, ab_arm, language, t, t))
    return cid


def get(conversation_id: str, user_id: int) -> dict:
    row = db.query_one("SELECT * FROM conversations WHERE id = ? AND user_id = ?", (conversation_id, user_id))
    if not row:
        raise ValidationError("Conversation not found.")
    return row


def list_for_user(user_id: int, persona: str | None = None, search: str | None = None,
                  limit: int = 100, include_archived: bool = False) -> list[dict]:
    sql = ("SELECT c.*, (SELECT COUNT(*) FROM messages m WHERE m.conversation_id = c.id) AS n_messages "
           "FROM conversations c WHERE c.user_id = ?")
    params: list = [user_id]
    if persona:
        sql += " AND c.persona = ?"
        params.append(persona)
    if not include_archived:
        sql += " AND c.archived = 0"
    if search:
        sql += (" AND (c.title LIKE ? OR EXISTS (SELECT 1 FROM messages m WHERE m.conversation_id = c.id "
                "AND m.content LIKE ?))")
        like = f"%{search.strip()[:100]}%"
        params += [like, like]
    sql += " ORDER BY c.updated_at DESC LIMIT ?"
    params.append(limit)
    return db.query(sql, tuple(params))


def messages(conversation_id: str) -> list[dict]:
    rows = db.query("SELECT idx, role, content, meta, created_at FROM messages WHERE conversation_id = ? "
                    "ORDER BY idx", (conversation_id,))
    return [{"role": r["role"], "content": r["content"], "created_at": r["created_at"], "idx": r["idx"],
             **db.loads(r["meta"])} for r in rows]


def append(conversation_id: str, role: str, content: str, meta: dict | None = None) -> int:
    t = db.now()
    with db.tx() as conn:
        idx = conn.execute("SELECT COALESCE(MAX(idx), -1) + 1 FROM messages WHERE conversation_id = ?",
                           (conversation_id,)).fetchone()[0]
        conn.execute("INSERT INTO messages (conversation_id, idx, role, content, meta, created_at) "
                     "VALUES (?,?,?,?,?,?)", (conversation_id, idx, role, content, db.dumps(meta or {}), t))
        conn.execute("UPDATE conversations SET updated_at = ? WHERE id = ?", (t, conversation_id))
    return idx


def save_lc_state(conversation_id: str, lc_messages: list[BaseMessage]) -> None:
    payload = db.dumps(messages_to_dict(lc_messages))
    with db.tx() as conn:
        conn.execute("INSERT INTO lc_state (conversation_id, messages_json) VALUES (?, ?) "
                     "ON CONFLICT(conversation_id) DO UPDATE SET messages_json = excluded.messages_json",
                     (conversation_id, payload))


def load_lc_state(conversation_id: str) -> list[BaseMessage]:
    row = db.query_one("SELECT messages_json FROM lc_state WHERE conversation_id = ?", (conversation_id,))
    if not row:
        return []
    try:
        return messages_from_dict(db.loads(row["messages_json"], []))
    except Exception:
        return []


def rename(conversation_id: str, user_id: int, title: str) -> None:
    get(conversation_id, user_id)
    with db.tx() as conn:
        conn.execute("UPDATE conversations SET title = ? WHERE id = ?", ((title or "").strip()[:80] or "Untitled",
                                                                         conversation_id))


def set_archived(conversation_id: str, user_id: int, archived: bool = True) -> None:
    get(conversation_id, user_id)
    with db.tx() as conn:
        conn.execute("UPDATE conversations SET archived = ? WHERE id = ?", (int(archived), conversation_id))


def delete(conversation_id: str, user_id: int) -> None:
    get(conversation_id, user_id)
    with db.tx() as conn:
        conn.execute("DELETE FROM conversations WHERE id = ?", (conversation_id,))


def delete_all(user_id: int) -> int:
    with db.tx() as conn:
        return conn.execute("DELETE FROM conversations WHERE user_id = ?", (user_id,)).rowcount
