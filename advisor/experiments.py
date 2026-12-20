"""A/B testing of RAG strategies.

Online:  each user is deterministically assigned to one arm (stable across sessions),
         every answer logs its arm, users rate answers 👍/👎, and arms are compared on
         satisfaction (two-proportion z-test), latency, tokens and cost.
Offline: the same strategies are scored on the golden dataset with retrieval metrics.
"""

from __future__ import annotations

import hashlib
import math

from . import db
from .config import settings

STRATEGIES: dict[str, dict] = {
    "similarity": {"mode": "similarity", "k": 5, "label": "Vector similarity, k=5"},
    "mmr": {"mode": "mmr", "k": 5, "label": "MMR (diverse), k=5"},
    "keyword": {"mode": "keyword", "k": 5, "label": "BM25 keyword, k=5"},
    "hybrid": {"mode": "hybrid", "k": 5, "label": "Hybrid vector + BM25, k=5"},
    "hybrid_k8": {"mode": "hybrid", "k": 8, "label": "Hybrid, k=8 (more context)"},
}
EXPERIMENT = "rag_strategy_v1"


def is_enabled() -> bool:
    return bool(db.get_setting("ab_testing_enabled", settings.ab_testing_enabled))


def arms() -> list[str]:
    raw = db.get_setting("ab_arms", settings.ab_arms)
    items = raw if isinstance(raw, list) else str(raw).split(",")
    return [a.strip() for a in items if a.strip() in STRATEGIES] or ["similarity"]


def configure(enabled: bool, arm_names: list[str]) -> None:
    db.set_setting("ab_testing_enabled", bool(enabled))
    db.set_setting("ab_arms", [a for a in arm_names if a in STRATEGIES])


def assign_arm(user_id: int, enabled: bool | None = None) -> str | None:
    """Stable hash-based assignment (same user -> same arm) when the experiment is on."""
    if not (is_enabled() if enabled is None else enabled):
        return None
    options = arms()
    h = int(hashlib.sha256(f"{EXPERIMENT}:{user_id}".encode()).hexdigest(), 16)
    return options[h % len(options)]


def strategy_for(arm: str | None) -> dict:
    if arm and arm in STRATEGIES:
        return {"name": arm, **STRATEGIES[arm]}
    return {"name": "default", "mode": settings.retrieval_mode, "k": settings.retrieval_k,
            "label": f"Default ({settings.retrieval_mode}, k={settings.retrieval_k})"}


def record_feedback(user_id: int, conversation_id: str, message_idx: int, rating: int, persona: str,
                    model: str | None, ab_arm: str | None, comment: str = "") -> None:
    rating = 1 if rating > 0 else -1
    with db.tx() as conn:
        conn.execute(
            "INSERT INTO feedback (ts, user_id, conversation_id, message_idx, persona, model, ab_arm, rating, comment) "
            "VALUES (?,?,?,?,?,?,?,?,?) ON CONFLICT(conversation_id, message_idx, user_id) DO UPDATE SET "
            "rating = excluded.rating, comment = excluded.comment, ts = excluded.ts",
            (db.now(), user_id, conversation_id, message_idx, persona, model, ab_arm, rating, comment[:500]))


def two_proportion_z(s1: int, n1: int, s2: int, n2: int) -> tuple[float, float]:
    """z statistic and two-sided p-value for H0: p1 == p2."""
    if min(n1, n2) == 0:
        return 0.0, 1.0
    p = (s1 + s2) / (n1 + n2)
    se = math.sqrt(p * (1 - p) * (1 / n1 + 1 / n2))
    if se == 0:
        return 0.0, 1.0
    z = (s1 / n1 - s2 / n2) / se
    return z, math.erfc(abs(z) / math.sqrt(2))


def results(since_ts: float = 0.0) -> dict:
    """Per-arm online metrics + significance test between the two best-rated arms."""
    usage = db.query(
        "SELECT ab_arm AS arm, COUNT(*) AS answers, AVG(latency_ms) AS latency_ms, "
        "AVG(COALESCE(input_tokens,0) + COALESCE(output_tokens,0)) AS tokens, AVG(cost_usd) AS cost_usd "
        "FROM events WHERE kind = 'chat' AND ab_arm IS NOT NULL AND ts >= ? GROUP BY ab_arm", (since_ts,))
    fb = {r["arm"]: r for r in db.query(
        "SELECT ab_arm AS arm, SUM(rating > 0) AS up, SUM(rating < 0) AS down FROM feedback "
        "WHERE ab_arm IS NOT NULL AND ts >= ? GROUP BY ab_arm", (since_ts,))}
    rows = []
    for u in usage:
        f = fb.get(u["arm"], {})
        up, down = int(f.get("up") or 0), int(f.get("down") or 0)
        rated = up + down
        rows.append({"arm": u["arm"], "label": STRATEGIES.get(u["arm"], {}).get("label", u["arm"]),
                     "answers": u["answers"], "rated": rated, "thumbs_up": up, "thumbs_down": down,
                     "satisfaction": (up / rated) if rated else None,
                     "avg_latency_ms": round(u["latency_ms"] or 0, 0), "avg_tokens": round(u["tokens"] or 0, 0),
                     "avg_cost_usd": round(u["cost_usd"] or 0, 5)})
    test = None
    rated = sorted([r for r in rows if r["rated"]], key=lambda r: -(r["satisfaction"] or 0))
    if len(rated) >= 2:
        a, b = rated[0], rated[1]
        z, p = two_proportion_z(a["thumbs_up"], a["rated"], b["thumbs_up"], b["rated"])
        test = {"leader": a["arm"], "runner_up": b["arm"], "z": round(z, 3), "p_value": round(p, 4),
                "significant": p < 0.05, "min_ratings_hint": 30}
    return {"experiment": EXPERIMENT, "arms": rows, "test": test}
