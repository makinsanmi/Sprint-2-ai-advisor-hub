"""Per-user rate limiting and spend control, persisted in the events table so limits
survive page reloads and apply across browser tabs.

    per minute : RATE_LIMIT_PER_MINUTE chat messages
    per day    : USER_MSGS_PER_DAY messages (admin can override per user)
    budget     : USER_DAILY_BUDGET_USD estimated spend per rolling 24 h (admin override)
"""

from __future__ import annotations

from dataclasses import dataclass

from . import db
from .auth import User
from .config import settings
from .security import ValidationError


@dataclass
class UsageSnapshot:
    last_minute: int
    last_day: int
    cost_day: float
    per_minute_limit: int
    per_day_limit: int
    budget_day: float

    @property
    def day_fraction(self) -> float:
        return self.last_day / max(self.per_day_limit, 1)

    @property
    def budget_fraction(self) -> float:
        return self.cost_day / self.budget_day if self.budget_day > 0 else 0.0


def snapshot(user: User) -> UsageSnapshot:
    t = db.now()
    row = db.query_one(
        "SELECT SUM(CASE WHEN ts > ? THEN 1 ELSE 0 END) AS m, COUNT(*) AS d, COALESCE(SUM(cost_usd), 0) AS c "
        "FROM events WHERE user_id = ? AND kind = 'chat' AND ts > ?", (t - 60, user.id, t - 86400))
    return UsageSnapshot(
        last_minute=row["m"] or 0, last_day=row["d"] or 0, cost_day=float(row["c"] or 0),
        per_minute_limit=settings.rate_limit_per_minute,
        per_day_limit=user.quota_per_day if user.quota_per_day is not None else settings.user_msgs_per_day,
        budget_day=user.budget_per_day if user.budget_per_day is not None else settings.user_daily_budget_usd,
    )


def check(user: User) -> UsageSnapshot:
    s = snapshot(user)
    if s.last_minute >= s.per_minute_limit:
        raise ValidationError(f"Rate limit: {s.per_minute_limit} messages per minute. Please wait a moment.")
    if s.last_day >= s.per_day_limit:
        raise ValidationError(f"Daily limit reached ({s.per_day_limit} messages in 24 h). Ask an admin to raise it.")
    if s.budget_day > 0 and s.cost_day >= s.budget_day:
        raise ValidationError(f"Daily budget reached (${s.budget_day:.2f} in 24 h). Ask an admin to raise it, "
                              "or switch to a cheaper/local model.")
    return s
