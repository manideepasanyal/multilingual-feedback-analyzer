"""Protection for a public deployment: API keys, a rate limit and a daily cost cap.

    API key      only callers with a key you hand out get answers (401 otherwise)
    rate limit   at most N requests per minute per key (429 + Retry-After)
    daily cap    at most M model calls per day for the whole service: a hard ceiling
                 on spending even if a valid key leaks or a client loops

Limits are kept in memory, which is enough for one replica. With several
replicas they would live in a shared store (Redis) or an API gateway.
"""

import secrets
import threading
import time
from collections import defaultdict
from datetime import UTC, datetime


def key_is_valid(sent: str | None, allowed: list[str]) -> bool:
    """Constant-time comparison, so response timing reveals nothing about the key."""
    if not sent:
        return False
    return any(secrets.compare_digest(sent.encode(), key.encode()) for key in allowed)


class RateLimiter:
    """Fixed one-minute windows per caller."""

    def __init__(self, per_minute: int, clock=time.monotonic):
        self.per_minute, self.clock = per_minute, clock
        self._windows: dict[str, tuple[float, int]] = defaultdict(lambda: (0.0, 0))
        self._lock = threading.Lock()

    def check(self, caller: str) -> int | None:
        """None if allowed, else seconds until the caller may try again."""
        now = self.clock()
        with self._lock:
            start, count = self._windows[caller]
            if now - start >= 60:
                start, count = now, 0
            if count >= self.per_minute:
                return max(1, int(60 - (now - start)) + 1)
            self._windows[caller] = (start, count + 1)
            return None


class DailyCap:
    """At most `limit` model calls per UTC day, across all callers."""

    def __init__(self, limit: int, today=lambda: datetime.now(UTC).date()):
        self.limit, self.today = limit, today
        self._day, self._count = None, 0
        self._lock = threading.Lock()

    def try_consume(self) -> bool:
        with self._lock:
            if self._day != self.today():
                self._day, self._count = self.today(), 0
            if self._count >= self.limit:
                return False
            self._count += 1
            return True
