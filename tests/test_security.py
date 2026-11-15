from datetime import date

from feedback_analyzer.security import DailyCap, RateLimiter, key_is_valid


def test_key_check():
    assert key_is_valid("abc", ["x", "abc"])
    assert not key_is_valid("ab", ["abc"]) and not key_is_valid(None, ["abc"]) and not key_is_valid("", ["abc"])


def test_rate_limiter_resets_after_a_minute():
    now = [0.0]
    limiter = RateLimiter(per_minute=2, clock=lambda: now[0])
    assert limiter.check("a") is None and limiter.check("a") is None
    assert limiter.check("a") is not None   # third call in the same minute
    assert limiter.check("b") is None       # other callers are independent
    now[0] = 61.0
    assert limiter.check("a") is None


def test_daily_cap_resets_on_a_new_day():
    day = [date(2026, 11, 15)]
    cap = DailyCap(limit=1, today=lambda: day[0])
    assert cap.try_consume() and not cap.try_consume()
    day[0] = date(2026, 11, 16)
    assert cap.try_consume()
