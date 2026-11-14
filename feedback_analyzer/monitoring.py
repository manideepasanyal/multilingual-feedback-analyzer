"""Live metrics for the running service, kept in memory.

A rolling window of the last classifications (default 1,000) gives the
numbers you check first when something seems wrong: volume, routes, failures,
validation retries, latency percentiles and cost. They reset on restart; the
logs and the database keep the long-term history.
"""

import threading
from collections import Counter, deque

import numpy as np


class Metrics:
    def __init__(self, window: int = 1000):
        self._events = deque(maxlen=window)
        self._lock = threading.Lock()  # requests run in parallel threads
        self.total = 0

    def record(self, event: dict) -> None:
        with self._lock:
            self._events.append(event)
            self.total += 1

    def snapshot(self) -> dict:
        with self._lock:
            events = list(self._events)
        classified = [e for e in events if e.get("latency_ms") is not None]  # got a model answer
        # Latency, cost, tokens and retries count only real API calls. A cached answer still
        # carries the numbers of its original call, which happened earlier and was paid then.
        called = [e for e in classified if not e.get("from_cache")]
        latencies = [e["latency_ms"] for e in called]
        cost = sum(e.get("cost_usd") or 0 for e in called)
        return {
            "requests_total": self.total,
            "window": len(events),
            "routes": dict(Counter(e["route"] for e in events)),
            "failures": sum(1 for e in events if e.get("error")),
            "validation_retries": sum(max((e.get("attempts") or 1) - 1, 0) for e in called),
            "model_calls": len(called),
            "from_cache": len(classified) - len(called),
            "latency_ms": {
                "mean": round(float(np.mean(latencies)), 1) if latencies else None,
                "p50": round(float(np.percentile(latencies, 50)), 1) if latencies else None,
                "p95": round(float(np.percentile(latencies, 95)), 1) if latencies else None,
            },
            "tokens": {k: sum(e.get(k) or 0 for e in called)
                       for k in ["input_tokens", "cache_read_tokens", "cache_write_tokens", "output_tokens"]},
            "cost_usd_total": round(cost, 6),
            "cost_usd_per_1000": round(cost / len(called) * 1000, 4) if called else None,
            "not_stored": sum(1 for e in events if e.get("stored") is False and e["route"] != "rejected"),
        }
