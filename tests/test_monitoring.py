from feedback_analyzer.monitoring import Metrics


def event(**fields) -> dict:
    return {"route": "team_queue", "latency_ms": 1000, "cost_usd": 0.0001, "attempts": 1,
            "from_cache": False, "input_tokens": 100, **fields}


def test_cached_answers_do_not_count_as_new_calls_cost_or_retries():
    m = Metrics()
    m.record(event())
    m.record(event(from_cache=True, attempts=2, cost_usd=0.5, latency_ms=9000))

    s = m.snapshot()
    assert s["model_calls"] == 1 and s["from_cache"] == 1
    assert s["validation_retries"] == 0
    assert s["cost_usd_total"] == 0.0001 and s["latency_ms"]["p95"] == 1000


def test_rejected_input_counts_as_a_request_but_not_a_model_call():
    m = Metrics()
    m.record({"route": "rejected", "stored": False})
    s = m.snapshot()
    assert s["requests_total"] == 1 and s["model_calls"] == 0 and s["latency_ms"]["p95"] is None
