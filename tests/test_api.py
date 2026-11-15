"""API tests with a fake LLM client: free, fast and deterministic.

Storage tests use a throwaway schema in the real database and are skipped
when no database is reachable.
"""

import logging
import uuid

import anthropic
import httpx2
import psycopg
import pytest
from fastapi.testclient import TestClient

from feedback_analyzer import db
from feedback_analyzer.api import MAX_REQUEST_CHARS, Settings, app
from feedback_analyzer.config import MissingConfigError, get_database_url
from feedback_analyzer.guardrails import MAX_CHARS
from feedback_analyzer.llm_classifier import LLMClassifier
from feedback_analyzer.monitoring import Metrics
from feedback_analyzer.security import DailyCap, RateLimiter
from tests.test_llm_classifier import INVALID, VALID, FakeClient, fake_response


@pytest.fixture
def make_client():
    """Start the app with a fake LLM client and optional database schema."""
    def start(*responses, database_url=None, schema=None, api_keys=None, per_minute=1000, daily=1000):
        fake = FakeClient(*responses)
        app.state.classifier = LLMClassifier(client=fake, cache_dir=None)
        app.state.settings = Settings(database_url=database_url, database_schema=schema,
                                      api_keys=api_keys or [], rate_limit_per_minute=per_minute,
                                      daily_model_calls=daily)
        app.state.metrics = Metrics()
        app.state.rate_limiter = RateLimiter(per_minute)
        app.state.daily_cap = DailyCap(daily)
        client = TestClient(app)
        client.fake = fake
        return client
    yield start
    for name in ("classifier", "settings", "metrics", "rate_limiter", "daily_cap"):
        if hasattr(app.state, name):
            delattr(app.state, name)
    for handler in logging.getLogger("feedback_analyzer").handlers:  # close test log files
        handler.close()
    logging.getLogger("feedback_analyzer").handlers = []


@pytest.fixture
def test_schema():
    """A real schema for storage tests, committed so the API's own connections see it."""
    try:
        url = get_database_url()
        conn = db.connect(url)
    except (MissingConfigError, psycopg.OperationalError) as e:
        pytest.skip(f"no database available: {e}")
    name = f"test_{uuid.uuid4().hex[:8]}"
    conn.execute(f"CREATE SCHEMA {name}")
    conn.execute(f"SET search_path TO {name}")
    db.apply_schema(conn)
    conn.commit()
    yield url, name
    conn.execute(f"DROP SCHEMA {name} CASCADE")
    conn.commit()
    conn.close()


# --- Request validation -------------------------------------------------------

@pytest.mark.parametrize("body", [{}, {"text": 123}, {"message": "hi"}, {"text": "x" * (MAX_REQUEST_CHARS + 1)}])
def test_invalid_requests_are_refused_with_422(make_client, body):
    client = make_client()
    assert client.post("/classify", json=body).status_code == 422
    assert client.fake.requests == []  # never reached the model


# --- Edge cases: guardrails before the model ----------------------------------

def test_empty_message_is_rejected_without_an_api_call(make_client):
    client = make_client()
    body = client.post("/classify", json={"text": "   "}).json()
    assert body["route"] == "rejected" and body["analysis"] is None
    assert client.fake.requests == []


def test_long_message_goes_to_a_person_without_an_api_call(make_client):
    client = make_client()
    body = client.post("/classify", json={"text": "x" * (MAX_CHARS + 1)}).json()
    assert body["route"] == "human_review" and body["reasons"] == ["too_long"]
    assert client.fake.requests == []


# --- Normal and failure paths -------------------------------------------------

def test_normal_message_returns_analysis_and_route(make_client):
    client = make_client(fake_response({**VALID, "urgency": "high"}))
    response = client.post("/classify", json={"text": "$35 for a bag and boarding in 1h!"})

    assert response.status_code == 200
    body = response.json()
    assert body["route"] == "team_queue_priority" and body["team"] == "pricing"
    assert body["analysis"]["urgency"] == "high"
    assert body["cost_usd"] > 0 and body["stored"] is False  # no database configured


def test_model_failure_goes_to_a_person_instead_of_an_error(make_client):
    request = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
    error = anthropic.InternalServerError("down", response=httpx2.Response(500, request=request), body=None)
    body = make_client(error).post("/classify", json={"text": "My train is late"}).json()

    assert body["route"] == "human_review"
    assert body["reasons"] == ["classification_failed: api_error: InternalServerError"]


def test_unreachable_database_does_not_break_the_answer(make_client):
    client = make_client(fake_response(VALID), database_url="postgresql://nobody@localhost:1/none")
    body = client.post("/classify", json={"text": "$35 for a bag?!"}).json()
    assert body["route"] == "team_queue" and body["stored"] is False


# --- Storage and health -------------------------------------------------------

def test_result_is_stored_as_a_production_prediction(make_client, test_schema):
    url, schema = test_schema
    client = make_client(fake_response(VALID), database_url=url, schema=schema)
    body = client.post("/classify", json={"text": "$35 for a bag?!"}).json()

    assert body["stored"] is True
    with db.connect(url, schema) as conn:
        row = conn.execute(
            "SELECT m.source, r.kind, p.topic, p.route FROM predictions p "
            "JOIN messages m ON m.id = p.message_id JOIN runs r ON r.id = p.run_id").fetchone()
    assert row == {"source": "api", "kind": "production", "topic": "pricing", "route": "team_queue"}


def test_health_reports_database_status(make_client, test_schema):
    url, schema = test_schema
    assert make_client(database_url=url, schema=schema).get("/health").json() == {"status": "ok", "database": "ok"}
    assert make_client().get("/health").json()["database"] == "not configured"


# --- Monitoring ---------------------------------------------------------------

def read_log(path) -> list[dict]:
    import json
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_classification_is_logged_as_json_without_the_message_text(make_client, tmp_path, monkeypatch):
    log_file = tmp_path / "service.log"
    monkeypatch.setenv("LOG_FILE", str(log_file))
    text = "Anna Schmidt here, booking 4711: $35 for a bag?!"
    with make_client(fake_response(VALID)) as client:
        response = client.post("/classify", json={"text": text})

    lines = read_log(log_file)
    event = next(e for e in lines if e["event"] == "classification")
    assert event["route"] == "team_queue" and event["topic"] == "pricing"
    assert event["cost_usd"] > 0 and event["input_tokens"] == 100 and event["latency_ms"] >= 0
    assert event["request_id"] == response.headers["X-Request-ID"]
    assert any(e["event"] == "http_request" and e["status"] == 200 for e in lines)
    assert "Anna" not in log_file.read_text() and "4711" not in log_file.read_text()


def test_validation_failures_are_logged_with_the_rule_not_the_answer(make_client, tmp_path, monkeypatch):
    log_file = tmp_path / "service.log"
    monkeypatch.setenv("LOG_FILE", str(log_file))
    with make_client(fake_response(INVALID), fake_response(VALID)) as client:
        client.post("/classify", json={"text": "$35 for a bag?!"})

    failure = next(e for e in read_log(log_file) if e["event"] == "llm_validation_failed")
    assert "topic must be set" in failure["problems"] and failure["will_retry"] is True
    assert "$35" not in log_file.read_text()


@pytest.mark.parametrize("sent, kept", [("abc-123", True), ("bad id\nINJECTED", False)])
def test_request_id_is_kept_only_if_safe(make_client, sent, kept):
    response = make_client().get("/health", headers={"X-Request-ID": sent})
    assert (response.headers["X-Request-ID"] == sent) is kept


def test_metrics_endpoint_aggregates_recent_classifications(make_client):
    client = make_client(fake_response(INVALID), fake_response(VALID), fake_response({**VALID, "urgency": "high"}))
    client.post("/classify", json={"text": "$35 for a bag?!"})          # needs one retry
    client.post("/classify", json={"text": "fee and boarding in 1h"})   # priority
    client.post("/classify", json={"text": ""})                        # rejected, no model call

    m = client.get("/metrics").json()
    assert m["requests_total"] == 3 and m["model_calls"] == 2
    assert m["routes"] == {"team_queue": 1, "team_queue_priority": 1, "rejected": 1}
    assert m["validation_retries"] == 1 and m["failures"] == 0
    assert m["latency_ms"]["p95"] is not None and m["cost_usd_total"] > 0


def test_startup_creates_the_schema_in_an_empty_database(make_client):
    try:
        url = get_database_url()
        conn = db.connect(url)
    except (MissingConfigError, psycopg.OperationalError) as e:
        pytest.skip(f"no database available: {e}")
    name = f"test_{uuid.uuid4().hex[:8]}"
    conn.execute(f"CREATE SCHEMA {name}")  # empty: no tables yet
    conn.commit()
    try:
        with make_client(database_url=url, schema=name) as client:
            assert client.get("/health").json()["database"] == "ok"
        tables = conn.execute("SELECT count(*) AS n FROM information_schema.tables WHERE table_schema = %s",
                              (name,)).fetchone()["n"]
        assert tables >= 5
    finally:
        conn.execute(f"DROP SCHEMA {name} CASCADE")
        conn.commit()
        conn.close()


def test_startup_survives_an_unreachable_database(make_client):
    with make_client(database_url="postgresql://nobody@localhost:1/none") as client:
        assert client.get("/health").json() == {"status": "ok", "database": "unavailable"}


# --- Protection for a public deployment ---------------------------------------

def test_without_configured_keys_the_api_stays_open_for_local_use(make_client):
    assert make_client(fake_response(VALID)).post("/classify", json={"text": "fee?"}).status_code == 200


@pytest.mark.parametrize("headers", [{}, {"X-API-Key": "wrong"}])
def test_missing_or_wrong_key_is_refused_before_any_model_call(make_client, headers):
    client = make_client(api_keys=["secret-1"])
    assert client.post("/classify", json={"text": "fee?"}, headers=headers).status_code == 401
    assert client.get("/metrics", headers=headers).status_code == 401
    assert client.fake.requests == []


def test_valid_key_works_and_health_stays_open(make_client):
    client = make_client(fake_response(VALID), api_keys=["secret-1", "secret-2"])
    assert client.post("/classify", json={"text": "fee?"}, headers={"X-API-Key": "secret-2"}).status_code == 200
    assert client.get("/health").status_code == 200  # cloud health probes carry no key


def test_rate_limit_returns_429_with_retry_after(make_client):
    client = make_client(per_minute=2)
    statuses = [client.post("/classify", json={"text": ""}).status_code for _ in range(3)]
    assert statuses == [200, 200, 429]
    assert int(client.post("/classify", json={"text": ""}).headers["Retry-After"]) >= 1


def test_daily_cap_stops_model_calls_but_not_free_checks(make_client):
    client = make_client(fake_response(VALID), daily=1)
    assert client.post("/classify", json={"text": "fee?"}).status_code == 200
    assert client.post("/classify", json={"text": "another fee?"}).status_code == 429  # would call the model
    assert client.post("/classify", json={"text": ""}).json()["route"] == "rejected"   # no model call: fine
