"""API tests with a fake LLM client: free, fast and deterministic.

Storage tests use a throwaway schema in the real database and are skipped
when no database is reachable.
"""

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
from tests.test_llm_classifier import VALID, FakeClient, fake_response


@pytest.fixture
def make_client():
    """Start the app with a fake LLM client and optional database schema."""
    def start(*responses, database_url=None, schema=None):
        fake = FakeClient(*responses)
        app.state.classifier = LLMClassifier(client=fake, cache_dir=None)
        app.state.settings = Settings(database_url=database_url, database_schema=schema)
        client = TestClient(app)
        client.fake = fake
        return client
    yield start
    for name in ("classifier", "settings"):
        if hasattr(app.state, name):
            delattr(app.state, name)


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
