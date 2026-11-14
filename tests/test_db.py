"""Integration tests against the real PostgreSQL database.

Each test runs in its own schema inside one transaction that is never
committed, so the real data is never touched and nothing is left behind.
Skipped when no database is reachable.
"""

import uuid

import psycopg
import pytest

from feedback_analyzer import db
from feedback_analyzer.config import MissingConfigError


@pytest.fixture
def conn():
    try:
        connection = db.connect()
    except (MissingConfigError, psycopg.OperationalError) as e:
        pytest.skip(f"no database available: {e}")
    schema = f"test_{uuid.uuid4().hex[:8]}"
    connection.execute(f"CREATE SCHEMA {schema}")
    connection.execute(f"SET search_path TO {schema}")
    db.apply_schema(connection)
    yield connection
    # Nothing was committed: rolling back removes the schema and every row.
    connection.rollback()
    connection.close()


def test_same_text_is_stored_once_and_metadata_is_kept(conn):
    first = db.upsert_message(conn, "Zug zu spät", "germeval", source_language="de")
    second = db.upsert_message(conn, "Zug zu spät", "germeval", test_msg_id="T001")

    assert first == second
    row = conn.execute("SELECT source_language, test_msg_id FROM messages WHERE id = %s", (first,)).fetchone()
    assert row == {"source_language": "de", "test_msg_id": "T001"}


def test_loading_a_run_twice_updates_instead_of_duplicating(conn):
    message_id = db.upsert_message(conn, "$35 for a bag?!", "airline")
    run_id = db.upsert_run(conn, "haiku test", kind="evaluation", system="llm", model="claude-haiku-5-5")
    prediction = {"message_id": message_id, "is_relevant": True, "language": "en", "topic": "pricing",
                  "sentiment": "negative", "urgency": "low", "route": "team_queue", "cost_usd": 0.0001}

    db.upsert_predictions(conn, run_id, [prediction])
    db.upsert_predictions(conn, db.upsert_run(conn, "haiku test", kind="evaluation", system="llm"),
                          [{**prediction, "urgency": "high"}])

    rows = conn.execute("SELECT urgency FROM predictions").fetchall()
    assert rows == [{"urgency": "high"}]


def test_database_refuses_labels_that_break_the_rules(conn):
    message_id = db.upsert_message(conn, "News about a strike", "germeval")
    with pytest.raises(psycopg.errors.CheckViolation):
        db.upsert_human_label(conn, message_id, "main", is_relevant=False, language="de",
                              topic="pricing", sentiment=None, urgency=None)


def test_view_joins_predictions_to_main_labels(conn):
    message_id = db.upsert_message(conn, "$35 for a bag?!", "airline", test_msg_id="T999")
    db.upsert_human_label(conn, message_id, "main", is_relevant=True, language="en",
                          topic="pricing", sentiment="negative", urgency="low")
    run_id = db.upsert_run(conn, "r", kind="evaluation", system="llm")
    db.upsert_predictions(conn, run_id, [{"message_id": message_id, "is_relevant": True, "topic": "booking"}])
    db.upsert_metrics(conn, run_id, [{"field": "topic", "language": "all", "n": 1, "macro_f1": 0.0}])

    row = conn.execute("SELECT label_topic, pred_topic FROM prediction_vs_label").fetchone()
    assert row == {"label_topic": "pricing", "pred_topic": "booking"}
