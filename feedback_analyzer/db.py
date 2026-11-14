"""Small data-access layer for PostgreSQL: plain SQL with psycopg 3.

Every write is an upsert (INSERT ... ON CONFLICT DO UPDATE), so loading the
same data twice updates rows instead of duplicating them. Callers decide when
to commit: a whole load is one transaction, so a failure leaves no half-written run.
"""

import hashlib
from pathlib import Path

import psycopg
from psycopg.rows import dict_row

from feedback_analyzer.config import get_database_url

SCHEMA = Path(__file__).resolve().parent.parent / "db" / "schema.sql"

PREDICTION_COLUMNS = [
    "is_relevant", "language", "topic", "sentiment", "urgency", "summary_en",
    "safety_concern", "confidence", "route", "route_reasons", "error", "attempts",
    "latency_ms", "input_tokens", "cache_read_tokens", "cache_write_tokens",
    "output_tokens", "cost_usd",
]


def connect(url: str | None = None, schema: str | None = None) -> psycopg.Connection:
    """Open a connection. `schema` sets the search path (tests use a throwaway schema)."""
    options = {"options": f"-c search_path={schema}"} if schema else {}
    return psycopg.connect(url or get_database_url(), row_factory=dict_row, **options)


def prediction_values(row: dict) -> dict:
    """Convert a row from runs.to_row (strings, '' for missing) into database values."""
    def empty_to_none(value):
        return None if value == "" or (isinstance(value, float) and value != value) else value

    values = {c: empty_to_none(row.get(c, "")) for c in PREDICTION_COLUMNS}
    values["language"] = empty_to_none(row.get("language_pred", ""))
    values["is_relevant"] = {"yes": True, "no": False}.get(row.get("is_relevant", ""))
    values["latency_ms"] = round(row["latency_s"] * 1000) if row.get("latency_s") not in (None, "") else None
    if values["safety_concern"] is not None:
        values["safety_concern"] = bool(values["safety_concern"])
    return values


def apply_schema(conn: psycopg.Connection) -> None:
    conn.execute(SCHEMA.read_text(encoding="utf-8"))


def text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def upsert_message(conn: psycopg.Connection, text: str, source: str, *, source_row_id: str | None = None,
                   source_language: str | None = None, test_msg_id: str | None = None) -> int:
    """Store a text once; return its id. Known metadata is filled in, never erased."""
    row = conn.execute(
        """
        INSERT INTO messages (text, text_sha256, source, source_row_id, source_language, test_msg_id)
        VALUES (%s, %s, %s, %s, %s, %s)
        ON CONFLICT (text_sha256) DO UPDATE SET
            source_row_id   = COALESCE(EXCLUDED.source_row_id, messages.source_row_id),
            source_language = COALESCE(EXCLUDED.source_language, messages.source_language),
            test_msg_id     = COALESCE(EXCLUDED.test_msg_id, messages.test_msg_id)
        RETURNING id
        """,
        (text, text_hash(text), source, source_row_id, source_language, test_msg_id),
    ).fetchone()
    return row["id"]


def upsert_human_label(conn: psycopg.Connection, message_id: int, round: str, *, is_relevant: bool,
                       language: str, topic: str | None, sentiment: str | None, urgency: str | None,
                       notes: str | None = None, in_core: bool = True) -> None:
    conn.execute(
        """
        INSERT INTO human_labels (message_id, round, is_relevant, language, topic, sentiment, urgency, notes, in_core)
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
        ON CONFLICT (message_id, round) DO UPDATE SET
            is_relevant = EXCLUDED.is_relevant, language = EXCLUDED.language, topic = EXCLUDED.topic,
            sentiment = EXCLUDED.sentiment, urgency = EXCLUDED.urgency, notes = EXCLUDED.notes,
            in_core = EXCLUDED.in_core
        """,
        (message_id, round, is_relevant, language, topic, sentiment, urgency, notes, in_core),
    )


def upsert_run(conn: psycopg.Connection, run_key: str, *, kind: str, system: str, model: str | None = None,
               prompt_id: str | None = None, effort: str | None = None, sample: int = 0,
               git_commit: str | None = None) -> int:
    row = conn.execute(
        """
        INSERT INTO runs (run_key, kind, system, model, prompt_id, effort, sample, git_commit)
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
        ON CONFLICT (run_key) DO UPDATE SET git_commit = EXCLUDED.git_commit
        RETURNING id
        """,
        (run_key, kind, system, model, prompt_id, effort, sample, git_commit),
    ).fetchone()
    return row["id"]


def upsert_predictions(conn: psycopg.Connection, run_id: int, rows: list[dict]) -> None:
    """`rows`: dicts with message_id and any of PREDICTION_COLUMNS (missing ones become NULL)."""
    columns = ", ".join(PREDICTION_COLUMNS)
    placeholders = ", ".join(["%s"] * (len(PREDICTION_COLUMNS) + 2))
    updates = ", ".join(f"{c} = EXCLUDED.{c}" for c in PREDICTION_COLUMNS)
    with conn.cursor() as cur:
        cur.executemany(
            f"""
            INSERT INTO predictions (run_id, message_id, {columns}) VALUES ({placeholders})
            ON CONFLICT (run_id, message_id) DO UPDATE SET {updates}
            """,
            [(run_id, r["message_id"], *(r.get(c) for c in PREDICTION_COLUMNS)) for r in rows],
        )


def upsert_metrics(conn: psycopg.Connection, run_id: int, rows: list[dict]) -> None:
    """`rows`: dicts with field, language, n, macro_f1 and optionally ci_low, ci_high, accuracy."""
    with conn.cursor() as cur:
        cur.executemany(
            """
            INSERT INTO run_metrics (run_id, field, language, n, macro_f1, ci_low, ci_high, accuracy)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT (run_id, field, language) DO UPDATE SET
                n = EXCLUDED.n, macro_f1 = EXCLUDED.macro_f1, ci_low = EXCLUDED.ci_low,
                ci_high = EXCLUDED.ci_high, accuracy = EXCLUDED.accuracy
            """,
            [(run_id, r["field"], r["language"], r["n"], r["macro_f1"],
              r.get("ci_low"), r.get("ci_high"), r.get("accuracy")) for r in rows],
        )
