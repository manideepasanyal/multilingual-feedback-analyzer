import json
import logging

from feedback_analyzer.logging_setup import JsonFormatter, text_fingerprint


def test_formatter_writes_one_json_object_with_event_and_fields():
    record = logging.LogRecord("feedback_analyzer.api", logging.INFO, __file__, 1, "classification", None, None)
    record.fields = {"latency_ms": 812, "route": "team_queue"}

    entry = json.loads(JsonFormatter().format(record))

    assert entry["event"] == "classification" and entry["level"] == "INFO"
    assert entry["latency_ms"] == 812 and entry["route"] == "team_queue"
    assert entry["ts"].endswith("+00:00")  # timestamps in UTC


def test_fingerprint_identifies_text_without_containing_it():
    fp = text_fingerprint("Mein Name ist Anna Schmidt, Buchung 12345")
    assert fp["text_chars"] == 41 and len(fp["text_sha256_8"]) == 8
    assert "Anna" not in json.dumps(fp)
