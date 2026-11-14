"""Structured logging: one JSON object per line.

JSON lines can be searched and aggregated by tools (CloudWatch, Azure Monitor,
Grafana Loki, or a pandas script) without fragile text parsing.

Events are logged with an `event` name and their fields passed via `extra`:
    log.info("classification", extra={"fields": {"latency_ms": 812, "route": "team_queue"}})

Never put customer message text into a log: logs are copied, shipped and kept
for a long time. Log the length and a short hash instead (see `text_fingerprint`).
"""

import hashlib
import json
import logging
import sys
from contextvars import ContextVar
from datetime import UTC, datetime

# Set once per HTTP request; every log line written while handling it carries the id,
# including lines from deeper code that knows nothing about requests.
request_id_var: ContextVar[str | None] = ContextVar("request_id", default=None)


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        entry = {
            "ts": datetime.fromtimestamp(record.created, UTC).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "logger": record.name,
            "event": record.getMessage(),
        }
        if (request_id := request_id_var.get()) is not None:
            entry["request_id"] = request_id
        entry.update(getattr(record, "fields", {}))
        if record.exc_info:
            entry["exception"] = self.formatException(record.exc_info)
        return json.dumps(entry, ensure_ascii=False, default=str)


def configure_logging(level: str = "INFO", log_file: str | None = None) -> None:
    """JSON lines to stdout (what containers and cloud platforms collect) and optionally a file."""
    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stdout)]
    if log_file:
        handlers.append(logging.FileHandler(log_file, encoding="utf-8"))
    for handler in handlers:
        handler.setFormatter(JsonFormatter())
    root = logging.getLogger("feedback_analyzer")
    root.handlers = handlers
    root.setLevel(level)
    root.propagate = False


def text_fingerprint(text: str) -> dict:
    """Identify a message in logs without revealing its content."""
    return {"text_chars": len(text), "text_sha256_8": hashlib.sha256(text.encode()).hexdigest()[:8]}
