"""Summarise the service's JSON logs and check them against thresholds (SLOs).

Reads 'classification' and 'llm_*' events written by the API (LOG_FILE) and
prints volume, routes, failures, validation retries, latency per language,
tokens and cost. Exits with code 1 if any threshold is breached, so a
scheduler or CI job can turn a breach into an alert.

Usage:
    python scripts/summarize_logs.py logs/service.log
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

THRESHOLDS = {
    "failure_rate": 0.02,        # share of model calls that ended without a valid answer
    "p95_latency_ms": 5000,
    "usd_per_1000": 0.50,        # ~4x the measured cost: above this, something changed
    "human_review_share": 0.25,  # reviewer capacity; a jump also hints at drift
    "not_stored": 0,
}


def load(path: Path) -> pd.DataFrame:
    events = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return pd.DataFrame(events)


def main() -> None:
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("logs/service.log")
    logs = load(path)
    c = logs[logs["event"] == "classification"].copy()
    if c.empty:
        sys.exit(f"No classification events in {path}")
    called = c[c["latency_ms"].notna()]
    fresh = called[~called["from_cache"].astype(bool)]  # latency and cost of real API calls

    print(f"{len(c)} classifications from {c['ts'].min()} to {c['ts'].max()}\n")
    print("Routes:\n" + c["route"].value_counts(normalize=True).round(2).to_string() + "\n")
    lat = fresh.groupby(fresh["language"].fillna("?"))["latency_ms"].describe(percentiles=[0.5, 0.95])
    print("Latency of API calls (ms) by language:\n" + lat[["count", "50%", "95%"]].round(0).to_string() + "\n")
    tokens = fresh[["input_tokens", "cache_read_tokens", "cache_write_tokens", "output_tokens"]].sum()
    print("Tokens (API calls): " + ", ".join(f"{k} {int(v):,}" for k, v in tokens.items()))
    events = logs["event"].value_counts()
    print(f"Validation failures: {events.get('llm_validation_failed', 0)}, refusals: "
          f"{events.get('llm_refusal', 0)}, API errors: {events.get('llm_api_error', 0)}, "
          f"storage failures: {events.get('storage_failed', 0)}\n")

    measured = {
        "failure_rate": called["error"].notna().mean() if len(called) else 0.0,
        "p95_latency_ms": float(np.percentile(fresh["latency_ms"], 95)) if len(fresh) else 0.0,
        "usd_per_1000": fresh["cost_usd"].mean() * 1000 if len(fresh) else 0.0,
        "human_review_share": (c["route"] == "human_review").mean(),
        "not_stored": int(((~c["stored"].astype(bool)) & (c["route"] != "rejected")).sum()),
    }
    breaches = 0
    print("Checks:")
    for name, limit in THRESHOLDS.items():
        ok = measured[name] <= limit
        breaches += not ok
        print(f"  {'OK   ' if ok else 'ALERT'} {name:20} {measured[name]:10.3f}  (limit {limit})")
    sys.exit(1 if breaches else 0)


if __name__ == "__main__":
    main()
