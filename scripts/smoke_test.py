"""Check a running deployment from the outside (local Docker or the cloud).

Default checks cost nothing (no model call):
    - GET /health: service up and database reachable
    - POST /classify with a missing field: 422
    - POST /classify with empty text: routed "rejected"
    - the request id sent is echoed back
    - GET /metrics answers
With --with-llm, one real message is classified as well (a fraction of a cent).

Usage:
    python scripts/smoke_test.py http://localhost:8000 [--with-llm]
    SMOKE_API_KEY=... python scripts/smoke_test.py https://<app>.azurecontainerapps.io
Exits with code 1 if any check fails.
"""

import argparse
import json
import os
import sys
import urllib.error
import urllib.request


API_KEY = os.getenv("SMOKE_API_KEY")  # sent as X-API-Key when the deployment requires one


def call(base: str, path: str, body: dict | None = None, request_id: str | None = None,
         api_key: str | None = API_KEY) -> tuple[int, dict, dict]:
    data = json.dumps(body).encode() if body is not None else None
    headers = {"Content-Type": "application/json", **({"X-Request-ID": request_id} if request_id else {}),
               **({"X-API-Key": api_key} if api_key else {})}
    req = urllib.request.Request(base.rstrip("/") + path, data=data, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return r.status, json.loads(r.read()), dict(r.headers)
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"{}"), dict(e.headers)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("base_url")
    parser.add_argument("--with-llm", action="store_true", help="also classify one real message")
    args = parser.parse_args()

    checks = []
    status, body, _ = call(args.base_url, "/health")
    checks.append(("health: service ok", status == 200 and body.get("status") == "ok"))
    checks.append(("health: database ok", body.get("database") == "ok"))
    status, _, _ = call(args.base_url, "/classify", {"msg": "wrong field"})
    checks.append(("missing field -> 422", status == 422))
    status, body, headers = call(args.base_url, "/classify", {"text": "  "}, request_id="smoke-1")
    checks.append(("empty text -> rejected", body.get("route") == "rejected"))
    checks.append(("request id echoed", headers.get("x-request-id", headers.get("X-Request-ID")) == "smoke-1"))
    status, body, _ = call(args.base_url, "/metrics")
    checks.append(("metrics answer", status == 200 and "requests_total" in body))
    if API_KEY:
        status, _, _ = call(args.base_url, "/classify", {"text": "hi"}, api_key="wrong-key")
        checks.append(("wrong key -> 401", status == 401))
    if args.with_llm:
        status, body, _ = call(args.base_url, "/classify",
                               {"text": "My rental car has a flat tyre and I'm on the hard shoulder."})
        checks.append(("real message classified", status == 200 and body.get("analysis") is not None))

    for name, ok in checks:
        print(f"{'PASS' if ok else 'FAIL'}  {name}")
    sys.exit(0 if all(ok for _, ok in checks) else 1)


if __name__ == "__main__":
    main()
