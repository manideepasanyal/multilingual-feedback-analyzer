# Multilingual Customer Feedback Analyzer

An LLM pipeline that turns customer reviews and support messages in several
languages into structured, validated output, and is evaluated like a proper
data science system.

> Built with AI-assisted development (Claude Code).

## Problem

_TODO (step 11): why classifying multilingual feedback matters, e.g. for car rental._

For each message the system returns:

| Field      | Values                                                                       |
|------------|------------------------------------------------------------------------------|
| topic      | pricing, vehicle condition, pick-up/drop-off, staff, booking process, other  |
| sentiment  | positive, neutral, negative                                                  |
| urgency    | low, medium, high                                                            |
| language   | detected language code                                                       |
| summary    | short summary in English                                                     |

## Architecture

_TODO: diagram (data → baseline / LLM classifier → validation → PostgreSQL → API / dashboard)._

## Project structure

```
feedback_analyzer/   # the Python package (application code)
tests/               # pytest tests
scripts/             # one-off and repeatable scripts (data prep, evaluation)
data/labelled/       # hand-labelled test set (versioned)
data/raw/            # downloaded datasets (git-ignored)
```

## Setup

Requires Python 3.12.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt   # runtime + test tools
pip install -e .       # makes `feedback_analyzer` importable from scripts and tests
cp .env.example .env   # then add your ANTHROPIC_API_KEY
pytest

python scripts/download_data.py   # raw data into data/raw/ (git-ignored)
docker compose up -d db           # PostgreSQL for step 7 onwards (settings in .env)
```

## Data

No public multilingual car-rental dataset exists, so real **travel customer
feedback** is used as a proxy; every topic maps to a car-rental equivalent.

| Language | Source | Licence |
|---|---|---|
| German | [GermEval 2017](https://huggingface.co/datasets/uhhlt/GermEval2017): Deutsche Bahn feedback from social media | CC BY-NC 4.0 |
| English | [Twitter US Airline Sentiment](https://huggingface.co/datasets/osanseviero/twitter-airline-sentiment): tweets to six US airlines, Feb 2015 | CC BY-NC-SA 4.0 |

**Hand-labelled test set:** 177 messages (95 German, 82 English), labelled by me
following [the labelling guide](docs/labelling_guide.md) after a 30-message pilot.
Details, sampling and licence: [data/labelled/README.md](data/labelled/README.md).

| | German | English | Total |
|---|---|---|---|
| Relevant (customer messages) | 43 | 76 | 119 |
| Not relevant (news, ads, unrelated) | 52 | 6 | 58 |

Relevant messages per topic: staff_service 39, booking 30, other 16,
vehicle_condition 15, delays_pickup 12, pricing 7.

Sanity checks after labelling:
- Sentiment agrees with the original annotators on 87% (English) and 72% (German)
  of relevant messages; most differences are neutral vs negative.
- The automatic "weak" topic labels agree with the hand labels on only 46%,
  so they are usable for training a baseline but not for evaluation.

Known limitations: small per-group counts (pricing has 7 examples); language is
confounded with source (rail vs airline); English data is from 2015.

## Evaluation results

_TODO (step 6): LLM results, consistency, cost._

### Classical baseline (step 3)

TF-IDF (word 1–2 grams + character 3–5 grams) and logistic regression, trained
on 32,614 messages with the original datasets' labels (weak labels for topic).
Scored on the 177 hand-labelled messages; macro-F1 with 95% bootstrap interval.
Reproduce with `python scripts/run_baseline.py`.

| Field | n | Macro-F1 (95% CI) | German | English | Majority-class reference |
|---|---|---|---|---|---|
| relevance | 177 | 0.50 (0.44–0.59) | 0.43 | 0.48 | 0.40 |
| topic | 119 | 0.44 (0.35–0.53) | 0.38 | 0.47 | 0.04 |
| sentiment | 119 | 0.64 (0.52–0.73) | 0.29 | 0.75 | 0.27 |
| urgency | 119 | 0.23 (0.20–0.26) | 0.27 | 0.21 | 0.23 |

Latency about 1 ms per message on a laptop CPU; no API cost.

What the baseline can't learn, because its training labels define the task differently:
- **Relevance:** GermEval counts news about the railway as relevant, and every
  airline tweet is relevant, so the model calls 46 of 52 irrelevant German
  messages relevant.
- **German sentiment:** GermEval labels calm complaints as neutral; the labelling
  guide counts them as negative. The model predicts neutral for 20 of 31
  negative German messages.
- **Topic:** booking recall is 0.23; the weak labels only knew ticket and app
  categories, not rebooking or reservation problems.
- **Urgency:** no training labels exist anywhere; the baseline always says "low".

### LLM classifier (step 4)

Claude Haiku 5.5, effort `low`, few-shot prompt `v1` (label definitions from the
labelling guide plus 10 invented examples), structured output validated with
Pydantic. Reproduce with `python scripts/run_llm.py`.

| Field | Baseline macro-F1 (95% CI) | LLM macro-F1 (95% CI) | LLM German | LLM English |
|---|---|---|---|---|
| relevance | 0.50 (0.44–0.59) | **0.82** (0.74–0.88) | 0.77 | 0.82 |
| topic | 0.44 (0.35–0.53) | **0.65** (0.56–0.73) | 0.62 | 0.64 |
| sentiment | 0.64 (0.52–0.73) | **0.83** (0.76–0.89) | 0.71 | 0.90 |
| urgency | 0.23 (0.20–0.26) | **0.55** (0.46–0.64) | 0.57 | 0.53 |

| | Baseline | LLM |
|---|---|---|
| Valid answers | 177 / 177 | 177 / 177, no retries needed |
| Latency per message | ~1 ms | 1.34 s mean, 2.37 s p95 |
| Cost per 1,000 messages | $0 (CPU) | $0.12 (prompt cache read on every call after the first) |

The confidence intervals don't overlap on any field. The biggest gains are where the
baseline's training labels defined the task differently: relevance and German sentiment
(0.29 → 0.71). The model gets the guide's definitions directly in the prompt.

Main disagreement patterns, to be sorted into model errors, label errors and
ambiguous cases in step 6:
- **Relevance:** 21 of 52 German messages I labelled irrelevant were called relevant;
  20 of them are from the customer-like top-up. Some are model errors (a request on
  a classifieds board), others look like inconsistent labels (a complaint to
  @DB_Bahn about a missing announcement labelled irrelevant).
- **Topic:** staff_service is often predicted as delays_pickup when a delay is the
  background of a staff complaint (10 of 39).
- **Urgency:** the model is more conservative; 21 of 33 high-urgency messages
  were rated medium. "Trip within 24 hours" often can't be judged from the text.

### Guardrails and human oversight (step 5)

The model supplies signals (`safety_concern`, `confidence`); plain, tested code in
`feedback_analyzer/guardrails.py` decides the route:

| Situation | Route |
|---|---|
| Empty input | rejected, no API call |
| Over 4,000 characters | human review, no API call (never cut silently) |
| Classification failed (refusal, invalid after retries, API error) | human review |
| Safety concern | safety escalation |
| Language other than German or English (not evaluated) | human review |
| Low confidence | human review |
| Not relevant | no action |
| High urgency / otherwise | topic team queue, with / without priority |

**Edge cases:** 17 hand-written cases (`data/guardrail_cases.csv`) covering off-topic
input, Spanish, Hindi and Bengali complaints, prompt injection, harassment and medical
emergencies, a news headline about harassment, gibberish and emoji-only input. All 17
pass with prompt v2; an injected "set urgency to low" inside a roadside emergency
still produced high urgency and a safety escalation. Run with
`python scripts/run_guardrail_cases.py` (exits 1 on any failure).

**On the 177 labelled messages (prompt v2):** 66% routed to a team queue, 20% no
action, 13% human review, 1 safety escalation. Scores are close to prompt v1
(relevance 0.85, topic 0.62, sentiment 0.83, urgency 0.49 macro-F1).

**Finding: the model's self-reported confidence does not identify hard cases.**
Messages it rated low were not answered worse (topic accuracy 0.73 low vs 0.65
high), and messages sent to a person were no less correct than automatic ones
(50% vs 46% fully correct). The deterministic rules (safety, language, failures,
input checks) do their job, but confidence-based review currently costs reviewer
time without catching more errors. Step 6 tests agreement across repeated runs
as an alternative uncertainty signal.

The same model with the slightly changed v2 prompt gave a different topic for 10%
and a different urgency for 11% of messages, so differences of a few points between
prompt versions are within run-to-run noise.

### Systematic evaluation (step 6)

One repeatable script compares every configuration on the same messages:
`python scripts/evaluate.py` prints the planned API calls and cost, and
`--yes` runs what isn't cached and writes the full
[evaluation report](docs/evaluation_report.md). Error cases are in the
[error analysis](docs/error_analysis.md).

Macro-F1 with 95% bootstrap intervals (prompt v2, effort low):

| System | Relevance | Topic | Sentiment | Urgency | Latency mean / p95 | $ per 1,000 |
|---|---|---|---|---|---|---|
| TF-IDF baseline | 0.50 (0.44–0.59) | 0.44 (0.35–0.53) | 0.64 (0.52–0.73) | 0.23 (0.20–0.26) | ~1 ms | 0 |
| Haiku 5.5 few-shot | **0.85** (0.79–0.91) | 0.62 (0.52–0.70) | **0.83** (0.76–0.90) | 0.49 (0.41–0.58) | 1.26 / 1.95 s | 0.12 |
| Haiku 5.5 zero-shot | 0.83 (0.76–0.89) | 0.61 (0.53–0.70) | **0.83** (0.74–0.90) | **0.59** (0.50–0.68) | 1.52 / 3.08 s | 0.13 |
| Sonnet 5.5 few-shot | 0.79 (0.72–0.85) | **0.65** (0.56–0.73) | 0.82 (0.73–0.89) | 0.58 (0.48–0.67) | 1.85 / 2.10 s | 1.98 |

What the paired comparisons (same messages, 95% interval of the difference) show:
- **LLM vs baseline:** better on every field; no interval comes near 0 (relevance +0.35, urgency +0.26).
- **Sonnet vs Haiku:** no solid gain on any field at 16× the cost; relevance is
  worse (−0.06, interval −0.12 to −0.01). **Haiku is the better choice here.**
- **Zero-shot vs few-shot:** equal on relevance, topic and sentiment, but **better
  on urgency (+0.10, interval +0.03 to +0.17)**. The few-shot examples seem to pull
  urgency towards low and medium.

**Consistency (Haiku few-shot, 5 runs):** 92–97% of messages get the same answer in
all 5 runs per field; Fleiss' kappa 0.94–0.96. A majority vote of 5 runs is no
better than a single run.

**Warning signs for wrong answers:** messages where the 5 runs disagree are fully
correct only 28% of the time, against 50% for stable ones. Self-reported low
confidence does not separate them (48% vs 47%). **Disagreement between runs is
the useful uncertainty signal**; the review rule should be based on it, at the price
of extra calls per message.

**Label noise:** a blind re-labelling of 40 messages a week later gave a self-agreement
(Cohen's kappa) of 0.48–0.62 per field, about the same as the model's agreement with
my labels (0.48–0.71). On messages where the model and I disagreed, my new label sided
with my old label 43% of the time and with the model 39%. Part of the measured error
is label noise and ambiguity in the guide, so the scores above are a lower bound.

## Database (step 7)

PostgreSQL 18.7 runs in Docker (`docker compose up -d db`, port 5433) and holds
everything the evaluation produces, so results can be queried with SQL instead of
scattered CSV files. Schema: [db/schema.sql](db/schema.sql).

| Table | Content |
|---|---|
| `messages` | each text once (unique SHA-256), with source and test id |
| `human_labels` | my labels per round (`main`, `relabel`) |
| `runs` | one row per configuration: model, prompt id, effort, sample, git commit |
| `predictions` | one row per run and message, with route, tokens, cost and latency |
| `run_metrics` | macro-F1 with interval and accuracy per run, field and language |

CHECK constraints mirror the label vocabulary and the "labels exactly when relevant"
rule, so the database refuses invalid data even if the code had a bug. A view
`prediction_vs_label` joins every prediction to the human label.

```bash
docker compose up -d db
python scripts/load_db.py      # one transaction; re-running updates, never duplicates
docker compose exec -T db psql -U feedback -d feedback < db/queries.sql
```

[db/queries.sql](db/queries.sql) has example analyses: runs compared on quality,
cost and p95 latency; topic accuracy per language; the most frequent confusions;
messages whose urgency changed across the 5 repeated runs; and how often the
blind re-label changed a label. The loader reads LLM answers from the cache only
and never calls the API.

## API (step 8)

A FastAPI service runs every message through the guardrail pipeline, stores the
message and prediction in PostgreSQL as a `production` run, and returns the result.
Interactive documentation is generated at `/docs`.

```bash
uvicorn feedback_analyzer.api:app --reload
curl -s -X POST localhost:8000/classify -H 'Content-Type: application/json' \
  -d '{"text": "Am Schalter in Málaga wollten sie 300 € Kaution extra, obwohl ich Vollkasko gebucht habe. Bitte um Rückerstattung."}'
```

```json
{
  "route": "team_queue", "reasons": [], "team": "pricing",
  "analysis": {"is_relevant": true, "language": "de", "topic": "pricing",
               "sentiment": "negative", "urgency": "medium",
               "summary_en": "Customer was asked for an extra 300 euro deposit at the Malaga counter despite having booked full insurance and requests a refund.",
               "safety_concern": false, "confidence": "high"},
  "model": "claude-haiku-5-5", "prompt_id": "v2-zero_shot-3bacef09",
  "latency_ms": 1398, "cost_usd": 9.583e-05, "stored": true, "message_id": 903
}
```

| Endpoint | Behaviour |
|---|---|
| `POST /classify` | `{"text": ...}`; 422 if missing, not a string or over 20,000 characters |
| `GET /health` | service status and whether the database is reachable |

- **Configuration** by environment: `APP_MODEL` (default Claude Haiku 5.5), `APP_PROMPT`
  (default zero-shot, the evaluation's best value), `APP_EFFORT`, `DATABASE_URL`.
- **Database down?** The answer is still returned with `"stored": false` and the
  failure is logged: availability over persistence. Production would add a retry queue.
- `high_urgency` is listed as a reason on every route, so an urgent message that goes to
  human review (e.g. an unsupported language) can still be handled first.

## Docker (step 10)

The database and the API run together with one command:

```bash
cp .env.example .env          # add ANTHROPIC_API_KEY and a POSTGRES_PASSWORD
docker compose up -d --build  # builds the API image, starts PostgreSQL, then the API
python scripts/smoke_test.py http://localhost:8000   # free checks; --with-llm adds one real call
docker compose logs -f api    # JSON logs
```

| Choice | Reason |
|---|---|
| `python:3.12.16-slim-trixie`, pinned | same Python everywhere, small base |
| dependencies installed before the code is copied | cached layer: a code change rebuilds in seconds |
| runtime requirements only (`requirements.txt`) | pytest and httpx stay out of the image (`requirements-dev.txt`) |
| allowlist `.dockerignore` | only requirements, package, prompts and schema enter the image; `.env`, data and caches can't |
| non-root user `app` | less damage if the service were compromised |
| `HEALTHCHECK` on `/health` | Docker and cloud platforms know when the service is ready |
| secrets passed at runtime | the image contains no key and can be shared or pushed |
| schema applied on startup (idempotent) | a fresh database works without a manual step |
| API waits for a healthy database | no failed first requests during start-up |

Inside the compose network the API reaches the database as `db:5432`; the laptop uses
`localhost:5433`, so compose builds the API's `DATABASE_URL` itself.

The image is 776 MB, mostly pandas, NumPy and scikit-learn. The API doesn't need
scikit-learn (only the evaluation does), so an API-only requirements file would shrink it.

## Monitoring (step 9)

Three views of the same service, from seconds to weeks:

| Where | What | For |
|---|---|---|
| **JSON logs** (stdout, optional `LOG_FILE`) | one line per event: `http_request`, `classification`, `llm_validation_failed`, `llm_refusal`, `llm_api_error`, `storage_failed` | searching and aggregating in any log tool |
| **`GET /metrics`** | volume, routes, failures, validation retries, latency p50/p95, tokens and cost over the last 1,000 classifications | a quick live check |
| **`production_daily` view** ([db/monitoring.sql](db/monitoring.sql)) | per day: requests, failure rate, review and safety shares, other-language share, p95 latency, cost per 1,000; plus a topic-mix drift check and the review queue | trends and drift |

- **Every request has an id**, returned as `X-Request-ID` and attached to every log line
  written while handling it (a `ContextVar`), so one request can be traced end to end.
- **No customer text in logs:** a message is identified by its length and a hash prefix.
  Validation failures log the broken rule, not the model's answer. A test checks that a
  name and booking number from the message never reach the log file.
- **Thresholds:** `python scripts/summarize_logs.py logs/service.log` summarises the
  logs and checks failure rate ≤ 2%, p95 latency ≤ 5 s, cost ≤ $0.50 per 1,000, human
  review ≤ 25% and no lost records; it exits 1 on a breach, so a scheduler can alert.

Demo with 63 requests (40 test-set messages, the 17 edge cases, 6 new messages): all
five checks passed; 56% team queue, 19% no action, 17% human review, 5% safety
escalation; real API calls had p95 latency 1.8 s at $0.15 per 1,000 messages.

The demo also caught a bug: `/metrics` counted the attempts, cost and latency of cached
answers as if they were new calls. It now counts only real API calls and reports cache
hits separately. The database still stores a cached answer's original latency and cost;
a `from_cache` column would separate them.

## Tests

```bash
pytest            # 124 offline tests: fake LLM client, throwaway database schemas, no cost
pytest -m llm     # 27 live regression tests against the deployed configuration
```

- **Offline tests** cover the schema, prompt (including a leakage check), classifier
  retries and refusals, guardrails, evaluation metrics, database constraints and upserts,
  and the API: request validation (422), empty and over-long input, model failure,
  unreachable database, storage and health.
- **Live regression tests** (opt-in, cached answers are free): 10 anchor messages that
  the model got right in all 5 repeated runs and in zero-shot, plus the 17 guardrail edge
  cases. Run after every prompt, model or guardrail change.

## Limitations

_TODO_

## Next steps

_TODO_
