# Multilingual Customer Feedback Analyzer

An LLM service that reads customer messages in German and English and returns a
structured, validated analysis (relevance, topic, sentiment, urgency, an English
summary) plus a routing decision with human review where the system shouldn't decide
alone. It is evaluated like a data science system: hand-labelled test set, baseline,
confidence intervals, paired model comparisons, consistency, cost and latency.

> Built with AI-assisted development (Claude Code). Design decisions, labelling and
> evaluation choices are my own; every step is documented in the commit history.

## Results at a glance

177 hand-labelled messages (95 German, 82 English); macro-F1 with 95% bootstrap intervals.

| System | Relevance | Topic | Sentiment | Urgency | Latency mean / p95 | $ per 1,000 |
|---|---|---|---|---|---|---|
| TF-IDF + logistic regression | 0.50 (0.44–0.59) | 0.44 (0.35–0.53) | 0.64 (0.52–0.73) | 0.23 (0.20–0.26) | ~1 ms | 0 |
| Claude Haiku 5.5, few-shot | **0.85** (0.79–0.91) | 0.62 (0.52–0.70) | **0.83** (0.76–0.90) | 0.49 (0.41–0.58) | 1.3 / 2.0 s | 0.12 |
| **Claude Haiku 5.5, zero-shot (deployed)** | 0.83 (0.76–0.89) | 0.61 (0.53–0.70) | **0.83** (0.74–0.90) | **0.59** (0.50–0.68) | 1.5 / 3.1 s | 0.13 |
| Claude Sonnet 5.5, few-shot | 0.79 (0.72–0.85) | **0.65** (0.56–0.73) | 0.82 (0.73–0.89) | 0.58 (0.48–0.67) | 1.9 / 2.1 s | 1.98 |

**Key findings**
- **The LLM beats the baseline on every field** (paired bootstrap; relevance +0.35, urgency +0.26).
  The baseline learned the original datasets' definitions; the LLM gets my labelling guide in the prompt.
- **The bigger model isn't worth it here:** Sonnet 5.5 is not solidly better on any field, worse on
  relevance, and 16× the cost. Haiku 5.5 is the deployed model.
- **Few-shot examples steered urgency the wrong way:** zero-shot is solidly better on urgency
  (+0.10, interval +0.03 to +0.17) and equal elsewhere.
- **Self-reported confidence is useless; disagreement isn't:** across 5 repeated runs, messages the model
  answered inconsistently were fully correct 28% of the time vs 50% for stable ones, while "low
  confidence" separated nothing (48% vs 47%).
- **My labels are part of the error:** a blind re-label a week later gave a self-agreement (Cohen's kappa
  0.48–0.62) close to the model's agreement with me (0.48–0.71). The scores are a lower bound.

Full numbers: [evaluation report](docs/evaluation_report.md) · concrete failure cases:
[error analysis](docs/error_analysis.md) · step-by-step details: [technical notes](docs/technical_notes.md).

## What it returns

```bash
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

| Field | Values |
|---|---|
| `topic` | `pricing`, `vehicle_condition`, `delays_pickup`, `staff_service`, `booking`, `other` |
| `sentiment` / `urgency` | `positive`, `neutral`, `negative` / `low`, `medium`, `high` |
| `route` | `team_queue`, `team_queue_priority`, `human_review`, `safety_escalation`, `no_action`, `rejected` |

## The problem

A car-rental comparison platform receives thousands of reviews, emails and chat
messages a day, in many languages. Someone has to decide for each one: which team
handles it, how urgent it is, whether it is a complaint or praise, and what it says,
in a language the team can read. Reading all of them doesn't scale; a model that is
wrong without anyone noticing is worse. This project builds the classifier, measures
how good it really is, and puts guardrails and human review around it.

No public multilingual car-rental dataset exists, so real travel feedback stands in:
Deutsche Bahn feedback from social media (German) and tweets to US airlines (English).
Every topic maps to a car-rental equivalent (e.g. `delays_pickup` = waiting at the counter).

## Architecture

**A live request:**

```mermaid
flowchart LR
    client["Client / CRM"] -->|"POST /classify"| api["FastAPI"]
    api --> checks{"Input checks"}
    checks -->|"empty"| rejected["rejected"]
    checks -->|"over 4,000 chars"| review["human review"]
    checks -->|"ok"| llm["Claude Haiku 5.5<br/>prompt from labelling guide<br/>JSON schema output"]
    llm --> validate{"Pydantic validation"}
    validate -->|"invalid: retry with error, max 3"| llm
    validate --> routing{"Routing rules in code"}
    routing --> queue["team queue / priority"]
    routing --> review
    routing --> safety["safety escalation"]
    routing --> noaction["no action"]
    api --> db[("PostgreSQL")]
    api --> logs["JSON logs + /metrics"]
```

**How the evaluation was built:**

```mermaid
flowchart LR
    raw["GermEval 2017 + airline tweets"] --> sample["stratified sample<br/>300 messages"]
    sample --> labels["my labels: 177 core<br/>+ 40 blind re-labels"]
    raw --> weak["weak labels"] --> baseline["TF-IDF baseline"]
    labels --> evaluate["evaluate.py<br/>bootstrap, paired tests,<br/>consistency, cost"]
    baseline --> evaluate
    runs["LLM runs: Haiku few/zero-shot,<br/>Sonnet, 5 repeats"] --> evaluate
    evaluate --> report["report + error analysis"]
    evaluate --> db[("PostgreSQL")]
```

| Component | Where | Notes |
|---|---|---|
| Prompt | [prompts/](prompts/) | label definitions and decision rules from the [labelling guide](docs/labelling_guide.md); versioned, hashed into a prompt id |
| Structured output | [schema.py](feedback_analyzer/schema.py) | JSON schema sent to the API, Pydantic validation after, CHECK constraints in the database |
| Classifier | [llm_classifier.py](feedback_analyzer/llm_classifier.py) | retries with the validation error, refusal and API-error handling, prompt caching, answer cache, cost per call |
| Guardrails | [guardrails.py](feedback_analyzer/guardrails.py) | the model gives signals; plain code decides the route; tested on 17 edge cases incl. prompt injection |
| API | [api.py](feedback_analyzer/api.py) | `/classify`, `/health`, `/metrics`, `/docs`; request ids; no message text in logs |
| Storage | [db/schema.sql](db/schema.sql) | messages, human labels, runs, predictions, metrics; SQL [analyses](db/queries.sql) and [monitoring](db/monitoring.sql) |

## Run it

**With Docker** (PostgreSQL + API):

```bash
cp .env.example .env              # add ANTHROPIC_API_KEY and a POSTGRES_PASSWORD
docker compose up -d --build
python scripts/smoke_test.py http://localhost:8000   # free checks against the running service
open http://localhost:8000/docs   # interactive API documentation
```

**For development** (Python 3.12):

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt && pip install -e .
pytest                            # 126 offline tests: fake LLM client, throwaway DB schemas, no cost
pytest -m llm                     # 27 live regression tests (opt-in; cached answers are free)
```

**Reproduce the evaluation:**

```bash
python scripts/download_data.py   # pinned dataset versions
python scripts/run_baseline.py    # TF-IDF baseline, ~1 minute
python scripts/evaluate.py        # prints planned API calls and cost; add --yes to run
python scripts/load_db.py         # everything into PostgreSQL, one transaction
```

The full evaluation (7 LLM runs × 177 messages) cost about $0.46; answers are cached,
so re-running is free.

## Deployed on Azure

The service ran on **Azure Container Apps** with **Azure Database for PostgreSQL** in
France Central (EU), on a Free Trial subscription with the spending limit on, from
15 November to 11 December 2026. It was then deleted before the trial ended; total Azure
cost €0.00. The scripts below recreate it in minutes.

```bash
az login
./deploy/azure/deploy.sh      # build linux/amd64 image -> ghcr.io, create or update everything
SMOKE_API_KEY=... python scripts/smoke_test.py https://<app>.francecentral.azurecontainerapps.io --with-llm
./deploy/azure/teardown.sh    # delete the whole resource group
```

| Piece | Azure | Setting |
|---|---|---|
| API | Container App | 0.5 CPU, 1 GB, 0–1 replicas (scales to zero), HTTPS ingress |
| Image | GitHub Container Registry | `linux/amd64`, tagged with the git commit, public (contains no secrets) |
| Database | PostgreSQL Flexible Server | Burstable B1ms, 32 GB, SSL required, reachable from Azure services only |
| Secrets | Container Apps secrets | Claude key, database URL, service API keys; referenced, never in the image |
| Logs | Log Analytics workspace | the JSON logs, queried with [KQL](deploy/azure/queries.kql) |
| Protection | in the API | `X-API-Key`, 30 requests/min per caller, 200 model calls/day cost ceiling |

**Live result:** all 8 smoke checks passed from outside (health, database, 422, rejected empty
input, request id, metrics, 401 on a wrong key, a real classification). A German message about
waiting 40 minutes at a rental counter came back as `delays_pickup`, high urgency, priority queue,
in 1.2 s for $0.0001, stored in the cloud database and visible in Azure's logs under its request id;
the [KQL queries](deploy/azure/queries.kql) found it in Log Analytics the next day.

**Screenshots from the live deployment** (the subscription ID is hidden):

*The resource group: API, its Container Apps environment, the database and the log workspace, all in France Central.*
![Azure resource group with four resources in France Central](docs/images/azure/resource-group.png)

*The Container App running, linked to its environment and Log Analytics workspace.*
![Container App overview showing status Running](docs/images/azure/container-app.png)

*The structured JSON logs queried with KQL in Log Analytics: each request with its id, route, language, topic and latency.*
![KQL query over the API's logs with three classification events](docs/images/azure/logs-kql.png)

*The API's interactive documentation, generated by FastAPI from the request and response models.*
![FastAPI documentation page for POST /classify](docs/images/azure/api-docs.png)

**Cost:** €0.00 after the first day according to Azure Cost Management: the database size is in
the free-services allowance, logs stay inside the free 5 GB a month, and Container Apps stays
inside its monthly free grant because it scales to zero. Claude calls (about $0.0001 each) are
billed separately and capped at 200 a day.

**What the first deployment taught me** (each fix is a commit): a new subscription must register
resource providers first; Free Trial capacity differs by region and zone (the database size was
refused in Germany West Central, West Europe, Sweden Central and North Europe, and accepted in
France Central zone 1), so the script pins region and zone; and CLI arguments change between
versions, so I check the installed CLI's help instead of writing commands from memory.

## How it is evaluated

- **Test set:** 300 messages sampled stratified by topic and sentiment; 177 labelled by me
  after a 30-message pilot that sharpened the [guide](docs/labelling_guide.md). Original
  dataset labels are kept apart to avoid anchoring; private names are redacted.
- **Metrics:** macro-F1 (rare classes count equally), 95% bootstrap intervals, and per-language scores.
- **Comparisons:** paired bootstrap on the same messages (the difference's interval must exclude 0).
- **Consistency:** each message classified 5 times; unanimity and Fleiss' kappa (0.94–0.96).
- **Label noise:** 40 messages re-labelled blind, mixed with a control group, so corrections
  never come from looking at the model's answer.
- **No leakage:** test messages come from a held-out split, are removed from baseline training,
  and a test fails if a few-shot example appears in the test set.

## Limitations

- **Proxy domain:** rail and airline feedback, not car rental; real messages may differ in topics and tone.
- **Language and source are confounded:** all German is rail, all English is airline, so a language
  gap can't be separated from a domain gap. Only German and English are evaluated; other languages
  go to human review.
- **Small, single-annotator test set:** 177 messages, about 8–39 per topic (pricing has 7), labelled
  by one person with moderate self-agreement. Intervals are wide and topic/urgency are partly ambiguous.
- **No held-out set for tuning:** the prompt was not tuned on the test set on purpose, so fixes found
  in the error analysis are not yet applied.
- **English data is from 2015 tweets;** today's emails and chats may look different.
- **Human review uses self-reported confidence,** which the evaluation showed doesn't work; disagreement
  across runs works better but isn't wired into the API yet.
- **Operational gaps:** rate limit and daily cap live in memory (correct for one replica only), the
  database is reached over its public endpoint with an "Azure services only" firewall rule rather than
  a private network, secrets sit in Container Apps rather than Key Vault, a new database connection per
  request, a 776 MB image (scikit-learn isn't needed by the API), and cached answers keep their
  original latency and cost in the database.
- **No live deployment:** it ran on a 30-day Free Trial and was deleted on 11 December 2026; the
  scripts in `deploy/azure/` recreate it in minutes, and the screenshots show it running.

## What I would do next

1. **Label a fresh held-out set** (ideally with a second annotator and adjudication), then tune the
   prompt on the current set: urgency examples, topic tie-breaks, negative relevance examples.
2. **Route by disagreement:** classify each message 2–3 times and send unstable answers to people;
   measure reviewer load against errors caught.
3. **Real car-rental data and more languages,** each with its own labelled sample before automating it.
4. **Production hardening:** managed identity and Key Vault instead of secrets in the app, a private
   network for the database, shared rate limits (Redis or an API gateway), a connection pool, a queue for
   bursts and storage retries, a slimmer image, Alembic migrations, infrastructure as Bicep or Terraform,
   and CI that runs the tests and the live regression set before every deploy.
5. **Alerts in Azure Monitor** on the step 9 thresholds (built on the [KQL queries](deploy/azure/queries.kql))
   and a weekly drift check of topic and language mix against the test set.

## Project structure

```
feedback_analyzer/   application code: prompt, schema, classifier, guardrails, pipeline,
                     evaluation, consistency, database, API, logging, monitoring
prompts/             versioned prompt: instructions and few-shot examples
db/                  schema, example analyses, monitoring queries
scripts/             data download, sampling, baseline, LLM runs, evaluation, DB load,
                     guardrail cases, log summary, smoke test
tests/               offline tests and opt-in live regression tests
deploy/azure/        deploy and teardown scripts, Log Analytics queries
data/labelled/       hand-labelled test set, re-labels, sources (versioned)
data/guardrail_cases.csv   17 edge cases with the routes the policy allows
docs/                labelling guide, evaluation report, error analysis, technical notes
```

## Data and licences

- German: [GermEval 2017](https://huggingface.co/datasets/uhhlt/GermEval2017) (Wojatzki et al., 2017), CC BY-NC 4.0.
- English: [Twitter US Airline Sentiment](https://huggingface.co/datasets/osanseviero/twitter-airline-sentiment)
  (CrowdFlower, Data for Everyone), CC BY-NC-SA 4.0.

The labelled files in `data/labelled/` are adapted from these sources and shared under
CC BY-NC-SA 4.0 (non-commercial, attribution, share-alike); see
[data/labelled/README.md](data/labelled/README.md).
