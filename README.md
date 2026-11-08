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
pip install -r requirements.txt
pip install -e .       # makes `feedback_analyzer` importable from scripts and tests
cp .env.example .env   # then add your ANTHROPIC_API_KEY
pytest

python scripts/download_data.py   # raw data into data/raw/ (git-ignored)
```

## Data

_TODO (step 2): dataset source, licence, labelling guide, test set statistics._

## Evaluation results

_TODO (step 6): baseline vs. LLM per class and per language, consistency, latency, cost._

## Limitations

_TODO_

## Next steps

_TODO_
