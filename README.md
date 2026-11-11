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

_TODO (step 6): baseline vs. LLM per class and per language, consistency, latency, cost._

## Limitations

_TODO_

## Next steps

_TODO_
