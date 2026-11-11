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

## Limitations

_TODO_

## Next steps

_TODO_
