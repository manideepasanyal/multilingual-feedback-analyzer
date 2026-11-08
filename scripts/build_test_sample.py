"""Draw the stratified test sample that will be labelled by hand.

Writes two files to data/labelled/:
    test_set_to_label.csv   msg_id + text + empty label columns (fill these in)
    test_set_sources.csv    where each message came from + its ORIGINAL labels,
                            kept separate so they don't bias the labeller

Sampling, per language (120 each, 240 total):
    - 15 messages from each specific weak topic (5 topics x 15 = 75)
    - 45 "rest" messages from the weak topic "other", balanced by original
      sentiment; for German, 12 of them are posts the original annotators
      marked off-topic (useful later for the "off-topic" guardrail)

The sample is deliberately balanced rather than representative, so every
class has enough examples to measure. Report per-class and macro scores,
not plain accuracy.

Usage:
    python scripts/build_test_sample.py
"""

import sys
from pathlib import Path

import pandas as pd

from feedback_analyzer.labels import Topic
from feedback_analyzer.sources import add_weak_topics, load_airline, load_germeval

SEED = 42
PER_TOPIC = 15
OFF_TOPIC_DE = 12
SENTIMENTS = ["positive", "neutral", "negative"]

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "labelled"
LABEL_COLUMNS = ["is_relevant", "language", "topic", "sentiment", "urgency", "notes"]


def sample_language(pool: pd.DataFrame, rest_size: int, off_topic: int) -> pd.DataFrame:
    """Stratified sample from one language's pool (see module docstring)."""
    pool = pool.drop_duplicates("text")
    parts = []

    on_topic = pool[pool["orig_relevant"]]
    for topic in Topic:
        if topic is not Topic.OTHER:
            chosen = on_topic[on_topic["weak_topic"] == topic].sample(PER_TOPIC, random_state=SEED)
            parts.append(chosen.assign(stratum=f"topic:{topic}"))

    if off_topic:
        chosen = pool[~pool["orig_relevant"]].sample(off_topic, random_state=SEED)
        parts.append(chosen.assign(stratum="off_topic"))

    rest = on_topic[on_topic["weak_topic"] == Topic.OTHER]
    per_sentiment = (rest_size - off_topic) // len(SENTIMENTS)
    for sentiment in SENTIMENTS:
        chosen = rest[rest["orig_sentiment"] == sentiment].sample(per_sentiment, random_state=SEED)
        parts.append(chosen.assign(stratum=f"rest:{sentiment}"))

    return pd.concat(parts)


def main() -> None:
    to_label_path = OUT / "test_set_to_label.csv"
    if to_label_path.exists():
        sys.exit(f"{to_label_path} already exists; refusing to overwrite your labels.")

    german = add_weak_topics(load_germeval(RAW / "germeval2017" / "test_syn-2017-09-15.tsv", "test_syn"))
    english = add_weak_topics(load_airline(RAW / "airline_tweets" / "Tweets.csv"))

    sample = pd.concat([
        sample_language(german, rest_size=45, off_topic=OFF_TOPIC_DE),
        sample_language(english, rest_size=45, off_topic=0),
    ])

    # Shuffle so the labeller sees languages and strata mixed, then number.
    sample = sample.sample(frac=1, random_state=SEED).reset_index(drop=True)
    sample.insert(0, "msg_id", [f"T{i:03d}" for i in range(1, len(sample) + 1)])

    OUT.mkdir(parents=True, exist_ok=True)
    to_label = sample[["msg_id", "text"]].assign(**{col: "" for col in LABEL_COLUMNS})
    to_label.to_csv(to_label_path, index=False)

    sources = sample[["msg_id", "row_id", "source", "language", "stratum", "weak_topic",
                      "orig_relevant", "orig_sentiment", "orig_category"]]
    sources.to_csv(OUT / "test_set_sources.csv", index=False)

    print(f"Wrote {len(sample)} messages to {to_label_path.relative_to(ROOT)}")
    print(sample.groupby(["language", "stratum"]).size().to_string())


if __name__ == "__main__":
    main()
