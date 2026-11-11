"""Build the training set for the classical baseline from the raw datasets.

Labels come from the ORIGINAL datasets, never from the hand-labelled test set:
    relevant   original relevance flag (GermEval; every airline tweet counts as relevant)
    sentiment  original annotators' sentiment (good quality)
    topic      weak topic from mapped categories and keywords (noisy, ~46% correct)
Urgency has no training labels anywhere.

Leakage protection: every message that is in the test sample (core or not)
is removed, and so is any training message whose text is identical to a test
text (retweets and copies appear in several places).
"""

from pathlib import Path

import pandas as pd

from feedback_analyzer.sources import add_weak_topics, load_airline, load_germeval

GERMEVAL_TRAIN = Path("germeval2017") / "train-2017-09-15.tsv"
AIRLINE = Path("airline_tweets") / "Tweets.csv"


def remove_test_overlap(train: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    """Drop training rows that are test rows or have the same text as one."""
    same_row = train["row_id"].isin(test["row_id"])
    same_text = train["text"].str.strip().str.lower().isin(test["text"].str.strip().str.lower())
    return train[~same_row & ~same_text]


def build_training_set(raw_dir: Path, test: pd.DataFrame) -> pd.DataFrame:
    """Return one table with text, language and the three trainable labels.

    `test` needs the columns row_id and text (all sampled messages).
    """
    german = load_germeval(raw_dir / GERMEVAL_TRAIN, split="train")
    english = load_airline(raw_dir / AIRLINE)
    data = add_weak_topics(pd.concat([german, english], ignore_index=True))
    data = remove_test_overlap(data, test).drop_duplicates("text")

    return pd.DataFrame({
        "row_id": data["row_id"],
        "language": data["language"],
        "text": data["text"],
        "relevant": data["orig_relevant"],
        "sentiment": data["orig_sentiment"],
        "topic": data["weak_topic"],
    }).reset_index(drop=True)
