"""Append 60 extra German messages (T241-T300) to the test set.

Why: the pilot showed that most German messages in the original sample were
news or unrelated threads, leaving too few relevant German messages per topic.
This top-up draws only texts that look like customer messages (first person or
addressed to Deutsche Bahn, see `looks_like_customer_message`), 10 per weak
topic, from the same GermEval test split, excluding anything already sampled.

Existing rows and labels are never modified; new rows are appended with
empty label columns. Refuses to run twice.

Usage:
    python scripts/add_german_topup.py
"""

import sys
from pathlib import Path

import pandas as pd

from feedback_analyzer.labels import Topic
from feedback_analyzer.sources import add_weak_topics, load_germeval, looks_like_customer_message

SEED = 42
PER_TOPIC = 10
FIRST_ID = 241

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw" / "germeval2017" / "test_syn-2017-09-15.tsv"
TO_LABEL = ROOT / "data" / "labelled" / "test_set_to_label.csv"
SOURCES = ROOT / "data" / "labelled" / "test_set_sources.csv"


def main() -> None:
    to_label = pd.read_csv(TO_LABEL, dtype=str, keep_default_na=False)
    sources = pd.read_csv(SOURCES, dtype=str, keep_default_na=False)
    if f"T{FIRST_ID:03d}" in set(to_label["msg_id"]):
        sys.exit("Top-up already added; refusing to add it twice.")

    german = add_weak_topics(load_germeval(RAW, "test_syn"))
    pool = german[
        german["orig_relevant"]
        & ~german["row_id"].isin(sources["row_id"])
        & german["text"].map(looks_like_customer_message)
    ].drop_duplicates("text")

    picked = pd.concat(
        pool[pool["weak_topic"] == topic]
        .sample(PER_TOPIC, random_state=SEED)
        .assign(stratum=f"topup:{topic}")
        for topic in Topic
    )
    picked = picked.sample(frac=1, random_state=SEED).reset_index(drop=True)
    picked.insert(0, "msg_id", [f"T{FIRST_ID + i:03d}" for i in range(len(picked))])

    new_rows = picked[["msg_id", "text"]].assign(
        **{col: "" for col in to_label.columns if col not in ("msg_id", "text")}
    )
    pd.concat([to_label, new_rows]).to_csv(TO_LABEL, index=False)

    new_sources = picked[sources.columns].astype(str)
    pd.concat([sources, new_sources]).to_csv(SOURCES, index=False)

    print(f"Appended {len(picked)} German messages: {picked.msg_id.iloc[0]}-{picked.msg_id.iloc[-1]}")
    print(picked["stratum"].value_counts().to_string())


if __name__ == "__main__":
    main()
