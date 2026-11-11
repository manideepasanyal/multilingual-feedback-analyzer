"""Check the hand-labelled test set and show labelling progress.

Usage:
    python scripts/check_labels.py

Exits with code 1 if any row has a problem, so it can also run in CI.
"""

import sys
from pathlib import Path

import pandas as pd

from feedback_analyzer.annotation import LABEL_FIELDS, is_unlabelled, validate_row

LABELLED = Path(__file__).resolve().parent.parent / "data" / "labelled"
PATH = LABELLED / "test_set_to_label.csv"
SOURCES = LABELLED / "test_set_sources.csv"


def main() -> None:
    df = pd.read_csv(PATH, dtype=str, keep_default_na=False)
    # The sources file is written only by scripts, so it defines which ids must exist.
    expected_ids = pd.read_csv(SOURCES, dtype=str)["msg_id"].tolist()
    problems = 0

    if df["msg_id"].tolist() != expected_ids:
        print("ERROR: msg_id column changed (rows deleted, added or re-sorted?)")
        problems += 1

    rows = df.to_dict("records")
    for row in rows:
        for error in validate_row(row):
            print(f"{row['msg_id']}: {error}")
            problems += 1

    done = df[[not is_unlabelled(row) for row in rows]]
    print(f"\nLabelled: {len(done)}/{len(df)} rows, problems: {problems}")
    if len(done):
        for field in LABEL_FIELDS:
            counts = done[field].str.strip().replace("", "(empty)").value_counts()
            print(f"  {field:12} " + ", ".join(f"{k}={v}" for k, v in counts.items()))

    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
