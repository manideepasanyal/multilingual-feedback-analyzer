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
    # The sources file is written only by scripts, so it defines which ids exist
    # and which belong to the core subset.
    sources = pd.read_csv(SOURCES, dtype=str, keep_default_na=False)
    problems = 0

    if df["msg_id"].tolist() != sources["msg_id"].tolist():
        print("ERROR: msg_id column changed (rows deleted, added or re-sorted?)")
        problems += 1
    elif "core" in df and not df["core"].equals(sources["core"]):
        print("ERROR: core column changed; re-run scripts/select_core_subset.py")
        problems += 1

    rows = df.to_dict("records")
    for row in rows:
        for error in validate_row(row):
            print(f"{row['msg_id']}: {error}")
            problems += 1

    is_done = pd.Series([not is_unlabelled(row) for row in rows], index=df.index)
    done = df[is_done]
    in_core = sources["core"].eq("yes")
    print(f"\nCore subset: {(is_done & in_core).sum()}/{in_core.sum()} labelled "
          f"(all rows: {len(done)}/{len(df)}), problems: {problems}")
    todo = df.loc[in_core & ~is_done, "msg_id"]
    if len(todo):
        print(f"  next core rows to label: {', '.join(todo.head(5))} ...")
    if len(done):
        for field in LABEL_FIELDS:
            counts = done[field].str.strip().replace("", "(empty)").value_counts()
            print(f"  {field:12} " + ", ".join(f"{k}={v}" for k, v in counts.items()))

    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
