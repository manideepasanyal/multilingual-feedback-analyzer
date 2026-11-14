"""Build a blind re-labelling sheet: 25 model disagreements mixed with 15 agreements.

The labeller sees only the text, under new ids (R01-R40), in random order: not
their old labels, not the model's answer, not which group a message is in.

Afterwards scripts/score_relabel.py compares:
    - self-agreement (Cohen's kappa) between old and new labels: label noise
    - how often labels change on disagreement vs agreement messages: if they change
      much more often where the model disagreed, the old labels there were
      likely wrong, not the model

Writes:
    data/labelled/relabel_sheet.csv   fill this in (same columns as the main sheet)
    data/labelled/relabel_key.csv     msg_id and group per R-id; don't open before labelling

Usage:
    python scripts/make_relabel_sheet.py
"""

import sys
from pathlib import Path

import pandas as pd

from feedback_analyzer.evaluation import all_fields_correct, load_gold
from feedback_analyzer.runs import RunConfig, run

ROOT = Path(__file__).resolve().parent.parent
SHEET = ROOT / "data" / "labelled" / "relabel_sheet.csv"
KEY = ROOT / "data" / "labelled" / "relabel_key.csv"
MAIN = RunConfig("claude-haiku-5-5", "few_shot", "low")
SEED = 42
N_DISAGREE, N_AGREE = 25, 15


def main() -> None:
    if SHEET.exists():
        sys.exit(f"{SHEET.relative_to(ROOT)} already exists; refusing to overwrite your labels.")

    gold = load_gold(ROOT)
    pred = run(MAIN, gold["text"])  # cached answers of the main configuration: no cost
    if pred["from_cache"].sum() < len(pred):
        print("Note: some answers were not cached and were fetched now.")
    correct = all_fields_correct(gold, pred)

    picked = pd.concat([
        gold[~correct].sample(N_DISAGREE, random_state=SEED).assign(group="disagreement"),
        gold[correct].sample(N_AGREE, random_state=SEED).assign(group="agreement"),
    ]).sample(frac=1, random_state=SEED)
    picked["relabel_id"] = [f"R{i:02d}" for i in range(1, len(picked) + 1)]

    sheet = picked[["relabel_id", "text"]].assign(
        is_relevant="", language="", topic="", sentiment="", urgency="", notes="")
    sheet.to_csv(SHEET, index=False)
    picked.reset_index()[["relabel_id", "msg_id", "group"]].to_csv(KEY, index=False)
    print(f"Wrote {len(sheet)} messages to {SHEET.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
