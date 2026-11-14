"""Score the blind re-labelling: label noise and who was right on disagreements.

Reads data/labelled/relabel_sheet.csv (your new labels), the key, the original
labels and the main configuration's cached answers, and prints:
    1. self-agreement per field (Cohen's kappa, old vs new labels)
    2. how often labels changed, disagreement vs agreement messages
    3. on disagreement messages: do new labels side with the old label or the model?

Usage:
    python scripts/score_relabel.py
"""

import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import cohen_kappa_score

from feedback_analyzer.annotation import validate_row
from feedback_analyzer.evaluation import load_gold
from feedback_analyzer.runs import RunConfig, run

ROOT = Path(__file__).resolve().parent.parent
LABELLED = ROOT / "data" / "labelled"
FIELDS = ["is_relevant", "topic", "sentiment", "urgency"]
MAIN = RunConfig("claude-haiku-5-5", "few_shot", "low")


def main() -> None:
    sheet = pd.read_csv(LABELLED / "relabel_sheet.csv", dtype=str, keep_default_na=False)
    for c in [*FIELDS, "language"]:
        sheet[c] = sheet[c].str.strip().str.lower()
    problems = [f"{r['relabel_id']}: {e}" for r in sheet.to_dict("records") for e in validate_row(r)]
    unlabelled = sheet[sheet["is_relevant"] == ""]["relabel_id"].tolist()
    if problems or unlabelled:
        print("\n".join(problems))
        sys.exit(f"Fix the problems above / still unlabelled: {unlabelled}")

    key = pd.read_csv(LABELLED / "relabel_key.csv", dtype=str)
    gold = load_gold(ROOT)
    model = run(MAIN, gold["text"])  # cached: no cost
    new = sheet.merge(key, on="relabel_id").set_index("msg_id")
    old, mod = gold.loc[new.index], model.loc[new.index]

    print("1. Self-agreement, old vs new labels (all 40 messages; '' = not relevant)")
    for f in FIELDS:
        print(f"   {f:12} agreement {(old[f] == new[f]).mean():.0%}   Cohen's kappa {cohen_kappa_score(old[f], new[f]):.2f}")

    changed = (old[FIELDS] != new[FIELDS]).any(axis=1)
    print("\n2. Share of messages where at least one label changed")
    for group, rows in new.groupby("group"):
        print(f"   {group:13} {changed[rows.index].mean():.0%}  (n={len(rows)})")

    print("\n3. Disagreement messages: per field where old label and model differed, the new label sides with ...")
    dis = new[new["group"] == "disagreement"]
    counts = {"old label": 0, "model": 0, "neither": 0}
    for f in FIELDS:
        for msg_id in dis.index:
            if old.at[msg_id, f] != mod.at[msg_id, f]:
                n = new.at[msg_id, f]
                side = "old label" if n == old.at[msg_id, f] else "model" if n == mod.at[msg_id, f] else "neither"
                counts[side] += 1
    total = sum(counts.values())
    for side, n in counts.items():
        print(f"   {side:10} {n:3} ({n / total:.0%})")


if __name__ == "__main__":
    main()
