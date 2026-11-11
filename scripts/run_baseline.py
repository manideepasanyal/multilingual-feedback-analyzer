"""Train the TF-IDF baseline and score it on the hand-labelled test set.

Also scores a majority-class reference (always the most common class in the
TRAINING data), which any real model must beat.

Writes to outputs/baseline/ (git-ignored):
    predictions.csv   one row per test message, with gold labels next to predictions
    report.md         summary table, per-class scores and confusion matrices

Usage:
    python scripts/run_baseline.py
"""

import time
from pathlib import Path

import pandas as pd

from feedback_analyzer.baseline import BaselineClassifier
from feedback_analyzer.evaluation import CLASSES, evaluate, load_gold, summary_table
from feedback_analyzer.training_data import build_training_set

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs" / "baseline"


def majority_predictions(train: pd.DataFrame, index: pd.Index) -> pd.DataFrame:
    relevant = train[train["relevant"]]
    return pd.DataFrame({
        "is_relevant": "yes" if train["relevant"].mean() >= 0.5 else "no",
        "topic": relevant["topic"].mode()[0],
        "sentiment": relevant["sentiment"].mode()[0],
        "urgency": "low",
    }, index=index)


def write_report(results: dict, majority: dict, path: Path) -> None:
    parts = ["# Baseline results\n",
             "## TF-IDF + logistic regression\n", summary_table(results).to_markdown(), "\n",
             "## Majority-class reference\n", summary_table(majority).to_markdown(), "\n"]
    for field in CLASSES:
        parts += [f"## {field}: per class\n", results[field]["per_class"].round(2).to_markdown(), "\n",
                  f"### {field}: confusion matrix (rows = human, columns = model)\n",
                  results[field]["confusion"].to_markdown(), "\n"]
    path.write_text("\n".join(parts), encoding="utf-8")


def main() -> None:
    gold = load_gold(ROOT)
    all_sampled = pd.read_csv(ROOT / "data" / "labelled" / "test_set_to_label.csv", dtype=str,
                              keep_default_na=False).merge(
        pd.read_csv(ROOT / "data" / "labelled" / "test_set_sources.csv", dtype=str)[["msg_id", "row_id"]],
        on="msg_id")

    train = build_training_set(ROOT / "data" / "raw", test=all_sampled)
    print(f"Training on {len(train):,} messages ...")
    start = time.perf_counter()
    model = BaselineClassifier().fit(train)
    print(f"  trained in {time.perf_counter() - start:.0f}s")

    start = time.perf_counter()
    pred = model.predict(gold["text"])
    ms_per_message = (time.perf_counter() - start) / len(gold) * 1000

    results = evaluate(gold, pred)
    majority = evaluate(gold, majority_predictions(train, gold.index))

    OUT.mkdir(parents=True, exist_ok=True)
    gold[["lang", "text", *CLASSES]].merge(
        pred, left_index=True, right_index=True, suffixes=("", "_pred")).to_csv(OUT / "predictions.csv")
    write_report(results, majority, OUT / "report.md")

    print(f"\nPrediction latency: {ms_per_message:.2f} ms per message (CPU, no API cost)\n")
    print("TF-IDF + logistic regression:\n", summary_table(results).to_string(), "\n")
    print("Majority-class reference:\n", summary_table(majority).to_string(), "\n")
    print(f"Full report: {(OUT / 'report.md').relative_to(ROOT)}")


if __name__ == "__main__":
    main()
