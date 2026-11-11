"""Score predictions against the hand-labelled test set.

Used for every system (baseline, LLM variants), so they are compared with
exactly the same code.

    relevance                  scored on all labelled core messages
    topic, sentiment, urgency  scored only where the HUMAN marked the message
                               relevant (these fields don't exist otherwise)

Main metric: macro-F1 (every class counts equally, which suits a small,
deliberately balanced test set), with a 95% bootstrap confidence interval.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support

from feedback_analyzer.labels import Sentiment, Topic, Urgency

LABELLED = Path("data") / "labelled"
CLASSES = {
    "is_relevant": ["yes", "no"],
    "topic": [t.value for t in Topic],
    "sentiment": [s.value for s in Sentiment],
    "urgency": [u.value for u in Urgency],
}
SEED = 42


def load_gold(root: Path = Path(".")) -> pd.DataFrame:
    """Labelled core messages, with the source language (not the label) as `lang`."""
    labels = pd.read_csv(root / LABELLED / "test_set_to_label.csv", dtype=str, keep_default_na=False)
    sources = pd.read_csv(root / LABELLED / "test_set_sources.csv", dtype=str, keep_default_na=False)
    gold = labels.merge(sources[["msg_id", "row_id", "stratum", "language"]],
                        on="msg_id", suffixes=("", "_source"))
    gold = gold[(gold["core"] == "yes") & (gold["is_relevant"] != "")]
    return gold.rename(columns={"language_source": "lang"}).set_index("msg_id")


def macro_f1(y_true, y_pred, classes) -> float:
    return f1_score(y_true, y_pred, labels=classes, average="macro", zero_division=0)


def bootstrap_ci(y_true, y_pred, classes, n: int = 1000, seed: int = SEED) -> tuple[float, float]:
    """95% interval of macro-F1 when the test messages are resampled with replacement."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    rng = np.random.default_rng(seed)
    scores = [
        macro_f1(y_true[idx], y_pred[idx], classes)
        for idx in (rng.integers(0, len(y_true), len(y_true)) for _ in range(n))
    ]
    return float(np.percentile(scores, 2.5)), float(np.percentile(scores, 97.5))


def score_field(gold: pd.DataFrame, pred: pd.DataFrame, field: str) -> dict:
    """All metrics for one field. `pred` is indexed by msg_id like `gold`."""
    rows = gold if field == "is_relevant" else gold[gold["is_relevant"] == "yes"]
    y_true, y_pred = rows[field], pred.loc[rows.index, field]
    classes = CLASSES[field]

    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=classes, zero_division=0)
    low, high = bootstrap_ci(y_true, y_pred, classes)
    return {
        "n": len(rows),
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": macro_f1(y_true, y_pred, classes),
        "macro_f1_ci": (low, high),
        "per_language": {
            lang: macro_f1(y_true[rows["lang"] == lang], y_pred[rows["lang"] == lang], classes)
            for lang in sorted(rows["lang"].unique())
        },
        "per_class": pd.DataFrame(
            {"precision": precision, "recall": recall, "f1": f1, "support": support}, index=classes),
        "confusion": pd.DataFrame(
            confusion_matrix(y_true, y_pred, labels=classes),
            index=[f"true {c}" for c in classes], columns=[f"pred {c}" for c in classes]),
    }


def evaluate(gold: pd.DataFrame, pred: pd.DataFrame) -> dict[str, dict]:
    return {field: score_field(gold, pred, field) for field in CLASSES}


def summary_table(results: dict[str, dict]) -> pd.DataFrame:
    """One row per field: the numbers that go into the README."""
    return pd.DataFrame([
        {
            "field": field,
            "n": r["n"],
            "accuracy": round(r["accuracy"], 2),
            "macro_f1": round(r["macro_f1"], 2),
            "95% CI": f"{r['macro_f1_ci'][0]:.2f}–{r['macro_f1_ci'][1]:.2f}",
            **{f"macro_f1_{lang}": round(v, 2) for lang, v in r["per_language"].items()},
        }
        for field, r in results.items()
    ]).set_index("field")
