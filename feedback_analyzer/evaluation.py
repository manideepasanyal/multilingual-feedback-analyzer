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
    """Average F1 over the classes that actually occur (in the labels or the predictions).

    Averaging over all possible classes would count a class with no examples in
    this subset (e.g. a bootstrap sample without any "pricing" message) as F1 = 0
    and drag the score down for no reason.
    """
    present = [c for c in classes if c in set(y_true) | set(y_pred)]
    return f1_score(y_true, y_pred, labels=present, average="macro", zero_division=0)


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


AUTOMATIC_ROUTES = {"team_queue", "team_queue_priority", "no_action"}


def all_fields_correct(gold: pd.DataFrame, pred: pd.DataFrame) -> pd.Series:
    """Per message: relevance right and, if relevant, topic, sentiment and urgency right."""
    pred = pred.loc[gold.index]
    correct = gold["is_relevant"] == pred["is_relevant"]
    for field in ["topic", "sentiment", "urgency"]:
        correct &= (gold["is_relevant"] == "no") | (gold[field] == pred[field])
    return correct


def routing_report(gold: pd.DataFrame, pred: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Does the guardrail routing send the right messages to people?

    Returns: share of each route; accuracy by the model's confidence on relevant
    messages; share of fully correct answers for automatic vs human routes.
    """
    pred = pred.loc[gold.index]
    routes = pred["route"].value_counts().to_frame("n").assign(
        share=lambda d: (d["n"] / d["n"].sum()).round(2))

    rel = gold["is_relevant"] == "yes"
    by_confidence = pd.DataFrame({
        "confidence": pred.loc[rel, "confidence"],
        **{f"{f}_correct": gold.loc[rel, f] == pred.loc[rel, f] for f in ["topic", "sentiment", "urgency"]},
    }).groupby("confidence").agg(
        n=("topic_correct", "size"),
        **{f"{f}_acc": (f"{f}_correct", "mean") for f in ["topic", "sentiment", "urgency"]},
    ).round(2).reindex(["high", "medium", "low"]).dropna(how="all")

    correct = all_fields_correct(gold, pred)
    automatic = pred["route"].isin(AUTOMATIC_ROUTES).map({True: "automatic", False: "to a person"})
    by_route = correct.groupby(automatic).agg(n="size", all_fields_correct="mean").round(2)
    return routes, by_confidence, by_route


def paired_bootstrap(gold: pd.DataFrame, pred_a: pd.DataFrame, pred_b: pd.DataFrame, field: str,
                     n: int = 2000, seed: int = SEED) -> dict:
    """Macro-F1 difference (b - a) on the SAME messages, with a 95% interval.

    Both systems answered the same test messages, so we resample messages and
    recompute the difference each time. That is more powerful than comparing two
    separate intervals, which can overlap even when one system is clearly better.
    """
    rows = gold if field == "is_relevant" else gold[gold["is_relevant"] == "yes"]
    y_true = rows[field].to_numpy()
    a, b = pred_a.loc[rows.index, field].to_numpy(), pred_b.loc[rows.index, field].to_numpy()
    classes = CLASSES[field]
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n):
        idx = rng.integers(0, len(y_true), len(y_true))
        diffs.append(macro_f1(y_true[idx], b[idx], classes) - macro_f1(y_true[idx], a[idx], classes))
    diffs = np.asarray(diffs)
    return {
        "diff": macro_f1(y_true, b, classes) - macro_f1(y_true, a, classes),
        "ci": (float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))),
        "share_b_better": float((diffs > 0).mean()),
    }
