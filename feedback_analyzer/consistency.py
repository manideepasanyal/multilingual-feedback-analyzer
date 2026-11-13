"""How stable are the model's answers when the same message is sent several times?

The model can't be run at temperature 0 (current models reject sampling
parameters), so every call is a fresh sample. Repeating runs measures that
randomness directly, and tests whether disagreement between runs is a better
warning sign for wrong answers than the model's self-reported confidence.
"""

from collections import Counter

import numpy as np
import pandas as pd

FIELDS = ["is_relevant", "topic", "sentiment", "urgency"]


def fleiss_kappa(answers: pd.DataFrame) -> float:
    """Agreement between repeated runs, corrected for chance (1 = always identical).

    `answers`: one row per message, one column per run, values are categories.
    """
    categories = sorted(set(answers.to_numpy().ravel()))
    counts = np.array([[(row == c).sum() for c in categories] for row in answers.to_numpy()])
    n_raters = answers.shape[1]
    p_item = ((counts * (counts - 1)).sum(axis=1)) / (n_raters * (n_raters - 1))
    p_bar = p_item.mean()
    p_cat = counts.sum(axis=0) / counts.sum()
    p_expected = (p_cat ** 2).sum()
    return float((p_bar - p_expected) / (1 - p_expected)) if p_expected < 1 else 1.0


def stack(preds: list[pd.DataFrame], field: str) -> pd.DataFrame:
    return pd.concat([p[field] for p in preds], axis=1, keys=range(len(preds)))


def consistency_table(preds: list[pd.DataFrame]) -> pd.DataFrame:
    """Per field: share of messages where every run agrees, and Fleiss' kappa."""
    rows = []
    for field in FIELDS:
        answers = stack(preds, field)
        rows.append({
            "field": field,
            "unanimous": round(float(answers.nunique(axis=1).eq(1).mean()), 2),
            "fleiss_kappa": round(fleiss_kappa(answers), 2),
        })
    return pd.DataFrame(rows).set_index("field")


def majority_vote(preds: list[pd.DataFrame]) -> pd.DataFrame:
    """Most frequent answer per message and field (ties go to the first run's answer).

    Relevance is voted first; topic, sentiment and urgency are then voted only
    among runs that agree with the voted relevance, so the result stays consistent.
    """
    out = pd.DataFrame(index=preds[0].index)
    relevance = stack(preds, "is_relevant")
    out["is_relevant"] = [_vote(row) for row in relevance.itertuples(index=False)]
    for field in ["topic", "sentiment", "urgency"]:
        answers = stack(preds, field)
        out[field] = [
            _vote([v for v, r in zip(row, rel) if r == voted])
            for row, rel, voted in zip(answers.itertuples(index=False),
                                       relevance.itertuples(index=False), out["is_relevant"])
        ]
    return out


def _vote(values) -> str:
    values = list(values)
    counts = Counter(values)
    best = max(counts.values())
    return next(v for v in values if counts[v] == best)  # earliest among the most frequent


def is_stable(preds: list[pd.DataFrame]) -> pd.Series:
    """True for messages where all runs gave identical answers on every field."""
    return pd.concat([stack(preds, f).nunique(axis=1).eq(1) for f in FIELDS], axis=1).all(axis=1)
