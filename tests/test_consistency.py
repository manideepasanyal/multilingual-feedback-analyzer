import pandas as pd
import pytest

from feedback_analyzer.consistency import consistency_table, fleiss_kappa, is_stable, majority_vote
from feedback_analyzer.evaluation import paired_bootstrap


def run(**fields) -> pd.DataFrame:
    base = {"is_relevant": ["yes", "yes", "no"], "topic": ["pricing", "booking", ""],
            "sentiment": ["negative", "neutral", ""], "urgency": ["low", "high", ""]}
    return pd.DataFrame({**base, **fields}, index=["a", "b", "c"])


def test_identical_runs_are_perfectly_consistent():
    table = consistency_table([run(), run(), run()])
    assert (table["unanimous"] == 1.0).all()
    assert (table["fleiss_kappa"] == 1.0).all()


def test_fleiss_kappa_is_zero_for_chance_level_agreement():
    # Two categories used equally often, each message gets one of each: no agreement beyond chance.
    answers = pd.DataFrame({0: ["x", "y"] * 10, 1: ["y", "x"] * 10})
    assert fleiss_kappa(answers) == pytest.approx(-1.0)  # systematic disagreement
    answers = pd.DataFrame({0: ["x"] * 10 + ["y"] * 10, 1: ["x", "y"] * 10})
    assert abs(fleiss_kappa(answers)) < 0.01


def test_majority_vote_and_stability():
    runs = [run(), run(urgency=["medium", "high", ""]), run(urgency=["low", "high", ""])]
    voted = majority_vote(runs)
    assert list(voted["urgency"]) == ["low", "high", ""]
    assert list(is_stable(runs)) == [False, True, True]


def test_majority_vote_keeps_labels_consistent_with_voted_relevance():
    flipped = run(is_relevant=["no", "yes", "no"], topic=["", "booking", ""],
                  sentiment=["", "neutral", ""], urgency=["", "high", ""])
    voted = majority_vote([run(), flipped, run()])
    assert voted.loc["a", "is_relevant"] == "yes" and voted.loc["a", "topic"] == "pricing"


def test_paired_bootstrap_detects_a_clearly_better_system():
    gold = pd.DataFrame({"is_relevant": ["yes"] * 40, "topic": ["pricing", "booking"] * 20})
    worse = gold.assign(topic="pricing")   # always the same answer
    better = gold.copy()                   # always right
    result = paired_bootstrap(gold, worse, better, "topic", n=300)
    assert result["diff"] > 0.5 and result["ci"][0] > 0 and result["share_b_better"] == 1.0
