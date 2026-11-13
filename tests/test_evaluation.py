import pandas as pd
import pytest

from feedback_analyzer.evaluation import bootstrap_ci, macro_f1, score_field


def make_gold() -> pd.DataFrame:
    return pd.DataFrame({
        "is_relevant": ["yes", "yes", "yes", "no"],
        "topic": ["pricing", "booking", "pricing", ""],
        "lang": ["en", "en", "de", "de"],
    }, index=["T1", "T2", "T3", "T4"])


def test_topic_is_scored_only_on_messages_the_human_marked_relevant():
    gold = make_gold()
    # T4 is irrelevant; whatever the model says about its topic must not count.
    pred = pd.DataFrame({"topic": ["pricing", "booking", "pricing", "booking"]}, index=gold.index)

    result = score_field(gold, pred, "topic")

    assert result["n"] == 3
    assert result["accuracy"] == 1.0


def test_macro_f1_gives_rare_classes_equal_weight():
    y_true = ["other"] * 9 + ["pricing"]
    y_pred = ["other"] * 10  # never predicts pricing: 90% accurate, but useless for pricing
    assert macro_f1(y_true, y_pred, ["other", "pricing"]) == pytest.approx((18 / 19 + 0) / 2)


def test_bootstrap_interval_contains_the_point_estimate():
    y_true = ["a", "b"] * 20
    y_pred = ["a", "b"] * 15 + ["b", "a"] * 5
    low, high = bootstrap_ci(y_true, y_pred, ["a", "b"], n=200)
    assert low <= macro_f1(y_true, y_pred, ["a", "b"]) <= high


def test_all_fields_correct_ignores_labels_of_irrelevant_messages():
    from feedback_analyzer.evaluation import all_fields_correct
    gold = pd.DataFrame({"is_relevant": ["yes", "no", "yes"], "topic": ["pricing", "", "booking"],
                         "sentiment": ["negative", "", "neutral"], "urgency": ["low", "", "low"]},
                        index=["a", "b", "c"])
    pred = gold.copy()
    pred.loc["b", "topic"] = "pricing"   # irrelevant anyway: doesn't count
    pred.loc["c", "urgency"] = "high"    # relevant: counts as wrong
    assert all_fields_correct(gold, pred).tolist() == [True, True, False]


def test_macro_f1_ignores_classes_absent_from_both_labels_and_predictions():
    # Only two of six possible topics occur; the other four must not count as F1 = 0.
    classes = ["pricing", "booking", "other", "staff_service", "delays_pickup", "vehicle_condition"]
    assert macro_f1(["pricing", "booking"], ["pricing", "booking"], classes) == 1.0
