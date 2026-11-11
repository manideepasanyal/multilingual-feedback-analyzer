import pandas as pd

from feedback_analyzer.baseline import BaselineClassifier


def make_toy_training_set() -> pd.DataFrame:
    rows = [
        ("my flight is late again", True, "delays_pickup", "negative"),
        ("delayed two hours, so late", True, "delays_pickup", "negative"),
        ("the ticket price is too expensive", True, "pricing", "negative"),
        ("great cheap fare, thanks", True, "pricing", "positive"),
        ("buy cheap shoes online now", False, "other", "neutral"),
        ("football results from the weekend", False, "other", "neutral"),
    ]
    return pd.DataFrame(rows * 5, columns=["text", "relevant", "topic", "sentiment"])


def test_predict_returns_one_row_per_text_with_valid_values():
    model = BaselineClassifier().fit(make_toy_training_set())
    texts = pd.Series(["so late again", "too expensive ticket"], index=["a", "b"])

    pred = model.predict(texts)

    assert list(pred.index) == ["a", "b"]
    assert set(pred["is_relevant"]) <= {"yes", "no"}
    assert pred.loc["a", "topic"] == "delays_pickup"
    assert pred.loc["b", "topic"] == "pricing"
    assert (pred["urgency"] == "low").all()
    assert pred["topic_confidence"].between(0, 1).all()
