import pandas as pd

from feedback_analyzer.training_data import remove_test_overlap


def test_removes_test_rows_and_copies_of_test_texts():
    train = pd.DataFrame({
        "row_id": ["airline:1", "airline:2", "airline:3", "airline:4"],
        "text": ["in the test set", "Same Text As A Test Message ", "unrelated", "also fine"],
    })
    test = pd.DataFrame({
        "row_id": ["airline:1", "airline:99"],
        "text": ["in the test set", "same text as a test message"],
    })

    kept = remove_test_overlap(train, test)

    assert list(kept["row_id"]) == ["airline:3", "airline:4"]
