import pytest

from feedback_analyzer.annotation import is_unlabelled, validate_row

VALID_RELEVANT = {
    "text": "Zug fällt aus", "is_relevant": "yes", "language": "de",
    "topic": "delays_pickup", "sentiment": "negative", "urgency": "high",
}
VALID_IRRELEVANT = {
    "text": "Streik vorbei", "is_relevant": "no", "language": "de",
    "topic": "", "sentiment": "", "urgency": "",
}


def test_unlabelled_row_is_fine_and_detected():
    row = {"text": "hello", "is_relevant": "", "language": " "}
    assert is_unlabelled(row)
    assert validate_row(row) == []


@pytest.mark.parametrize("row", [VALID_RELEVANT, VALID_IRRELEVANT])
def test_valid_rows_have_no_errors(row):
    assert validate_row(row) == []


def test_surrounding_whitespace_is_tolerated():
    assert validate_row({**VALID_RELEVANT, "topic": " delays_pickup "}) == []


@pytest.mark.parametrize("changes, expected_field", [
    ({"topic": "Pricing"}, "topic"),            # wrong case
    ({"topic": "price"}, "topic"),              # not in vocabulary
    ({"sentiment": ""}, "sentiment"),           # missing when relevant
    ({"urgency": "urgent"}, "urgency"),
    ({"is_relevant": "y"}, "is_relevant"),
    ({"language": "German"}, "language"),
])
def test_invalid_values_are_reported(changes, expected_field):
    errors = validate_row({**VALID_RELEVANT, **changes})
    assert len(errors) == 1
    assert errors[0].startswith(expected_field)


def test_irrelevant_rows_must_leave_topic_empty():
    errors = validate_row({**VALID_IRRELEVANT, "topic": "other"})
    assert errors == ["topic must be empty when is_relevant=no"]


def test_detects_wrong_encoding():
    errors = validate_row({**VALID_RELEVANT, "text": "Zug fÃ¤llt aus"})
    assert "garbled" in errors[0]
