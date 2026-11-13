import json

import pytest
from pydantic import ValidationError

from feedback_analyzer.schema import FeedbackAnalysis, api_output_format

VALID_RELEVANT = {
    "is_relevant": True, "language": "de", "topic": "delays_pickup",
    "sentiment": "negative", "urgency": "high",
    "summary_en": "Connecting train missed; customer stuck in Fulda.",
    "safety_concern": False, "confidence": "high",
}
VALID_IRRELEVANT = {
    "is_relevant": False, "language": "de", "topic": None, "sentiment": None,
    "urgency": None, "summary_en": "News report about a planned strike.",
    "safety_concern": False, "confidence": "high",
}


def test_accepts_valid_relevant_and_irrelevant_answers():
    assert FeedbackAnalysis.model_validate(VALID_RELEVANT).topic == "delays_pickup"
    assert FeedbackAnalysis.model_validate(VALID_IRRELEVANT).topic is None


def test_parses_raw_json_text_as_returned_by_the_api():
    analysis = FeedbackAnalysis.model_validate_json(json.dumps(VALID_RELEVANT))
    assert analysis.urgency == "high"


@pytest.mark.parametrize("change, message", [
    ({"topic": None}, "topic must be set"),
    ({"is_relevant": False}, "must be null"),
    ({"topic": "weather"}, "topic"),            # not an allowed value
    ({"language": "German"}, "language"),       # not a 2-letter code
    ({"summary_en": "x" * 301}, "summary_en"),  # too long
])
def test_rejects_invalid_answers_with_a_useful_message(change, message):
    with pytest.raises(ValidationError, match=message):
        FeedbackAnalysis.model_validate({**VALID_RELEVANT, **change})


def test_api_schema_lists_allowed_values_and_forbids_extra_fields():
    schema = api_output_format()["schema"]
    assert schema["additionalProperties"] is False
    assert "pricing" in json.dumps(schema)
    assert set(schema["required"]) >= {"is_relevant", "topic", "summary_en"}
