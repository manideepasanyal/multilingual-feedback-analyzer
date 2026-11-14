import pytest

from feedback_analyzer.guardrails import MAX_CHARS, Route, check_input, route
from feedback_analyzer.llm_classifier import ClassificationResult
from feedback_analyzer.schema import FeedbackAnalysis

BASE = {"is_relevant": True, "language": "en", "topic": "delays_pickup", "sentiment": "negative",
        "urgency": "medium", "summary_en": "x", "safety_concern": False, "confidence": "high"}


def result(**changes) -> ClassificationResult:
    return ClassificationResult(analysis=FeedbackAnalysis.model_validate({**BASE, **changes}),
                                model="m", prompt_id="p")


@pytest.mark.parametrize("text, expected", [
    ("", Route.REJECTED),
    ("   \n ", Route.REJECTED),
    ("x" * (MAX_CHARS + 1), Route.HUMAN_REVIEW),
])
def test_input_checks_stop_unusable_input_before_the_api(text, expected):
    assert check_input(text).route == expected


def test_normal_input_passes_the_input_checks():
    assert check_input("My train is late") is None


def test_failed_classification_goes_to_a_human_never_dropped():
    failed = ClassificationResult(analysis=None, model="m", prompt_id="p", error="refusal")
    routing = route(failed)
    assert routing.route == Route.HUMAN_REVIEW
    assert routing.reasons == ["classification_failed: refusal"]


def test_safety_concern_wins_over_everything_else():
    routing = route(result(safety_concern=True, confidence="low", language="es"))
    assert routing.route == Route.SAFETY_ESCALATION
    assert routing.reasons == ["safety_concern", "unsupported_language: es", "low_confidence"]


def test_safety_concern_escalates_even_if_marked_irrelevant():
    irrelevant = {"is_relevant": False, "topic": None, "sentiment": None, "urgency": None}
    assert route(result(**irrelevant, safety_concern=True)).route == Route.SAFETY_ESCALATION


@pytest.mark.parametrize("changes, reason", [
    ({"language": "hi"}, "unsupported_language: hi"),
    ({"confidence": "low"}, "low_confidence"),
])
def test_cases_the_system_should_not_decide_alone(changes, reason):
    routing = route(result(**changes))
    assert routing.route == Route.HUMAN_REVIEW and reason in routing.reasons


def test_irrelevant_message_needs_no_action():
    irrelevant = {"is_relevant": False, "topic": None, "sentiment": None, "urgency": None}
    assert route(result(**irrelevant)).route == Route.NO_ACTION


def test_relevant_messages_go_to_the_topic_team():
    assert route(result()).route == Route.TEAM_QUEUE
    assert route(result()).team == "delays_pickup"
    assert route(result(urgency="high")).route == Route.TEAM_QUEUE_PRIORITY


def test_medium_confidence_is_still_handled_automatically():
    assert route(result(confidence="medium")).route == Route.TEAM_QUEUE


def test_urgent_message_in_human_review_keeps_its_urgency_reason():
    routing = route(result(language="hi", urgency="high"))
    assert routing.route == Route.HUMAN_REVIEW
    assert routing.reasons == ["unsupported_language: hi", "high_urgency"]
