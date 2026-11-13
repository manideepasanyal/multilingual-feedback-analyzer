from feedback_analyzer.guardrails import Route
from feedback_analyzer.llm_classifier import LLMClassifier
from feedback_analyzer.pipeline import analyze
from tests.test_llm_classifier import VALID, FakeClient, fake_response


def test_rejected_input_never_reaches_the_api():
    client = FakeClient()  # would fail if called: no prepared responses
    output = analyze("   ", LLMClassifier(client=client, cache_dir=None))

    assert output.routing.route == Route.REJECTED
    assert output.result is None and client.requests == []


def test_normal_message_is_classified_and_routed():
    client = FakeClient(fake_response({**VALID, "urgency": "high"}))
    output = analyze("$35 for a bag and my flight leaves in an hour!", LLMClassifier(client=client, cache_dir=None))

    assert output.routing.route == Route.TEAM_QUEUE_PRIORITY
    assert output.routing.team == "pricing"
    assert output.result.analysis.urgency == "high"
