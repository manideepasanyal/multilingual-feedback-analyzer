"""Tests with a fake API client: no network, no cost, fully repeatable."""

import json
from types import SimpleNamespace

import anthropic
import httpx2 as httpx
import pytest

from feedback_analyzer.llm_classifier import LLMClassifier, Usage

VALID = {"is_relevant": True, "language": "en", "topic": "pricing", "sentiment": "negative",
         "urgency": "low", "summary_en": "Customer complains about a fee.",
         "safety_concern": False, "confidence": "high"}
INVALID = {**VALID, "topic": None}  # relevant but no topic: breaks the cross-field rule


def fake_response(answer: dict | str, stop_reason: str = "end_turn"):
    text = answer if isinstance(answer, str) else json.dumps(answer)
    return SimpleNamespace(
        content=[SimpleNamespace(type="thinking", thinking=""), SimpleNamespace(type="text", text=text)],
        stop_reason=stop_reason,
        usage=SimpleNamespace(input_tokens=100, output_tokens=50,
                              cache_creation_input_tokens=0, cache_read_input_tokens=2000),
    )


class FakeClient:
    """Returns the prepared responses in order and records every request."""

    def __init__(self, *responses):
        self.responses = list(responses)
        self.requests = []
        self.messages = self

    def create(self, **kwargs):
        self.requests.append(kwargs)
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def make_classifier(client, tmp_path=None, **kwargs):
    return LLMClassifier(client=client, cache_dir=tmp_path, **kwargs)


def test_valid_answer_on_first_attempt():
    client = FakeClient(fake_response(VALID))
    result = make_classifier(client).classify("$35 for a bag?!")

    assert result.ok and result.analysis.topic == "pricing"
    assert result.attempts == 1 and result.error is None
    request = client.requests[0]
    assert request["output_config"]["format"]["type"] == "json_schema"
    assert request["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert "<message>" in request["messages"][0]["content"]


def test_invalid_answer_is_retried_with_the_validation_error():
    client = FakeClient(fake_response(INVALID), fake_response(VALID))
    result = make_classifier(client).classify("$35 for a bag?!")

    assert result.ok and result.attempts == 2
    retry_messages = client.requests[1]["messages"]
    assert retry_messages[1]["role"] == "assistant"
    assert "topic must be set" in retry_messages[2]["content"]


def test_gives_up_after_max_attempts():
    client = FakeClient(*[fake_response("not json at all")] * 3)
    result = make_classifier(client, max_attempts=3).classify("hello")

    assert not result.ok
    assert result.error == "invalid_after_retries" and result.attempts == 3


def test_refusal_is_recorded_and_not_retried():
    client = FakeClient(fake_response("", stop_reason="refusal"))
    result = make_classifier(client).classify("something")

    assert result.error == "refusal" and result.attempts == 1 and not client.responses


def test_api_error_is_recorded_instead_of_crashing():
    request = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    error = anthropic.BadRequestError("bad", response=httpx.Response(400, request=request), body=None)
    result = make_classifier(FakeClient(error)).classify("something")

    assert not result.ok and result.error == "api_error: BadRequestError"


def test_second_call_for_same_text_comes_from_cache(tmp_path):
    client = FakeClient(fake_response(VALID))
    classifier = make_classifier(client, tmp_path)

    first = classifier.classify("$35 for a bag?!")
    second = classifier.classify("$35 for a bag?!")

    assert len(client.requests) == 1
    assert second.from_cache and second.analysis == first.analysis


def test_cost_uses_cached_and_uncached_token_prices():
    usage = Usage(input_tokens=1_000_000, cache_read_tokens=1_000_000, output_tokens=1_000_000)
    assert usage.cost_usd("claude-haiku-5-5") == pytest.approx(0.10 + 0.01 + 0.50)


def test_samples_of_the_same_text_are_separate_api_calls(tmp_path):
    client = FakeClient(fake_response(VALID), fake_response({**VALID, "urgency": "high"}))
    classifier = make_classifier(client, tmp_path)

    first = classifier.classify("$35 for a bag?!", sample=0)
    repeat = classifier.classify("$35 for a bag?!", sample=1)

    assert len(client.requests) == 2 and not repeat.from_cache
    assert (first.analysis.urgency, repeat.analysis.urgency) == ("low", "high")
    assert classifier.classify("$35 for a bag?!", sample=1).from_cache  # each sample is cached
