"""One entry point for analysing a message: input checks -> LLM -> routing.

Everything that handles real messages (scripts, the API) goes through
`analyze`, so the guardrails can't be skipped by accident.
"""

from dataclasses import dataclass

from feedback_analyzer.guardrails import Routing, check_input, route
from feedback_analyzer.llm_classifier import ClassificationResult, LLMClassifier


@dataclass
class PipelineOutput:
    routing: Routing
    result: ClassificationResult | None  # None when the input checks stopped the message


def analyze(text: str, classifier: LLMClassifier) -> PipelineOutput:
    stopped = check_input(text)
    if stopped is not None:
        return PipelineOutput(routing=stopped, result=None)  # no API call, no cost
    result = classifier.classify(text)
    return PipelineOutput(routing=route(result), result=result)
