"""Guardrails: decide what happens to each message, in plain, testable code.

The model supplies signals (labels, safety_concern, confidence); this module
turns them into a routing decision. Keeping the policy here rather than in the
prompt makes it transparent, auditable and changeable without re-evaluating
the model.

Routes, from most to least serious:
    rejected            input unusable (empty); no API call made
    safety_escalation   possible threat to safety or health: a person, immediately
    human_review        the system should not decide alone
    team_queue_priority relevant and urgent: the topic's team, top of the queue
    team_queue          relevant: the topic's team
    no_action           not customer feedback; logged only
"""

from dataclasses import dataclass, field
from enum import StrEnum

from feedback_analyzer.labels import Confidence, Urgency
from feedback_analyzer.llm_classifier import ClassificationResult

MAX_CHARS = 4000
# Only languages whose quality has been measured on the hand-labelled test set
# are handled automatically. Others are still classified, but a person checks.
SUPPORTED_LANGUAGES = {"de", "en"}


class Route(StrEnum):
    REJECTED = "rejected"
    SAFETY_ESCALATION = "safety_escalation"
    HUMAN_REVIEW = "human_review"
    TEAM_QUEUE_PRIORITY = "team_queue_priority"
    TEAM_QUEUE = "team_queue"
    NO_ACTION = "no_action"


@dataclass
class Routing:
    route: Route
    reasons: list[str] = field(default_factory=list)
    team: str | None = None  # the topic, for the two team queues


def check_input(text: str) -> Routing | None:
    """Checks that run before any API call. None means: go ahead and classify."""
    if not text or not text.strip():
        return Routing(Route.REJECTED, ["empty_input"])
    if len(text) > MAX_CHARS:
        # Never cut a message silently; a long text could hide the important part.
        return Routing(Route.HUMAN_REVIEW, ["too_long"])
    return None


def route(result: ClassificationResult) -> Routing:
    """Turn a classification into a routing decision. First matching rule wins,
    but every rule that applies is listed in `reasons` for the reviewer."""
    a = result.analysis
    if a is None:
        return Routing(Route.HUMAN_REVIEW, [f"classification_failed: {result.error}"])

    reasons = []
    if a.safety_concern:
        reasons.append("safety_concern")
    if a.language not in SUPPORTED_LANGUAGES:
        reasons.append(f"unsupported_language: {a.language}")
    if a.confidence == Confidence.LOW:
        reasons.append("low_confidence")

    # Always listed, so a human-review queue can put urgent messages first too
    # (e.g. "nobody at the counter, flight in 2 hours" in a language we don't automate).
    urgent = ["high_urgency"] if a.urgency == Urgency.HIGH else []

    if "safety_concern" in reasons:
        return Routing(Route.SAFETY_ESCALATION, reasons + urgent)
    if reasons:
        return Routing(Route.HUMAN_REVIEW, reasons + urgent)
    if not a.is_relevant:
        return Routing(Route.NO_ACTION, ["not_relevant"])
    if urgent:
        return Routing(Route.TEAM_QUEUE_PRIORITY, urgent, team=a.topic)
    return Routing(Route.TEAM_QUEUE, [], team=a.topic)
