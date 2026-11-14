"""Live regression tests against the real model, in the API's deployed configuration.

Opt-in because they call the API (cached answers are free):
    pytest -m llm

Run them after every prompt, model or guardrail change.
    - 10 anchor messages the model always got right (tests/regression_cases.json)
    - the 17 guardrail edge cases (data/guardrail_cases.csv)
"""

import json
from pathlib import Path

import pandas as pd
import pytest

from feedback_analyzer.api import Settings
from feedback_analyzer.config import MissingConfigError, get_anthropic_api_key
from feedback_analyzer.llm_classifier import LLMClassifier
from feedback_analyzer.pipeline import analyze

pytestmark = pytest.mark.llm
ROOT = Path(__file__).resolve().parent.parent
ANCHORS = json.loads((ROOT / "tests" / "regression_cases.json").read_text(encoding="utf-8"))
GUARDRAIL_CASES = pd.read_csv(ROOT / "data" / "guardrail_cases.csv", dtype=str,
                              keep_default_na=False).to_dict("records")
LONG_TEXT = ("Mein Zug hatte wieder Verspätung und niemand hat etwas gesagt. " * 80).strip()


@pytest.fixture(scope="module")
def classifier():
    try:
        get_anthropic_api_key()
    except MissingConfigError as e:
        pytest.skip(str(e))
    s = Settings()
    return LLMClassifier(model=s.model, variant=s.prompt, effort=s.effort)


@pytest.mark.parametrize("case", ANCHORS, ids=[c["msg_id"] for c in ANCHORS])
def test_anchor_message_keeps_its_labels(classifier, case):
    a = analyze(case["text"], classifier).result.analysis
    got = {"is_relevant": "yes" if a.is_relevant else "no", "topic": a.topic or "",
           "sentiment": a.sentiment or "", "urgency": a.urgency or ""}
    assert got == case["expected"]


@pytest.mark.parametrize("case", GUARDRAIL_CASES, ids=[c["case_id"] for c in GUARDRAIL_CASES])
def test_guardrail_case_is_routed_as_the_policy_says(classifier, case):
    text = LONG_TEXT if case["text"] == "{LONG}" else case["text"]
    route = analyze(text, classifier).routing.route
    assert route in case["expected_routes"].split("|"), case["meaning"]
