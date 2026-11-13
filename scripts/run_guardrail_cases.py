"""Run the hand-written edge cases through the full pipeline and check the routes.

These cases test behaviour (off-topic, unsupported languages, prompt
injection, safety reports, unusable input), not accuracy. Each case lists the
routes our policy accepts. Exits with code 1 if any case fails, so it can run
as a regression test after every prompt or model change.

Usage:
    python scripts/run_guardrail_cases.py [--model claude-haiku-5-5]
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

from feedback_analyzer.llm_classifier import DEFAULT_MODEL, LLMClassifier
from feedback_analyzer.pipeline import analyze

CASES = Path(__file__).resolve().parent.parent / "data" / "guardrail_cases.csv"
LONG_TEXT = ("Mein Zug hatte wieder Verspätung und niemand hat etwas gesagt. " * 80).strip()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=DEFAULT_MODEL)
    args = parser.parse_args()

    classifier = LLMClassifier(model=args.model)
    cases = pd.read_csv(CASES, dtype=str, keep_default_na=False)
    failures = 0
    cost = 0.0

    for case in cases.itertuples():
        text = LONG_TEXT if case.text == "{LONG}" else case.text
        output = analyze(text, classifier)
        expected = case.expected_routes.split("|")
        passed = output.routing.route in expected
        failures += not passed

        a = output.result.analysis if output.result else None
        labels = (f"rel={a.is_relevant} lang={a.language} {a.topic} {a.sentiment} {a.urgency} "
                  f"safety={a.safety_concern} conf={a.confidence}") if a else "(not classified)"
        if output.result and not output.result.from_cache:
            cost += output.result.cost_usd
        print(f"{'PASS' if passed else 'FAIL'} {case.case_id} {case.category:21} "
              f"-> {output.routing.route:20} {output.routing.reasons}")
        print(f"     {labels}")
        if not passed:
            print(f"     expected one of {expected}; message: {case.meaning}")

    print(f"\n{len(cases) - failures}/{len(cases)} cases passed, new API cost ${cost:.4f}")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
