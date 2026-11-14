"""Pick 10 anchor messages for the live regression tests.

An anchor is a hand-labelled message that the model answered correctly in all
5 repeated few-shot runs AND in the zero-shot run. If one fails after a prompt
or model change, it is a real regression, not run-to-run noise.
5 German and 5 English, including irrelevant ones. Uses cached answers only.

Writes tests/regression_cases.json (expected values = my labels).

Usage:
    python scripts/make_regression_set.py
"""

import json
from pathlib import Path

import pandas as pd

from feedback_analyzer.evaluation import all_fields_correct, load_gold
from feedback_analyzer.runs import RunConfig, run

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "tests" / "regression_cases.json"
SEED = 42
FIELDS = ["is_relevant", "topic", "sentiment", "urgency"]


def main() -> None:
    gold = load_gold(ROOT)
    configs = [RunConfig("claude-haiku-5-5", "few_shot", "low", sample=s) for s in range(5)]
    configs.append(RunConfig("claude-haiku-5-5", "zero_shot", "low"))
    always_right = pd.concat(
        [all_fields_correct(gold, run(c, gold["text"])) for c in configs], axis=1).all(axis=1)
    pool = gold[always_right]

    picked = []
    for lang in ["de", "en"]:
        candidates = pool[pool["lang"] == lang]
        irrelevant = candidates[candidates["is_relevant"] == "no"].sample(min(1, len(candidates)), random_state=SEED)
        relevant = candidates[candidates["is_relevant"] == "yes"]
        # spread over topics: one per topic first, then fill up to 5
        spread = relevant.groupby("topic").sample(1, random_state=SEED)
        rest = relevant.drop(spread.index).sample(frac=1, random_state=SEED)
        picked.append(pd.concat([irrelevant, spread, rest]).head(5))
    picked = pd.concat(picked)

    cases = [{"msg_id": msg_id, "text": r["text"],
              "expected": {f: r[f] for f in FIELDS}} for msg_id, r in picked.iterrows()]
    OUT.write_text(json.dumps(cases, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"{len(pool)} messages were always right; wrote {len(cases)} anchors to {OUT.relative_to(ROOT)}")
    print(picked[["lang", *FIELDS]].to_string())


if __name__ == "__main__":
    main()
