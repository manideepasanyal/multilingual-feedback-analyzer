"""Systematic evaluation: all configurations, one report.

Compares the TF-IDF baseline and several LLM configurations on the
hand-labelled test set and writes docs/evaluation_report.md (committed) plus
CSV files in outputs/evaluation/ (git-ignored).

    1. quality per field and language, with 95% bootstrap intervals
    2. paired comparisons (same messages): LLM vs baseline, model vs model, prompt vs prompt
    3. consistency: the main configuration run 5 times
    4. which warning sign finds wrong answers: self-reported confidence or disagreement
    5. latency (mean, p95) and cost per 1,000 messages
    6. per-class scores, confusion matrices and an error table for the main configuration

Answers are cached, so only missing ones cost money. Without --yes the script
only prints how many new API calls each configuration needs and what they cost.

Usage:
    python scripts/evaluate.py          # plan and cost estimate, no API calls
    python scripts/evaluate.py --yes    # run what's missing, then write the report
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from feedback_analyzer.consistency import consistency_table, is_stable, majority_vote
from feedback_analyzer.evaluation import (CLASSES, all_fields_correct, evaluate, load_gold,
                                          paired_bootstrap, summary_table)
from feedback_analyzer.llm_classifier import PRICES, LLMClassifier
from feedback_analyzer.runs import RunConfig, run

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs" / "evaluation"
REPORT = ROOT / "docs" / "evaluation_report.md"

MAIN = RunConfig("claude-haiku-5-5", "few_shot", "low")
REPEATS = [RunConfig(MAIN.model, MAIN.variant, MAIN.effort, sample=s) for s in range(1, 5)]
COMPARE = [
    RunConfig("claude-haiku-5-5", "zero_shot", "low"),
    RunConfig("claude-sonnet-5-5", "few_shot", "low"),
]
CONFIGS = [MAIN, *COMPARE, *REPEATS]

# Rough tokens per call from earlier runs, for the cost estimate only.
EST_TOKENS = {"input": 200, "cache_read": 5000, "output": 250}


def estimate(config: RunConfig, texts: pd.Series) -> tuple[int, float]:
    classifier = LLMClassifier(model=config.model, variant=config.variant, effort=config.effort)
    missing = sum(not classifier._cache_path(t, config.sample).exists() for t in texts)
    p_in, p_write, p_read, p_out = PRICES[config.model]
    per_call = (EST_TOKENS["input"] * p_in + EST_TOKENS["cache_read"] * p_read
                + EST_TOKENS["output"] * p_out) / 1e6
    write_once = EST_TOKENS["cache_read"] * p_write / 1e6 if missing else 0
    return missing, missing * per_call + write_once


def load_baseline(gold: pd.DataFrame) -> pd.DataFrame:
    path = ROOT / "outputs" / "baseline" / "predictions.csv"
    if not path.exists():
        sys.exit("Baseline predictions missing: run python scripts/run_baseline.py first.")
    raw = pd.read_csv(path, dtype=str, keep_default_na=False).set_index("msg_id")
    return raw[[f"{f}_pred" for f in CLASSES]].rename(columns=lambda c: c.removesuffix("_pred")).loc[gold.index]


def scores_row(name: str, gold: pd.DataFrame, pred: pd.DataFrame) -> dict:
    ok = pred.index[pred.get("error", pd.Series("", index=pred.index)) == ""]
    results = evaluate(gold.loc[ok], pred.loc[ok])
    row = {"system": name, "valid": f"{len(ok)}/{len(pred)}"}
    for field, r in results.items():
        row[field] = f"{r['macro_f1']:.2f} ({r['macro_f1_ci'][0]:.2f}–{r['macro_f1_ci'][1]:.2f})"
        for lang, value in r["per_language"].items():
            row[f"{field} {lang}"] = round(value, 2)
    if "latency_s" in pred:
        row["latency mean s"] = round(pred["latency_s"].mean(), 2)
        row["latency p95 s"] = round(float(np.percentile(pred["latency_s"], 95)), 2)
        row["$ per 1,000"] = round(pred["cost_usd"].mean() * 1000, 3)
    return row


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--yes", action="store_true", help="make the missing API calls")
    args = parser.parse_args()

    gold = load_gold(ROOT)
    texts = gold["text"]

    print("Plan (only uncached answers cost money):")
    total = 0.0
    for config in CONFIGS:
        missing, cost = estimate(config, texts)
        total += cost
        print(f"  {config.label:32} {missing:3} new calls, ~${cost:.3f}")
    print(f"  {'total':32}     ~${total:.2f}")
    if not args.yes and total > 0:
        print("\nNothing was sent. Re-run with --yes to make these calls.")
        return

    preds = {}
    for config in CONFIGS:
        print(f"Running {config.label} ...")
        preds[config] = run(config, texts)

    baseline = load_baseline(gold)
    OUT.mkdir(parents=True, exist_ok=True)
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    md = ["# Evaluation report", "",
          f"{len(gold)} hand-labelled messages ({(gold['lang'] == 'de').sum()} German, "
          f"{(gold['lang'] == 'en').sum()} English); topic, sentiment and urgency are scored on the "
          f"{(gold['is_relevant'] == 'yes').sum()} messages labelled relevant. Macro-F1 with 95% bootstrap "
          "intervals. Generated by `python scripts/evaluate.py`.", ""]

    # 1 + 5. Quality, latency, cost
    table = pd.DataFrame([scores_row("TF-IDF baseline", gold, baseline)]
                         + [scores_row(c.label, gold, preds[c]) for c in [MAIN, *COMPARE]]).set_index("system")
    table.to_csv(OUT / "scores.csv")
    md += ["## 1. Quality, latency and cost", "", table.to_markdown(), ""]

    # 2. Paired comparisons
    pairs = [("TF-IDF baseline", baseline, MAIN.label, preds[MAIN])] + [
        (MAIN.label, preds[MAIN], c.label, preds[c]) for c in COMPARE]
    rows = []
    for name_a, a, name_b, b in pairs:
        for field in CLASSES:
            r = paired_bootstrap(gold, a, b, field)
            rows.append({"comparison": f"{name_b} vs {name_a}", "field": field,
                         "macro-F1 difference": round(r["diff"], 3),
                         "95% CI": f"{r['ci'][0]:+.3f} to {r['ci'][1]:+.3f}",
                         "share of resamples where first is better": round(r["share_b_better"], 2)})
    comparisons = pd.DataFrame(rows)
    comparisons.to_csv(OUT / "paired_comparisons.csv", index=False)
    md += ["## 2. Paired comparisons (same messages)", "",
           "A difference is solid when its 95% interval does not include 0.", "",
           comparisons.to_markdown(index=False), ""]

    # 3. Consistency
    runs = [preds[MAIN], *[preds[c] for c in REPEATS]]
    consistency = consistency_table(runs)
    voted = majority_vote(runs)
    md += ["## 3. Consistency: the main configuration run 5 times", "",
           "The model can't be run at temperature 0, so every call is a new sample.", "",
           consistency.to_markdown(), "",
           "Majority vote of the 5 runs vs a single run:", "",
           pd.DataFrame([scores_row("single run", gold, preds[MAIN]),
                         scores_row("majority of 5", gold, voted)]).set_index("system")
           [list(CLASSES)].to_markdown(), ""]

    # 4. Warning signs for wrong answers
    correct = all_fields_correct(gold, preds[MAIN])
    stable = is_stable(runs).loc[gold.index]
    low_conf = preds[MAIN].loc[gold.index, "confidence"].eq("low")
    signals = pd.DataFrame([
        {"signal": "runs disagree (unstable)", "flagged": int((~stable).sum()),
         "correct when flagged": round(correct[~stable].mean(), 2),
         "correct when not flagged": round(correct[stable].mean(), 2)},
        {"signal": "self-reported low confidence", "flagged": int(low_conf.sum()),
         "correct when flagged": round(correct[low_conf].mean(), 2),
         "correct when not flagged": round(correct[~low_conf].mean(), 2)},
    ]).set_index("signal")
    md += ["## 4. Which warning sign finds wrong answers?", "",
           "Share of messages with every field correct. A useful signal flags messages "
           "that are much less often correct.", "", signals.to_markdown(), ""]

    # 6. Details and errors for the main configuration
    results = evaluate(gold, preds[MAIN])
    md += ["## 5. Details for the main configuration", ""]
    for field in CLASSES:
        md += [f"### {field}", "", results[field]["per_class"].round(2).to_markdown(), "",
               results[field]["confusion"].to_markdown(), ""]
    errors = gold[["lang", "text", *CLASSES]].merge(
        preds[MAIN][[*CLASSES, "confidence", "summary_en"]],
        left_index=True, right_index=True, suffixes=("", "_pred"),
    ).assign(all_correct=correct, stable=stable)
    errors[~errors["all_correct"]].to_csv(OUT / "errors.csv")
    md += [f"{(~correct).sum()} messages have at least one wrong field; "
           "see outputs/evaluation/errors.csv.", ""]

    REPORT.write_text("\n".join(md), encoding="utf-8")
    print(f"\nWrote {REPORT.relative_to(ROOT)} and {OUT.relative_to(ROOT)}/")


if __name__ == "__main__":
    main()
