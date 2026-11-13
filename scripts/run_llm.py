"""Classify the hand-labelled test messages with Claude and score the result.

Answers are cached in data/cache/llm/, so re-running costs nothing unless the
model, prompt, effort or message changes.

Usage:
    python scripts/run_llm.py --limit 10            # smoke test, a few cents at most
    python scripts/run_llm.py                       # all labelled core messages
    python scripts/run_llm.py --model claude-sonnet-5-5 --variant zero_shot

Writes outputs/llm/<run name>/predictions.csv and report.md (git-ignored).
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from feedback_analyzer.config import MissingConfigError, get_anthropic_api_key
from feedback_analyzer.evaluation import CLASSES, evaluate, load_gold, routing_report, summary_table
from feedback_analyzer.llm_classifier import DEFAULT_MODEL, LLMClassifier
from feedback_analyzer.runs import RunConfig, run

ROOT = Path(__file__).resolve().parent.parent


def print_progress(total: int):
    def show(i, msg_id, result):
        a = result.analysis
        shown = (f"{a.is_relevant!s:5} {a.topic or '-':17} {a.sentiment or '-':8} {a.urgency or '-':6}"
                 if a else f"ERROR {result.error}")
        print(f"[{i:3}/{total}] {msg_id} {shown} {result.latency_s:5.2f}s"
              f"{' (cache)' if result.from_cache else ''}")
    return show


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--variant", default="few_shot", choices=["few_shot", "zero_shot"])
    parser.add_argument("--effort", default="low", choices=["low", "medium", "high"])
    parser.add_argument("--limit", type=int, help="only the first N labelled messages")
    args = parser.parse_args()

    try:
        get_anthropic_api_key()  # fail early, before any work, if the key is missing
    except MissingConfigError as e:
        raise SystemExit(f"Error: {e}") from None
    gold = load_gold(ROOT)
    if args.limit:
        gold = gold.head(args.limit)

    classifier = LLMClassifier(model=args.model, variant=args.variant, effort=args.effort)
    run_name = f"{args.model}__{classifier.prompt_id}__{args.effort}"
    print(f"Run {run_name} on {len(gold)} messages\n")

    config = RunConfig(model=args.model, variant=args.variant, effort=args.effort)
    pred = run(config, gold["text"], classifier=classifier, progress=print_progress(len(gold)))
    fresh = pred[~pred["from_cache"]]
    failed = pred[pred["error"] != ""]

    print(f"\nFailures: {len(failed)} {failed['error'].value_counts().to_dict() if len(failed) else ''}")
    print(f"Retries needed: {(pred['attempts'] > 1).sum()} messages")
    if len(fresh):
        print(f"New API calls: {len(fresh)}, cost ${fresh['cost_usd'].sum():.4f} "
              f"(${fresh['cost_usd'].mean() * 1000:.3f} per 1,000 messages), "
              f"latency mean {fresh['latency_s'].mean():.2f}s, p95 {np.percentile(fresh['latency_s'], 95):.2f}s")
        print(f"Prompt cache: {fresh['cache_read_tokens'].sum():,} tokens read from cache, "
              f"{fresh['cache_write_tokens'].sum():,} written, {fresh['input_tokens'].sum():,} uncached")

    out = ROOT / "outputs" / "llm" / run_name
    out.mkdir(parents=True, exist_ok=True)
    gold[["lang", "text", *CLASSES]].merge(
        pred, left_index=True, right_index=True, suffixes=("_gold", "")).to_csv(out / "predictions.csv")

    scorable = pred.loc[pred["error"] == ""]
    results = evaluate(gold.loc[scorable.index], scorable)
    table = summary_table(results)
    (out / "report.md").write_text(
        f"# {run_name}\n\n{table.to_markdown()}\n\n" + "\n".join(
            f"## {f}\n\n{results[f]['per_class'].round(2).to_markdown()}\n\n{results[f]['confusion'].to_markdown()}\n"
            for f in CLASSES), encoding="utf-8")
    print(f"\nScores on {len(scorable)} messages without errors:\n{table.to_string()}")

    if pred["confidence"].ne("").any():
        routes, by_confidence, by_route = routing_report(gold, pred)
        print(f"\nRoutes:\n{routes.to_string()}")
        print(f"\nAccuracy by the model's confidence (relevant messages):\n{by_confidence.to_string()}")
        print(f"\nAll fields correct, automatic vs sent to a person:\n{by_route.to_string()}")
    print(f"\nSaved to {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
