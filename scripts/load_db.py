"""Load messages, human labels, evaluation runs and metrics into PostgreSQL.

Everything is one transaction: if anything fails, nothing is written.
Re-running updates existing rows instead of duplicating them.

LLM runs are read from the answer cache only; this script never calls the API.
A configuration with uncached answers is skipped (run scripts/evaluate.py --yes first).

Usage:
    docker compose up -d db
    python scripts/load_db.py
"""

import subprocess
from pathlib import Path

import pandas as pd

from feedback_analyzer import db
from feedback_analyzer.evaluation import CLASSES, evaluate, load_gold
from feedback_analyzer.llm_classifier import LLMClassifier
from feedback_analyzer.runs import RunConfig, run

ROOT = Path(__file__).resolve().parent.parent
LABELLED = ROOT / "data" / "labelled"

LLM_CONFIGS = [RunConfig("claude-haiku-5-5", "few_shot", "low", sample=s) for s in range(5)] + [
    RunConfig("claude-haiku-5-5", "zero_shot", "low"),
    RunConfig("claude-sonnet-5-5", "few_shot", "low"),
]


def none_if_empty(value):
    return None if value == "" or (isinstance(value, float) and pd.isna(value)) else value


def yes_no(value):
    return {"yes": True, "no": False}.get(value)


def git_commit() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                              capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def load_messages_and_labels(conn) -> dict[str, int]:
    labels = pd.read_csv(LABELLED / "test_set_to_label.csv", dtype=str, keep_default_na=False)
    sources = pd.read_csv(LABELLED / "test_set_sources.csv", dtype=str, keep_default_na=False)
    data = labels.merge(sources[["msg_id", "row_id", "source", "language"]], on="msg_id",
                        suffixes=("", "_source"))
    ids = {}
    for r in data.itertuples():
        ids[r.msg_id] = db.upsert_message(conn, r.text, r.source, source_row_id=r.row_id,
                                          source_language=r.language_source, test_msg_id=r.msg_id)
        if r.is_relevant:
            db.upsert_human_label(conn, ids[r.msg_id], "main", is_relevant=yes_no(r.is_relevant),
                                  language=r.language, topic=none_if_empty(r.topic),
                                  sentiment=none_if_empty(r.sentiment), urgency=none_if_empty(r.urgency),
                                  notes=none_if_empty(r.notes), in_core=r.core == "yes")

    relabel = pd.read_csv(LABELLED / "relabel_sheet.csv", dtype=str, keep_default_na=False).merge(
        pd.read_csv(LABELLED / "relabel_key.csv", dtype=str), on="relabel_id")
    for r in relabel.itertuples():
        if r.is_relevant:
            db.upsert_human_label(conn, ids[r.msg_id], "relabel", is_relevant=yes_no(r.is_relevant),
                                  language=r.language, topic=none_if_empty(r.topic),
                                  sentiment=none_if_empty(r.sentiment), urgency=none_if_empty(r.urgency),
                                  notes=none_if_empty(r.notes))
    print(f"messages: {len(ids)}, main labels: {(data.is_relevant != '').sum()}, relabels: {len(relabel)}")
    return ids


def metric_rows(gold: pd.DataFrame, pred: pd.DataFrame) -> list[dict]:
    rows = []
    for language in ["all", "de", "en"]:
        subset = gold if language == "all" else gold[gold["lang"] == language]
        ok = subset.index[pred.loc[subset.index].get("error", pd.Series("", index=subset.index)) == ""]
        for field, r in evaluate(subset.loc[ok], pred.loc[ok]).items():
            rows.append({"field": field, "language": language, "n": r["n"], "macro_f1": r["macro_f1"],
                         "ci_low": r["macro_f1_ci"][0], "ci_high": r["macro_f1_ci"][1],
                         "accuracy": r["accuracy"]})
    return rows


def prediction_rows(pred: pd.DataFrame, ids: dict[str, int]) -> list[dict]:
    rows = []
    for msg_id, r in pred.iterrows():
        row = {"message_id": ids[msg_id]}
        for column in db.PREDICTION_COLUMNS:
            if column == "language":
                row[column] = none_if_empty(r.get("language_pred", ""))
            elif column == "latency_ms":
                row[column] = round(r["latency_s"] * 1000) if "latency_s" in r else None
            else:
                row[column] = none_if_empty(r.get(column, ""))
        row["is_relevant"] = yes_no(r["is_relevant"])
        if row["safety_concern"] is not None:
            row["safety_concern"] = bool(row["safety_concern"])
        rows.append(row)
    return rows


def fully_cached(config: RunConfig, texts: pd.Series) -> bool:
    classifier = LLMClassifier(model=config.model, variant=config.variant, effort=config.effort)
    return all(classifier._cache_path(t, config.sample).exists() for t in texts)


def main() -> None:
    gold = load_gold(ROOT)
    commit = git_commit()
    with db.connect() as conn:  # commits at the end of the block, rolls back on any error
        db.apply_schema(conn)
        ids = load_messages_and_labels(conn)

        baseline = pd.read_csv(ROOT / "outputs" / "baseline" / "predictions.csv", dtype=str,
                               keep_default_na=False).set_index("msg_id")
        baseline = baseline[[f"{f}_pred" for f in CLASSES]].rename(columns=lambda c: c.removesuffix("_pred"))
        run_id = db.upsert_run(conn, "tfidf-logreg baseline", kind="evaluation", system="baseline",
                               git_commit=commit)
        db.upsert_predictions(conn, run_id, prediction_rows(baseline, ids))
        db.upsert_metrics(conn, run_id, metric_rows(gold, baseline))
        print("run: tfidf-logreg baseline")

        for config in LLM_CONFIGS:
            if not fully_cached(config, gold["text"]):
                print(f"skipped (not fully cached, run scripts/evaluate.py --yes): {config.label}")
                continue
            pred = run(config, gold["text"])
            classifier = LLMClassifier(model=config.model, variant=config.variant, effort=config.effort)
            key = f"{config.model} {classifier.prompt_id} {config.effort} sample={config.sample}"
            run_id = db.upsert_run(conn, key, kind="evaluation", system="llm", model=config.model,
                                   prompt_id=classifier.prompt_id, effort=config.effort,
                                   sample=config.sample, git_commit=commit)
            db.upsert_predictions(conn, run_id, prediction_rows(pred, ids))
            db.upsert_metrics(conn, run_id, metric_rows(gold, pred))
            print(f"run: {key}")
    print("Done: everything committed in one transaction.")


if __name__ == "__main__":
    main()
