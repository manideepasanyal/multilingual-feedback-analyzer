"""Mark a balanced "core" subset of the test set (about 177 of 300 messages).

Why: labelling all 300 messages takes about 2 hours more than the subset does.
The core subset keeps every sampling group represented, so per-topic and
per-language scores are still possible, just with wider confidence intervals.

Rules:
    - the pilot rows (T001-T030) are always in the core: they are already labelled
    - each sampling group is filled up to its target with a random draw
      (fixed seed); groups already at or above target get nothing extra

Writes a `core` column (yes/no) to test_set_sources.csv and the same column,
right after msg_id, to test_set_to_label.csv so it is visible while labelling.
Labels are never changed. Re-running gives the same result.

Usage:
    python scripts/select_core_subset.py
"""

from pathlib import Path

import pandas as pd

SEED = 42
PILOT_IDS = {f"T{i:03d}" for i in range(1, 31)}

# Target number of core messages per (language, stratum prefix).
TARGETS = {
    ("de", "topup"): 10,       # customer-like German messages: keep all
    ("de", "topic"): 5,
    ("de", "rest"): 2,         # mostly news: a few as off-topic examples
    ("de", "off_topic"): 3,
    ("en", "topic"): 11,
    ("en", "rest"): 9,
}

LABELLED = Path(__file__).resolve().parent.parent / "data" / "labelled"
TO_LABEL = LABELLED / "test_set_to_label.csv"
SOURCES = LABELLED / "test_set_sources.csv"


def target_for(language: str, stratum: str) -> int:
    return TARGETS[(language, stratum.split(":")[0])]


def select_core(sources: pd.DataFrame) -> set[str]:
    core = set(PILOT_IDS)
    for (language, stratum), group in sources.groupby(["language", "stratum"]):
        missing = target_for(language, stratum) - group["msg_id"].isin(PILOT_IDS).sum()
        candidates = group[~group["msg_id"].isin(PILOT_IDS)]
        if missing > 0:
            core |= set(candidates.sample(missing, random_state=SEED)["msg_id"])
    return core


def main() -> None:
    sources = pd.read_csv(SOURCES, dtype=str, keep_default_na=False).drop(columns="core", errors="ignore")
    to_label = pd.read_csv(TO_LABEL, dtype=str, keep_default_na=False).drop(columns="core", errors="ignore")

    core = select_core(sources)
    flag = lambda ids: ids.isin(core).map({True: "yes", False: "no"})  # noqa: E731

    sources["core"] = flag(sources["msg_id"])
    to_label.insert(1, "core", flag(to_label["msg_id"]))
    sources.to_csv(SOURCES, index=False)
    to_label.to_csv(TO_LABEL, index=False)

    in_core = sources[sources["core"] == "yes"]
    print(f"Core subset: {len(in_core)} of {len(sources)} messages "
          f"({len(in_core) - len(PILOT_IDS)} still to label)")
    print(in_core.groupby("language").size().to_string())


if __name__ == "__main__":
    main()
