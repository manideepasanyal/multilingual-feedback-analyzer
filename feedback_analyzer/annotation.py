"""Checks for the hand-labelled test set.

A row is either
    - unlabelled: all label fields empty (still to do), or
    - complete and valid according to docs/labelling_guide.md.
Anything in between is reported as an error, so mistakes are caught while
labelling rather than months later in the evaluation.
"""

import re

from feedback_analyzer.labels import Sentiment, Topic, Urgency

LABEL_FIELDS = ["is_relevant", "language", "topic", "sentiment", "urgency"]
ALLOWED = {
    "is_relevant": {"yes", "no"},
    "topic": {t.value for t in Topic},
    "sentiment": {s.value for s in Sentiment},
    "urgency": {u.value for u in Urgency},
}
_LANGUAGE_CODE = re.compile(r"^[a-z]{2}$")
# "Ã¤" instead of "ä" etc.: UTF-8 text that was re-saved with the wrong encoding.
_MOJIBAKE = re.compile(r"Ã[\x80-\xbf¤¶¼Ÿ„–œ]")


def is_unlabelled(row: dict[str, str]) -> bool:
    return all(not row.get(field, "").strip() for field in LABEL_FIELDS)


def validate_row(row: dict[str, str]) -> list[str]:
    """Return a list of problems with one row (empty list = fine)."""
    errors = []
    if _MOJIBAKE.search(row.get("text", "")):
        errors.append("text looks garbled (ä→Ã¤); re-save the file as CSV UTF-8")
    if is_unlabelled(row):
        return errors

    values = {field: row.get(field, "").strip() for field in LABEL_FIELDS}

    relevant = values["is_relevant"]
    if relevant not in ALLOWED["is_relevant"]:
        errors.append(f"is_relevant={relevant!r}; use one of {sorted(ALLOWED['is_relevant'])}")

    if not _LANGUAGE_CODE.match(values["language"]):
        errors.append(f"language={values['language']!r}; use a 2-letter lowercase code like 'de'")

    for field in ["topic", "sentiment", "urgency"]:
        value = values[field]
        if relevant == "no" and value:
            errors.append(f"{field} must be empty when is_relevant=no")
        elif relevant == "yes" and value not in ALLOWED[field]:
            errors.append(f"{field}={value!r}; use one of {sorted(ALLOWED[field])}")

    return errors
