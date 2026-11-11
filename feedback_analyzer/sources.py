"""Load the raw datasets into one common table and derive weak topic labels.

Common columns:
    source        "germeval" or "airline"
    row_id        stable id like "germeval_test_syn:42" (row number, not the
                  original URL/tweet id, which would point back to the author)
    language      "de" or "en" (known from the source)
    text          cleaned message text
    orig_relevant whether the original annotators marked it as on-topic
    orig_sentiment, orig_category   the original labels, kept for reference

"Weak" labels are cheap, automatic and noisy: they come from mapping the
original categories (or keywords) onto our topics. They are good enough to
train a baseline and to stratify a sample, but never used as test labels.
"""

import csv
import re
from pathlib import Path

import pandas as pd

from feedback_analyzer.labels import Topic

# --- Cleaning -----------------------------------------------------------------

# Company accounts are useful context ("@united my flight..."), so they stay.
# Every other @handle belongs to a private person and is masked.
COMPANY_HANDLES = {
    "virginamerica", "united", "southwestair", "jetblue", "usairways",
    "americanair", "db_bahn", "db_info", "dbregio", "db_presse",
}

_URL = re.compile(r"https?://\S+")
_HANDLE = re.compile(r"@(\w+)")


def clean_text(text: str) -> str:
    """Replace links with URL and private @handles with @user."""
    text = _URL.sub("URL", text)
    text = _HANDLE.sub(
        lambda m: m.group(0) if m.group(1).lower() in COMPANY_HANDLES else "@user",
        text,
    )
    return " ".join(text.split())  # collapse whitespace and newlines


# --- Weak topic labels --------------------------------------------------------

_PRICE_WORDS = {
    "en": re.compile(
        r"\$\d|\bfees?\b|\bprices?\b|\bfares?\b|\brefund|\bcharg(e|ed|es|ing)\b"
        r"|\bexpensive|\bcheap|\bcompensat|\bvoucher",
        re.IGNORECASE,
    ),
    "de": re.compile(
        r"€|\beuro\b|\bteuer|\bpreis|\bkosten|\berstatt|\bentschädig|\bgünstig|\bbillig",
        re.IGNORECASE,
    ),
}

_CATEGORY_TO_TOPIC = {
    # GermEval aspect categories
    "Komfort_und_Ausstattung": Topic.VEHICLE_CONDITION,
    "Toiletten": Topic.VEHICLE_CONDITION,
    "Connectivity": Topic.VEHICLE_CONDITION,
    "Auslastung_und_Platzangebot": Topic.VEHICLE_CONDITION,
    "Gastronomisches_Angebot": Topic.VEHICLE_CONDITION,
    "Zugfahrt": Topic.DELAYS_PICKUP,
    "Sonstige_Unregelmässigkeiten": Topic.DELAYS_PICKUP,
    "Service_und_Kundenbetreuung": Topic.STAFF_SERVICE,
    "Informationen": Topic.STAFF_SERVICE,
    "Ticketkauf": Topic.BOOKING,
    "DB_App_und_Website": Topic.BOOKING,
    # Airline negative reasons
    "Bad Flight": Topic.VEHICLE_CONDITION,
    "Late Flight": Topic.DELAYS_PICKUP,
    "Cancelled Flight": Topic.DELAYS_PICKUP,
    "longlines": Topic.DELAYS_PICKUP,
    "Customer Service Issue": Topic.STAFF_SERVICE,
    "Flight Attendant Complaints": Topic.STAFF_SERVICE,
    "Flight Booking Problems": Topic.BOOKING,
}


def weak_topic(language: str, orig_category: str, text: str) -> Topic:
    """Map original labels/keywords to one of our topics (noisy by design).

    Price keywords win because neither dataset has a price category.
    orig_category may hold several GermEval aspects separated by spaces;
    the first one that maps to a topic is used.
    """
    if _PRICE_WORDS[language].search(text):
        return Topic.PRICING
    for category in _split_categories(orig_category):
        if category in _CATEGORY_TO_TOPIC:
            return _CATEGORY_TO_TOPIC[category]
    return Topic.OTHER


def _split_categories(orig_category: str) -> list[str]:
    if not orig_category:
        return []
    if ":" not in orig_category:  # airline: one reason, may contain spaces
        return [orig_category]
    # GermEval: "Allgemein:neutral Zugfahrt:negative"
    return [part.split(":")[0] for part in orig_category.split()]


# --- Customer-message filter ----------------------------------------------------

_FIRST_PERSON_DE = re.compile(r"\b(?:ich|mich|mir|mein\w*|wir|uns|unser\w*)\b", re.IGNORECASE)
_TO_COMPANY_DE = re.compile(r"@db_(?:bahn|info)\b", re.IGNORECASE)
_SHARED_POST = re.compile(r'^"?(?:RT )?@user:')
MAX_CUSTOMER_LENGTH = 400  # longer GermEval texts are mostly news article snippets


def looks_like_customer_message(text: str) -> bool:
    """Rough filter for German texts written by a traveller, not a newsroom.

    Used only to pick candidates for hand labelling; the human decides.
    A message qualifies if it is written in the first person or addressed to
    Deutsche Bahn, is not a retweet of someone else's post, and is short.
    """
    personal = bool(_FIRST_PERSON_DE.search(text) or _TO_COMPANY_DE.search(text))
    shared = bool(_SHARED_POST.match(text))
    return personal and not shared and len(text) < MAX_CUSTOMER_LENGTH


# --- Loaders ------------------------------------------------------------------

COLUMNS = ["source", "row_id", "language", "text",
           "orig_relevant", "orig_sentiment", "orig_category"]


def load_germeval(path: Path, split: str) -> pd.DataFrame:
    raw = pd.read_csv(
        path, sep="\t", header=None, quoting=csv.QUOTE_NONE, dtype=str,
        names=["url", "text", "relevance", "sentiment", "aspects", "_trailing"],
    ).fillna("")
    return pd.DataFrame({
        "source": "germeval",
        "row_id": [f"germeval_{split}:{i}" for i in range(len(raw))],
        "language": "de",
        "text": raw["text"].map(clean_text),
        "orig_relevant": raw["relevance"].eq("true"),
        "orig_sentiment": raw["sentiment"],
        "orig_category": raw["aspects"].str.strip(),
    })


def load_airline(path: Path) -> pd.DataFrame:
    raw = pd.read_csv(path, dtype=str).fillna("")
    return pd.DataFrame({
        "source": "airline",
        "row_id": [f"airline:{i}" for i in range(len(raw))],
        "language": "en",
        "text": raw["text"].map(clean_text),
        "orig_relevant": True,  # every tweet is addressed to an airline
        "orig_sentiment": raw["airline_sentiment"],
        "orig_category": raw["negativereason"],
    })


def add_weak_topics(df: pd.DataFrame) -> pd.DataFrame:
    topics = [
        weak_topic(lang, cat, text)
        for lang, cat, text in zip(df["language"], df["orig_category"], df["text"])
    ]
    return df.assign(weak_topic=[t.value for t in topics])
