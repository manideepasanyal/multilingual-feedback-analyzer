"""Classical baseline: TF-IDF features + logistic regression, one model per label.

    relevance  trained on all training messages
    topic      trained on relevant messages only (weak labels)
    sentiment  trained on relevant messages only (original labels)
    urgency    no training labels exist, so it always predicts "low"
               (a majority-class baseline: most feedback needs no action)

The output columns match the hand-labelled test set, so the same evaluation
code can score this baseline and, later, the LLM.
"""

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline

from feedback_analyzer.labels import Urgency

SEED = 42


def make_text_classifier() -> Pipeline:
    features = FeatureUnion([
        # whole words and word pairs: "zu spät", "customer service"
        ("words", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
        # 3-5 letter pieces inside words: robust to typos and German compounds
        ("chars", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, sublinear_tf=True)),
    ])
    model = LogisticRegression(class_weight="balanced", max_iter=2000, random_state=SEED)
    return Pipeline([("features", features), ("model", model)])


class BaselineClassifier:
    def fit(self, train: pd.DataFrame) -> "BaselineClassifier":
        relevant = train[train["relevant"]]
        self.relevance = make_text_classifier().fit(train["text"], train["relevant"])
        self.topic = make_text_classifier().fit(relevant["text"], relevant["topic"])
        self.sentiment = make_text_classifier().fit(relevant["text"], relevant["sentiment"])
        return self

    def predict(self, texts: pd.Series) -> pd.DataFrame:
        """Predict every field for every text, plus the model's confidence.

        Topic and sentiment are predicted for all texts; evaluation decides
        which ones to score (only those a human marked relevant).
        """
        topic_proba = self.topic.predict_proba(texts)
        sentiment_proba = self.sentiment.predict_proba(texts)
        return pd.DataFrame({
            # np.where on the raw array: a new pd.Series would get a 0..n index
            # that doesn't align with `texts.index` and silently turn into NaN.
            "is_relevant": np.where(self.relevance.predict(texts), "yes", "no"),
            "topic": self.topic.classes_[topic_proba.argmax(axis=1)],
            "topic_confidence": topic_proba.max(axis=1),
            "sentiment": self.sentiment.classes_[sentiment_proba.argmax(axis=1)],
            "sentiment_confidence": sentiment_proba.max(axis=1),
            "urgency": Urgency.LOW.value,
        }, index=texts.index)
