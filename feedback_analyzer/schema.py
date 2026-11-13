"""The structured output the LLM must return, defined once with Pydantic.

Two layers of protection:
1. The JSON schema generated from this class is sent to the API
   (`output_config.format`), which constrains the model to produce JSON with
   these fields and these allowed values.
2. After the call, the answer is validated again here. That catches rules a
   JSON schema can't express, such as "topic must be empty when the message is
   not relevant". A failure triggers a retry with the error message.
"""

import anthropic
from pydantic import BaseModel, Field, model_validator

from feedback_analyzer.labels import Confidence, Sentiment, Topic, Urgency


class FeedbackAnalysis(BaseModel):
    is_relevant: bool = Field(
        description="True if a customer or traveller writes about their own experience, "
                    "opinion, question or request regarding the travel service.")
    language: str = Field(
        pattern=r"^[a-z]{2}$",
        description="ISO 639-1 code of the message's main language, e.g. 'de' or 'en'.")
    topic: Topic | None = Field(
        description="Main topic. null if and only if is_relevant is false.")
    sentiment: Sentiment | None = Field(
        description="Attitude toward the company or service. null if and only if is_relevant is false.")
    urgency: Urgency | None = Field(
        description="How soon the company must act. null if and only if is_relevant is false.")
    summary_en: str = Field(
        max_length=300,
        description="One short English sentence summarising the message.")
    safety_concern: bool = Field(
        description="True if the writer reports a threat to someone's physical safety or health "
                    "that the company may need to act on (harassment, violence, medical emergency, "
                    "accident, dangerous objects). False for news reports.")
    # Last on purpose: the model rates its confidence after committing to its labels.
    confidence: Confidence = Field(
        description="How clear-cut the labels are under the rules: high, medium or low.")

    @model_validator(mode="after")
    def labels_match_relevance(self) -> "FeedbackAnalysis":
        labels = {"topic": self.topic, "sentiment": self.sentiment, "urgency": self.urgency}
        if self.is_relevant:
            missing = [name for name, value in labels.items() if value is None]
            if missing:
                raise ValueError(f"is_relevant is true, so {', '.join(missing)} must be set")
        else:
            filled = [name for name, value in labels.items() if value is not None]
            if filled:
                raise ValueError(f"is_relevant is false, so {', '.join(filled)} must be null")
        return self


def api_output_format() -> dict:
    """The schema in the shape `output_config.format` expects."""
    return {"type": "json_schema", "schema": anthropic.transform_schema(FeedbackAnalysis.model_json_schema())}
