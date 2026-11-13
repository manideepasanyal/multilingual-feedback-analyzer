"""The label vocabulary: the only values each output field may take.

Defined once here so the labelling guide, the baseline, the LLM schema and
the evaluation all use exactly the same categories.
"""

from enum import StrEnum


class Topic(StrEnum):
    PRICING = "pricing"                    # prices, fees, refunds, compensation
    VEHICLE_CONDITION = "vehicle_condition"  # condition, cleanliness, comfort, equipment
    DELAYS_PICKUP = "delays_pickup"        # delays, cancellations, waiting, pick-up/drop-off
    STAFF_SERVICE = "staff_service"        # staff behaviour, customer service, information
    BOOKING = "booking"                    # booking, tickets, app/website, changes
    OTHER = "other"                        # on-topic but none of the above


class Sentiment(StrEnum):
    POSITIVE = "positive"
    NEUTRAL = "neutral"
    NEGATIVE = "negative"


class Urgency(StrEnum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class Confidence(StrEnum):
    """The model's own judgement of how clear-cut its labels are (not a probability)."""
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
