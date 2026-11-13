"""Run a classifier configuration over the labelled messages and collect one row per message.

Shared by scripts/run_llm.py (one configuration) and scripts/evaluate.py (all
configurations), so both use exactly the same code.
"""

from collections.abc import Callable
from dataclasses import dataclass

import pandas as pd

from feedback_analyzer.guardrails import route
from feedback_analyzer.llm_classifier import ClassificationResult, LLMClassifier


@dataclass(frozen=True)
class RunConfig:
    model: str
    variant: str = "few_shot"
    effort: str = "low"
    sample: int = 0  # >0: an independent repeat of the same configuration (consistency test)

    @property
    def label(self) -> str:
        short = self.model.removeprefix("claude-")
        return f"{short} {self.variant} {self.effort}" + (f" #{self.sample}" if self.sample else "")


def to_row(result: ClassificationResult) -> dict:
    a = result.analysis
    routing = route(result)
    return {
        "route": routing.route.value,
        "route_reasons": "; ".join(routing.reasons),
        "confidence": a.confidence.value if a else "",
        "safety_concern": a.safety_concern if a else "",
        "is_relevant": ("yes" if a.is_relevant else "no") if a else "",
        "language_pred": a.language if a else "",
        "topic": (a.topic or "") if a else "",
        "sentiment": (a.sentiment or "") if a else "",
        "urgency": (a.urgency or "") if a else "",
        "summary_en": a.summary_en if a else "",
        "error": result.error or "",
        "attempts": result.attempts,
        "from_cache": result.from_cache,
        # Latency and cost are those of the original API call, also for cached answers,
        # so reports don't depend on whether a run hit the cache.
        "latency_s": result.latency_s,
        "cost_usd": result.cost_usd,
        "input_tokens": result.usage.input_tokens,
        "cache_read_tokens": result.usage.cache_read_tokens,
        "cache_write_tokens": result.usage.cache_write_tokens,
        "output_tokens": result.usage.output_tokens,
    }


def run(config: RunConfig, texts: pd.Series, classifier: LLMClassifier | None = None,
        progress: Callable[[int, str, ClassificationResult], None] | None = None) -> pd.DataFrame:
    """Classify every text (indexed by msg_id); returns one row per message."""
    classifier = classifier or LLMClassifier(model=config.model, variant=config.variant, effort=config.effort)
    rows = {}
    for i, (msg_id, text) in enumerate(texts.items(), 1):
        result = classifier.classify(text, sample=config.sample)
        rows[msg_id] = to_row(result)
        if progress:
            progress(i, msg_id, result)
    return pd.DataFrame.from_dict(rows, orient="index")
