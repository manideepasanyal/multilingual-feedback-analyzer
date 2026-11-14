"""Classify one message with Claude: structured output, validation, retries, cache.

For each message:
    1. look for a cached answer (same model, prompt, effort and text): free
    2. call the API with the cached system prompt and the JSON schema
    3. stop on a refusal; treat a cut-off answer as invalid
    4. validate the JSON with Pydantic (FeedbackAnalysis)
    5. if invalid, show the model the error and ask again (up to max_attempts)
    6. record tokens, cost and latency of every call

The SDK itself already retries rate limits (429), server errors and network
problems; the retries here are only for answers that fail validation.
"""

import hashlib
import json
import logging
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import anthropic
from pydantic import ValidationError

from feedback_analyzer.config import get_anthropic_api_key
from feedback_analyzer.prompt import build_system_prompt, build_user_message, prompt_id
from feedback_analyzer.schema import FeedbackAnalysis, api_output_format

log = logging.getLogger("feedback_analyzer.llm")
DEFAULT_MODEL = "claude-haiku-5-5"
CACHE_DIR = Path(__file__).resolve().parent.parent / "data" / "cache" / "llm"

# USD per million tokens: (input, 5-minute cache write, cache read, output).
# Source: platform.claude.com/docs/en/about-claude/pricing, checked 2026-11-12.
PRICES = {
    "claude-haiku-5-5": (0.10, 0.125, 0.01, 0.50),
    "claude-sonnet-5-5": (2.00, 2.50, 0.10, 10.00),
    "claude-opus-5-5": (4.00, 5.00, 0.20, 20.00),
}


@dataclass
class Usage:
    input_tokens: int = 0
    cache_write_tokens: int = 0
    cache_read_tokens: int = 0
    output_tokens: int = 0

    def add(self, usage) -> None:
        self.input_tokens += usage.input_tokens
        self.cache_write_tokens += usage.cache_creation_input_tokens or 0
        self.cache_read_tokens += usage.cache_read_input_tokens or 0
        self.output_tokens += usage.output_tokens

    def cost_usd(self, model: str) -> float:
        p_in, p_write, p_read, p_out = PRICES[model]
        return (self.input_tokens * p_in + self.cache_write_tokens * p_write
                + self.cache_read_tokens * p_read + self.output_tokens * p_out) / 1_000_000


@dataclass
class ClassificationResult:
    analysis: FeedbackAnalysis | None
    model: str
    prompt_id: str
    attempts: int = 0
    latency_s: float = 0.0
    usage: Usage = field(default_factory=Usage)
    cost_usd: float = 0.0
    error: str | None = None      # "refusal", "invalid_after_retries", "api_error: ..."
    from_cache: bool = False

    @property
    def ok(self) -> bool:
        return self.analysis is not None

    def to_json(self) -> str:
        data = asdict(self)
        data["analysis"] = self.analysis.model_dump(mode="json") if self.analysis else None
        return json.dumps(data, ensure_ascii=False)

    @classmethod
    def from_json(cls, text: str) -> "ClassificationResult":
        data = json.loads(text)
        analysis = FeedbackAnalysis.model_validate(data.pop("analysis")) if data["analysis"] else None
        return cls(analysis=analysis, usage=Usage(**data.pop("usage")), **data)


class LLMClassifier:
    def __init__(self, client: anthropic.Anthropic | None = None, model: str = DEFAULT_MODEL,
                 variant: str = "few_shot", effort: str = "low", max_attempts: int = 3,
                 cache_dir: Path | None = CACHE_DIR):
        if model not in PRICES:
            raise ValueError(f"no price known for {model!r}; add it to PRICES")
        self.client = client or anthropic.Anthropic(api_key=get_anthropic_api_key(), max_retries=4)
        self.model, self.effort, self.max_attempts = model, effort, max_attempts
        self.system_prompt = build_system_prompt(variant)
        self.prompt_id = prompt_id(variant)
        self.cache_dir = cache_dir

    def _cache_path(self, text: str, sample: int) -> Path | None:
        if self.cache_dir is None:
            return None
        key = f"{self.model}|{self.prompt_id}|{self.effort}|{text}"
        if sample:  # sample 0 keeps the original key, so existing cache entries stay valid
            key += f"|sample={sample}"
        return self.cache_dir / f"{hashlib.sha256(key.encode()).hexdigest()}.json"

    def classify(self, text: str, sample: int = 0) -> ClassificationResult:
        """Classify one message. `sample` > 0 forces an independent call for the same
        text (cached separately), which the consistency test needs."""
        path = self._cache_path(text, sample)
        if path and path.exists():
            cached = ClassificationResult.from_json(path.read_text(encoding="utf-8"))
            cached.from_cache = True
            return cached

        result = self._call_with_retries(text)
        if path and result.ok:  # failures are retried on the next run, not remembered
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(result.to_json(), encoding="utf-8")
        return result

    def _call_with_retries(self, text: str) -> ClassificationResult:
        result = ClassificationResult(analysis=None, model=self.model, prompt_id=self.prompt_id)
        messages = [{"role": "user", "content": build_user_message(text)}]
        start = time.perf_counter()

        for attempt in range(1, self.max_attempts + 1):
            result.attempts = attempt
            try:
                response = self.client.messages.create(
                    model=self.model,
                    max_tokens=2048,  # thinking tokens count toward this limit
                    system=[{"type": "text", "text": self.system_prompt,
                             "cache_control": {"type": "ephemeral"}}],
                    messages=messages,
                    output_config={"format": api_output_format(), "effort": self.effort},
                )
            except anthropic.APIError as e:  # already retried by the SDK where sensible
                result.error = f"api_error: {type(e).__name__}"
                log.error("llm_api_error", extra={"fields": {
                    **self._log_fields(), "attempt": attempt, "error_type": type(e).__name__,
                    "status_code": getattr(e, "status_code", None)}})
                break
            result.usage.add(response.usage)

            if response.stop_reason == "refusal":
                result.error = "refusal"
                log.warning("llm_refusal", extra={"fields": {
                    **self._log_fields(), "attempt": attempt,
                    "category": getattr(getattr(response, "stop_details", None), "category", None)}})
                break

            answer = next((b.text for b in response.content if b.type == "text"), "")
            try:
                result.analysis = FeedbackAnalysis.model_validate_json(answer)
                result.error = None
                break
            except ValidationError as e:
                result.error = "invalid_after_retries"
                problems = "; ".join(f"{'.'.join(map(str, err['loc'])) or 'answer'}: {err['msg']}"
                                     for err in e.errors())
                # Field names and rule messages only: never the answer or the customer text.
                log.warning("llm_validation_failed", extra={"fields": {
                    **self._log_fields(), "attempt": attempt, "problems": problems,
                    "will_retry": attempt < self.max_attempts}})
                messages += [
                    {"role": "assistant", "content": response.content},
                    {"role": "user", "content": f"That answer was invalid ({problems}). "
                                                "Return a corrected answer for the same message."},
                ]

        result.latency_s = time.perf_counter() - start
        result.cost_usd = result.usage.cost_usd(self.model)
        return result

    def _log_fields(self) -> dict:
        return {"model": self.model, "prompt_id": self.prompt_id, "effort": self.effort}
