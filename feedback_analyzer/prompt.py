"""Assemble the prompt from the versioned files in prompts/.

Context engineering = choosing what the model sees and in what form:
    1. instructions: role, task, label definitions and decision rules
       (the same rules as docs/labelling_guide.md)
    2. examples (few-shot variant only): invented messages with correct answers
    3. the message itself, wrapped in <message> tags and treated as data

The system prompt is identical for every message, so it is sent with a cache
marker: after the first call it is read from the prompt cache at a fraction
of the price. Only the short user message changes.
"""

import hashlib
import json
from pathlib import Path

PROMPTS = Path(__file__).resolve().parent.parent / "prompts"
PROMPT_VERSION = "v2"  # v2: adds safety_concern and confidence
VARIANTS = ("zero_shot", "few_shot")


def load_examples() -> list[dict]:
    return json.loads((PROMPTS / "classifier_examples.json").read_text(encoding="utf-8"))


def build_system_prompt(variant: str = "few_shot") -> str:
    if variant not in VARIANTS:
        raise ValueError(f"unknown prompt variant {variant!r}; use one of {VARIANTS}")
    prompt = (PROMPTS / "classifier_instructions.md").read_text(encoding="utf-8")
    if variant == "few_shot":
        rendered = "\n\n".join(
            f"<example>\n<message>\n{ex['text']}\n</message>\n"
            f"<answer>\n{json.dumps(ex['answer'], ensure_ascii=False)}\n</answer>\n</example>"
            for ex in load_examples()
        )
        prompt += f"\n## Examples\n\n{rendered}\n"
    return prompt


def build_user_message(text: str) -> str:
    # A message can't close the tag early and smuggle in text outside it.
    safe = text.replace("</message>", "</ message>")
    return f"<message>\n{safe}\n</message>"


def prompt_id(variant: str) -> str:
    """Version name plus a short hash of the exact text, stored with every result.

    The hash changes whenever the prompt files change, so cached answers from an
    older prompt are never mixed up with new ones.
    """
    digest = hashlib.sha256(build_system_prompt(variant).encode()).hexdigest()[:8]
    return f"{PROMPT_VERSION}-{variant}-{digest}"
