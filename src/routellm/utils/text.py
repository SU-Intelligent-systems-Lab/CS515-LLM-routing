"""Text helpers shared by dataset builders."""

import json
import re
from collections.abc import Sequence


def normalize_text_for_matching(text: str) -> str:
    """Normalize text for deterministic exact-match leakage checks."""
    return re.sub(r"\s+", " ", text.strip().lower())


def coerce_prompt_text(value: object) -> str:
    """Convert raw prompt values into the single prompt string used downstream."""
    if isinstance(value, str):
        return value
    if isinstance(value, Sequence) and not isinstance(value, bytes):
        return "\n\n".join(str(part) for part in value)
    return str(value)


def extract_first_turn_text(value: object) -> str:
    """Extract the first user turn from RouteLLM/LMSYS prompt fields.

    The released battle datasets store prompts as JSON-encoded lists. RouteLLM's
    similarity-weighted ranking code trains on the first turn and filters very
    short prompts before aligning with the released embeddings.
    """
    prompt_value = value
    if isinstance(value, str):
        try:
            parsed_value = json.loads(value)
            prompt_value = parsed_value
        except json.JSONDecodeError:
            return value.strip()
    if isinstance(prompt_value, Sequence) and not isinstance(prompt_value, bytes):
        if len(prompt_value) == 0:
            return ""
        return str(prompt_value[0]).strip()
    return str(prompt_value).strip()
