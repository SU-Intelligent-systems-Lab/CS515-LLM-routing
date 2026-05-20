"""Leakage checks for evaluation dataset construction."""

from pathlib import Path

from routellm.models import PairwisePreferenceSample
from routellm.utils.jsonl import read_jsonl
from routellm.utils.text import normalize_text_for_matching


def load_normalized_gold_prompts(d_gold_path: Path) -> set[str]:
    """Load normalized prompts from D_gold for exact-match exclusion."""
    if not d_gold_path.exists():
        raise FileNotFoundError(
            "D_gold is required before building MMLU evaluation data. "
            f"Missing path: {d_gold_path}"
        )
    gold_rows = read_jsonl(d_gold_path, PairwisePreferenceSample)
    return {normalize_text_for_matching(row.prompt) for row in gold_rows}


def is_prompt_leaked(prompt: str, normalized_gold_prompts: set[str]) -> bool:
    """Return True when an evaluation prompt exactly matches a D_gold prompt."""
    return normalize_text_for_matching(prompt) in normalized_gold_prompts
