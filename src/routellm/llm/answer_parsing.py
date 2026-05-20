"""Answer parsing and grading for cached evaluation generations."""

import re
from decimal import Decimal, InvalidOperation

from routellm.dataset.eval.load_eval_dataset import EvaluationDatasetName

MMLU_ANSWER_PATTERN = re.compile(r"\b([ABCD])\b", re.IGNORECASE)
FINAL_ANSWER_PATTERN = re.compile(r"final answer\s*:\s*([^\n]+)", re.IGNORECASE)
NUMBER_PATTERN = re.compile(r"-?\d[\d,]*(?:\.\d+)?(?:/\d[\d,]*(?:\.\d+)?)?")


def parse_answer(dataset: str, response_text: str) -> str | None:
    """Parse a model response into the answer format expected by a dataset."""
    if dataset == EvaluationDatasetName.MMLU.value:
        return parse_mmlu_answer(response_text)
    if dataset == EvaluationDatasetName.GSM8K.value:
        return parse_gsm8k_answer(response_text)
    raise ValueError(f"Unsupported evaluation dataset: {dataset}")


def parse_mmlu_answer(response_text: str) -> str | None:
    """Extract a single MMLU answer letter from model output."""
    stripped = response_text.strip().upper()
    if stripped in {"A", "B", "C", "D"}:
        return stripped

    parenthesized = stripped.strip("()[]{} ")
    if parenthesized in {"A", "B", "C", "D"}:
        return parenthesized

    match = MMLU_ANSWER_PATTERN.search(response_text)
    if match is None:
        return None
    return match.group(1).upper()


def parse_gsm8k_answer(response_text: str) -> str | None:
    """Extract a final numeric GSM8K answer, preferring the explicit marker."""
    final_match = FINAL_ANSWER_PATTERN.search(response_text)
    if final_match is not None:
        marker_numbers = NUMBER_PATTERN.findall(final_match.group(1))
        if marker_numbers:
            return normalize_numeric_answer(marker_numbers[-1])

    numbers = NUMBER_PATTERN.findall(response_text)
    if not numbers:
        return None
    return normalize_numeric_answer(numbers[-1])


def grade_answer(dataset: str, parsed_answer: str | None, gold_answer: str) -> bool | None:
    """Return correctness for a parsed answer, or None when parsing failed."""
    if parsed_answer is None:
        return None
    if dataset == EvaluationDatasetName.MMLU.value:
        return parsed_answer.upper() == gold_answer.strip().upper()
    if dataset == EvaluationDatasetName.GSM8K.value:
        return normalize_numeric_answer(parsed_answer) == normalize_numeric_answer(gold_answer)
    raise ValueError(f"Unsupported evaluation dataset: {dataset}")


def normalize_numeric_answer(answer_text: str) -> str:
    """Normalize numeric answer strings for exact GSM8K comparison."""
    cleaned = answer_text.strip().replace(",", "")
    cleaned = cleaned.rstrip(".")
    if "/" in cleaned:
        numerator_text, denominator_text = cleaned.split("/", maxsplit=1)
        try:
            denominator = Decimal(denominator_text)
            if denominator == 0:
                return cleaned
            return _format_decimal(Decimal(numerator_text) / denominator)
        except InvalidOperation:
            return cleaned

    try:
        return _format_decimal(Decimal(cleaned))
    except InvalidOperation:
        return cleaned


def _format_decimal(value: Decimal) -> str:
    """Format a Decimal without scientific notation or insignificant zeros."""
    normalized = value.normalize()
    if normalized == normalized.to_integral():
        return str(normalized.quantize(Decimal(1)))
    return format(normalized, "f").rstrip("0").rstrip(".")
