"""Validate cached evaluation generations and embeddings after inference."""

import argparse
import logging
import time
from dataclasses import dataclass
from pathlib import Path

from routellm.config import Settings, get_settings
from routellm.dataset.eval.load_eval_dataset import EvaluationDatasetName, load_eval_dataset
from routellm.dataset.train.common import configure_logging
from routellm.llm.eval_prompts import embedding_cache_path, generation_cache_path
from routellm.models import EvaluationEmbeddingResult, EvaluationSample, LLMInferenceResult
from routellm.utils.jsonl import read_jsonl

LOGGER = logging.getLogger(__name__)


@dataclass
class ValidationTotals:
    """Mutable validation summary counters."""

    errors: int = 0
    warnings: int = 0
    generation_rows: int = 0
    embedding_rows: int = 0
    estimated_cost_usd: float = 0.0
    has_cost_estimates: bool = False


def validate_inference_cache(
    datasets: list[EvaluationDatasetName],
    model_names: list[str],
    limit: int | None,
) -> ValidationTotals:
    """Validate that expected cache rows exist and conform to project contracts."""
    settings = get_settings()
    start_time = time.monotonic()
    totals = ValidationTotals()

    for dataset in datasets:
        samples = load_eval_dataset(dataset)
        selected_samples = samples[: _limit_for_dataset(settings, dataset, limit)]
        expected_by_id = {sample.id: sample for sample in selected_samples}
        LOGGER.info(
            "validating dataset=%s selected_rows=%s",
            dataset.value,
            len(selected_samples),
        )

        _validate_embeddings(settings, dataset.value, expected_by_id, totals)
        for model_name in model_names:
            _validate_generations(settings, dataset.value, model_name, expected_by_id, totals)

    elapsed_seconds = time.monotonic() - start_time
    if totals.has_cost_estimates:
        LOGGER.info(
            "estimated cached generation cost total_usd=%.6f",
            totals.estimated_cost_usd,
        )
    LOGGER.info(
        "validation finished errors=%s warnings=%s generation_rows=%s embedding_rows=%s "
        "elapsed_seconds=%.2f",
        totals.errors,
        totals.warnings,
        totals.generation_rows,
        totals.embedding_rows,
        elapsed_seconds,
    )
    return totals


def _validate_generations(
    settings: Settings,
    dataset: str,
    model_name: str,
    expected_by_id: dict[str, EvaluationSample],
    totals: ValidationTotals,
) -> None:
    """Validate one generation cache file."""
    path = generation_cache_path(settings, dataset, model_name)
    if not path.exists():
        _error(totals, "missing generation cache path=%s", path)
        return

    rows = read_jsonl(path, LLMInferenceResult)
    totals.generation_rows += len(rows)
    rows_by_id: dict[str, LLMInferenceResult] = {}
    duplicate_ids: set[str] = set()
    for row in rows:
        if row.sample_id in rows_by_id:
            duplicate_ids.add(row.sample_id)
        rows_by_id[row.sample_id] = row
        if row.estimated_cost_usd is not None:
            totals.has_cost_estimates = True
            totals.estimated_cost_usd += row.estimated_cost_usd

    if duplicate_ids:
        _error(
            totals,
            "duplicate generation rows dataset=%s model=%s duplicates=%s",
            dataset,
            model_name,
            len(duplicate_ids),
        )

    missing_ids = sorted(set(expected_by_id).difference(rows_by_id))
    if missing_ids:
        _error(
            totals,
            "missing generation rows dataset=%s model=%s missing=%s first_missing=%s",
            dataset,
            model_name,
            len(missing_ids),
            missing_ids[0],
        )

    for sample_id, sample in expected_by_id.items():
        row = rows_by_id.get(sample_id)
        if row is None:
            continue
        _validate_generation_row(row, sample, model_name, totals)


def _validate_generation_row(
    row: LLMInferenceResult,
    sample: EvaluationSample,
    model_name: str,
    totals: ValidationTotals,
) -> None:
    """Validate semantic expectations for one cached generation row."""
    if row.dataset != sample.dataset:
        _error(totals, "generation dataset mismatch sample_id=%s", sample.id)
    if row.model_name != model_name:
        _error(totals, "generation model mismatch sample_id=%s expected=%s", sample.id, model_name)
    if row.prompt != sample.prompt:
        _error(totals, "generation prompt mismatch sample_id=%s model=%s", sample.id, model_name)
    if row.gold_answer != sample.gold_answer:
        _error(totals, "generation gold answer mismatch sample_id=%s model=%s", sample.id, model_name)
    if not row.raw_response.strip():
        _error(totals, "empty raw response sample_id=%s model=%s", sample.id, model_name)
    if row.parsed_answer is None:
        _warning(totals, "unparsed answer sample_id=%s model=%s", sample.id, model_name)
    if row.is_correct is None:
        _warning(totals, "missing correctness sample_id=%s model=%s", sample.id, model_name)
    if row.input_tokens is not None and row.input_tokens <= 0:
        _warning(totals, "non-positive input tokens sample_id=%s model=%s", sample.id, model_name)
    if row.output_tokens is not None and row.output_tokens <= 0:
        _warning(totals, "non-positive output tokens sample_id=%s model=%s", sample.id, model_name)


def _validate_embeddings(
    settings: Settings,
    dataset: str,
    expected_by_id: dict[str, EvaluationSample],
    totals: ValidationTotals,
) -> None:
    """Validate one embedding cache file."""
    path = embedding_cache_path(settings, dataset)
    if not path.exists():
        _error(totals, "missing embedding cache path=%s", path)
        return

    rows = read_jsonl(path, EvaluationEmbeddingResult)
    totals.embedding_rows += len(rows)
    rows_by_id: dict[str, EvaluationEmbeddingResult] = {}
    duplicate_ids: set[str] = set()
    for row in rows:
        if row.sample_id in rows_by_id:
            duplicate_ids.add(row.sample_id)
        rows_by_id[row.sample_id] = row

    if duplicate_ids:
        _error(
            totals,
            "duplicate embedding rows dataset=%s duplicates=%s",
            dataset,
            len(duplicate_ids),
        )

    missing_ids = sorted(set(expected_by_id).difference(rows_by_id))
    if missing_ids:
        _error(
            totals,
            "missing embedding rows dataset=%s missing=%s first_missing=%s",
            dataset,
            len(missing_ids),
            missing_ids[0],
        )

    for sample_id, sample in expected_by_id.items():
        row = rows_by_id.get(sample_id)
        if row is None:
            continue
        if row.dataset != sample.dataset:
            _error(totals, "embedding dataset mismatch sample_id=%s", sample_id)
        if row.embedding_model != settings.embedding_model_name:
            _error(totals, "embedding model mismatch sample_id=%s", sample_id)
        if not row.embedding:
            _error(totals, "empty embedding sample_id=%s", sample_id)


def _limit_for_dataset(
    settings: Settings,
    dataset: EvaluationDatasetName,
    explicit_limit: int | None,
) -> int:
    """Resolve the effective validation sample limit for a dataset."""
    if explicit_limit is not None:
        return explicit_limit
    if dataset == EvaluationDatasetName.MMLU:
        return settings.eval_sample_limit_mmlu
    if dataset == EvaluationDatasetName.GSM8K:
        return settings.eval_sample_limit_gsm8k
    raise ValueError(f"Unsupported dataset: {dataset}")


def _parse_dataset_args(values: list[str]) -> list[EvaluationDatasetName]:
    """Convert CLI dataset values into enum values."""
    if "all" in values:
        return [EvaluationDatasetName.MMLU, EvaluationDatasetName.GSM8K]
    return [EvaluationDatasetName(value) for value in values]


def _error(totals: ValidationTotals, message: str, *args: object) -> None:
    """Log a validation error and increment the error counter."""
    totals.errors += 1
    LOGGER.error(message, *args)


def _warning(totals: ValidationTotals, message: str, *args: object) -> None:
    """Log a validation warning and increment the warning counter."""
    totals.warnings += 1
    LOGGER.warning(message, *args)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for inference cache validation."""
    settings = get_settings()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=["all", EvaluationDatasetName.MMLU.value, EvaluationDatasetName.GSM8K.value],
        default=["all"],
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=list(settings.model_names),
        help="Logical model names to validate. Defaults to MODEL_NAMES.",
    )
    parser.add_argument("--limit", type=int, default=None, help="Optional per-dataset limit.")
    return parser.parse_args()


def main() -> None:
    """Run cache validation and exit nonzero on validation errors."""
    configure_logging()
    args = parse_args()
    totals = validate_inference_cache(
        datasets=_parse_dataset_args(args.datasets),
        model_names=list(args.models),
        limit=args.limit,
    )
    if totals.errors > 0:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
