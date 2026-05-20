"""Reusable loaders for standardized evaluation datasets."""

from enum import StrEnum
from pathlib import Path

from routellm.config import get_settings
from routellm.models import EvaluationSample
from routellm.utils.jsonl import read_jsonl


class EvaluationDatasetName(StrEnum):
    """Evaluation datasets used by the project."""

    MMLU = "mmlu"
    GSM8K = "gsm8k"


def eval_dataset_path(dataset: EvaluationDatasetName, processed_data_dir: Path) -> Path:
    """Return the standardized evaluation dataset path."""
    return processed_data_dir / "eval" / f"{dataset.value}_eval.jsonl"


def load_eval_dataset(
    dataset: EvaluationDatasetName,
    path: Path | None = None,
) -> list[EvaluationSample]:
    """Load a standardized evaluation dataset."""
    settings = get_settings()
    dataset_path = path or eval_dataset_path(dataset, settings.processed_data_dir)
    if not dataset_path.exists():
        raise FileNotFoundError(f"Evaluation dataset does not exist: {dataset_path}")
    return read_jsonl(dataset_path, EvaluationSample)
