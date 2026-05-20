"""Reusable loaders for normalized RouteLLM training variants."""

from pathlib import Path

from routellm.config import get_settings
from routellm.dataset.train.specs import TrainingVariant, variant_train_path
from routellm.models import PairwisePreferenceSample
from routellm.utils.jsonl import read_jsonl


def load_train_dataset(
    variant: TrainingVariant,
    path: Path | None = None,
) -> list[PairwisePreferenceSample]:
    """Load a paper-aligned training variant as PairwisePreferenceSample rows."""
    settings = get_settings()
    dataset_path = path or variant_train_path(settings.processed_data_dir, variant)
    if not dataset_path.exists():
        raise FileNotFoundError(f"Training variant does not exist: {dataset_path}")
    return read_jsonl(dataset_path, PairwisePreferenceSample)
