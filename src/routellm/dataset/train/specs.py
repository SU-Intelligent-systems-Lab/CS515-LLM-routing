"""Dataset source names and artifact paths for training data."""

from enum import StrEnum
from pathlib import Path

from pydantic import BaseModel, ConfigDict


class TrainingSource(StrEnum):
    """Raw RouteLLM training sources used in the reproduction."""

    ARENA = "d_arena"
    JUDGE = "d_judge"
    GOLD = "d_gold"


class TrainingVariant(StrEnum):
    """Paper-aligned training dataset variants."""

    ARENA = "arena"
    ARENA_JUDGE = "arena_judge"
    ARENA_GOLD = "arena_gold"


class RawTrainingSourceSpec(BaseModel):
    """Hugging Face source and local filenames for one training dataset."""

    model_config = ConfigDict(frozen=True)

    source: TrainingSource
    dataset_name: str
    raw_filename: str
    embeddings_dataset_name: str
    embeddings_raw_filename: str
    processed_filename: str


TRAINING_SOURCE_SPECS: tuple[RawTrainingSourceSpec, ...] = (
    RawTrainingSourceSpec(
        source=TrainingSource.ARENA,
        dataset_name="lmarena-ai/arena-human-preference-55k",
        raw_filename="d_arena.parquet",
        embeddings_dataset_name="routellm/arena_battles_embeddings",
        embeddings_raw_filename="d_arena_embeddings.parquet",
        processed_filename="d_arena.jsonl",
    ),
    RawTrainingSourceSpec(
        source=TrainingSource.JUDGE,
        dataset_name="routellm/gpt4_judge_battles",
        raw_filename="d_judge.parquet",
        embeddings_dataset_name="routellm/gpt4_judge_battles_embeddings",
        embeddings_raw_filename="d_judge_embeddings.parquet",
        processed_filename="d_judge.jsonl",
    ),
    RawTrainingSourceSpec(
        source=TrainingSource.GOLD,
        dataset_name="routellm/mmlu_battles",
        raw_filename="d_gold.parquet",
        embeddings_dataset_name="routellm/mmlu_battles_embeddings",
        embeddings_raw_filename="d_gold_embeddings.parquet",
        processed_filename="d_gold.jsonl",
    ),
)


def get_training_source_spec(source: TrainingSource) -> RawTrainingSourceSpec:
    """Return the source specification for a training source."""
    for spec in TRAINING_SOURCE_SPECS:
        if spec.source == source:
            return spec
    raise ValueError(f"Unsupported training source: {source}")


def raw_train_path(raw_data_dir: Path, filename: str) -> Path:
    """Return the raw training artifact path for a filename."""
    return raw_data_dir / "train" / filename


def processed_train_path(processed_data_dir: Path, filename: str) -> Path:
    """Return the processed training artifact path for a filename."""
    return processed_data_dir / "train" / filename


def variant_train_path(processed_data_dir: Path, variant: TrainingVariant) -> Path:
    """Return the JSONL path for a paper-aligned training variant."""
    return processed_data_dir / "train" / "variants" / f"{variant.value}.jsonl"
