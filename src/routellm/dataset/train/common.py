"""Shared helpers for normalizing RouteLLM battle datasets."""

import logging
from pathlib import Path

import pandas as pd

from routellm.models import PairwisePreferenceSample
from routellm.utils.text import extract_first_turn_text

LOGGER = logging.getLogger(__name__)
MIN_ROUTE_PROMPT_LENGTH = 16


def configure_logging() -> None:
    """Configure script logging with a compact, readable format."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")


def load_parquet(path: Path) -> pd.DataFrame:
    """Load a parquet artifact with an explicit missing-file error."""
    if not path.exists():
        raise FileNotFoundError(f"Expected parquet artifact does not exist: {path}")
    LOGGER.info("loading parquet path=%s", path)
    return pd.read_parquet(path)


def coerce_bool(value: object) -> bool:
    """Convert raw winner flag values into booleans."""
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value == 1
    if isinstance(value, float):
        return int(value) == 1
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes"}
    return bool(value)


def coerce_embedding(value: object) -> list[float]:
    """Convert a raw embedding cell into a concrete list of floats."""
    if isinstance(value, list):
        return [float(item) for item in value]
    if isinstance(value, tuple):
        return [float(item) for item in value]
    if hasattr(value, "tolist"):
        listed = value.tolist()
        if isinstance(listed, list):
            return [float(item) for item in listed]
    raise ValueError("Embedding value cannot be converted into list[float]")


def build_pairwise_samples(
    battles: pd.DataFrame,
    embeddings: pd.DataFrame,
    source: str,
) -> list[PairwisePreferenceSample]:
    """Normalize battle and embedding rows into PairwisePreferenceSample objects."""
    required_columns = {
        "id",
        "model_a",
        "model_b",
        "prompt",
        "winner_model_a",
        "winner_model_b",
        "winner_tie",
    }
    missing_columns = required_columns.difference(set(battles.columns))
    if missing_columns:
        missing_text = ", ".join(sorted(missing_columns))
        raise ValueError(f"Missing required battle columns: {missing_text}")
    if "embeddings" not in embeddings.columns:
        raise ValueError("Missing required embeddings column: embeddings")

    prepared_battles = battles.copy()
    prepared_battles["prompt"] = prepared_battles["prompt"].apply(extract_first_turn_text)
    before_filter_count = len(prepared_battles)
    prepared_battles = prepared_battles[
        prepared_battles["prompt"].apply(len) >= MIN_ROUTE_PROMPT_LENGTH
    ].reset_index(drop=True)
    dropped_count = before_filter_count - len(prepared_battles)
    if dropped_count > 0:
        LOGGER.info(
            "dropped short prompts before embedding alignment source=%s dropped=%s",
            source,
            dropped_count,
        )

    if len(prepared_battles) != len(embeddings):
        raise ValueError(
            f"Battle rows and embedding rows must align by row count: "
            f"{len(prepared_battles)} != {len(embeddings)}"
        )

    samples: list[PairwisePreferenceSample] = []
    for position, row in prepared_battles.iterrows():
        embedding_value = embeddings.iloc[position]["embeddings"]
        raw_id = row["id"]
        samples.append(
            PairwisePreferenceSample(
                id=f"{source}:{raw_id}",
                source=source,
                prompt=str(row["prompt"]),
                model_a=str(row["model_a"]),
                model_b=str(row["model_b"]),
                winner_model_a=coerce_bool(row["winner_model_a"]),
                winner_model_b=coerce_bool(row["winner_model_b"]),
                winner_tie=coerce_bool(row["winner_tie"]),
                prompt_embedding=coerce_embedding(embedding_value),
            )
        )
    return samples
