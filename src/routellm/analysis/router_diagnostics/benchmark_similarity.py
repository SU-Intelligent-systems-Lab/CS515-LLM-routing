"""Benchmark-to-training embedding similarity diagnostics."""

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from routellm.config import Settings
from routellm.dataset.train.specs import TrainingVariant
from routellm.llm.eval_prompts import embedding_cache_path
from routellm.models import EvaluationEmbeddingResult
from routellm.routers.sw_ranking.index import (
    build_sw_ranking_index,
    load_sw_ranking_index,
)
from routellm.utils.jsonl import read_jsonl

LOGGER = logging.getLogger(__name__)


def benchmark_similarity_dataframe(
    settings: Settings,
    dataset_variants: dict[str, list[TrainingVariant]],
) -> pd.DataFrame:
    """Compute max train-embedding cosine similarity for each benchmark/variant."""
    rows: list[dict[str, object]] = []
    for dataset, variants in dataset_variants.items():
        eval_embeddings = _load_normalized_eval_embeddings(settings, dataset)
        for variant in variants:
            checkpoint_dir = build_sw_ranking_index(variant=variant)
            index = load_sw_ranking_index(checkpoint_dir)
            max_similarities = _max_cosine_similarities(
                eval_embeddings,
                index.normalized_embeddings,
            )
            rows.append(_similarity_summary(dataset, variant.value, max_similarities))
            LOGGER.info(
                "computed benchmark similarity dataset=%s variant=%s eval_rows=%s train_rows=%s",
                dataset,
                variant.value,
                len(eval_embeddings),
                len(index.normalized_embeddings),
            )
    return pd.DataFrame(rows)


def _load_normalized_eval_embeddings(settings: Settings, dataset: str) -> np.ndarray:
    """Load normalized benchmark prompt embeddings."""
    rows = read_jsonl(embedding_cache_path(settings, dataset), EvaluationEmbeddingResult)
    matrix = np.asarray([row.embedding for row in rows], dtype=np.float32)
    return _l2_normalize(matrix)


def _max_cosine_similarities(
    eval_embeddings: np.ndarray,
    train_embeddings: np.ndarray,
    chunk_size: int = 32,
) -> np.ndarray:
    """Return each eval embedding's maximum cosine similarity to training rows."""
    max_values: list[np.ndarray] = []
    for start_index in range(0, len(eval_embeddings), chunk_size):
        chunk = eval_embeddings[start_index : start_index + chunk_size]
        similarities = chunk @ train_embeddings.T
        max_values.append(np.max(similarities, axis=1))
    return np.concatenate(max_values)


def _similarity_summary(
    dataset: str,
    training_variant: str,
    values: np.ndarray,
) -> dict[str, object]:
    """Return summary statistics for max-cosine similarities."""
    return {
        "dataset": dataset,
        "training_variant": training_variant,
        "count": int(len(values)),
        "mean": float(np.mean(values)),
        "std": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
        "min": float(np.min(values)),
        "p05": float(np.quantile(values, 0.05)),
        "p10": float(np.quantile(values, 0.10)),
        "p25": float(np.quantile(values, 0.25)),
        "p50": float(np.quantile(values, 0.50)),
        "p75": float(np.quantile(values, 0.75)),
        "p90": float(np.quantile(values, 0.90)),
        "p95": float(np.quantile(values, 0.95)),
        "max": float(np.max(values)),
    }


def _l2_normalize(matrix: np.ndarray) -> np.ndarray:
    """Return row-normalized vectors with zero rows left unchanged."""
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    safe_norms = np.where(norms == 0.0, 1.0, norms)
    return matrix / safe_norms
