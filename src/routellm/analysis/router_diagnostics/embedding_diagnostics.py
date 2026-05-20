"""Embedding and similarity-weight diagnostics for SW-ranking.

These diagnostics verify the data path that drives official RouteLLM
SW-ranking before interpreting weak router curves. The module intentionally
lives under analysis rather than routers: it inspects embedding sources,
nearest-neighbor retrieval, and official similarity weights without changing
router prediction behavior.
"""

import argparse
import hashlib
import logging
import math
import shutil
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from routellm.config import Settings, get_settings
from routellm.dataset.eval.load_eval_dataset import (
    EvaluationDatasetName,
    load_eval_dataset,
)
from routellm.dataset.train.common import configure_logging
from routellm.dataset.train.load_train_dataset import load_train_dataset
from routellm.dataset.train.specs import TrainingVariant
from routellm.llm.eval_prompts import embedding_cache_path
from routellm.models import EvaluationEmbeddingResult, EvaluationSample
from routellm.plotting_config import (
    apply_plot_theme,
    dataset_label,
    finalize_axes,
    save_figure,
)
from routellm.routers.sw_ranking.index import (
    DEFAULT_SW_WEIGHT_BASE,
    build_sw_ranking_index,
)
from routellm.routers.tiers import normalize_model_name
from routellm.utils.jsonl import read_jsonl

LOGGER = logging.getLogger(__name__)
DEFAULT_NEIGHBOR_SAMPLE_COUNT = 5
DEFAULT_EXAMPLE_SAMPLE_COUNT = 2
DEFAULT_NEIGHBOR_TOP_K = 10
NORM_PLOT_SAMPLE_SIZE = 10_000
SIMILARITY_CHUNK_SIZE = 16
RANDOM_SEED = 42


@dataclass(frozen=True)
class EmbeddingDiagnosticsResult:
    """Dataframes produced by embedding and SW-weight diagnostics."""

    embedding_summary: pd.DataFrame
    similarity_weight_summary: pd.DataFrame
    nearest_neighbors: pd.DataFrame


@dataclass(frozen=True)
class DiagnosticOutputPaths:
    """Timestamped and latest output directories for direct CLI runs."""

    run_dir: Path
    latest_dir: Path


@dataclass(frozen=True)
class LoadedEvalEmbeddings:
    """Evaluation samples aligned to their embedding matrix rows."""

    dataset: str
    samples: list[EvaluationSample]
    embeddings: np.ndarray


@dataclass(frozen=True)
class LoadedTrainRows:
    """Training rows retained by the same rules as the SW-ranking index."""

    variant: TrainingVariant
    prompts: list[str]
    row_ids: list[str]
    model_a: list[str]
    model_b: list[str]
    winner_model_a: list[bool]
    winner_model_b: list[bool]
    winner_tie: list[bool]
    embeddings: np.ndarray
    normalized_embeddings: np.ndarray


def run_embedding_diagnostics(
    output_dir: Path,
    settings: Settings,
    dataset_variants: dict[str, list[TrainingVariant]],
    neighbor_sample_count: int = DEFAULT_NEIGHBOR_SAMPLE_COUNT,
    neighbor_top_k: int = DEFAULT_NEIGHBOR_TOP_K,
    example_sample_count: int = DEFAULT_EXAMPLE_SAMPLE_COUNT,
) -> EmbeddingDiagnosticsResult:
    """Write embedding summaries, SW-weight diagnostics, nearest neighbors, and plots."""
    start_time = time.monotonic()
    output_dir.mkdir(parents=True, exist_ok=True)
    plot_dir = output_dir / "plots"
    variants = _unique_variants(dataset_variants)
    datasets = sorted(dataset_variants)

    LOGGER.info(
        "starting embedding diagnostics datasets=%s variants=%s output_dir=%s",
        datasets,
        [variant.value for variant in variants],
        output_dir,
    )
    eval_sources = {
        dataset: _load_eval_embeddings(settings, dataset)
        for dataset in datasets
    }
    train_sources = {
        variant: _load_train_rows_for_variant(variant)
        for variant in variants
    }

    embedding_summary, norm_plot_rows = _embedding_summary(
        eval_sources=eval_sources,
        train_sources=train_sources,
    )
    similarity_weight_summary = _similarity_weight_summary(
        eval_sources=eval_sources,
        train_sources=train_sources,
        dataset_variants=dataset_variants,
    )
    nearest_neighbors = _nearest_neighbors(
        eval_sources=eval_sources,
        train_sources=train_sources,
        dataset_variants=dataset_variants,
        sample_count=neighbor_sample_count,
        top_k=neighbor_top_k,
    )

    embedding_summary.to_csv(output_dir / "embedding_summary.csv", index=False)
    similarity_weight_summary.to_csv(output_dir / "similarity_weight_summary.csv", index=False)
    nearest_neighbors.to_csv(output_dir / "nearest_neighbors.csv", index=False)
    _write_neighbor_examples(
        output_dir / "nearest_neighbor_examples.md",
        nearest_neighbors=nearest_neighbors,
        example_sample_count=example_sample_count,
    )
    _write_plots(
        plot_dir=plot_dir,
        norm_plot_rows=norm_plot_rows,
        similarity_weight_summary=similarity_weight_summary,
    )
    LOGGER.info(
        "finished embedding diagnostics elapsed_seconds=%.2f",
        time.monotonic() - start_time,
    )
    return EmbeddingDiagnosticsResult(
        embedding_summary=embedding_summary,
        similarity_weight_summary=similarity_weight_summary,
        nearest_neighbors=nearest_neighbors,
    )


def _load_eval_embeddings(settings: Settings, dataset: str) -> LoadedEvalEmbeddings:
    """Load evaluation samples and embeddings, preserving sample order."""
    samples = load_eval_dataset(EvaluationDatasetName(dataset))
    rows = read_jsonl(embedding_cache_path(settings, dataset), EvaluationEmbeddingResult)
    embeddings_by_id = {
        row.sample_id: row.embedding
        for row in rows
        if row.dataset == dataset and row.embedding_model == settings.embedding_model_name
    }
    retained_samples = [sample for sample in samples if sample.id in embeddings_by_id]
    embeddings = np.asarray(
        [embeddings_by_id[sample.id] for sample in retained_samples],
        dtype=np.float32,
    )
    return LoadedEvalEmbeddings(
        dataset=dataset,
        samples=retained_samples,
        embeddings=embeddings,
    )


def _load_train_rows_for_variant(variant: TrainingVariant) -> LoadedTrainRows:
    """Load full pairwise rows retained by official SW-ranking for one variant."""
    raw_rows = load_train_dataset(variant)
    prompts: list[str] = []
    row_ids: list[str] = []
    model_a: list[str] = []
    model_b: list[str] = []
    winner_model_a: list[bool] = []
    winner_model_b: list[bool] = []
    winner_tie: list[bool] = []
    embeddings: list[list[float]] = []
    for row in raw_rows:
        if row.prompt_embedding is None:
            continue
        if sum(int(outcome) for outcome in (row.winner_model_a, row.winner_model_b, row.winner_tie)) != 1:
            continue
        prompts.append(row.prompt)
        row_ids.append(row.id)
        model_a.append(normalize_model_name(row.model_a))
        model_b.append(normalize_model_name(row.model_b))
        winner_model_a.append(bool(row.winner_model_a))
        winner_model_b.append(bool(row.winner_model_b))
        winner_tie.append(bool(row.winner_tie))
        embeddings.append(row.prompt_embedding)

    embedding_matrix = np.asarray(embeddings, dtype=np.float32)
    return LoadedTrainRows(
        variant=variant,
        prompts=prompts,
        row_ids=row_ids,
        model_a=model_a,
        model_b=model_b,
        winner_model_a=winner_model_a,
        winner_model_b=winner_model_b,
        winner_tie=winner_tie,
        embeddings=embedding_matrix,
        normalized_embeddings=_l2_normalize(embedding_matrix),
    )


def _embedding_summary(
    eval_sources: dict[str, LoadedEvalEmbeddings],
    train_sources: dict[TrainingVariant, LoadedTrainRows],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return source-level embedding health summary and sampled norm rows for plots."""
    summary_rows: list[dict[str, object]] = []
    norm_rows: list[dict[str, object]] = []
    for dataset, source in eval_sources.items():
        source_name = "eval_embedding_cache"
        summary_rows.append(
            _embedding_summary_row(
                source_name=source_name,
                dataset_or_variant=dataset,
                matrix=source.embeddings,
            )
        )
        norm_rows.extend(
            _sample_norm_plot_rows(source_name, dataset, source.embeddings)
        )
    for variant, source in train_sources.items():
        source_name = "train_variant"
        summary_rows.append(
            _embedding_summary_row(
                source_name=source_name,
                dataset_or_variant=variant.value,
                matrix=source.embeddings,
            )
        )
        norm_rows.extend(
            _sample_norm_plot_rows(source_name, variant.value, source.embeddings)
        )
    return pd.DataFrame(summary_rows), pd.DataFrame(norm_rows)


def _embedding_summary_row(
    source_name: str,
    dataset_or_variant: str,
    matrix: np.ndarray,
) -> dict[str, object]:
    """Compute required embedding health metrics for one source matrix."""
    if matrix.size == 0:
        return {
            "source_name": source_name,
            "dataset_or_variant": dataset_or_variant,
            "count": 0,
            "embedding_dim": 0,
            "norm_mean": math.nan,
            "norm_std": math.nan,
            "norm_min": math.nan,
            "norm_max": math.nan,
            "zero_vector_count": 0,
            "nan_count": 0,
            "duplicate_embedding_count": 0,
        }
    norms = np.linalg.norm(np.nan_to_num(matrix, nan=0.0), axis=1)
    return {
        "source_name": source_name,
        "dataset_or_variant": dataset_or_variant,
        "count": int(matrix.shape[0]),
        "embedding_dim": int(matrix.shape[1]) if matrix.ndim == 2 else 0,
        "norm_mean": float(np.mean(norms)),
        "norm_std": float(np.std(norms, ddof=1)) if len(norms) > 1 else 0.0,
        "norm_min": float(np.min(norms)),
        "norm_max": float(np.max(norms)),
        "zero_vector_count": int(np.sum(norms == 0.0)),
        "nan_count": int(np.isnan(matrix).sum()),
        "duplicate_embedding_count": _duplicate_embedding_count(matrix),
    }


def _duplicate_embedding_count(matrix: np.ndarray) -> int:
    """Count exact duplicate vectors using stable row digests."""
    seen_digests: set[bytes] = set()
    duplicate_count = 0
    contiguous_matrix = np.ascontiguousarray(matrix)
    for row in contiguous_matrix:
        digest = hashlib.blake2b(row.tobytes(), digest_size=16).digest()
        if digest in seen_digests:
            duplicate_count += 1
        else:
            seen_digests.add(digest)
    return duplicate_count


def _sample_norm_plot_rows(
    source_name: str,
    dataset_or_variant: str,
    matrix: np.ndarray,
) -> list[dict[str, object]]:
    """Return sampled norm rows so distribution plots stay lightweight."""
    if matrix.size == 0:
        return []
    norms = np.linalg.norm(np.nan_to_num(matrix, nan=0.0), axis=1)
    sample_indices = _sample_indices(len(norms), NORM_PLOT_SAMPLE_SIZE)
    return [
        {
            "source_name": source_name,
            "dataset_or_variant": dataset_or_variant,
            "norm": float(norms[index]),
        }
        for index in sample_indices
    ]


def _similarity_weight_summary(
    eval_sources: dict[str, LoadedEvalEmbeddings],
    train_sources: dict[TrainingVariant, LoadedTrainRows],
    dataset_variants: dict[str, list[TrainingVariant]],
) -> pd.DataFrame:
    """Compute official SW similarity and weight concentration metrics."""
    rows: list[dict[str, object]] = []
    for dataset, variants in dataset_variants.items():
        eval_source = eval_sources[dataset]
        normalized_eval = _l2_normalize(eval_source.embeddings)
        for variant in variants:
            build_sw_ranking_index(variant=variant)
            train_source = train_sources[variant]
            for start_index in range(0, len(eval_source.samples), SIMILARITY_CHUNK_SIZE):
                end_index = start_index + SIMILARITY_CHUNK_SIZE
                query_chunk = normalized_eval[start_index:end_index]
                similarities = query_chunk @ train_source.normalized_embeddings.T
                for row_offset, similarity_row in enumerate(similarities):
                    sample = eval_source.samples[start_index + row_offset]
                    weights = _official_sw_weights(similarity_row)
                    rows.append(
                        _similarity_weight_row(
                            dataset=dataset,
                            training_variant=variant.value,
                            sample_id=sample.id,
                            similarities=similarity_row,
                            weights=weights,
                        )
                    )
            LOGGER.info(
                "computed SW weight diagnostics dataset=%s variant=%s eval_rows=%s train_rows=%s",
                dataset,
                variant.value,
                len(eval_source.samples),
                len(train_source.prompts),
            )
    return pd.DataFrame(rows)


def _similarity_weight_row(
    dataset: str,
    training_variant: str,
    sample_id: str,
    similarities: np.ndarray,
    weights: np.ndarray,
) -> dict[str, object]:
    """Return one required similarity/weight summary row."""
    sorted_weights = np.sort(weights)[::-1]
    total_weight = float(np.sum(weights))
    return {
        "dataset": dataset,
        "training_variant": training_variant,
        "sample_id": sample_id,
        "max_similarity": float(np.max(similarities)),
        "mean_similarity": float(np.mean(similarities)),
        "std_similarity": float(np.std(similarities)),
        "p50_similarity": float(np.quantile(similarities, 0.50)),
        "p90_similarity": float(np.quantile(similarities, 0.90)),
        "p99_similarity": float(np.quantile(similarities, 0.99)),
        "max_weight": float(np.max(weights)),
        "mean_weight": float(np.mean(weights)),
        "top1_weight_share": _top_weight_share(sorted_weights, total_weight, 1),
        "top10_weight_share": _top_weight_share(sorted_weights, total_weight, 10),
        "top100_weight_share": _top_weight_share(sorted_weights, total_weight, 100),
        "top1000_weight_share": _top_weight_share(sorted_weights, total_weight, 1000),
        "effective_sample_size": _effective_sample_size(weights),
    }


def _nearest_neighbors(
    eval_sources: dict[str, LoadedEvalEmbeddings],
    train_sources: dict[TrainingVariant, LoadedTrainRows],
    dataset_variants: dict[str, list[TrainingVariant]],
    sample_count: int,
    top_k: int,
) -> pd.DataFrame:
    """Return top-k nearest full pairwise training rows for selected eval prompts."""
    rows: list[dict[str, object]] = []
    for dataset, variants in dataset_variants.items():
        eval_source = eval_sources[dataset]
        sample_indices = list(range(min(sample_count, len(eval_source.samples))))
        normalized_eval = _l2_normalize(eval_source.embeddings[sample_indices])
        for variant in variants:
            train_source = train_sources[variant]
            similarities = normalized_eval @ train_source.normalized_embeddings.T
            for row_index, similarity_row in enumerate(similarities):
                sample = eval_source.samples[sample_indices[row_index]]
                weights = _official_sw_weights(similarity_row)
                neighbor_indices = _top_indices(similarity_row, top_k)
                for rank, train_index in enumerate(neighbor_indices, start=1):
                    rows.append(
                        {
                            "dataset": dataset,
                            "training_variant": variant.value,
                            "eval_sample_id": sample.id,
                            "eval_prompt": sample.prompt,
                            "rank": rank,
                            "similarity": float(similarity_row[train_index]),
                            "weight": float(weights[train_index]),
                            "train_row_id": train_source.row_ids[train_index],
                            "train_prompt": train_source.prompts[train_index],
                            "model_a": train_source.model_a[train_index],
                            "model_b": train_source.model_b[train_index],
                            "winner_model_a": train_source.winner_model_a[train_index],
                            "winner_model_b": train_source.winner_model_b[train_index],
                            "winner_tie": train_source.winner_tie[train_index],
                        }
                    )
    return pd.DataFrame(rows)


def _write_neighbor_examples(
    output_path: Path,
    nearest_neighbors: pd.DataFrame,
    example_sample_count: int,
) -> None:
    """Write compact human-readable nearest-neighbor examples."""
    lines = [
        "# Nearest Neighbor Examples",
        "",
        "These examples use official SW-ranking cosine similarities and weights.",
        "They are intended for manual inspection of semantic retrieval quality.",
        "",
    ]
    if nearest_neighbors.empty:
        lines.append("_No nearest neighbors were available._")
        output_path.write_text("\n".join(lines), encoding="utf-8")
        return
    selected = nearest_neighbors.sort_values(
        ["dataset", "training_variant", "eval_sample_id", "rank"]
    )
    for (dataset, variant), variant_df in selected.groupby(["dataset", "training_variant"], sort=True):
        lines.extend([f"## {dataset_label(str(dataset))} / {variant}", ""])
        sample_ids = list(dict.fromkeys(variant_df["eval_sample_id"].astype(str)))[:example_sample_count]
        for sample_id in sample_ids:
            sample_df = variant_df[variant_df["eval_sample_id"] == sample_id]
            eval_prompt = str(sample_df.iloc[0]["eval_prompt"])
            lines.extend(
                [
                    f"### Eval sample `{sample_id}`",
                    "",
                    _markdown_quote(_truncate_text(eval_prompt, 900)),
                    "",
                ]
            )
            for _, row in sample_df.sort_values("rank").iterrows():
                winner = _winner_label(row)
                lines.extend(
                    [
                        (
                            f"- Rank {int(row['rank'])}: similarity={float(row['similarity']):.4f}, "
                            f"weight={float(row['weight']):.2f}, "
                            f"battle={row['model_a']} vs {row['model_b']}, winner={winner}"
                        ),
                        "",
                        _markdown_quote(_truncate_text(str(row["train_prompt"]), 700)),
                        "",
                    ]
                )
    output_path.write_text("\n".join(lines), encoding="utf-8")


def _write_plots(
    plot_dir: Path,
    norm_plot_rows: pd.DataFrame,
    similarity_weight_summary: pd.DataFrame,
) -> None:
    """Write publication-ready embedding and SW-weight diagnostic plots."""
    apply_plot_theme()
    _plot_embedding_norms(plot_dir, norm_plot_rows)
    _plot_max_similarity(plot_dir, similarity_weight_summary)
    _plot_effective_sample_size(plot_dir, similarity_weight_summary)
    _plot_top_weight_shares(plot_dir, similarity_weight_summary)


def _plot_embedding_norms(plot_dir: Path, norm_plot_rows: pd.DataFrame) -> None:
    """Plot sampled raw embedding norm distributions by source."""
    if norm_plot_rows.empty:
        return
    plot_df = norm_plot_rows.copy()
    plot_df["source_label"] = plot_df["source_name"] + ": " + plot_df["dataset_or_variant"]
    fig, ax = plt.subplots(figsize=(8.8, 4.8))
    sns.histplot(
        data=plot_df,
        x="norm",
        hue="source_label",
        stat="density",
        common_norm=False,
        element="step",
        fill=False,
        bins=30,
        ax=ax,
    )
    finalize_axes(ax, "Embedding Norm Distributions", "Raw embedding L2 norm", "Density")
    save_figure(fig, plot_dir / "embedding_norm_distributions.png")


def _plot_max_similarity(plot_dir: Path, similarity_weight_summary: pd.DataFrame) -> None:
    """Plot max train-similarity distributions by dataset and training variant."""
    if similarity_weight_summary.empty:
        return
    plot_df = similarity_weight_summary.copy()
    plot_df["dataset_label"] = plot_df["dataset"].map(lambda value: dataset_label(str(value)))
    grid = sns.displot(
        data=plot_df,
        x="max_similarity",
        hue="training_variant",
        col="dataset_label",
        kind="hist",
        stat="density",
        common_norm=False,
        bins=28,
        height=4.2,
        aspect=1.05,
    )
    grid.set_axis_labels("Max cosine similarity", "Density")
    grid.set_titles("{col_name}")
    save_figure(grid.figure, plot_dir / "max_similarity_distributions.png")


def _plot_effective_sample_size(plot_dir: Path, similarity_weight_summary: pd.DataFrame) -> None:
    """Plot official SW effective sample size distributions."""
    if similarity_weight_summary.empty:
        return
    plot_df = similarity_weight_summary.copy()
    plot_df["dataset_label"] = plot_df["dataset"].map(lambda value: dataset_label(str(value)))
    fig, ax = plt.subplots(figsize=(8.8, 4.8))
    sns.boxplot(
        data=plot_df,
        x="dataset_label",
        y="effective_sample_size",
        hue="training_variant",
        ax=ax,
    )
    finalize_axes(ax, "SW Weight Effective Sample Size", "Benchmark", "ESS")
    ax.legend(title="Training variant", loc="upper left", bbox_to_anchor=(1.01, 1.0))
    save_figure(fig, plot_dir / "effective_sample_size_distributions.png")


def _plot_top_weight_shares(plot_dir: Path, similarity_weight_summary: pd.DataFrame) -> None:
    """Plot mean top-k official SW weight shares."""
    if similarity_weight_summary.empty:
        return
    plot_df = similarity_weight_summary.melt(
        id_vars=["dataset", "training_variant"],
        value_vars=[
            "top1_weight_share",
            "top10_weight_share",
            "top100_weight_share",
            "top1000_weight_share",
        ],
        var_name="top_k",
        value_name="weight_share",
    )
    plot_df["dataset_label"] = plot_df["dataset"].map(lambda value: dataset_label(str(value)))
    plot_df["top_k"] = plot_df["top_k"].map(
        {
            "top1_weight_share": "Top 1",
            "top10_weight_share": "Top 10",
            "top100_weight_share": "Top 100",
            "top1000_weight_share": "Top 1000",
        }
    )
    grid = sns.catplot(
        data=plot_df,
        x="top_k",
        y="weight_share",
        hue="training_variant",
        col="dataset_label",
        kind="bar",
        errorbar=("ci", 95),
        height=4.2,
        aspect=1.05,
    )
    grid.set_axis_labels("Nearest training rows", "Mean share")
    grid.set_titles("{col_name}")
    save_figure(grid.figure, plot_dir / "top_k_weight_shares.png")


def _official_sw_weights(similarities: np.ndarray) -> np.ndarray:
    """Return official `10 * 10 ** (similarity / max_similarity)` weights."""
    max_similarity = float(np.max(similarities))
    if max_similarity <= 0.0:
        return np.full_like(similarities, fill_value=math.nan, dtype=np.float64)
    return (
        DEFAULT_SW_WEIGHT_BASE
        * np.power(DEFAULT_SW_WEIGHT_BASE, similarities.astype(np.float64) / max_similarity)
    )


def _effective_sample_size(weights: np.ndarray) -> float:
    """Return `(sum weights)^2 / sum(weights^2)` for one query."""
    total_weight = float(np.sum(weights))
    squared_weight = float(np.sum(np.square(weights)))
    if squared_weight == 0.0 or math.isnan(squared_weight):
        return math.nan
    return (total_weight * total_weight) / squared_weight


def _top_weight_share(sorted_weights: np.ndarray, total_weight: float, top_k: int) -> float:
    """Return top-k mass divided by total mass."""
    if total_weight == 0.0 or math.isnan(total_weight):
        return math.nan
    return float(np.sum(sorted_weights[:top_k]) / total_weight)


def _top_indices(values: np.ndarray, top_k: int) -> np.ndarray:
    """Return indices of the top-k values sorted descending."""
    k = min(top_k, len(values))
    if k == 0:
        return np.asarray([], dtype=np.int64)
    unsorted = np.argpartition(-values, kth=k - 1)[:k]
    return unsorted[np.argsort(-values[unsorted])]


def _sample_indices(count: int, sample_size: int) -> np.ndarray:
    """Return deterministic row indices for plotting samples."""
    if count <= sample_size:
        return np.arange(count)
    rng = np.random.default_rng(RANDOM_SEED)
    return np.sort(rng.choice(count, size=sample_size, replace=False))


def _l2_normalize(matrix: np.ndarray) -> np.ndarray:
    """Return row-normalized vectors with zero rows left unchanged."""
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    safe_norms = np.where(norms == 0.0, 1.0, norms)
    return matrix / safe_norms


def _unique_variants(dataset_variants: dict[str, list[TrainingVariant]]) -> list[TrainingVariant]:
    """Return training variants in first-seen order."""
    variants: list[TrainingVariant] = []
    for variant_list in dataset_variants.values():
        for variant in variant_list:
            if variant not in variants:
                variants.append(variant)
    return variants


def _winner_label(row: pd.Series) -> str:
    """Return the winner label for a nearest-neighbor row."""
    if bool(row["winner_model_a"]):
        return "model_a"
    if bool(row["winner_model_b"]):
        return "model_b"
    return "tie"


def _markdown_quote(text: str) -> str:
    """Format text as a Markdown block quote."""
    return "\n".join(f"> {line}" for line in text.splitlines())


def _truncate_text(text: str, max_chars: int) -> str:
    """Return compact text for Markdown examples."""
    normalized = " ".join(text.split())
    if len(normalized) <= max_chars:
        return normalized
    return normalized[: max_chars - 3].rstrip() + "..."


def _build_output_paths(settings: Settings) -> DiagnosticOutputPaths:
    """Return timestamped and latest output directories for direct runs."""
    run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    base_dir = settings.data_dir / "analysis" / "router_diagnostics"
    return DiagnosticOutputPaths(
        run_dir=base_dir / "runs" / run_id,
        latest_dir=base_dir / "latest",
    )


def _publish_latest(run_dir: Path, latest_dir: Path) -> None:
    """Merge standalone embedding diagnostics into the latest diagnostics folder."""
    if not latest_dir.exists():
        shutil.copytree(run_dir, latest_dir)
        return
    for source_path in run_dir.rglob("*"):
        relative_path = source_path.relative_to(run_dir)
        target_path = latest_dir / relative_path
        if source_path.is_dir():
            target_path.mkdir(parents=True, exist_ok=True)
            continue
        target_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source_path, target_path)


def _default_dataset_variants(datasets: list[EvaluationDatasetName]) -> dict[str, list[TrainingVariant]]:
    """Return paper-requested benchmark/variant combinations."""
    dataset_values = {dataset.value for dataset in datasets}
    variants: dict[str, list[TrainingVariant]] = {}
    if EvaluationDatasetName.MMLU.value in dataset_values:
        variants[EvaluationDatasetName.MMLU.value] = [
            TrainingVariant.ARENA,
            TrainingVariant.ARENA_GOLD,
        ]
    if EvaluationDatasetName.GSM8K.value in dataset_values:
        variants[EvaluationDatasetName.GSM8K.value] = [
            TrainingVariant.ARENA,
            TrainingVariant.ARENA_JUDGE,
        ]
    return variants


def _parse_dataset_args(values: list[str]) -> list[EvaluationDatasetName]:
    """Convert CLI dataset values into enum values."""
    if "all" in values:
        return [EvaluationDatasetName.MMLU, EvaluationDatasetName.GSM8K]
    return [EvaluationDatasetName(value) for value in values]


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for embedding diagnostics."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=["all", EvaluationDatasetName.MMLU.value, EvaluationDatasetName.GSM8K.value],
        default=["all"],
    )
    parser.add_argument("--neighbor-sample-count", type=int, default=DEFAULT_NEIGHBOR_SAMPLE_COUNT)
    parser.add_argument("--neighbor-top-k", type=int, default=DEFAULT_NEIGHBOR_TOP_K)
    parser.add_argument("--example-sample-count", type=int, default=DEFAULT_EXAMPLE_SAMPLE_COUNT)
    return parser.parse_args()


def main() -> None:
    """Run standalone embedding diagnostics and publish the latest directory."""
    configure_logging()
    settings = get_settings()
    args = parse_args()
    output_paths = _build_output_paths(settings)
    datasets = _parse_dataset_args(args.datasets)
    run_embedding_diagnostics(
        output_dir=output_paths.run_dir,
        settings=settings,
        dataset_variants=_default_dataset_variants(datasets),
        neighbor_sample_count=int(args.neighbor_sample_count),
        neighbor_top_k=int(args.neighbor_top_k),
        example_sample_count=int(args.example_sample_count),
    )
    _publish_latest(output_paths.run_dir, output_paths.latest_dir)


if __name__ == "__main__":
    main()
