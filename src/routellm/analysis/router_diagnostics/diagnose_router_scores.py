"""Generate report-ready diagnostics for router scores and training variants."""

import argparse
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

from routellm.analysis.router_diagnostics.benchmark_similarity import (
    benchmark_similarity_dataframe,
)
from routellm.analysis.router_diagnostics.embedding_diagnostics import (
    run_embedding_diagnostics,
)
from routellm.analysis.router_diagnostics.report import write_diagnosis_report
from routellm.analysis.router_diagnostics.row_alignment import (
    run_row_alignment_diagnostics,
)
from routellm.analysis.router_plot_helpers import curve_label
from routellm.config import Settings, get_settings
from routellm.dataset.eval.load_eval_dataset import EvaluationDatasetName
from routellm.dataset.train.common import configure_logging
from routellm.dataset.train.specs import TrainingVariant
from routellm.llm.eval_prompts import generation_cache_path
from routellm.models import LLMInferenceResult, RouterPrediction
from routellm.plotting_config import (
    apply_plot_theme,
    dataset_label,
    finalize_axes,
    model_label,
    pair_slug,
    save_figure,
)
from routellm.routers.pairs import active_model_pairs
from routellm.routers.random import RANDOM_MULTI_SEED_VARIANT, RANDOM_ROUTER_NAME
from routellm.routers.random.index import is_random_seed_variant
from routellm.routers.sw_ranking.index import load_pairwise_battles_with_stats
from routellm.utils.jsonl import read_jsonl

LOGGER = logging.getLogger(__name__)
SCORE_QUANTILES: tuple[float, ...] = (0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99)
OPPORTUNITY_GROUP_LABELS: dict[str, str] = {
    "strong_helpful": "Strong helpful",
    "strong_harmful": "Strong harmful",
    "both_correct": "Both correct",
    "both_wrong": "Both wrong",
}
TRAINING_VARIANT_LABELS: dict[str, str] = {
    "arena": "D_arena",
    "arena_gold": "D_arena + D_gold",
    "arena_judge": "D_arena + D_judge",
}


@dataclass(frozen=True)
class DiagnosticOutputPaths:
    """Output directories for one router diagnostics run."""

    run_dir: Path
    latest_dir: Path


def run_router_diagnostics(
    datasets: list[EvaluationDatasetName],
    model_names: list[str],
) -> None:
    """Build router diagnostic CSV files, plots, and report."""
    settings = get_settings()
    start_time = time.monotonic()
    output_paths = _build_output_paths(settings)
    dataset_values = [dataset.value for dataset in datasets]
    model_pairs = active_model_pairs(model_names)
    if not model_pairs:
        raise ValueError("No active weak/strong model pairs found for diagnostics")

    LOGGER.info(
        "starting router diagnostics datasets=%s models=%s run_dir=%s",
        dataset_values,
        model_names,
        output_paths.run_dir,
    )
    training_variant_summary = _training_variant_summary()
    prediction_rows = _load_prediction_rows(settings, dataset_values, model_pairs)
    generation_rows = _load_generation_rows(settings, dataset_values, model_names)
    router_score_summary = _router_score_summary(prediction_rows)
    scored_predictions = _join_prediction_outcomes(prediction_rows, generation_rows)
    score_by_opportunity_group = _score_by_opportunity_group(scored_predictions)
    score_correlation = _score_correlation(scored_predictions)
    benchmark_similarity = benchmark_similarity_dataframe(
        settings=settings,
        dataset_variants=_benchmark_variants(dataset_values),
    )
    embedding_diagnostics = run_embedding_diagnostics(
        output_dir=output_paths.run_dir,
        settings=settings,
        dataset_variants=_benchmark_variants(dataset_values),
    )
    run_row_alignment_diagnostics(
        output_dir=output_paths.run_dir,
        settings=settings,
    )
    random_summary = _random_seed_summary(score_correlation)

    _write_outputs(
        output_dir=output_paths.run_dir,
        training_variant_summary=training_variant_summary,
        router_score_summary=router_score_summary,
        score_by_opportunity_group=score_by_opportunity_group,
        score_correlation=score_correlation,
        benchmark_similarity=benchmark_similarity,
        random_summary=random_summary,
    )
    _write_plots(
        output_dir=output_paths.run_dir,
        training_variant_summary=training_variant_summary,
        prediction_rows=prediction_rows,
        score_by_opportunity_group=score_by_opportunity_group,
        benchmark_similarity=benchmark_similarity,
    )
    write_diagnosis_report(
        output_dir=output_paths.run_dir,
        training_variant_summary=training_variant_summary,
        score_correlation=score_correlation,
        benchmark_similarity=benchmark_similarity,
        random_summary=random_summary,
        embedding_summary=embedding_diagnostics.embedding_summary,
        similarity_weight_summary=embedding_diagnostics.similarity_weight_summary,
        nearest_neighbors=embedding_diagnostics.nearest_neighbors,
    )
    _publish_latest(output_paths.run_dir, output_paths.latest_dir)
    LOGGER.info(
        "finished router diagnostics latest_dir=%s elapsed_seconds=%.2f",
        output_paths.latest_dir,
        time.monotonic() - start_time,
    )


def _build_output_paths(settings: Settings) -> DiagnosticOutputPaths:
    """Return timestamped and latest output directories."""
    run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    base_dir = settings.data_dir / "analysis" / "router_diagnostics"
    return DiagnosticOutputPaths(
        run_dir=base_dir / "runs" / run_id,
        latest_dir=base_dir / "latest",
    )


def _training_variant_summary() -> pd.DataFrame:
    """Summarize full pairwise preference rows used by official SW-ranking."""
    rows: list[dict[str, object]] = []
    for variant in (TrainingVariant.ARENA, TrainingVariant.ARENA_GOLD, TrainingVariant.ARENA_JUDGE):
        load_result = load_pairwise_battles_with_stats(variant)
        model_a_wins = load_result.winner_distribution.get("model_a", 0)
        model_b_wins = load_result.winner_distribution.get("model_b", 0)
        ties = load_result.winner_distribution.get("tie", 0)
        retained = max(1, load_result.retained_rows)
        rows.append(
            {
                "training_variant": variant.value,
                "total_rows": load_result.total_rows,
                "retained_rows": load_result.retained_rows,
                "skipped_missing_embeddings": load_result.skipped_missing_embedding,
                "skipped_invalid_outcomes": load_result.skipped_invalid_outcome,
                "unique_models": len(load_result.model_distribution),
                "model_a_wins": model_a_wins,
                "model_b_wins": model_b_wins,
                "ties": ties,
                "model_a_win_rate": model_a_wins / retained,
                "model_b_win_rate": model_b_wins / retained,
                "tie_rate": ties / retained,
            }
        )
    return pd.DataFrame(rows)


def _load_prediction_rows(
    settings: Settings,
    datasets: list[str],
    model_pairs: list[tuple[str, str]],
) -> pd.DataFrame:
    """Load all router prediction rows for selected datasets and model pairs."""
    allowed_pairs = set(model_pairs)
    rows: list[dict[str, object]] = []
    for dataset in datasets:
        prediction_root = settings.data_dir / "eval" / "router_predictions" / dataset
        if not prediction_root.exists():
            LOGGER.warning("prediction root missing dataset=%s path=%s", dataset, prediction_root)
            continue
        for prediction_path in sorted(prediction_root.glob("*/*/*.jsonl")):
            predictions = read_jsonl(prediction_path, RouterPrediction)
            for prediction in predictions:
                if (prediction.weak_model, prediction.strong_model) not in allowed_pairs:
                    continue
                rows.append(
                    {
                        "sample_id": prediction.sample_id,
                        "dataset": prediction.dataset,
                        "router_name": prediction.router_name,
                        "training_variant": prediction.training_variant,
                        "router_label": curve_label(
                            prediction.router_name,
                            prediction.training_variant,
                        ),
                        "weak_model": prediction.weak_model,
                        "strong_model": prediction.strong_model,
                        "pair_slug": pair_slug(prediction.weak_model, prediction.strong_model),
                        "score_strong": prediction.score_strong,
                    }
                )
    return pd.DataFrame(rows)


def _load_generation_rows(
    settings: Settings,
    datasets: list[str],
    model_names: list[str],
) -> dict[tuple[str, str], dict[str, LLMInferenceResult]]:
    """Load generation results keyed by dataset/model and sample ID."""
    rows_by_key: dict[tuple[str, str], dict[str, LLMInferenceResult]] = {}
    for dataset in datasets:
        for model_name in model_names:
            path = generation_cache_path(settings, dataset, model_name)
            if not path.exists():
                rows_by_key[(dataset, model_name)] = {}
                continue
            rows = read_jsonl(path, LLMInferenceResult)
            rows_by_key[(dataset, model_name)] = {row.sample_id: row for row in rows}
    return rows_by_key


def _router_score_summary(prediction_rows: pd.DataFrame) -> pd.DataFrame:
    """Summarize score distributions for each prediction file identity."""
    rows: list[dict[str, object]] = []
    group_columns = ["dataset", "router_name", "training_variant", "weak_model", "strong_model"]
    for group_key, group_df in prediction_rows.groupby(group_columns, sort=True):
        dataset, router_name, training_variant, weak_model, strong_model = group_key
        scores = group_df["score_strong"].astype(float).to_numpy()
        row = {
            "dataset": dataset,
            "router_name": router_name,
            "training_variant": training_variant,
            "router_label": curve_label(str(router_name), str(training_variant)),
            "weak_model": weak_model,
            "strong_model": strong_model,
            "count": int(len(scores)),
            "mean": float(np.mean(scores)),
            "std": float(np.std(scores, ddof=1)) if len(scores) > 1 else 0.0,
            "min": float(np.min(scores)),
            "max": float(np.max(scores)),
        }
        for quantile in SCORE_QUANTILES:
            row[f"p{int(quantile * 100):02d}"] = float(np.quantile(scores, quantile))
        rows.append(row)
    return pd.DataFrame(rows)


def _join_prediction_outcomes(
    prediction_rows: pd.DataFrame,
    generation_rows: dict[tuple[str, str], dict[str, LLMInferenceResult]],
) -> pd.DataFrame:
    """Attach weak/strong correctness and opportunity group to predictions."""
    rows: list[dict[str, object]] = []
    for _, row in prediction_rows.iterrows():
        dataset = str(row["dataset"])
        sample_id = str(row["sample_id"])
        weak_model = str(row["weak_model"])
        strong_model = str(row["strong_model"])
        weak_result = generation_rows.get((dataset, weak_model), {}).get(sample_id)
        strong_result = generation_rows.get((dataset, strong_model), {}).get(sample_id)
        if not _is_successful_generation(weak_result) or not _is_successful_generation(strong_result):
            continue
        weak_correct = bool(weak_result.is_correct) if weak_result is not None else False
        strong_correct = bool(strong_result.is_correct) if strong_result is not None else False
        rows.append(
            {
                **row.to_dict(),
                "weak_correct": weak_correct,
                "strong_correct": strong_correct,
                "opportunity_group": _opportunity_group(weak_correct, strong_correct),
                "strong_helpful_label": int(strong_correct and not weak_correct),
            }
        )
    return pd.DataFrame(rows)


def _is_successful_generation(row: LLMInferenceResult | None) -> bool:
    """Return whether a generation row is usable for diagnostics."""
    return row is not None and row.is_correct is not None and bool(row.raw_response.strip())


def _opportunity_group(weak_correct: bool, strong_correct: bool) -> str:
    """Classify a sample by actual weak/strong usefulness."""
    if strong_correct and not weak_correct:
        return "strong_helpful"
    if weak_correct and not strong_correct:
        return "strong_harmful"
    if weak_correct and strong_correct:
        return "both_correct"
    return "both_wrong"


def _score_by_opportunity_group(scored_predictions: pd.DataFrame) -> pd.DataFrame:
    """Summarize router scores by weak/strong correctness opportunity group."""
    rows: list[dict[str, object]] = []
    group_columns = [
        "dataset",
        "weak_model",
        "strong_model",
        "router_name",
        "training_variant",
        "opportunity_group",
    ]
    for group_key, group_df in scored_predictions.groupby(group_columns, sort=True):
        dataset, weak_model, strong_model, router_name, training_variant, opportunity_group = group_key
        scores = group_df["score_strong"].astype(float).to_numpy()
        rows.append(
            {
                "dataset": dataset,
                "weak_model": weak_model,
                "strong_model": strong_model,
                "router_name": router_name,
                "training_variant": training_variant,
                "router_label": curve_label(str(router_name), str(training_variant)),
                "opportunity_group": opportunity_group,
                "count": int(len(scores)),
                "mean": float(np.mean(scores)),
                "std": float(np.std(scores, ddof=1)) if len(scores) > 1 else 0.0,
                "min": float(np.min(scores)),
                "p25": float(np.quantile(scores, 0.25)),
                "p50": float(np.quantile(scores, 0.50)),
                "p75": float(np.quantile(scores, 0.75)),
                "max": float(np.max(scores)),
            }
        )
    return pd.DataFrame(rows)


def _score_correlation(scored_predictions: pd.DataFrame) -> pd.DataFrame:
    """Compute AUROC/AP diagnostics for identifying strong-helpful samples."""
    rows: list[dict[str, object]] = []
    group_columns = ["dataset", "weak_model", "strong_model", "router_name", "training_variant"]
    for group_key, group_df in scored_predictions.groupby(group_columns, sort=True):
        dataset, weak_model, strong_model, router_name, training_variant = group_key
        scores = group_df["score_strong"].astype(float).to_numpy()
        labels = group_df["strong_helpful_label"].astype(int).to_numpy()
        helpful_scores = group_df[group_df["opportunity_group"] == "strong_helpful"]["score_strong"].astype(float)
        harmful_scores = group_df[group_df["opportunity_group"] == "strong_harmful"]["score_strong"].astype(float)
        helpful_mean = _nullable_mean(helpful_scores)
        harmful_mean = _nullable_mean(harmful_scores)
        rows.append(
            {
                "dataset": dataset,
                "weak_model": weak_model,
                "strong_model": strong_model,
                "router_name": router_name,
                "training_variant": training_variant,
                "router_label": curve_label(str(router_name), str(training_variant)),
                "num_samples": int(len(group_df)),
                "num_strong_helpful": int(labels.sum()),
                "auroc_strong_helpful": _manual_auroc(scores, labels),
                "average_precision_strong_helpful": _manual_average_precision(scores, labels),
                "mean_score_helpful": helpful_mean,
                "mean_score_harmful": harmful_mean,
                "helpful_minus_harmful": (
                    None if helpful_mean is None or harmful_mean is None else helpful_mean - harmful_mean
                ),
            }
        )
    return pd.DataFrame(rows)


def _manual_auroc(scores: np.ndarray, labels: np.ndarray) -> float | None:
    """Compute AUROC for binary labels without sklearn."""
    positive_scores = scores[labels == 1]
    negative_scores = scores[labels == 0]
    if len(positive_scores) == 0 or len(negative_scores) == 0:
        return None
    wins = 0.0
    for positive_score in positive_scores:
        wins += float(np.sum(positive_score > negative_scores))
        wins += 0.5 * float(np.sum(positive_score == negative_scores))
    return wins / float(len(positive_scores) * len(negative_scores))


def _manual_average_precision(scores: np.ndarray, labels: np.ndarray) -> float | None:
    """Compute average precision for binary labels without sklearn."""
    positive_count = int(labels.sum())
    if positive_count == 0:
        return None
    order = np.argsort(-scores)
    ordered_labels = labels[order]
    true_positives = np.cumsum(ordered_labels)
    ranks = np.arange(1, len(ordered_labels) + 1)
    precision_at_rank = true_positives / ranks
    return float(np.sum(precision_at_rank * ordered_labels) / positive_count)


def _nullable_mean(series: pd.Series) -> float | None:
    """Return a float mean or None for empty series."""
    if series.empty:
        return None
    return float(series.mean())


def _random_seed_summary(score_correlation: pd.DataFrame) -> pd.DataFrame:
    """Summarize random seed variability from score-correlation diagnostics."""
    random_df = score_correlation[
        (score_correlation["router_name"] == RANDOM_ROUTER_NAME)
        & (score_correlation["training_variant"].map(lambda value: is_random_seed_variant(str(value))))
    ]
    if random_df.empty:
        return pd.DataFrame()
    rows: list[dict[str, object]] = []
    for group_key, group_df in random_df.groupby(["dataset", "weak_model", "strong_model"], sort=True):
        dataset, weak_model, strong_model = group_key
        auroc_mean, auroc_low, auroc_high = _mean_ci(group_df["auroc_strong_helpful"])
        ap_mean, ap_low, ap_high = _mean_ci(group_df["average_precision_strong_helpful"])
        rows.append(
            {
                "dataset": dataset,
                "weak_model": weak_model,
                "strong_model": strong_model,
                "num_random_seeds": int(group_df["training_variant"].nunique()),
                "auroc_mean": auroc_mean,
                "auroc_ci_low": auroc_low,
                "auroc_ci_high": auroc_high,
                "average_precision_mean": ap_mean,
                "average_precision_ci_low": ap_low,
                "average_precision_ci_high": ap_high,
                "auroc_ci_width": None if auroc_low is None or auroc_high is None else auroc_high - auroc_low,
                "average_precision_ci_width": None if ap_low is None or ap_high is None else ap_high - ap_low,
            }
        )
    return pd.DataFrame(rows)


def _mean_ci(series: pd.Series) -> tuple[float | None, float | None, float | None]:
    """Return mean and normal-approximate 95% CI."""
    clean_values = series.dropna().astype(float)
    if clean_values.empty:
        return None, None, None
    mean_value = float(clean_values.mean())
    if len(clean_values) < 2:
        return mean_value, mean_value, mean_value
    margin = 1.96 * float(clean_values.std(ddof=1) / math.sqrt(len(clean_values)))
    return mean_value, mean_value - margin, mean_value + margin


def _benchmark_variants(datasets: list[str]) -> dict[str, list[TrainingVariant]]:
    """Return benchmark/variant combinations requested for similarity diagnostics."""
    variants: dict[str, list[TrainingVariant]] = {}
    if "mmlu" in datasets:
        variants["mmlu"] = [TrainingVariant.ARENA, TrainingVariant.ARENA_GOLD]
    if "gsm8k" in datasets:
        variants["gsm8k"] = [TrainingVariant.ARENA, TrainingVariant.ARENA_JUDGE]
    return variants


def _write_outputs(
    output_dir: Path,
    training_variant_summary: pd.DataFrame,
    router_score_summary: pd.DataFrame,
    score_by_opportunity_group: pd.DataFrame,
    score_correlation: pd.DataFrame,
    benchmark_similarity: pd.DataFrame,
    random_summary: pd.DataFrame,
) -> None:
    """Write all diagnostic CSV outputs."""
    output_dir.mkdir(parents=True, exist_ok=True)
    training_variant_summary.to_csv(output_dir / "training_variant_summary.csv", index=False)
    router_score_summary.to_csv(output_dir / "router_score_summary.csv", index=False)
    score_by_opportunity_group.to_csv(output_dir / "score_by_opportunity_group.csv", index=False)
    score_correlation.to_csv(output_dir / "score_correlation.csv", index=False)
    benchmark_similarity.to_csv(output_dir / "benchmark_similarity.csv", index=False)
    random_summary.to_csv(output_dir / "random_seed_summary.csv", index=False)


def _write_plots(
    output_dir: Path,
    training_variant_summary: pd.DataFrame,
    prediction_rows: pd.DataFrame,
    score_by_opportunity_group: pd.DataFrame,
    benchmark_similarity: pd.DataFrame,
) -> None:
    """Write report-ready diagnostic plots."""
    apply_plot_theme()
    plot_dir = output_dir / "plots"
    _plot_label_distribution(plot_dir, training_variant_summary)
    _plot_score_distributions(plot_dir, prediction_rows)
    _plot_score_by_opportunity_group(plot_dir, score_by_opportunity_group)
    _plot_benchmark_similarity(plot_dir, benchmark_similarity)


def _plot_label_distribution(plot_dir: Path, training_variant_summary: pd.DataFrame) -> None:
    """Plot full pairwise outcome counts by training variant."""
    label_df = training_variant_summary.melt(
        id_vars=["training_variant"],
        value_vars=["model_a_wins", "model_b_wins", "ties"],
        var_name="label",
        value_name="count",
    )
    label_df["training_variant_label"] = label_df["training_variant"].map(_training_variant_label)
    label_df["label"] = label_df["label"].map(
        {
            "model_a_wins": "Model A wins",
            "model_b_wins": "Model B wins",
            "ties": "Ties",
        }
    )
    fig, ax = plt.subplots(figsize=(8, 4.8))
    sns.barplot(data=label_df, x="training_variant_label", y="count", hue="label", ax=ax)
    finalize_axes(ax, "Full Pairwise Outcomes by Variant", "Training variant", "Rows")
    ax.legend(title="Label", loc="upper left", bbox_to_anchor=(1.01, 1.0))
    save_figure(fig, plot_dir / "label_distribution_by_variant.png")


def _plot_score_distributions(plot_dir: Path, prediction_rows: pd.DataFrame) -> None:
    """Plot score distributions comparing Random, SW Ranking, and SW Ranking (A)."""
    plot_df = _diagnostic_router_plot_df(prediction_rows)
    for (dataset, weak_model, strong_model), pair_df in plot_df.groupby(
        ["dataset", "weak_model", "strong_model"],
        sort=True,
    ):
        fig, ax = plt.subplots(figsize=(7.4, 4.8))
        sns.histplot(
            data=pair_df,
            x="score_strong",
            hue="router_label",
            stat="density",
            common_norm=False,
            element="step",
            fill=False,
            bins=24,
            ax=ax,
        )
        title = (
            f"{dataset_label(str(dataset))}: Score Distributions, "
            f"{model_label(str(weak_model))} to {model_label(str(strong_model))}"
        )
        finalize_axes(ax, title, "score_strong", "Density")
        save_figure(
            fig,
            plot_dir
            / "score_distributions"
            / str(dataset)
            / f"{pair_slug(str(weak_model), str(strong_model))}.png",
        )


def _plot_score_by_opportunity_group(plot_dir: Path, score_by_opportunity_group: pd.DataFrame) -> None:
    """Plot mean score by weak/strong correctness opportunity group."""
    plot_df = _diagnostic_router_plot_df(score_by_opportunity_group)
    group_order = ["strong_helpful", "strong_harmful", "both_correct", "both_wrong"]
    for (dataset, weak_model, strong_model), pair_df in plot_df.groupby(
        ["dataset", "weak_model", "strong_model"],
        sort=True,
    ):
        pair_df = pair_df.copy()
        pair_df["opportunity_group_label"] = pair_df["opportunity_group"].map(_opportunity_group_label)
        fig, ax = plt.subplots(figsize=(8.8, 4.8))
        sns.barplot(
            data=pair_df,
            x="opportunity_group_label",
            y="mean",
            hue="router_label",
            order=[_opportunity_group_label(group) for group in group_order],
            ax=ax,
        )
        title = (
            f"{dataset_label(str(dataset))}: Scores by Opportunity Group, "
            f"{model_label(str(weak_model))} to {model_label(str(strong_model))}"
        )
        finalize_axes(ax, title, "Outcome group", "Mean score_strong")
        ax.tick_params(axis="x", rotation=20)
        ax.legend(title="Router", loc="upper left", bbox_to_anchor=(1.01, 1.0))
        save_figure(
            fig,
            plot_dir
            / "score_by_opportunity_group"
            / str(dataset)
            / f"{pair_slug(str(weak_model), str(strong_model))}.png",
        )


def _plot_benchmark_similarity(plot_dir: Path, benchmark_similarity: pd.DataFrame) -> None:
    """Plot benchmark-to-training max cosine similarity."""
    plot_df = benchmark_similarity.copy()
    plot_df["dataset_label"] = plot_df["dataset"].map(lambda value: dataset_label(str(value)))
    plot_df["training_variant_label"] = plot_df["training_variant"].map(_training_variant_label)
    fig, ax = plt.subplots(figsize=(7.4, 4.8))
    sns.barplot(
        data=plot_df,
        x="dataset_label",
        y="mean",
        hue="training_variant_label",
        ax=ax,
    )
    finalize_axes(ax, "Benchmark Similarity to Training Variants", "Benchmark", "Mean max cosine")
    ax.legend(title="Training variant", loc="upper left", bbox_to_anchor=(1.01, 1.0))
    save_figure(fig, plot_dir / "benchmark_similarity" / "mean_max_cosine.png")


def _diagnostic_router_plot_df(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Keep router variants requested for diagnostic comparison plots."""
    if dataframe.empty:
        return dataframe
    keep_mask = dataframe.apply(_is_diagnostic_plot_row, axis=1)
    plot_df = dataframe[keep_mask].copy()
    random_mask = plot_df["router_name"].eq(RANDOM_ROUTER_NAME)
    plot_df.loc[random_mask, "router_label"] = "Random"
    return plot_df


def _is_diagnostic_plot_row(row: pd.Series) -> bool:
    """Return whether a row belongs in Random/SW/SW(A) diagnostic plots."""
    router_name = str(row["router_name"])
    training_variant = str(row["training_variant"])
    dataset = str(row["dataset"])
    if router_name == RANDOM_ROUTER_NAME:
        return is_random_seed_variant(training_variant) or training_variant == RANDOM_MULTI_SEED_VARIANT
    if router_name == "oracle":
        return False
    if router_name == "sw_ranking":
        if training_variant == "arena":
            return True
        if dataset == "mmlu":
            return training_variant == "arena_gold"
        if dataset == "gsm8k":
            return training_variant == "arena_judge"
    return False


def _training_variant_label(training_variant: object) -> str:
    """Return a display label for one training variant."""
    return TRAINING_VARIANT_LABELS.get(str(training_variant), str(training_variant))


def _opportunity_group_label(opportunity_group: object) -> str:
    """Return a display label for one weak/strong correctness group."""
    return OPPORTUNITY_GROUP_LABELS.get(str(opportunity_group), str(opportunity_group))


def _publish_latest(run_dir: Path, latest_dir: Path) -> None:
    """Replace latest diagnostics with the completed run."""
    if latest_dir.exists():
        shutil.rmtree(latest_dir)
    shutil.copytree(run_dir, latest_dir)


def _parse_dataset_args(values: list[str]) -> list[EvaluationDatasetName]:
    """Convert CLI dataset arguments into enum values."""
    if "all" in values:
        return [EvaluationDatasetName.MMLU, EvaluationDatasetName.GSM8K]
    return [EvaluationDatasetName(value) for value in values]


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    settings = get_settings()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=["all", EvaluationDatasetName.MMLU.value, EvaluationDatasetName.GSM8K.value],
        default=["all"],
    )
    parser.add_argument("--models", nargs="+", default=list(settings.model_names))
    return parser.parse_args()


def main() -> None:
    """Run router diagnostics."""
    configure_logging()
    args = parse_args()
    run_router_diagnostics(
        datasets=_parse_dataset_args(args.datasets),
        model_names=list(args.models),
    )


if __name__ == "__main__":
    main()
