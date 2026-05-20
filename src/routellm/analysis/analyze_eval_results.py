"""Analyze cached evaluation generations before router implementation."""

import argparse
import json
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

from routellm.plotting_config import (
    DATASET_COLORS,
    MODEL_COLORS,
    OUTCOME_COLORS,
    apply_plot_theme,
    dataset_label,
    finalize_axes,
    model_label,
    outcome_label,
    pair_slug,
    save_figure,
)
from routellm.routers.pairs import active_model_pairs, parse_model_pair_values
from routellm.config import Settings, get_settings
from routellm.dataset.eval.load_eval_dataset import (
    EvaluationDatasetName,
    load_eval_dataset,
)
from routellm.dataset.train.common import configure_logging
from routellm.llm.eval_prompts import embedding_cache_path, generation_cache_path
from routellm.models import (
    EvaluationEmbeddingResult,
    EvaluationSample,
    LLMInferenceResult,
)
from routellm.utils.jsonl import read_jsonl

LOGGER = logging.getLogger(__name__)

SUCCESS_STATUS = "success"
OUTCOME_COLUMNS: tuple[str, str, str, str] = (
    "both_correct",
    "weak_only_correct",
    "strong_only_correct",
    "both_wrong",
)


@dataclass(frozen=True)
class AnalysisOutputPaths:
    """Output directories for one baseline analysis run."""

    base_dir: Path
    run_dir: Path
    latest_dir: Path


def analyze_eval_results(
    datasets: list[EvaluationDatasetName],
    model_names: list[str],
    requested_pairs: list[tuple[str, str]] | None,
) -> None:
    """Build baseline metrics, tables, report, and plots from cached generations."""
    settings = get_settings()
    start_time = time.monotonic()
    output_paths = _build_output_paths(settings)
    dataset_values = [dataset.value for dataset in datasets]
    LOGGER.info(
        "starting eval baseline analysis datasets=%s models=%s run_dir=%s",
        dataset_values,
        model_names,
        output_paths.run_dir,
    )

    eval_samples_by_dataset = _load_eval_samples(datasets)
    generation_rows = _load_generation_rows(settings, dataset_values, model_names)
    embedding_rows = _load_embedding_rows(settings, dataset_values)
    sample_outcomes_df, blocked_df = _build_sample_outcomes(
        eval_samples_by_dataset=eval_samples_by_dataset,
        generation_rows=generation_rows,
        embedding_rows=embedding_rows,
        model_names=model_names,
    )
    model_metrics_df = _build_model_metrics(
        sample_outcomes_df=sample_outcomes_df,
        model_names=model_names,
    )
    pairwise_df = _build_pairwise_metrics(
        sample_outcomes_df=sample_outcomes_df,
        model_names=model_names,
        requested_pairs=requested_pairs,
    )
    baseline_summary_df = _build_baseline_summary(
        sample_outcomes_df=sample_outcomes_df,
        blocked_df=blocked_df,
        model_metrics_df=model_metrics_df,
        pairwise_df=pairwise_df,
        model_names=model_names,
    )

    _write_outputs(
        output_dir=output_paths.run_dir,
        baseline_summary_df=baseline_summary_df,
        model_metrics_df=model_metrics_df,
        pairwise_df=pairwise_df,
        sample_outcomes_df=sample_outcomes_df,
        blocked_df=blocked_df,
    )
    _write_plots(
        output_dir=output_paths.run_dir,
        model_metrics_df=model_metrics_df,
        pairwise_df=pairwise_df,
        model_names=model_names,
    )
    _write_report(
        output_dir=output_paths.run_dir,
        baseline_summary_df=baseline_summary_df,
        model_metrics_df=model_metrics_df,
        pairwise_df=pairwise_df,
        blocked_df=blocked_df,
    )
    _publish_latest(output_paths.run_dir, output_paths.latest_dir)

    elapsed_seconds = time.monotonic() - start_time
    LOGGER.info(
        "finished eval baseline analysis latest_dir=%s elapsed_seconds=%.2f",
        output_paths.latest_dir,
        elapsed_seconds,
    )


def _build_output_paths(settings: Settings) -> AnalysisOutputPaths:
    """Return timestamped and latest output directories."""
    run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    base_dir = settings.data_dir / "analysis" / "eval_baselines"
    return AnalysisOutputPaths(
        base_dir=base_dir,
        run_dir=base_dir / "runs" / run_id,
        latest_dir=base_dir / "latest",
    )


def _load_eval_samples(
    datasets: list[EvaluationDatasetName],
) -> dict[str, list[EvaluationSample]]:
    """Load expected evaluation samples by dataset."""
    samples_by_dataset: dict[str, list[EvaluationSample]] = {}
    for dataset in datasets:
        samples = load_eval_dataset(dataset)
        samples_by_dataset[dataset.value] = samples
        LOGGER.info(
            "loaded eval samples dataset=%s rows=%s", dataset.value, len(samples)
        )
    return samples_by_dataset


def _load_generation_rows(
    settings: Settings,
    datasets: list[str],
    model_names: list[str],
) -> dict[tuple[str, str], dict[str, LLMInferenceResult]]:
    """Load cached generation rows keyed by dataset, model, and sample ID."""
    rows_by_key: dict[tuple[str, str], dict[str, LLMInferenceResult]] = {}
    for dataset in datasets:
        for model_name in model_names:
            path = generation_cache_path(settings, dataset, model_name)
            if not path.exists():
                LOGGER.warning(
                    "generation cache missing dataset=%s model=%s path=%s",
                    dataset,
                    model_name,
                    path,
                )
                rows_by_key[(dataset, model_name)] = {}
                continue
            rows = read_jsonl(path, LLMInferenceResult)
            rows_by_sample: dict[str, LLMInferenceResult] = {}
            duplicate_count = 0
            for row in rows:
                if row.sample_id in rows_by_sample:
                    duplicate_count += 1
                rows_by_sample[row.sample_id] = row
            if duplicate_count > 0:
                LOGGER.warning(
                    "duplicate generation rows dataset=%s model=%s duplicates=%s",
                    dataset,
                    model_name,
                    duplicate_count,
                )
            rows_by_key[(dataset, model_name)] = rows_by_sample
            LOGGER.info(
                "loaded generation cache dataset=%s model=%s rows=%s path=%s",
                dataset,
                model_name,
                len(rows),
                path,
            )
    return rows_by_key


def _load_embedding_rows(
    settings: Settings,
    datasets: list[str],
) -> dict[str, dict[str, EvaluationEmbeddingResult]]:
    """Load cached embedding rows keyed by dataset and sample ID."""
    rows_by_dataset: dict[str, dict[str, EvaluationEmbeddingResult]] = {}
    for dataset in datasets:
        path = embedding_cache_path(settings, dataset)
        if not path.exists():
            LOGGER.warning("embedding cache missing dataset=%s path=%s", dataset, path)
            rows_by_dataset[dataset] = {}
            continue
        rows = read_jsonl(path, EvaluationEmbeddingResult)
        rows_by_sample: dict[str, EvaluationEmbeddingResult] = {}
        duplicate_count = 0
        for row in rows:
            if row.sample_id in rows_by_sample:
                duplicate_count += 1
            rows_by_sample[row.sample_id] = row
        if duplicate_count > 0:
            LOGGER.warning(
                "duplicate embedding rows dataset=%s duplicates=%s",
                dataset,
                duplicate_count,
            )
        rows_by_dataset[dataset] = rows_by_sample
        LOGGER.info(
            "loaded embedding cache dataset=%s rows=%s path=%s",
            dataset,
            len(rows),
            path,
        )
    return rows_by_dataset


def _build_sample_outcomes(
    eval_samples_by_dataset: dict[str, list[EvaluationSample]],
    generation_rows: dict[tuple[str, str], dict[str, LLMInferenceResult]],
    embedding_rows: dict[str, dict[str, EvaluationEmbeddingResult]],
    model_names: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build sample-level outcomes and blocked/failed issue rows."""
    outcome_rows: list[dict[str, object]] = []
    blocked_rows: list[dict[str, object]] = []

    for dataset, samples in eval_samples_by_dataset.items():
        dataset_embeddings = embedding_rows.get(dataset, {})
        for sample in samples:
            outcome_row: dict[str, object] = {
                "dataset": dataset,
                "sample_id": sample.id,
                "split": sample.split,
                "gold_answer": sample.gold_answer,
                "embedding_present": sample.id in dataset_embeddings,
            }
            if sample.id not in dataset_embeddings:
                blocked_rows.append(
                    _blocked_row(
                        dataset=dataset,
                        sample_id=sample.id,
                        model_name="",
                        artifact_type="embedding",
                        issue_type="missing_embedding_row",
                        issue_detail="No cached embedding row found for expected sample.",
                    )
                )

            for model_name in model_names:
                row = generation_rows.get((dataset, model_name), {}).get(sample.id)
                status, issue_detail = _generation_status(row)
                safe_name = _safe_model_name(model_name)
                outcome_row[f"{safe_name}_status"] = status
                outcome_row[f"{safe_name}_parsed_answer"] = (
                    row.parsed_answer if row is not None else None
                )
                outcome_row[f"{safe_name}_is_correct"] = (
                    row.is_correct if row is not None else None
                )
                outcome_row[f"{safe_name}_input_tokens"] = (
                    row.input_tokens if row is not None else None
                )
                outcome_row[f"{safe_name}_output_tokens"] = (
                    row.output_tokens if row is not None else None
                )
                outcome_row[f"{safe_name}_estimated_cost_usd"] = (
                    row.estimated_cost_usd if row is not None else None
                )
                if status != SUCCESS_STATUS:
                    blocked_rows.append(
                        _blocked_row(
                            dataset=dataset,
                            sample_id=sample.id,
                            model_name=model_name,
                            artifact_type="generation",
                            issue_type=status,
                            issue_detail=issue_detail,
                        )
                    )
            outcome_rows.append(outcome_row)

    return pd.DataFrame(outcome_rows), pd.DataFrame(
        blocked_rows,
        columns=[
            "dataset",
            "sample_id",
            "model_name",
            "artifact_type",
            "issue_type",
            "issue_detail",
        ],
    )


def _generation_status(row: LLMInferenceResult | None) -> tuple[str, str]:
    """Return status and issue detail for one cached generation row."""
    if row is None:
        return (
            "missing_generation_row",
            "No cached generation row found for expected sample/model.",
        )
    raw_response = row.raw_response.strip()
    if not raw_response:
        return "empty_raw_response", "Cached generation row has an empty raw response."
    if _looks_content_filtered(raw_response):
        return (
            "content_filtered",
            "Cached raw response appears to contain a content-filter message.",
        )
    if row.parsed_answer is None:
        return (
            "unparsed_answer",
            "Cached raw response could not be parsed into an answer.",
        )
    if row.is_correct is None:
        return (
            "missing_correctness",
            "Cached generation row does not include correctness.",
        )
    return SUCCESS_STATUS, ""


def _looks_content_filtered(raw_response: str) -> bool:
    """Heuristically detect content-filter messages in cached raw responses."""
    lowered = raw_response.lower()
    return (
        "content filter" in lowered
        or "content-filter" in lowered
        or "content_filtered" in lowered
        or "filtered by" in lowered
    )


def _blocked_row(
    dataset: str,
    sample_id: str,
    model_name: str,
    artifact_type: str,
    issue_type: str,
    issue_detail: str,
) -> dict[str, object]:
    """Build a blocked/failed issue row."""
    return {
        "dataset": dataset,
        "sample_id": sample_id,
        "model_name": model_name,
        "artifact_type": artifact_type,
        "issue_type": issue_type,
        "issue_detail": issue_detail,
    }


def _build_model_metrics(
    sample_outcomes_df: pd.DataFrame,
    model_names: list[str],
) -> pd.DataFrame:
    """Compute per-model metrics for each dataset and all datasets."""
    rows: list[dict[str, object]] = []
    datasets = sorted(
        str(dataset) for dataset in sample_outcomes_df["dataset"].unique()
    )
    for dataset in datasets:
        dataset_df = sample_outcomes_df[sample_outcomes_df["dataset"] == dataset]
        rows.extend(_model_metric_rows(dataset, dataset_df, model_names))
    rows.extend(_model_metric_rows("all", sample_outcomes_df, model_names))
    return pd.DataFrame(rows)


def _model_metric_rows(
    dataset: str,
    dataset_df: pd.DataFrame,
    model_names: list[str],
) -> list[dict[str, object]]:
    """Build model metric rows for one dataset frame."""
    rows: list[dict[str, object]] = []
    expected_rows = len(dataset_df)
    for model_name in model_names:
        safe_name = _safe_model_name(model_name)
        status_column = f"{safe_name}_status"
        correctness_column = f"{safe_name}_is_correct"
        input_column = f"{safe_name}_input_tokens"
        output_column = f"{safe_name}_output_tokens"
        cost_column = f"{safe_name}_estimated_cost_usd"

        successful_df = dataset_df[dataset_df[status_column] == SUCCESS_STATUS]
        successful_rows = len(successful_df)
        correct_rows = int(successful_df[correctness_column].fillna(False).sum())
        total_cost = _nullable_sum(successful_df[cost_column])
        rows.append(
            {
                "dataset": dataset,
                "model_name": model_name,
                "expected_rows": expected_rows,
                "successful_rows": successful_rows,
                "failed_or_missing_rows": expected_rows - successful_rows,
                "correct_rows": correct_rows,
                "accuracy": _safe_divide(correct_rows, successful_rows),
                "total_input_tokens": int(successful_df[input_column].fillna(0).sum()),
                "total_output_tokens": int(
                    successful_df[output_column].fillna(0).sum()
                ),
                "total_estimated_cost_usd": total_cost,
                "avg_estimated_cost_usd": (
                    _safe_divide(total_cost, successful_rows)
                    if total_cost is not None
                    else None
                ),
            }
        )
    return rows


def _build_pairwise_metrics(
    sample_outcomes_df: pd.DataFrame,
    model_names: list[str],
    requested_pairs: list[tuple[str, str]] | None,
) -> pd.DataFrame:
    """Compute weak/strong opportunity metrics by dataset and aggregated."""
    active_pairs = active_model_pairs(model_names, requested_pairs)
    rows: list[dict[str, object]] = []
    datasets = sorted(
        str(dataset) for dataset in sample_outcomes_df["dataset"].unique()
    )
    for dataset in datasets:
        dataset_df = sample_outcomes_df[sample_outcomes_df["dataset"] == dataset]
        for weak_model, strong_model in active_pairs:
            rows.append(
                _pairwise_metric_row(dataset, dataset_df, weak_model, strong_model)
            )
    for weak_model, strong_model in active_pairs:
        rows.append(
            _pairwise_metric_row("all", sample_outcomes_df, weak_model, strong_model)
        )
    return pd.DataFrame(rows)


def _pairwise_metric_row(
    dataset: str,
    dataset_df: pd.DataFrame,
    weak_model: str,
    strong_model: str,
) -> dict[str, object]:
    """Build one pairwise opportunity metric row."""
    weak_safe = _safe_model_name(weak_model)
    strong_safe = _safe_model_name(strong_model)
    compared_df = dataset_df[
        (dataset_df[f"{weak_safe}_status"] == SUCCESS_STATUS)
        & (dataset_df[f"{strong_safe}_status"] == SUCCESS_STATUS)
    ]
    n_compared = len(compared_df)
    weak_correct = compared_df[f"{weak_safe}_is_correct"].fillna(False).astype(bool)
    strong_correct = compared_df[f"{strong_safe}_is_correct"].fillna(False).astype(bool)

    both_correct = int((weak_correct & strong_correct).sum())
    weak_only_correct = int((weak_correct & ~strong_correct).sum())
    strong_only_correct = int((~weak_correct & strong_correct).sum())
    both_wrong = int((~weak_correct & ~strong_correct).sum())
    weak_accuracy = _safe_divide(both_correct + weak_only_correct, n_compared)
    strong_accuracy = _safe_divide(both_correct + strong_only_correct, n_compared)
    oracle_accuracy = _safe_divide(
        both_correct + weak_only_correct + strong_only_correct,
        n_compared,
    )
    oracle_gain = (
        oracle_accuracy - weak_accuracy
        if oracle_accuracy is not None and weak_accuracy is not None
        else None
    )

    return {
        "dataset": dataset,
        "weak_model": weak_model,
        "strong_model": strong_model,
        "n_compared": n_compared,
        "weak_accuracy": weak_accuracy,
        "strong_accuracy": strong_accuracy,
        "both_correct": both_correct,
        "weak_only_correct": weak_only_correct,
        "strong_only_correct": strong_only_correct,
        "both_wrong": both_wrong,
        "oracle_accuracy": oracle_accuracy,
        "oracle_gain_over_weak": oracle_gain,
        "strong_call_needed_rate_for_oracle": _safe_divide(
            strong_only_correct,
            n_compared,
        ),
        "weak_hurts_count": strong_only_correct,
        "strong_helps_count": strong_only_correct,
    }


def _build_baseline_summary(
    sample_outcomes_df: pd.DataFrame,
    blocked_df: pd.DataFrame,
    model_metrics_df: pd.DataFrame,
    pairwise_df: pd.DataFrame,
    model_names: list[str],
) -> pd.DataFrame:
    """Build high-level baseline summary key/value rows."""
    all_model_metrics = model_metrics_df[model_metrics_df["dataset"] == "all"]
    all_pairwise = pairwise_df[pairwise_df["dataset"] == "all"]
    rows: list[dict[str, object]] = [
        {"metric": "expected_samples", "value": len(sample_outcomes_df)},
        {
            "metric": "datasets",
            "value": ", ".join(sorted(sample_outcomes_df["dataset"].unique())),
        },
        {"metric": "models", "value": ", ".join(model_names)},
        {"metric": "blocked_or_failed_rows", "value": len(blocked_df)},
        {
            "metric": "missing_generation_rows",
            "value": _count_issue(blocked_df, "missing_generation_row"),
        },
        {
            "metric": "content_filtered_rows",
            "value": _count_issue(blocked_df, "content_filtered"),
        },
    ]
    for _, row in all_model_metrics.iterrows():
        model_name = str(row["model_name"])
        rows.append({"metric": f"{model_name}_accuracy_all", "value": row["accuracy"]})
        rows.append(
            {
                "metric": f"{model_name}_successful_rows_all",
                "value": row["successful_rows"],
            }
        )
        rows.append(
            {
                "metric": f"{model_name}_estimated_cost_usd_all",
                "value": row["total_estimated_cost_usd"],
            }
        )
    for _, row in all_pairwise.iterrows():
        pair_name = f"{row['weak_model']}__{row['strong_model']}"
        rows.append(
            {
                "metric": f"{pair_name}_oracle_gain_over_weak_all",
                "value": row["oracle_gain_over_weak"],
            }
        )
        rows.append(
            {
                "metric": f"{pair_name}_oracle_strong_call_rate_all",
                "value": row["strong_call_needed_rate_for_oracle"],
            }
        )
    return pd.DataFrame(rows)


def _count_issue(blocked_df: pd.DataFrame, issue_type: str) -> int:
    """Count blocked rows for one issue type."""
    if blocked_df.empty:
        return 0
    return int((blocked_df["issue_type"] == issue_type).sum())


def _write_outputs(
    output_dir: Path,
    baseline_summary_df: pd.DataFrame,
    model_metrics_df: pd.DataFrame,
    pairwise_df: pd.DataFrame,
    sample_outcomes_df: pd.DataFrame,
    blocked_df: pd.DataFrame,
) -> None:
    """Write CSV and JSON analysis outputs."""
    output_dir.mkdir(parents=True, exist_ok=True)
    baseline_summary_df.to_csv(output_dir / "baseline_summary.csv", index=False)
    model_metrics_df.to_csv(output_dir / "model_dataset_metrics.csv", index=False)
    pairwise_df.to_csv(output_dir / "pairwise_opportunity.csv", index=False)
    sample_outcomes_df.to_csv(output_dir / "sample_outcomes.csv", index=False)
    blocked_df.to_csv(output_dir / "blocked_or_failed_samples.csv", index=False)
    summary_records = _records_for_json(baseline_summary_df)
    with (output_dir / "baseline_summary.json").open(
        "w", encoding="utf-8"
    ) as output_file:
        json.dump(summary_records, output_file, indent=2)


def _records_for_json(dataframe: pd.DataFrame) -> list[dict[str, object]]:
    """Convert a dataframe to JSON records with NaN values replaced by None."""
    records: list[dict[str, object]] = []
    for record in dataframe.to_dict(orient="records"):
        cleaned_record: dict[str, object] = {}
        for key, value in record.items():
            cleaned_record[str(key)] = _json_value(value)
        records.append(cleaned_record)
    return records


def _json_value(value: object) -> object:
    """Convert pandas/numpy null scalars into JSON-compatible None."""
    if value is None:
        return None
    if isinstance(value, float) and math.isnan(value):
        return None
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        float_value = float(value)
        if math.isnan(float_value):
            return None
        return float_value
    return value


def _write_plots(
    output_dir: Path,
    model_metrics_df: pd.DataFrame,
    pairwise_df: pd.DataFrame,
    model_names: list[str],
) -> None:
    """Write baseline analysis plots."""
    apply_plot_theme()
    plot_dir = output_dir / "plots"
    dataset_model_metrics = model_metrics_df[
        model_metrics_df["dataset"] != "all"
    ].copy()
    dataset_model_metrics["model_label"] = dataset_model_metrics["model_name"].map(
        model_label
    )
    dataset_model_metrics["dataset_label"] = dataset_model_metrics["dataset"].map(
        dataset_label
    )

    _write_accuracy_plot(plot_dir, dataset_model_metrics, model_names)
    _write_cost_plot(plot_dir, dataset_model_metrics, model_names)
    _write_cost_success_tradeoff_plot(plot_dir, dataset_model_metrics, model_names)
    _write_pairwise_plots(plot_dir, pairwise_df)


def _write_accuracy_plot(
    plot_dir: Path,
    dataset_model_metrics: pd.DataFrame,
    model_names: list[str],
) -> None:
    """Write accuracy by model plot."""
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    sns.barplot(
        data=dataset_model_metrics,
        x="model_label",
        y="accuracy",
        hue="dataset_label",
        order=[model_label(model_name) for model_name in model_names],
        palette={dataset_label(key): color for key, color in DATASET_COLORS.items()},
        ax=ax,
    )
    ax.set_ylim(0, 1)
    ax.yaxis.set_major_formatter(lambda value, _: f"{value:.0%}")
    finalize_axes(ax, "Accuracy by Model", "Model", "Accuracy")
    ax.legend(title="Dataset", loc="upper left", bbox_to_anchor=(1.01, 1.0))
    save_figure(fig, plot_dir / "accuracy_by_model.png")


def _write_cost_plot(
    plot_dir: Path,
    dataset_model_metrics: pd.DataFrame,
    model_names: list[str],
) -> None:
    """Write estimated cost by model plot."""
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    sns.barplot(
        data=dataset_model_metrics,
        x="model_label",
        y="total_estimated_cost_usd",
        hue="dataset_label",
        order=[model_label(model_name) for model_name in model_names],
        palette={dataset_label(key): color for key, color in DATASET_COLORS.items()},
        ax=ax,
    )
    finalize_axes(ax, "Estimated Cost by Model", "Model", "Estimated cost (USD)")
    ax.legend(title="Dataset", loc="upper left", bbox_to_anchor=(1.01, 1.0))
    save_figure(fig, plot_dir / "cost_by_model.png")


def _write_cost_success_tradeoff_plot(
    plot_dir: Path,
    dataset_model_metrics: pd.DataFrame,
    model_names: list[str],
) -> None:
    """Write cost-vs-success scatter plots with one dot per model per dataset."""
    plot_df = dataset_model_metrics.copy()
    plot_df["total_estimated_cost_usd"] = pd.to_numeric(
        plot_df["total_estimated_cost_usd"],
        errors="coerce",
    )
    plot_df["accuracy"] = pd.to_numeric(plot_df["accuracy"], errors="coerce")
    plot_df = plot_df.dropna(subset=["total_estimated_cost_usd", "accuracy"])
    if plot_df.empty:
        LOGGER.warning(
            "skipping cost/success tradeoff plot because no cost rows are available"
        )
        return

    datasets = [
        dataset
        for dataset in sorted(str(value) for value in plot_df["dataset"].unique())
        if not plot_df[plot_df["dataset"] == dataset].empty
    ]
    fig, axes = plt.subplots(
        1,
        len(datasets),
        figsize=(6.2 * len(datasets), 4.8),
        sharey=True,
    )
    axes_list = list(np.atleast_1d(axes))
    plotted_models = set(str(model_name) for model_name in plot_df["model_name"])
    model_order = [
        model_name for model_name in model_names if model_name in plotted_models
    ]
    color_by_model = {
        model_name: MODEL_COLORS.get(model_name, "#475569")
        for model_name in model_order
    }

    for ax, dataset in zip(axes_list, datasets, strict=True):
        dataset_df = plot_df[plot_df["dataset"] == dataset].copy()
        max_cost = float(dataset_df["total_estimated_cost_usd"].max())
        for model_name in model_order:
            model_df = dataset_df[dataset_df["model_name"] == model_name]
            if model_df.empty:
                continue
            row = model_df.iloc[0]
            cost = float(row["total_estimated_cost_usd"])
            accuracy = float(row["accuracy"])
            label_offset = (-8, 5) if _is_right_edge_cost(cost, max_cost) else (6, 5)
            horizontal_alignment = "right" if label_offset[0] < 0 else "left"
            ax.scatter(
                [cost],
                [accuracy],
                s=80,
                color=color_by_model[model_name],
                edgecolor="white",
                linewidth=0.9,
                label=model_label(model_name),
                zorder=3,
            )
            ax.annotate(
                model_label(model_name),
                xy=(cost, accuracy),
                xytext=label_offset,
                textcoords="offset points",
                fontsize=9,
                color="#0F172A",
                ha=horizontal_alignment,
            )
        ax.margins(x=0.08)
        ax.set_ylim(0, 1)
        ax.yaxis.set_major_formatter(lambda value, _: f"{value:.0%}")
        ax.xaxis.set_major_formatter(lambda value, _: _format_usd_tick(value))
        finalize_axes(
            ax,
            f"{dataset_label(dataset)} Cost/Success Tradeoff",
            "Actual generation cost (USD)",
            "Benchmark success",
        )

    handles, labels = axes_list[-1].get_legend_handles_labels()
    if handles:
        by_label = dict(zip(labels, handles, strict=True))
        axes_list[-1].legend(
            by_label.values(),
            by_label.keys(),
            title="Model",
            loc="center left",
            bbox_to_anchor=(1.01, 0.5),
        )
    save_figure(fig, plot_dir / "cost_success_tradeoff.png")


def _write_pairwise_plots(plot_dir: Path, pairwise_df: pd.DataFrame) -> None:
    """Write one stacked count plot per weak/strong pair."""
    dataset_pairwise = pairwise_df[pairwise_df["dataset"] != "all"].copy()
    pairs = (
        dataset_pairwise[["weak_model", "strong_model"]]
        .drop_duplicates()
        .itertuples(index=False, name=None)
    )
    for weak_model, strong_model in pairs:
        pair_df = dataset_pairwise[
            (dataset_pairwise["weak_model"] == weak_model)
            & (dataset_pairwise["strong_model"] == strong_model)
        ]
        if pair_df.empty:
            continue
        fig, ax = plt.subplots(figsize=(8, 4.8))
        bottom_values = [0 for _ in range(len(pair_df))]
        x_labels = [dataset_label(str(dataset)) for dataset in pair_df["dataset"]]
        x_positions = list(range(len(pair_df)))
        for outcome in OUTCOME_COLUMNS:
            values = [int(value) for value in pair_df[outcome]]
            ax.bar(
                x_positions,
                values,
                bottom=bottom_values,
                label=outcome_label(outcome),
                color=OUTCOME_COLORS[outcome],
                width=0.58,
            )
            bottom_values = [
                bottom_value + value
                for bottom_value, value in zip(bottom_values, values, strict=True)
            ]
        ax.set_xticks(x_positions, x_labels)
        title = f"Pairwise Opportunity: {model_label(weak_model)} to {model_label(strong_model)}"
        finalize_axes(ax, title, "Dataset", "Compared samples")
        ax.legend(title="Outcome", loc="upper left", bbox_to_anchor=(1.01, 1.0))
        save_figure(
            fig,
            plot_dir
            / f"pairwise_opportunity_{pair_slug(weak_model, strong_model)}.png",
        )


def _write_report(
    output_dir: Path,
    baseline_summary_df: pd.DataFrame,
    model_metrics_df: pd.DataFrame,
    pairwise_df: pd.DataFrame,
    blocked_df: pd.DataFrame,
) -> None:
    """Write a Markdown analysis report."""
    lines: list[str] = [
        "# Evaluation Baseline Analysis",
        "",
        f"Generated at: {datetime.now(UTC).isoformat()}",
        "",
        "## Summary",
        "",
        _markdown_table(baseline_summary_df),
        "",
        "## Model Accuracy and Cost",
        "",
        _markdown_table(
            model_metrics_df[
                [
                    "dataset",
                    "model_name",
                    "expected_rows",
                    "successful_rows",
                    "failed_or_missing_rows",
                    "accuracy",
                    "total_estimated_cost_usd",
                ]
            ]
        ),
        "",
        "## Pairwise Opportunity",
        "",
        _markdown_table(pairwise_df),
        "",
        "## Blocked or Failed Samples",
        "",
        _blocked_report_section(blocked_df),
        "",
        "## Interpretation",
        "",
        _interpret_pairwise_results(pairwise_df),
        "",
    ]
    with (output_dir / "analysis_report.md").open("w", encoding="utf-8") as output_file:
        output_file.write("\n".join(lines))


def _blocked_report_section(blocked_df: pd.DataFrame) -> str:
    """Return a compact blocked/failed sample report section."""
    if blocked_df.empty:
        return "No blocked or failed rows were detected."
    issue_counts = (
        blocked_df.groupby(["artifact_type", "issue_type"], dropna=False)
        .size()
        .reset_index(name="count")
    )
    return _markdown_table(issue_counts)


def _interpret_pairwise_results(pairwise_df: pd.DataFrame) -> str:
    """Return short routing opportunity interpretation text."""
    all_rows = pairwise_df[pairwise_df["dataset"] == "all"]
    if all_rows.empty:
        return "No aggregate pairwise rows were available for interpretation."

    lines: list[str] = []
    for _, row in all_rows.iterrows():
        weak_model = str(row["weak_model"])
        strong_model = str(row["strong_model"])
        gain = row["oracle_gain_over_weak"]
        call_rate = row["strong_call_needed_rate_for_oracle"]
        n_compared = int(row["n_compared"])
        if gain is None or pd.isna(gain):
            lines.append(
                "- "
                f"{model_label(weak_model)} -> {model_label(strong_model)}: "
                "no comparable samples."
            )
            continue
        if float(gain) > 0.05:
            signal = "strong routing opportunity"
        elif float(gain) > 0.0:
            signal = "limited but positive routing opportunity"
        else:
            signal = "no positive oracle gain in this pilot"
        lines.append(
            "- "
            f"{model_label(weak_model)} -> {model_label(strong_model)}: {signal}; "
            f"oracle gain over weak is {float(gain):.3f} across {n_compared} samples, "
            f"requiring strong calls on {float(call_rate or 0.0):.1%} of comparable samples."
        )
    return "\n".join(lines)


def _markdown_table(dataframe: pd.DataFrame) -> str:
    """Render a small dataframe as a GitHub-flavored Markdown table."""
    if dataframe.empty:
        return "_No rows._"
    columns = [str(column) for column in dataframe.columns]
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    for _, row in dataframe.iterrows():
        values = [_format_markdown_value(row[column]) for column in dataframe.columns]
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def _format_markdown_value(value: object) -> str:
    """Format scalar values for Markdown tables."""
    if value is None or pd.isna(value):
        return ""
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def _publish_latest(run_dir: Path, latest_dir: Path) -> None:
    """Replace the latest analysis snapshot with the completed run output."""
    if latest_dir.exists():
        shutil.rmtree(latest_dir)
    shutil.copytree(run_dir, latest_dir)


def _nullable_sum(series: pd.Series) -> float | None:
    """Return None when all values are missing, otherwise return the numeric sum."""
    numeric_series = pd.to_numeric(series, errors="coerce")
    if int(numeric_series.notna().sum()) == 0:
        return None
    return float(numeric_series.sum())


def _safe_divide(
    numerator: float | int | None, denominator: float | int
) -> float | None:
    """Return numerator / denominator, guarding against empty denominators."""
    if numerator is None or denominator == 0:
        return None
    return float(numerator) / float(denominator)


def _safe_model_name(model_name: str) -> str:
    """Return a stable column-safe model name."""
    return model_name.replace(".", "_").replace("-", "_")


def _format_usd_tick(value: float) -> str:
    """Format a USD axis tick compactly for inference-cost plots."""
    return f"${value:.2f}"


def _is_right_edge_cost(cost: float, max_cost: float) -> bool:
    """Return whether a point label should be drawn left of a right-edge dot."""
    return max_cost > 0.0 and cost >= max_cost * 0.92


def _parse_dataset_args(values: list[str]) -> list[EvaluationDatasetName]:
    """Convert CLI dataset values into enum values."""
    if "all" in values:
        return [EvaluationDatasetName.MMLU, EvaluationDatasetName.GSM8K]
    return [EvaluationDatasetName(value) for value in values]


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for baseline evaluation analysis."""
    settings = get_settings()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=[
            "all",
            EvaluationDatasetName.MMLU.value,
            EvaluationDatasetName.GSM8K.value,
        ],
        default=["all"],
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=list(settings.model_names),
        help="Logical model names to analyze. Defaults to MODEL_NAMES.",
    )
    parser.add_argument(
        "--pairs",
        nargs="+",
        default=None,
        help="Optional weak:strong pair filters, for example ministral-3b:gpt-5.4.",
    )
    return parser.parse_args()


def main() -> None:
    """Run post-inference baseline analysis."""
    configure_logging()
    args = parse_args()
    analyze_eval_results(
        datasets=_parse_dataset_args(args.datasets),
        model_names=list(args.models),
        requested_pairs=parse_model_pair_values(args.pairs),
    )


if __name__ == "__main__":
    main()
