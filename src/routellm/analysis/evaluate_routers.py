"""Evaluate router predictions against cached LLM generations."""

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

from routellm.config import Settings, get_settings
from routellm.dataset.eval.load_eval_dataset import EvaluationDatasetName
from routellm.dataset.train.common import configure_logging
from routellm.llm.eval_prompts import generation_cache_path
from routellm.models import (
    LLMInferenceResult,
    RoutedCurvePoint,
    RouterPrediction,
    RouterSummaryMetrics,
)
from routellm.analysis.router_plot_helpers import (
    curve_label,
    label_from_series_key,
    main_comparison_curve_df,
    main_comparison_summary_df,
    series_key,
)
from routellm.plotting_config import (
    ROUTER_COLORS,
    apply_plot_theme,
    dataset_label,
    finalize_axes,
    model_label,
    pair_slug,
    save_figure,
)
from routellm.routers.pairs import active_model_pairs, parse_model_pair_values
from routellm.routers.random import RANDOM_MULTI_SEED_VARIANT, RANDOM_ROUTER_NAME
from routellm.routers.random.index import is_random_seed_variant
from routellm.utils.jsonl import read_jsonl

LOGGER = logging.getLogger(__name__)
DECILE_TARGETS: tuple[float, ...] = tuple(index / 10 for index in range(0, 11))
APGR_TARGETS: tuple[float, ...] = tuple(index / 10 for index in range(1, 11))


@dataclass(frozen=True)
class RouterEvaluationOutputPaths:
    """Output directories for one router evaluation run."""

    base_dir: Path
    run_dir: Path
    latest_dir: Path


@dataclass(frozen=True)
class ScoredOutcome:
    """One sample with a router score and weak/strong correctness outcomes."""

    sample_id: str
    score_strong: float
    weak_correct: bool
    strong_correct: bool


def evaluate_router_predictions(
    datasets: list[EvaluationDatasetName],
    model_names: list[str],
    requested_pairs: list[tuple[str, str]] | None,
    router_names: list[str] | None,
) -> None:
    """Build router call-performance tables, reports, and plots."""
    settings = get_settings()
    start_time = time.monotonic()
    output_paths = _build_output_paths(settings)
    dataset_values = [dataset.value for dataset in datasets]
    model_pairs = active_model_pairs(model_names, requested_pairs)
    LOGGER.info(
        "starting router evaluation datasets=%s models=%s routers=%s run_dir=%s",
        dataset_values,
        model_names,
        router_names or ["all"],
        output_paths.run_dir,
    )

    groups = _load_scored_groups(
        settings=settings,
        datasets=dataset_values,
        model_names=model_names,
        model_pairs=model_pairs,
        router_names=router_names,
    )
    groups.update(_aggregate_all_dataset_groups(groups))
    curve_rows, summary_rows = _evaluate_groups(groups)
    curve_df = _curve_dataframe(curve_rows)
    summary_df = pd.DataFrame(summary_rows)
    curve_df, summary_df = _append_random_multiseed_rows(curve_df, summary_df)
    improvements_df = _build_improvements(summary_df)

    _write_outputs(
        output_dir=output_paths.run_dir,
        curve_df=curve_df,
        summary_df=summary_df,
        improvements_df=improvements_df,
    )
    _write_plots(
        output_dir=output_paths.run_dir,
        curve_df=curve_df,
        summary_df=summary_df,
    )
    _write_report(
        output_dir=output_paths.run_dir,
        summary_df=summary_df,
        improvements_df=improvements_df,
    )
    _publish_latest(output_paths.run_dir, output_paths.latest_dir)

    elapsed_seconds = time.monotonic() - start_time
    LOGGER.info(
        "finished router evaluation latest_dir=%s elapsed_seconds=%.2f",
        output_paths.latest_dir,
        elapsed_seconds,
    )


def _build_output_paths(settings: Settings) -> RouterEvaluationOutputPaths:
    """Return timestamped and latest output directories."""
    run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    base_dir = settings.data_dir / "analysis" / "router_evaluation"
    return RouterEvaluationOutputPaths(
        base_dir=base_dir,
        run_dir=base_dir / "runs" / run_id,
        latest_dir=base_dir / "latest",
    )


def _load_scored_groups(
    settings: Settings,
    datasets: list[str],
    model_names: list[str],
    model_pairs: list[tuple[str, str]],
    router_names: list[str] | None,
) -> dict[tuple[str, str, str, str, str], list[ScoredOutcome]]:
    """Load predictions and generation correctness into evaluation groups."""
    groups: dict[tuple[str, str, str, str, str], list[ScoredOutcome]] = {}
    allowed_pairs = set(model_pairs)
    for dataset in datasets:
        generation_rows = _load_generation_rows(settings, dataset, model_names)
        for prediction_path in _prediction_paths(settings, dataset, router_names):
            predictions = read_jsonl(prediction_path, RouterPrediction)
            if not predictions:
                LOGGER.warning("empty prediction file path=%s", prediction_path)
                continue
            first_prediction = predictions[0]
            weak_model = first_prediction.weak_model
            strong_model = first_prediction.strong_model
            if (weak_model, strong_model) not in allowed_pairs:
                LOGGER.info(
                    "skipping prediction pair outside active models path=%s pair=%s->%s",
                    prediction_path,
                    weak_model,
                    strong_model,
                )
                continue
            group_key = (
                dataset,
                first_prediction.router_name,
                first_prediction.training_variant,
                weak_model,
                strong_model,
            )
            scored_rows = _score_predictions(
                dataset=dataset,
                predictions=predictions,
                weak_results=generation_rows.get((dataset, weak_model), {}),
                strong_results=generation_rows.get((dataset, strong_model), {}),
            )
            if not scored_rows:
                LOGGER.warning("no comparable prediction rows path=%s", prediction_path)
                continue
            groups[group_key] = scored_rows
            LOGGER.info(
                "loaded router group dataset=%s router=%s variant=%s pair=%s->%s rows=%s",
                dataset,
                first_prediction.router_name,
                first_prediction.training_variant,
                weak_model,
                strong_model,
                len(scored_rows),
            )
    return groups


def _load_generation_rows(
    settings: Settings,
    dataset: str,
    model_names: list[str],
) -> dict[tuple[str, str], dict[str, LLMInferenceResult]]:
    """Load cached generations keyed by dataset/model and sample ID."""
    rows_by_key: dict[tuple[str, str], dict[str, LLMInferenceResult]] = {}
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
        rows_by_key[(dataset, model_name)] = {row.sample_id: row for row in rows}
    return rows_by_key


def _prediction_paths(
    settings: Settings,
    dataset: str,
    router_names: list[str] | None,
) -> list[Path]:
    """Discover prediction JSONL artifacts for a dataset."""
    prediction_root = settings.data_dir / "eval" / "router_predictions" / dataset
    if not prediction_root.exists():
        LOGGER.warning("router prediction directory missing dataset=%s path=%s", dataset, prediction_root)
        return []
    paths = sorted(prediction_root.glob("*/*/*.jsonl"))
    if router_names is None:
        return paths
    allowed = set(router_names)
    return [path for path in paths if path.relative_to(prediction_root).parts[0] in allowed]


def _score_predictions(
    dataset: str,
    predictions: list[RouterPrediction],
    weak_results: dict[str, LLMInferenceResult],
    strong_results: dict[str, LLMInferenceResult],
) -> list[ScoredOutcome]:
    """Join router predictions to cached correctness outcomes."""
    rows_by_sample: dict[str, ScoredOutcome] = {}
    for prediction in predictions:
        if prediction.dataset != dataset:
            LOGGER.warning(
                "skipping prediction with mismatched dataset expected=%s actual=%s sample_id=%s",
                dataset,
                prediction.dataset,
                prediction.sample_id,
            )
            continue
        weak_result = weak_results.get(prediction.sample_id)
        strong_result = strong_results.get(prediction.sample_id)
        if not _is_successful_generation(weak_result) or not _is_successful_generation(
            strong_result
        ):
            continue
        rows_by_sample[prediction.sample_id] = ScoredOutcome(
            sample_id=prediction.sample_id,
            score_strong=prediction.score_strong,
            weak_correct=bool(weak_result.is_correct) if weak_result is not None else False,
            strong_correct=bool(strong_result.is_correct) if strong_result is not None else False,
        )
    return list(rows_by_sample.values())


def _is_successful_generation(row: LLMInferenceResult | None) -> bool:
    """Return whether a generation row is usable for routed evaluation."""
    return row is not None and row.is_correct is not None and bool(row.raw_response.strip())


def _aggregate_all_dataset_groups(
    groups: dict[tuple[str, str, str, str, str], list[ScoredOutcome]],
) -> dict[tuple[str, str, str, str, str], list[ScoredOutcome]]:
    """Aggregate per-dataset groups into all-dataset groups."""
    rows_by_router_key: dict[tuple[str, str, str, str], list[ScoredOutcome]] = {}
    datasets_by_router_key: dict[tuple[str, str, str, str], set[str]] = {}
    for (dataset, router_name, training_variant, weak_model, strong_model), rows in groups.items():
        router_key = (router_name, training_variant, weak_model, strong_model)
        rows_by_router_key.setdefault(router_key, []).extend(rows)
        datasets_by_router_key.setdefault(router_key, set()).add(dataset)

    aggregate_groups: dict[tuple[str, str, str, str, str], list[ScoredOutcome]] = {}
    for router_key, rows in rows_by_router_key.items():
        if not {"mmlu", "gsm8k"}.issubset(datasets_by_router_key[router_key]):
            continue
        router_name, training_variant, weak_model, strong_model = router_key
        key = ("all", router_name, training_variant, weak_model, strong_model)
        aggregate_groups[key] = rows
    return aggregate_groups


def _evaluate_groups(
    groups: dict[tuple[str, str, str, str, str], list[ScoredOutcome]],
) -> tuple[list[RoutedCurvePoint], list[dict[str, object]]]:
    """Evaluate each scored router group."""
    curve_rows: list[RoutedCurvePoint] = []
    summary_rows: list[dict[str, object]] = []
    for key, rows in sorted(groups.items()):
        group_curve_rows, summary_row = _evaluate_one_group(key, rows)
        curve_rows.extend(group_curve_rows)
        summary_rows.append(summary_row)
    return curve_rows, summary_rows


def _evaluate_one_group(
    key: tuple[str, str, str, str, str],
    rows: list[ScoredOutcome],
) -> tuple[list[RoutedCurvePoint], dict[str, object]]:
    """Evaluate one router/dataset/pair group."""
    dataset, router_name, training_variant, weak_model, strong_model = key
    sorted_rows = sorted(rows, key=lambda row: (-row.score_strong, row.sample_id))
    n_rows = len(sorted_rows)
    weak_correct_total = sum(int(row.weak_correct) for row in sorted_rows)
    strong_correct_total = sum(int(row.strong_correct) for row in sorted_rows)
    weak_accuracy = weak_correct_total / n_rows
    strong_accuracy = strong_correct_total / n_rows
    accuracy_gap = strong_accuracy - weak_accuracy
    cumulative_deltas = _cumulative_deltas(sorted_rows)

    curve_rows = [
        _curve_point(
            dataset=dataset,
            router_name=router_name,
            training_variant=training_variant,
            weak_model=weak_model,
            strong_model=strong_model,
            target_strong_call_rate=target,
            n_rows=n_rows,
            weak_correct_total=weak_correct_total,
            weak_accuracy=weak_accuracy,
            strong_accuracy=strong_accuracy,
            accuracy_gap=accuracy_gap,
            cumulative_deltas=cumulative_deltas,
        )
        for target in DECILE_TARGETS
    ]
    exact_pgr_by_rate = _exact_pgr_by_rate(
        n_rows=n_rows,
        weak_correct_total=weak_correct_total,
        accuracy_gap=accuracy_gap,
        cumulative_deltas=cumulative_deltas,
    )
    apgr_trapezoidal = _trapezoidal_apgr(exact_pgr_by_rate)
    cpt_50_exact_point = _cpt_exact(exact_pgr_by_rate, 0.50)
    cpt_80_exact_point = _cpt_exact(exact_pgr_by_rate, 0.80)
    cpt_50_interp = _cpt_interpolated(exact_pgr_by_rate, 0.50)
    cpt_80_interp = _cpt_interpolated(exact_pgr_by_rate, 0.80)
    summary_row = RouterSummaryMetrics(
        dataset=dataset,
        router_name=router_name,
        training_variant=training_variant,
        weak_model=weak_model,
        strong_model=strong_model,
        weak_accuracy=weak_accuracy,
        strong_accuracy=strong_accuracy,
        accuracy_gap=accuracy_gap,
        apgr=apgr_trapezoidal,
        apgr_decile_mean=_decile_mean_apgr(curve_rows),
        apgr_trapezoidal=apgr_trapezoidal,
        cpt_50=cpt_50_interp,
        cpt_50_pgr=None if cpt_50_interp is None else 0.50,
        cpt_50_exact=None if cpt_50_exact_point is None else cpt_50_exact_point[0],
        cpt_50_exact_pgr=None if cpt_50_exact_point is None else cpt_50_exact_point[1],
        cpt_50_interp=cpt_50_interp,
        cpt_80=cpt_80_interp,
        cpt_80_pgr=None if cpt_80_interp is None else 0.80,
        cpt_80_exact=None if cpt_80_exact_point is None else cpt_80_exact_point[0],
        cpt_80_exact_pgr=None if cpt_80_exact_point is None else cpt_80_exact_point[1],
        cpt_80_interp=cpt_80_interp,
        num_samples=n_rows,
    )
    return curve_rows, summary_row.model_dump()


def _cumulative_deltas(rows: list[ScoredOutcome]) -> list[int]:
    """Return cumulative correctness deltas from routing top-k rows to strong."""
    deltas = [0]
    running_delta = 0
    for row in rows:
        running_delta += int(row.strong_correct) - int(row.weak_correct)
        deltas.append(running_delta)
    return deltas


def _curve_point(
    dataset: str,
    router_name: str,
    training_variant: str,
    weak_model: str,
    strong_model: str,
    target_strong_call_rate: float,
    n_rows: int,
    weak_correct_total: int,
    weak_accuracy: float,
    strong_accuracy: float,
    accuracy_gap: float,
    cumulative_deltas: list[int],
) -> RoutedCurvePoint:
    """Build one decile curve point."""
    strong_calls = _target_to_call_count(target_strong_call_rate, n_rows)
    routed_accuracy = (weak_correct_total + cumulative_deltas[strong_calls]) / n_rows
    return RoutedCurvePoint(
        dataset=dataset,
        router_name=router_name,
        training_variant=training_variant,
        weak_model=weak_model,
        strong_model=strong_model,
        target_strong_call_rate=target_strong_call_rate,
        strong_call_rate=strong_calls / n_rows,
        routed_accuracy=routed_accuracy,
        weak_accuracy=weak_accuracy,
        strong_accuracy=strong_accuracy,
        pgr=_pgr(routed_accuracy, weak_accuracy, accuracy_gap),
        num_samples=n_rows,
    )


def _target_to_call_count(target: float, n_rows: int) -> int:
    """Convert a target call rate into a concrete top-k count."""
    return min(n_rows, max(0, int(target * n_rows + 0.5)))


def _exact_pgr_by_rate(
    n_rows: int,
    weak_correct_total: int,
    accuracy_gap: float,
    cumulative_deltas: list[int],
) -> list[tuple[float, float | None]]:
    """Return PGR at every possible strong-call count."""
    weak_accuracy = weak_correct_total / n_rows
    points: list[tuple[float, float | None]] = []
    for strong_calls in range(n_rows + 1):
        routed_accuracy = (weak_correct_total + cumulative_deltas[strong_calls]) / n_rows
        points.append(
            (
                strong_calls / n_rows,
                _pgr(routed_accuracy, weak_accuracy, accuracy_gap),
            )
        )
    return points


def _pgr(
    routed_accuracy: float,
    weak_accuracy: float,
    accuracy_gap: float,
) -> float | None:
    """Compute normalized performance gap recovered."""
    if accuracy_gap == 0.0:
        return None
    return (routed_accuracy - weak_accuracy) / accuracy_gap


def _decile_mean_apgr(curve_rows: list[RoutedCurvePoint]) -> float | None:
    """Compute the legacy decile-mean APGR diagnostic."""
    pgr_values = [
        row.pgr
        for row in curve_rows
        if row.target_strong_call_rate in APGR_TARGETS and row.pgr is not None
    ]
    if len(pgr_values) != len(APGR_TARGETS):
        return None
    return float(sum(pgr_values) / len(pgr_values))


def _cpt_exact(
    exact_pgr_by_rate: list[tuple[float, float | None]],
    target_pgr: float,
) -> tuple[float, float] | None:
    """Return the minimum strong-call rate and actual PGR reaching a target."""
    for strong_call_rate, pgr_value in exact_pgr_by_rate:
        if pgr_value is not None and pgr_value >= target_pgr:
            return strong_call_rate, pgr_value
    return None


def _cpt_interpolated(
    exact_pgr_by_rate: list[tuple[float, float | None]],
    target_pgr: float,
) -> float | None:
    """Return official-style interpolated CPT over the ranked PGR curve."""
    clean_points = [
        (strong_call_rate, pgr_value)
        for strong_call_rate, pgr_value in exact_pgr_by_rate
        if pgr_value is not None
    ]
    if not clean_points:
        return None
    previous_rate, previous_pgr = clean_points[0]
    if previous_pgr >= target_pgr:
        return previous_rate
    for strong_call_rate, pgr_value in clean_points[1:]:
        if pgr_value < target_pgr:
            previous_rate = strong_call_rate
            previous_pgr = pgr_value
            continue
        if pgr_value == previous_pgr:
            return strong_call_rate
        interpolation_fraction = (target_pgr - previous_pgr) / (pgr_value - previous_pgr)
        return previous_rate + interpolation_fraction * (strong_call_rate - previous_rate)
    return None


def _trapezoidal_apgr(
    exact_pgr_by_rate: list[tuple[float, float | None]],
) -> float | None:
    """Compute RouteLLM-style trapezoidal PGR AUC over exact call-rate points."""
    if any(pgr_value is None for _, pgr_value in exact_pgr_by_rate):
        return None
    x_values = np.array([strong_call_rate for strong_call_rate, _ in exact_pgr_by_rate])
    y_values = np.array([float(pgr_value) for _, pgr_value in exact_pgr_by_rate])
    return float(np.trapezoid(y_values, x_values))


def _curve_dataframe(curve_rows: list[RoutedCurvePoint]) -> pd.DataFrame:
    """Convert curve rows to a dataframe."""
    return pd.DataFrame([row.model_dump() for row in curve_rows])


def _build_improvements(summary_df: pd.DataFrame) -> pd.DataFrame:
    """Compare each router summary against the random baseline."""
    rows: list[dict[str, object]] = []
    random_df = summary_df[
        (summary_df["router_name"] == RANDOM_ROUTER_NAME)
        & (summary_df["training_variant"] == RANDOM_MULTI_SEED_VARIANT)
    ]
    if random_df.empty:
        random_df = summary_df[summary_df["router_name"] == RANDOM_ROUTER_NAME]
    for _, row in summary_df.iterrows():
        baseline = random_df[
            (random_df["dataset"] == row["dataset"])
            & (random_df["weak_model"] == row["weak_model"])
            & (random_df["strong_model"] == row["strong_model"])
        ]
        baseline_row = baseline.iloc[0] if not baseline.empty else None
        rows.append(
            {
                "dataset": row["dataset"],
                "router_name": row["router_name"],
                "training_variant": row["training_variant"],
                "weak_model": row["weak_model"],
                "strong_model": row["strong_model"],
                "apgr": row["apgr"],
                "random_apgr": _baseline_value(baseline_row, "apgr"),
                "apgr_delta_over_random": _subtract_nullable(
                    row["apgr"],
                    _baseline_value(baseline_row, "apgr"),
                ),
                "apgr_improvement_over_random": _relative_improvement(
                    row["apgr"],
                    _baseline_value(baseline_row, "apgr"),
                ),
                "cpt_50": row["cpt_50"],
                "random_cpt_50": _baseline_value(baseline_row, "cpt_50"),
                "cpt_50_reduction_vs_random": _subtract_nullable(
                    _baseline_value(baseline_row, "cpt_50"),
                    row["cpt_50"],
                ),
                "cpt_80": row["cpt_80"],
                "random_cpt_80": _baseline_value(baseline_row, "cpt_80"),
                "cpt_80_reduction_vs_random": _subtract_nullable(
                    _baseline_value(baseline_row, "cpt_80"),
                    row["cpt_80"],
                ),
                "num_samples": row["num_samples"],
            }
        )
    return pd.DataFrame(rows)


def _append_random_multiseed_rows(
    curve_df: pd.DataFrame,
    summary_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Append paper-style random mean and 95% CI rows when seed variants exist."""
    if curve_df.empty or summary_df.empty:
        return curve_df, summary_df

    random_seed_curve_df = curve_df[
        (curve_df["router_name"] == RANDOM_ROUTER_NAME)
        & (curve_df["training_variant"].map(lambda value: is_random_seed_variant(str(value))))
    ]
    random_seed_summary_df = summary_df[
        (summary_df["router_name"] == RANDOM_ROUTER_NAME)
        & (summary_df["training_variant"].map(lambda value: is_random_seed_variant(str(value))))
    ]
    if random_seed_curve_df.empty or random_seed_summary_df.empty:
        return curve_df, summary_df

    aggregate_curve_df = _random_aggregate_curve_df(random_seed_curve_df)
    aggregate_summary_df = _random_aggregate_summary_df(random_seed_summary_df)
    return (
        pd.concat([curve_df, aggregate_curve_df], ignore_index=True, sort=False),
        pd.concat([summary_df, aggregate_summary_df], ignore_index=True, sort=False),
    )


def _random_aggregate_curve_df(random_seed_curve_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate random-seed curve points into mean plus confidence intervals."""
    rows: list[dict[str, object]] = []
    group_columns = [
        "dataset",
        "weak_model",
        "strong_model",
        "target_strong_call_rate",
    ]
    for group_key, group_df in random_seed_curve_df.groupby(group_columns, sort=True):
        dataset, weak_model, strong_model, target_strong_call_rate = group_key
        strong_call_rate = float(group_df["strong_call_rate"].mean())
        routed_accuracy_mean, routed_accuracy_low, routed_accuracy_high = _mean_ci(
            group_df["routed_accuracy"]
        )
        pgr_mean, pgr_low, pgr_high = _mean_ci(group_df["pgr"])
        rows.append(
            {
                "dataset": dataset,
                "router_name": RANDOM_ROUTER_NAME,
                "training_variant": RANDOM_MULTI_SEED_VARIANT,
                "weak_model": weak_model,
                "strong_model": strong_model,
                "target_strong_call_rate": target_strong_call_rate,
                "strong_call_rate": strong_call_rate,
                "routed_accuracy": routed_accuracy_mean,
                "routed_accuracy_ci_low": routed_accuracy_low,
                "routed_accuracy_ci_high": routed_accuracy_high,
                "weak_accuracy": float(group_df["weak_accuracy"].iloc[0]),
                "strong_accuracy": float(group_df["strong_accuracy"].iloc[0]),
                "pgr": pgr_mean,
                "pgr_ci_low": pgr_low,
                "pgr_ci_high": pgr_high,
                "num_samples": int(group_df["num_samples"].iloc[0]),
                "num_random_seeds": int(group_df["training_variant"].nunique()),
            }
        )
    return pd.DataFrame(rows)


def _random_aggregate_summary_df(random_seed_summary_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate random-seed summary metrics into mean plus confidence intervals."""
    rows: list[dict[str, object]] = []
    group_columns = ["dataset", "weak_model", "strong_model"]
    for group_key, group_df in random_seed_summary_df.groupby(group_columns, sort=True):
        dataset, weak_model, strong_model = group_key
        apgr_mean, apgr_low, apgr_high = _mean_ci(group_df["apgr"])
        apgr_decile_mean, apgr_decile_low, apgr_decile_high = _mean_ci(
            group_df["apgr_decile_mean"]
        )
        cpt_50_mean, cpt_50_low, cpt_50_high = _mean_ci(group_df["cpt_50"])
        cpt_50_exact_mean, cpt_50_exact_low, cpt_50_exact_high = _mean_ci(
            group_df["cpt_50_exact"]
        )
        cpt_50_interp_mean, cpt_50_interp_low, cpt_50_interp_high = _mean_ci(
            group_df["cpt_50_interp"]
        )
        cpt_80_mean, cpt_80_low, cpt_80_high = _mean_ci(group_df["cpt_80"])
        cpt_80_exact_mean, cpt_80_exact_low, cpt_80_exact_high = _mean_ci(
            group_df["cpt_80_exact"]
        )
        cpt_80_interp_mean, cpt_80_interp_low, cpt_80_interp_high = _mean_ci(
            group_df["cpt_80_interp"]
        )
        rows.append(
            {
                "dataset": dataset,
                "router_name": RANDOM_ROUTER_NAME,
                "training_variant": RANDOM_MULTI_SEED_VARIANT,
                "weak_model": weak_model,
                "strong_model": strong_model,
                "weak_accuracy": float(group_df["weak_accuracy"].iloc[0]),
                "strong_accuracy": float(group_df["strong_accuracy"].iloc[0]),
                "accuracy_gap": float(group_df["accuracy_gap"].iloc[0]),
                "apgr": apgr_mean,
                "apgr_ci_low": apgr_low,
                "apgr_ci_high": apgr_high,
                "apgr_decile_mean": apgr_decile_mean,
                "apgr_decile_mean_ci_low": apgr_decile_low,
                "apgr_decile_mean_ci_high": apgr_decile_high,
                "apgr_trapezoidal": apgr_mean,
                "cpt_50": cpt_50_mean,
                "cpt_50_ci_low": cpt_50_low,
                "cpt_50_ci_high": cpt_50_high,
                "cpt_50_pgr": None,
                "cpt_50_exact": cpt_50_exact_mean,
                "cpt_50_exact_ci_low": cpt_50_exact_low,
                "cpt_50_exact_ci_high": cpt_50_exact_high,
                "cpt_50_exact_pgr": None,
                "cpt_50_interp": cpt_50_interp_mean,
                "cpt_50_interp_ci_low": cpt_50_interp_low,
                "cpt_50_interp_ci_high": cpt_50_interp_high,
                "cpt_80": cpt_80_mean,
                "cpt_80_ci_low": cpt_80_low,
                "cpt_80_ci_high": cpt_80_high,
                "cpt_80_pgr": None,
                "cpt_80_exact": cpt_80_exact_mean,
                "cpt_80_exact_ci_low": cpt_80_exact_low,
                "cpt_80_exact_ci_high": cpt_80_exact_high,
                "cpt_80_exact_pgr": None,
                "cpt_80_interp": cpt_80_interp_mean,
                "cpt_80_interp_ci_low": cpt_80_interp_low,
                "cpt_80_interp_ci_high": cpt_80_interp_high,
                "num_samples": int(group_df["num_samples"].iloc[0]),
                "num_random_seeds": int(group_df["training_variant"].nunique()),
            }
        )
    return pd.DataFrame(rows)


def _mean_ci(series: pd.Series) -> tuple[float | None, float | None, float | None]:
    """Return mean and normal-approximate 95% confidence interval."""
    clean_values = series.dropna().astype(float)
    if clean_values.empty:
        return None, None, None
    mean_value = float(clean_values.mean())
    if len(clean_values) < 2:
        return mean_value, mean_value, mean_value
    standard_error = float(clean_values.std(ddof=1) / math.sqrt(len(clean_values)))
    margin = 1.96 * standard_error
    return mean_value, mean_value - margin, mean_value + margin


def _baseline_value(row: pd.Series | None, column: str) -> object:
    """Return a baseline scalar or None."""
    if row is None:
        return None
    value = row[column]
    if pd.isna(value):
        return None
    return value


def _subtract_nullable(left_value: object, right_value: object) -> float | None:
    """Subtract nullable numeric values."""
    if left_value is None or right_value is None or pd.isna(left_value) or pd.isna(right_value):
        return None
    return float(left_value) - float(right_value)


def _relative_improvement(value: object, baseline_value: object) -> float | None:
    """Return relative improvement over a nonzero baseline."""
    delta = _subtract_nullable(value, baseline_value)
    if delta is None or baseline_value is None or pd.isna(baseline_value):
        return None
    baseline_float = float(baseline_value)
    if baseline_float == 0.0:
        return None
    return delta / baseline_float


def _write_outputs(
    output_dir: Path,
    curve_df: pd.DataFrame,
    summary_df: pd.DataFrame,
    improvements_df: pd.DataFrame,
) -> None:
    """Write router evaluation CSV and JSON outputs."""
    output_dir.mkdir(parents=True, exist_ok=True)
    curve_df.to_csv(output_dir / "curve_points.csv", index=False)
    summary_df.to_csv(output_dir / "summary_metrics.csv", index=False)
    improvements_df.to_csv(output_dir / "router_improvements.csv", index=False)
    _write_grouped_outputs(output_dir, curve_df, summary_df, improvements_df)
    with (output_dir / "summary_metrics.json").open("w", encoding="utf-8") as output_file:
        json.dump(_records_for_json(summary_df), output_file, indent=2)


def _write_grouped_outputs(
    output_dir: Path,
    curve_df: pd.DataFrame,
    summary_df: pd.DataFrame,
    improvements_df: pd.DataFrame,
) -> None:
    """Write dataset- and model-pair-specific result folders."""
    grouped_root = output_dir / "results"
    for dataset, dataset_curve_df in curve_df.groupby("dataset", sort=True):
        dataset_dir = grouped_root / "by_dataset" / str(dataset)
        dataset_dir.mkdir(parents=True, exist_ok=True)
        dataset_curve_df.to_csv(dataset_dir / "curve_points.csv", index=False)
        summary_df[summary_df["dataset"] == dataset].to_csv(
            dataset_dir / "summary_metrics.csv",
            index=False,
        )
        improvements_df[improvements_df["dataset"] == dataset].to_csv(
            dataset_dir / "router_improvements.csv",
            index=False,
        )
    for (weak_model, strong_model), pair_curve_df in curve_df.groupby(
        ["weak_model", "strong_model"],
        sort=True,
    ):
        pair_dir = grouped_root / "by_model_pair" / pair_slug(str(weak_model), str(strong_model))
        pair_dir.mkdir(parents=True, exist_ok=True)
        pair_curve_df.to_csv(pair_dir / "curve_points.csv", index=False)
        pair_summary_df = summary_df[
            (summary_df["weak_model"] == weak_model)
            & (summary_df["strong_model"] == strong_model)
        ]
        pair_summary_df.to_csv(pair_dir / "summary_metrics.csv", index=False)
        pair_improvements_df = improvements_df[
            (improvements_df["weak_model"] == weak_model)
            & (improvements_df["strong_model"] == strong_model)
        ]
        pair_improvements_df.to_csv(pair_dir / "router_improvements.csv", index=False)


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
    curve_df: pd.DataFrame,
    summary_df: pd.DataFrame,
) -> None:
    """Write call-performance and APGR plots."""
    if curve_df.empty:
        return
    apply_plot_theme()
    plot_dir = output_dir / "plots"
    main_curve_df = main_comparison_curve_df(curve_df)
    main_summary_df = main_comparison_summary_df(summary_df)
    _write_call_performance_plots(plot_dir, main_curve_df)
    _write_dataset_comparison_plots(plot_dir, main_curve_df)
    _write_model_pair_comparison_plots(plot_dir, main_curve_df)
    _write_sw_variant_comparison_plots(plot_dir, curve_df)
    _write_mf_variant_comparison_plots(plot_dir, curve_df)
    _write_bert_variant_comparison_plots(plot_dir, curve_df)
    _write_apgr_area_plots(plot_dir, curve_df, summary_df)
    _write_apgr_summary_plot(plot_dir, main_summary_df)

def _write_call_performance_plots(plot_dir: Path, curve_df: pd.DataFrame) -> None:
    """Write one PGR curve plot per dataset and weak/strong pair."""
    for (dataset, weak_model, strong_model), pair_df in curve_df.groupby(
        ["dataset", "weak_model", "strong_model"],
        sort=True,
    ):
        fig, ax = plt.subplots(figsize=(7.2, 4.6))
        title = (
            f"{dataset_label(str(dataset))}: "
            f"{model_label(str(weak_model))} to {model_label(str(strong_model))}"
        )
        _plot_curve_panel(
            ax=ax,
            pair_df=pair_df,
            dataset=str(dataset),
            weak_model=str(weak_model),
            strong_model=str(strong_model),
            title=title,
            show_legend=True,
        )
        save_figure(
            fig,
            plot_dir
            / "by_dataset"
            / str(dataset)
            / f"call_performance_{pair_slug(str(weak_model), str(strong_model))}.png",
        )
        fig, ax = plt.subplots(figsize=(7.2, 4.6))
        _plot_curve_panel(
            ax=ax,
            pair_df=pair_df,
            dataset=str(dataset),
            weak_model=str(weak_model),
            strong_model=str(strong_model),
            title=title,
            show_legend=True,
        )
        save_figure(
            fig,
            plot_dir
            / "by_model_pair"
            / pair_slug(str(weak_model), str(strong_model))
            / f"call_performance_{dataset}.png",
        )


def _write_dataset_comparison_plots(plot_dir: Path, curve_df: pd.DataFrame) -> None:
    """Write side-by-side MMLU/GSM8K plots for each model pair."""
    base_datasets = [
        dataset
        for dataset in ("gsm8k", "mmlu")
        if dataset in set(str(value) for value in curve_df["dataset"].unique())
    ]
    if not base_datasets:
        return
    for (weak_model, strong_model), pair_df in curve_df[
        curve_df["dataset"].isin(base_datasets)
    ].groupby(["weak_model", "strong_model"], sort=True):
        fig, axes = plt.subplots(
            1,
            len(base_datasets),
            figsize=(6.4 * len(base_datasets), 4.6),
            sharey=True,
        )
        axes_list = list(np.atleast_1d(axes))
        for ax, dataset in zip(axes_list, base_datasets, strict=True):
            dataset_df = pair_df[pair_df["dataset"] == dataset]
            _plot_curve_panel(
                ax=ax,
                pair_df=dataset_df,
                dataset=dataset,
                weak_model=str(weak_model),
                strong_model=str(strong_model),
                title=dataset_label(dataset),
                show_legend=ax is axes_list[-1],
            )
        _synchronize_y_limits(axes_list)
        save_figure(
            fig,
            plot_dir
            / "comparisons"
            / "datasets"
            / f"{pair_slug(str(weak_model), str(strong_model))}.png",
        )


def _write_model_pair_comparison_plots(plot_dir: Path, curve_df: pd.DataFrame) -> None:
    """Write side-by-side model-pair plots for each dataset."""
    for dataset, dataset_df in curve_df.groupby("dataset", sort=True):
        pairs = list(
            dataset_df[["weak_model", "strong_model"]]
            .drop_duplicates()
            .itertuples(index=False, name=None)
        )
        if not pairs:
            continue
        fig, axes = plt.subplots(1, len(pairs), figsize=(5.4 * len(pairs), 4.6))
        axes_list = list(np.atleast_1d(axes))
        for ax, (weak_model, strong_model) in zip(axes_list, pairs, strict=True):
            pair_df = dataset_df[
                (dataset_df["weak_model"] == weak_model)
                & (dataset_df["strong_model"] == strong_model)
            ]
            title = f"{model_label(str(weak_model))} to {model_label(str(strong_model))}"
            _plot_curve_panel(
                ax=ax,
                pair_df=pair_df,
                dataset=str(dataset),
                weak_model=str(weak_model),
                strong_model=str(strong_model),
                title=title,
                show_legend=ax is axes_list[-1],
            )
        save_figure(
            fig,
            plot_dir / "comparisons" / "model_pairs" / f"{dataset}.png",
        )


def _write_sw_variant_comparison_plots(plot_dir: Path, curve_df: pd.DataFrame) -> None:
    """Write Random vs SW Ranking vs SW Ranking (A) variant comparison plots."""
    _write_router_variant_comparison_plots(
        plot_dir=plot_dir,
        curve_df=curve_df,
        router_name="sw_ranking",
        output_folder="sw_training_variants",
        title_router_label="SW Ranking",
    )


def _write_mf_variant_comparison_plots(plot_dir: Path, curve_df: pd.DataFrame) -> None:
    """Write Random vs MF vs MF (A) variant comparison plots."""
    _write_router_variant_comparison_plots(
        plot_dir=plot_dir,
        curve_df=curve_df,
        router_name="matrix_factorization",
        output_folder="mf_training_variants",
        title_router_label="Matrix Factorization",
    )


def _write_bert_variant_comparison_plots(plot_dir: Path, curve_df: pd.DataFrame) -> None:
    """Write Random vs BERT vs BERT (A) variant comparison plots."""
    _write_router_variant_comparison_plots(
        plot_dir=plot_dir,
        curve_df=curve_df,
        router_name="bert",
        output_folder="bert_training_variants",
        title_router_label="BERT",
    )


def _write_router_variant_comparison_plots(
    plot_dir: Path,
    curve_df: pd.DataFrame,
    router_name: str,
    output_folder: str,
    title_router_label: str,
) -> None:
    """Write random-vs-base-vs-augmented comparison plots for one learned router."""
    augmented_variants = {"mmlu": "arena_gold", "gsm8k": "arena_judge"}
    for dataset, augmented_variant in augmented_variants.items():
        dataset_df = _variant_comparison_df(
            curve_df=curve_df,
            dataset=dataset,
            router_name=router_name,
            augmented_variant=augmented_variant,
        )
        if dataset_df.empty:
            continue
        for (weak_model, strong_model), pair_df in dataset_df.groupby(
            ["weak_model", "strong_model"],
            sort=True,
        ):
            fig, ax = plt.subplots(figsize=(7.2, 4.6))
            _plot_curve_panel(
                ax=ax,
                pair_df=pair_df,
                dataset=dataset,
                weak_model=str(weak_model),
                strong_model=str(strong_model),
                title=(
                    f"{dataset_label(dataset)}: {title_router_label} Training Data, "
                    f"{model_label(str(weak_model))} to {model_label(str(strong_model))}"
                ),
                show_legend=True,
            )
            save_figure(
                fig,
                plot_dir
                / "comparisons"
                / output_folder
                / dataset
                / f"{pair_slug(str(weak_model), str(strong_model))}.png",
            )


def _variant_comparison_df(
    curve_df: pd.DataFrame,
    dataset: str,
    router_name: str,
    augmented_variant: str,
) -> pd.DataFrame:
    """Return Random plus base/augmented rows for one router and dataset."""
    return curve_df[
        (curve_df["dataset"] == dataset)
        & (
            (
                (curve_df["router_name"] == RANDOM_ROUTER_NAME)
                & (curve_df["training_variant"] == RANDOM_MULTI_SEED_VARIANT)
            )
            | (
                (curve_df["router_name"] == router_name)
                & (curve_df["training_variant"].isin(["arena", augmented_variant]))
            )
        )
    ]


def _synchronize_y_limits(axes: list[plt.Axes]) -> None:
    """Apply one y-limit range across comparable panels."""
    y_lims = [ax.get_ylim() for ax in axes if ax.has_data()]
    if not y_lims:
        return
    lower = min(limit[0] for limit in y_lims)
    upper = max(limit[1] for limit in y_lims)
    for ax in axes:
        if ax.has_data():
            ax.set_ylim(lower, upper)


def _write_apgr_area_plots(
    plot_dir: Path,
    curve_df: pd.DataFrame,
    summary_df: pd.DataFrame,
) -> None:
    """Write APGR area plots for each router/dataset/model-pair curve."""
    for (
        dataset,
        weak_model,
        strong_model,
        router_name,
        training_variant,
    ), router_df in curve_df.groupby(
        ["dataset", "weak_model", "strong_model", "router_name", "training_variant"],
        sort=True,
    ):
        if str(router_name) == "oracle":
            continue
        if str(router_name) == RANDOM_ROUTER_NAME and is_random_seed_variant(
            str(training_variant)
        ):
            continue
        fig, ax = plt.subplots(figsize=(7, 4.6))
        summary_row = _summary_row(
            summary_df=summary_df,
            dataset=str(dataset),
            router_name=str(router_name),
            training_variant=str(training_variant),
            weak_model=str(weak_model),
            strong_model=str(strong_model),
        )
        _plot_apgr_area_panel(
            ax=ax,
            router_df=router_df,
            summary_row=summary_row,
            dataset=str(dataset),
            weak_model=str(weak_model),
            strong_model=str(strong_model),
            router_name=str(router_name),
            training_variant=str(training_variant),
            title=(
                f"{dataset_label(str(dataset))}: "
                f"{curve_label(str(router_name), str(training_variant))}, "
                f"{model_label(str(weak_model))} to {model_label(str(strong_model))}"
            ),
        )
        save_figure(
            fig,
            plot_dir
            / "apgr_area"
            / "by_dataset"
            / str(dataset)
            / pair_slug(str(weak_model), str(strong_model))
            / f"{router_name}_{training_variant}.png",
        )


def _plot_curve_panel(
    ax: plt.Axes,
    pair_df: pd.DataFrame,
    dataset: str,
    weak_model: str,
    strong_model: str,
    title: str,
    show_legend: bool,
) -> None:
    """Draw one paper-style call-performance panel."""
    del dataset
    if pair_df.empty:
        ax.set_axis_off()
        return
    palette = _series_palette(pair_df)
    for (router_name, training_variant), router_df in pair_df.groupby(
        ["router_name", "training_variant"],
        sort=True,
    ):
        ordered_df = router_df.sort_values("strong_call_rate")
        plot_series_key = series_key(str(router_name), str(training_variant))
        if _has_ci_band(ordered_df, "pgr"):
            ax.fill_between(
                ordered_df["strong_call_rate"].to_numpy(dtype=float),
                ordered_df["pgr_ci_low"].to_numpy(dtype=float),
                ordered_df["pgr_ci_high"].to_numpy(dtype=float),
                color=palette[plot_series_key],
                alpha=0.16,
                linewidth=0,
                zorder=1,
            )
        ax.plot(
            ordered_df["strong_call_rate"],
            ordered_df["pgr"],
            marker="o",
            markersize=3.5,
            linewidth=1.8,
            color=palette[plot_series_key],
            label=curve_label(str(router_name), str(training_variant)),
            zorder=2,
        )
    _add_model_reference_lines(ax, weak_model, strong_model)
    _format_curve_axes(ax, title, weak_model, strong_model)
    if show_legend:
        ax.legend(title="", loc="lower right", frameon=True)
    else:
        legend = ax.get_legend()
        if legend is not None:
            legend.remove()


def _plot_apgr_area_panel(
    ax: plt.Axes,
    router_df: pd.DataFrame,
    summary_row: pd.Series | None,
    dataset: str,
    weak_model: str,
    strong_model: str,
    router_name: str,
    training_variant: str,
    title: str,
) -> None:
    """Draw one APGR shaded-area panel."""
    del dataset
    ordered_df = router_df.sort_values("strong_call_rate")
    cpt_point = _cpt_plot_point(ordered_df, summary_row)
    x_values, y_values = _apgr_curve_values(ordered_df, cpt_point)
    plot_series_key = series_key(router_name, training_variant)
    color = _series_palette(ordered_df)[plot_series_key]
    ax.fill_between(x_values, 0.0, y_values, color=color, alpha=0.25, linewidth=0)
    ax.plot(
        x_values,
        y_values,
        marker="o",
        markersize=3.5,
        linewidth=1.9,
        color=color,
        label=curve_label(router_name, training_variant),
    )
    _add_model_reference_lines(ax, weak_model, strong_model)
    _add_cpt_reference(ax, cpt_point)
    _format_curve_axes(ax, title, weak_model, strong_model, cpt_point)
    apgr_value = None if summary_row is None else summary_row.get("apgr")
    if apgr_value is not None and not pd.isna(apgr_value):
        ax.text(
            0.60,
            0.36,
            f"APGR = {float(apgr_value):.2f}",
            transform=ax.transAxes,
            fontsize=11,
            color="#0F172A",
        )
    ax.legend(title="", loc="lower right", frameon=True)


def _has_ci_band(dataframe: pd.DataFrame, metric: str) -> bool:
    """Return whether a dataframe has usable CI bounds for a metric."""
    low_column = f"{metric}_ci_low"
    high_column = f"{metric}_ci_high"
    return (
        low_column in dataframe.columns
        and high_column in dataframe.columns
        and dataframe[low_column].notna().any()
        and dataframe[high_column].notna().any()
    )


def _apgr_curve_values(
    ordered_df: pd.DataFrame,
    cpt_point: tuple[float, float] | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return plotted APGR values with the exact CPT point inserted."""
    x_values = ordered_df["strong_call_rate"].to_numpy(dtype=float).copy()
    y_values = ordered_df["pgr"].fillna(0.0).to_numpy(dtype=float).copy()
    if cpt_point is None:
        return x_values, y_values

    cpt_x, cpt_y = cpt_point
    matching_indexes = np.where(np.isclose(x_values, cpt_x))[0]
    if len(matching_indexes) > 0:
        y_values[matching_indexes[0]] = cpt_y
        return x_values, y_values

    insert_index = int(np.searchsorted(x_values, cpt_x))
    return (
        np.insert(x_values, insert_index, cpt_x),
        np.insert(y_values, insert_index, cpt_y),
    )


def _summary_row(
    summary_df: pd.DataFrame,
    dataset: str,
    router_name: str,
    training_variant: str,
    weak_model: str,
    strong_model: str,
) -> pd.Series | None:
    """Return the summary row for a plotted router curve."""
    matching_df = summary_df[
        (summary_df["dataset"] == dataset)
        & (summary_df["router_name"] == router_name)
        & (summary_df["training_variant"] == training_variant)
        & (summary_df["weak_model"] == weak_model)
        & (summary_df["strong_model"] == strong_model)
    ]
    if matching_df.empty:
        return None
    return matching_df.iloc[0]


def _add_model_reference_lines(ax: plt.Axes, weak_model: str, strong_model: str) -> None:
    """Add weak-only and strong-only dashed reference lines."""
    del weak_model, strong_model
    ax.axhline(0.0, color="#8A8A8A", linestyle="--", linewidth=1.1, zorder=0)
    ax.axhline(1.0, color="#DC2626", linestyle="--", linewidth=1.1, zorder=0)


def _cpt_plot_point(
    ordered_df: pd.DataFrame,
    summary_row: pd.Series | None,
) -> tuple[float, float] | None:
    """Return the plotted router-curve point at CPT(50%)."""
    if summary_row is None:
        return None
    cpt_50 = summary_row.get("cpt_50")
    cpt_50_pgr = summary_row.get("cpt_50_pgr")
    if (
        cpt_50 is None
        or pd.isna(cpt_50)
        or cpt_50_pgr is None
        or pd.isna(cpt_50_pgr)
    ):
        return None
    return float(cpt_50), float(cpt_50_pgr)


def _add_cpt_reference(ax: plt.Axes, cpt_point: tuple[float, float] | None) -> None:
    """Add CPT(50%) guide segments to an APGR panel when available."""
    if cpt_point is None:
        return
    cpt_x, cpt_y = cpt_point
    ax.plot([0.0, cpt_x], [cpt_y, cpt_y], color="#16A34A", linestyle="--", linewidth=1.0)
    ax.plot([cpt_x, cpt_x], [0.0, cpt_y], color="#16A34A", linestyle="--", linewidth=1.0)
    ax.scatter([cpt_x], [cpt_y], color="#16A34A", s=28, zorder=5)


def _format_curve_axes(
    ax: plt.Axes,
    title: str,
    weak_model: str,
    strong_model: str,
    cpt_point: tuple[float, float] | None = None,
) -> None:
    """Apply paper-style axis formatting to one curve panel."""
    ax.set_xlim(-0.02, 1.02)
    pgr_values = [
        value
        for line in ax.lines
        for value in line.get_ydata()
        if value is not None and not pd.isna(value)
    ]
    max_y = max([1.05, *[float(value) for value in pgr_values]]) + 0.04
    min_y = min([-0.05, *[float(value) for value in pgr_values]]) - 0.02
    ax.set_ylim(min_y, max_y)
    ax.set_xticks(np.linspace(0, 1, 6))
    ax.xaxis.set_major_formatter(lambda value, _: f"{value:.0%}")
    y_ticks = [0.0, 1.0]
    y_tick_labels = [model_label(weak_model), model_label(strong_model)]
    if cpt_point is not None:
        cpt_y = cpt_point[1]
        insert_index = 1 if cpt_y < 1.0 else 2
        y_ticks.insert(insert_index, cpt_y)
        y_tick_labels.insert(insert_index, "CPT(50%)")
    ax.set_yticks(y_ticks)
    ax.set_yticklabels(y_tick_labels)
    ax.set_xlabel(f"% Calls to {model_label(strong_model)}")
    ax.set_ylabel("")
    finalize_axes(ax, title, f"% Calls to {model_label(strong_model)}", "")


def _write_apgr_summary_plot(plot_dir: Path, summary_df: pd.DataFrame) -> None:
    """Write APGR comparison by router and dataset."""
    if summary_df.empty:
        return
    fig, ax = plt.subplots(figsize=(9, 5))
    all_summary_df = summary_df[summary_df["dataset"] == "all"]
    all_has_learned_router = not all_summary_df[
        ~all_summary_df["router_name"].isin(["random", "oracle"])
    ].empty
    if not all_summary_df.empty and all_has_learned_router:
        plot_df = all_summary_df.copy()
    else:
        plot_df = summary_df[summary_df["dataset"].isin(["mmlu", "gsm8k"])].copy()
    plot_df = plot_df[plot_df["router_name"] != "oracle"].copy()
    if plot_df.empty:
        plt.close(fig)
        return
    plot_df["dataset_label"] = plot_df["dataset"].map(dataset_label)
    plot_df["router_label"] = plot_df.apply(
        lambda row: curve_label(str(row["router_name"]), str(row["training_variant"])),
        axis=1,
    )
    plot_df["pair_label"] = plot_df.apply(
        lambda row: f"{model_label(str(row['weak_model']))} -> {model_label(str(row['strong_model']))}",
        axis=1,
    )
    plot_df["series_key"] = plot_df.apply(
        lambda row: series_key(str(row["router_name"]), str(row["training_variant"])),
        axis=1,
    )
    palette = _series_palette(plot_df)
    sns.barplot(
        data=plot_df,
        x="pair_label",
        y="apgr",
        hue="series_key",
        palette=palette,
        ax=ax,
    )
    ax.yaxis.set_major_formatter(lambda value, _: f"{value:.0%}")
    finalize_axes(ax, "APGR by Router and Pair", "Weak/strong pair", "APGR")
    ax.tick_params(axis="x", rotation=20)
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(
        handles,
        [label_from_series_key(label) for label in labels],
        title="Router",
        loc="upper left",
        bbox_to_anchor=(1.01, 1.0),
    )
    save_figure(fig, plot_dir / "apgr_by_router_pair.png")


def _series_palette(dataframe: pd.DataFrame) -> dict[str, str]:
    """Return a plotting palette keyed by router plus training variant."""
    fallback_colors = sns.color_palette("tab10").as_hex()
    palette: dict[str, str] = {}
    plot_series_keys = sorted(
        {
            series_key(str(row["router_name"]), str(row["training_variant"]))
            for _, row in dataframe.iterrows()
        }
    )
    for index, plot_series_key in enumerate(plot_series_keys):
        router_name = plot_series_key.split(":", maxsplit=1)[0]
        palette[plot_series_key] = ROUTER_COLORS.get(
            plot_series_key,
            ROUTER_COLORS.get(router_name, fallback_colors[index % len(fallback_colors)]),
        )
    return palette


def _write_report(
    output_dir: Path,
    summary_df: pd.DataFrame,
    improvements_df: pd.DataFrame,
) -> None:
    """Write a Markdown report for router evaluation."""
    report_summary_df = main_comparison_summary_df(summary_df)
    report_improvements_df = improvements_df[
        improvements_df.apply(
            lambda row: (
                row["router_name"] != RANDOM_ROUTER_NAME
                or row["training_variant"] == RANDOM_MULTI_SEED_VARIANT
            ),
            axis=1,
        )
    ]
    lines = [
        "# Router Evaluation",
        "",
        f"Generated at: {datetime.now(UTC).isoformat()}",
        "",
        "## Summary Metrics",
        "",
        _markdown_table(report_summary_df),
        "",
        "## Improvement over Random",
        "",
        _markdown_table(report_improvements_df),
        "",
        "## Metric Notes",
        "",
        "APGR is computed as the normalized trapezoidal area under the PGR curve over strong-call rates [0, 1], matching the RouteLLM AUC-style implementation. The previous decile mean is retained only as a diagnostic when present. `cpt_50` and `cpt_80` use interpolated CPT over the ranked curve; exact first-reaching call rates are retained as `cpt_50_exact` and `cpt_80_exact`.",
        "",
    ]
    with (output_dir / "router_evaluation_report.md").open("w", encoding="utf-8") as output_file:
        output_file.write("\n".join(lines))


def _markdown_table(dataframe: pd.DataFrame) -> str:
    """Render a dataframe as a GitHub-flavored Markdown table."""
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


def _parse_dataset_args(values: list[str]) -> list[EvaluationDatasetName]:
    """Convert CLI dataset values into enum values."""
    if "all" in values:
        return [EvaluationDatasetName.MMLU, EvaluationDatasetName.GSM8K]
    return [EvaluationDatasetName(value) for value in values]


def _parse_router_args(values: list[str]) -> list[str] | None:
    """Convert CLI router values into optional router filters."""
    if "all" in values:
        return None
    return values


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for router evaluation."""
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
        help="Logical model names to evaluate. Defaults to MODEL_NAMES.",
    )
    parser.add_argument(
        "--pairs",
        nargs="+",
        default=None,
        help="Optional weak:strong pair filters, for example ministral-3b:gpt-5.4.",
    )
    parser.add_argument(
        "--routers",
        nargs="+",
        default=["all"],
        help="Router names to evaluate, or all discovered prediction caches.",
    )
    return parser.parse_args()


def main() -> None:
    """Run router evaluation."""
    configure_logging()
    args = parse_args()
    evaluate_router_predictions(
        datasets=_parse_dataset_args(args.datasets),
        model_names=list(args.models),
        requested_pairs=parse_model_pair_values(args.pairs),
        router_names=_parse_router_args(args.routers),
    )


if __name__ == "__main__":
    main()
