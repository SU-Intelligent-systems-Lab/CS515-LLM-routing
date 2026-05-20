"""Build final report plot, table, and source-result artifacts."""

from __future__ import annotations

import shutil
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from routellm.config import get_settings
from routellm.plotting_config import (
    MODEL_COLORS,
    ROUTER_COLORS,
    apply_plot_theme,
    dataset_label,
    finalize_axes,
    model_label,
    save_figure,
)


@dataclass(frozen=True)
class ReportPaths:
    """Filesystem locations used by the report asset build."""

    report_dir: Path
    plot_dir: Path
    table_dir: Path
    source_dir: Path
    router_eval_dir: Path
    router_diag_dir: Path
    baseline_dir: Path


@dataclass(frozen=True)
class CurveSpec:
    """One router curve to include in a report figure."""

    router_name: str
    training_variant: str
    label: str


MODEL_ORDER: tuple[str, ...] = (
    "ministral-3b",
    "gpt-5.4-nano",
    "gpt-5.4-mini",
    "gpt-5.4",
)

ROLES: dict[str, str] = {
    "ministral-3b": "Practical weak model",
    "gpt-5.4-nano": "Low-cost same-family weak model",
    "gpt-5.4-mini": "Same-family weak model",
    "gpt-5.4": "Strong model",
}

TRAINING_LABELS: dict[str, str] = {
    "arena": "D_arena",
    "arena_gold": "D_arena + D_gold",
    "arena_judge": "D_arena + D_judge",
    "multi_seed_mean": "Random",
    "none": "Random",
}

METHOD_LABELS: dict[str, str] = {
    "random": "Random",
    "bert": "BERT",
    "matrix_factorization": "Matrix Factorization",
    "sw_ranking": "SW Ranking",
    "oracle": "Oracle",
}

REPORT_ROUTER_COLORS: dict[str, str] = {
    "random": "#64748B",
    "sw_ranking": "#2563EB",
    "matrix_factorization": "#059669",
    "bert": "#DB2777",
}

SOURCE_FILES: tuple[tuple[str, str], ...] = (
    ("router_evaluation/latest/summary_metrics.csv", "router_summary_metrics.csv"),
    ("router_evaluation/latest/router_improvements.csv", "router_improvements.csv"),
    ("router_evaluation/latest/curve_points.csv", "router_curve_points.csv"),
    (
        "router_evaluation/latest/router_evaluation_report.md",
        "router_evaluation_report.md",
    ),
    ("router_diagnostics/latest/diagnosis_report.md", "router_diagnostics_report.md"),
    ("router_diagnostics/latest/benchmark_similarity.csv", "benchmark_similarity.csv"),
    ("router_diagnostics/latest/embedding_summary.csv", "embedding_summary.csv"),
    (
        "router_diagnostics/latest/similarity_weight_summary.csv",
        "similarity_weight_summary.csv",
    ),
    ("eval_baselines/latest/baseline_summary.csv", "baseline_summary.csv"),
    ("eval_baselines/latest/model_dataset_metrics.csv", "model_dataset_metrics.csv"),
    ("eval_baselines/latest/pairwise_opportunity.csv", "pairwise_opportunity.csv"),
)


def main() -> None:
    """Create all finalized report artifacts under data/report."""
    paths = _paths()
    _prepare_directories(paths)
    _copy_source_results(paths)

    summary_df = pd.read_csv(paths.router_eval_dir / "summary_metrics.csv")
    improvements_df = pd.read_csv(paths.router_eval_dir / "router_improvements.csv")
    curve_df = pd.read_csv(paths.router_eval_dir / "curve_points.csv")
    model_metrics_df = pd.read_csv(paths.baseline_dir / "model_dataset_metrics.csv")

    apply_plot_theme()
    _write_pipeline_plot(paths)
    _write_accuracy_cost_plot(paths, model_metrics_df)
    _write_curve_plot(
        paths=paths,
        curve_df=curve_df,
        dataset="mmlu",
        weak_model="ministral-3b",
        strong_model="gpt-5.4",
        specs=(
            CurveSpec("random", "multi_seed_mean", "Random mean"),
            CurveSpec("sw_ranking", "arena_gold", "SW Ranking (A)"),
            CurveSpec(
                "matrix_factorization",
                "arena_gold",
                "Matrix Factorization (A)",
            ),
            CurveSpec("bert", "arena_gold", "BERT (A)"),
        ),
        title="MMLU routing: Ministral 3B to GPT-5.4",
        output_name="figure_03_mmlu_ministral3b_to_gpt54_main_curve.png",
    )
    _write_curve_plot(
        paths=paths,
        curve_df=curve_df,
        dataset="mmlu",
        weak_model="gpt-5.4-mini",
        strong_model="gpt-5.4",
        specs=(
            CurveSpec("random", "multi_seed_mean", "Random mean"),
            CurveSpec("bert", "arena_gold", "BERT (A)"),
            CurveSpec("sw_ranking", "arena", "SW Ranking (base)"),
            CurveSpec("sw_ranking", "arena_gold", "SW Ranking (A)"),
        ),
        title="MMLU routing: GPT-5.4 Mini to GPT-5.4",
        output_name="figure_04_mmlu_mini_to_gpt54_best_case_curve.png",
    )
    table_05_df = _write_mmlu_transfer_summary_table(paths, improvements_df)
    _write_best_router_bar_plot(paths, table_05_df)
    _write_dataset_transfer_comparison_plot(paths, curve_df)
    _write_apgr_area_plot(
        paths=paths,
        curve_df=curve_df,
        summary_df=summary_df,
        dataset="mmlu",
        weak_model="ministral-3b",
        strong_model="gpt-5.4",
        spec=CurveSpec("bert", "arena_gold", "BERT (A)"),
        title="MMLU APGR: BERT (A), Ministral 3B to GPT-5.4",
        output_name="figure_07_mmlu_ministral3b_to_gpt54_bert_apgr.png",
    )

    _write_base_model_table(paths, model_metrics_df)
    _write_routing_opportunity_table(paths, summary_df)
    _write_pair_result_table(
        paths=paths,
        improvements_df=improvements_df,
        dataset="mmlu",
        weak_model="ministral-3b",
        strong_model="gpt-5.4",
        augmented_variant="arena_gold",
        output_stem="table_03_mmlu_ministral3b_to_gpt54",
    )
    _write_pair_result_table(
        paths=paths,
        improvements_df=improvements_df,
        dataset="mmlu",
        weak_model="gpt-5.4-mini",
        strong_model="gpt-5.4",
        augmented_variant="arena_gold",
        output_stem="table_04_mmlu_mini_to_gpt54",
    )
    _write_pair_result_table(
        paths=paths,
        improvements_df=improvements_df,
        dataset="gsm8k",
        weak_model="ministral-3b",
        strong_model="gpt-5.4",
        augmented_variant="arena_judge",
        output_stem="table_06_gsm8k_ministral3b_to_gpt54",
    )
    _write_paper_style_mmlu_table(paths, summary_df, improvements_df)
    _write_trend_comparison_table(paths)
    benchmark_similarity_df = pd.read_csv(paths.router_diag_dir / "benchmark_similarity.csv")
    _write_similarity_benchmark_table(paths, benchmark_similarity_df)
    _write_readme(paths)


def _paths() -> ReportPaths:
    settings = get_settings()
    analysis_dir = settings.data_dir / "analysis"
    report_dir = settings.data_dir / "report"
    return ReportPaths(
        report_dir=report_dir,
        plot_dir=report_dir / "plots",
        table_dir=report_dir / "tables",
        source_dir=report_dir / "source_results",
        router_eval_dir=analysis_dir / "router_evaluation" / "latest",
        router_diag_dir=analysis_dir / "router_diagnostics" / "latest",
        baseline_dir=analysis_dir / "eval_baselines" / "latest",
    )


def _prepare_directories(paths: ReportPaths) -> None:
    for directory in (
        paths.report_dir,
        paths.plot_dir,
        paths.table_dir,
        paths.source_dir,
    ):
        directory.mkdir(parents=True, exist_ok=True)


def _copy_source_results(paths: ReportPaths) -> None:
    analysis_dir = paths.report_dir.parent / "analysis"
    for source_relative, target_name in SOURCE_FILES:
        source_path = analysis_dir / source_relative
        if source_path.exists():
            shutil.copy2(source_path, paths.source_dir / target_name)


def _write_pipeline_plot(paths: ReportPaths) -> None:
    steps = (
        "RouteLLM training data",
        "Train router variants",
        "Evaluate base models on MMLU/GSM8K\n1000-sample subsets",
        "Generate router scores",
        "Transfer decisions to cached\nnewer-model outputs",
        "Compute PGR, APGR, CPT,\nand improvement over random",
        "Compare routers, model pairs,\nand datasets",
    )
    fig, ax = plt.subplots(figsize=(8, 6.6))
    ax.axis("off")
    y_positions = list(reversed([index for index in range(len(steps))]))
    for index, (step, y_position) in enumerate(zip(steps, y_positions, strict=True)):
        ax.text(
            0.5,
            y_position,
            step,
            ha="center",
            va="center",
            fontsize=11,
            color="#0F172A",
            bbox={
                "boxstyle": "round,pad=0.35,rounding_size=0.08",
                "facecolor": "#F8FAFC",
                "edgecolor": "#CBD5E1",
                "linewidth": 1.2,
            },
        )
        if index < len(steps) - 1:
            ax.annotate(
                "",
                xy=(0.5, y_position - 0.55),
                xytext=(0.5, y_position - 0.15),
                arrowprops={"arrowstyle": "->", "color": "#475569", "linewidth": 1.4},
            )
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.75, len(steps) - 0.25)
    fig.suptitle("RouteLLM Reproduction and Transfer Workflow", fontweight="bold")
    save_figure(fig, paths.plot_dir / "figure_01_pipeline.png")


def _write_accuracy_cost_plot(paths: ReportPaths, model_metrics_df: pd.DataFrame) -> None:
    plot_df = model_metrics_df[
        model_metrics_df["dataset"].isin(["mmlu", "gsm8k"])
    ].copy()
    plot_df["dataset_label"] = plot_df["dataset"].map(dataset_label)
    plot_df["model_label"] = plot_df["model_name"].map(model_label)
    datasets = ("mmlu", "gsm8k")
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.4), sharey=True)
    for ax, dataset in zip(axes, datasets, strict=True):
        dataset_df = plot_df[plot_df["dataset"] == dataset].copy()
        dataset_df["model_order"] = dataset_df["model_name"].map(
            {model_name: index for index, model_name in enumerate(MODEL_ORDER)}
        )
        dataset_df = dataset_df.sort_values("model_order")
        for _, row in dataset_df.iterrows():
            ax.scatter(
                row["avg_estimated_cost_usd"],
                row["accuracy"],
                s=80,
                color=MODEL_COLORS.get(row["model_name"], "#475569"),
                edgecolor="white",
                linewidth=0.8,
                zorder=3,
            )
            ax.annotate(
                model_label(str(row["model_name"])),
                (row["avg_estimated_cost_usd"], row["accuracy"]),
                textcoords="offset points",
                xytext=(6, 5),
                fontsize=8.5,
            )
        ax.set_xscale("log")
        ax.yaxis.set_major_formatter(lambda value, _position: f"{value:.0%}")
        finalize_axes(
            ax,
            title=dataset_label(dataset),
            xlabel="Estimated cost per successful call (USD, log scale)",
            ylabel="Accuracy",
        )
    save_figure(fig, paths.plot_dir / "figure_02_accuracy_cost_tradeoff.png")


def _write_curve_plot(
    paths: ReportPaths,
    curve_df: pd.DataFrame,
    dataset: str,
    weak_model: str,
    strong_model: str,
    specs: tuple[CurveSpec, ...],
    title: str,
    output_name: str,
) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    for spec in specs:
        selected_df = _select_curve(curve_df, dataset, weak_model, strong_model, spec)
        if selected_df.empty:
            continue
        color = _report_curve_color(spec)
        ax.plot(
            selected_df["strong_call_rate"],
            selected_df["pgr"],
            marker="o",
            linewidth=2.0,
            markersize=4.5,
            label=spec.label,
            color=color,
            linestyle=_report_curve_linestyle(spec),
        )
        if spec.router_name == "random" and "pgr_ci_low" in selected_df.columns:
            ci_df = selected_df.dropna(subset=["pgr_ci_low", "pgr_ci_high"])
            if not ci_df.empty:
                ax.fill_between(
                    ci_df["strong_call_rate"],
                    ci_df["pgr_ci_low"],
                    ci_df["pgr_ci_high"],
                    color=color,
                    alpha=0.15,
                    linewidth=0,
                )
    _add_report_model_reference_lines(ax)
    _format_report_curve_axes(ax, title, weak_model, strong_model)
    ax.legend(
        loc="lower right",
        fontsize=8.5,
        frameon=True,
        facecolor="white",
        edgecolor="#CBD5E1",
        handlelength=3.2,
    )
    save_figure(fig, paths.plot_dir / output_name)


def _select_curve(
    curve_df: pd.DataFrame,
    dataset: str,
    weak_model: str,
    strong_model: str,
    spec: CurveSpec,
) -> pd.DataFrame:
    selected_df = curve_df[
        (curve_df["dataset"] == dataset)
        & (curve_df["weak_model"] == weak_model)
        & (curve_df["strong_model"] == strong_model)
        & (curve_df["router_name"] == spec.router_name)
        & (curve_df["training_variant"] == spec.training_variant)
    ].copy()
    return selected_df.sort_values("strong_call_rate")


def _write_best_router_bar_plot(paths: ReportPaths, table_df: pd.DataFrame) -> None:
    plot_df = table_df.copy()
    plot_df["Improvement pct"] = plot_df["Improvement"] * 100
    fig, ax = plt.subplots(figsize=(8.8, 4.8))
    bars = ax.bar(
        plot_df["Model pair"],
        plot_df["Improvement pct"],
        color=["#9333EA", "#9333EA", "#D97706", "#9333EA"],
    )
    for bar, (_, row) in zip(bars, plot_df.iterrows(), strict=True):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.7,
            row["Best router"],
            ha="center",
            va="bottom",
            fontsize=8.5,
            rotation=0,
        )
    ax.axhline(0, color="#64748B", linewidth=1.0)
    ax.yaxis.set_major_formatter(lambda value, _position: f"{value:.0f}%")
    ax.tick_params(axis="x", labelrotation=20)
    finalize_axes(
        ax,
        title="Selected MMLU Router Gains by Model Pair",
        xlabel="Model pair",
        ylabel="APGR improvement over random",
    )
    save_figure(fig, paths.plot_dir / "figure_05_mmlu_best_router_by_pair.png")


def _write_dataset_transfer_comparison_plot(
    paths: ReportPaths,
    curve_df: pd.DataFrame,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
    dataset_specs = (
        (
            "mmlu",
            (
                CurveSpec("random", "multi_seed_mean", "Random mean"),
                CurveSpec("bert", "arena_gold", "BERT (A)"),
                CurveSpec("matrix_factorization", "arena_gold", "MF (A)"),
                CurveSpec("sw_ranking", "arena_gold", "SW Ranking (A)"),
            ),
        ),
        (
            "gsm8k",
            (
                CurveSpec("random", "multi_seed_mean", "Random mean"),
                CurveSpec("bert", "arena_judge", "BERT (A)"),
                CurveSpec("matrix_factorization", "arena_judge", "MF (A)"),
                CurveSpec("sw_ranking", "arena_judge", "SW Ranking (A)"),
            ),
        ),
    )
    for ax, (dataset, specs) in zip(axes, dataset_specs, strict=True):
        for spec in specs:
            selected_df = _select_curve(
                curve_df,
                dataset,
                "ministral-3b",
                "gpt-5.4",
                spec,
            )
            if selected_df.empty:
                continue
            color = _report_curve_color(spec)
            ax.plot(
                selected_df["strong_call_rate"],
                selected_df["pgr"],
                marker="o",
                linewidth=2.0,
                markersize=4.5,
                label=spec.label,
                color=color,
                linestyle=_report_curve_linestyle(spec),
            )
        _add_report_model_reference_lines(ax)
        _format_report_curve_axes(
            ax,
            f"{dataset_label(dataset)}: Ministral 3B to GPT-5.4",
            "ministral-3b",
            "gpt-5.4",
        )
    axes[1].legend(
        loc="lower right",
        fontsize=8.5,
        frameon=True,
        facecolor="white",
        edgecolor="#CBD5E1",
        handlelength=3.2,
    )
    save_figure(
        fig,
        paths.plot_dir / "figure_06_mmlu_vs_gsm8k_ministral3b_to_gpt54.png",
    )


def _write_apgr_area_plot(
    paths: ReportPaths,
    curve_df: pd.DataFrame,
    summary_df: pd.DataFrame,
    dataset: str,
    weak_model: str,
    strong_model: str,
    spec: CurveSpec,
    title: str,
    output_name: str,
) -> None:
    selected_df = _select_curve(curve_df, dataset, weak_model, strong_model, spec)
    if selected_df.empty:
        return
    summary_row = _single_router_row(
        summary_df,
        dataset,
        weak_model,
        strong_model,
        spec.router_name,
        spec.training_variant,
    )
    cpt_point = _cpt_plot_point(summary_row)
    x_values, y_values = _apgr_curve_values(selected_df, cpt_point)
    color = _report_curve_color(spec)
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    ax.fill_between(x_values, 0.0, y_values, color=color, alpha=0.25, linewidth=0)
    ax.plot(
        x_values,
        y_values,
        marker="o",
        markersize=4.5,
        linewidth=2.0,
        color=color,
        label=spec.label,
    )
    _add_report_model_reference_lines(ax)
    _add_cpt_reference(ax, cpt_point)
    _format_report_curve_axes(ax, title, weak_model, strong_model, cpt_point)
    ax.text(
        0.60,
        0.36,
        f"APGR = {float(summary_row['apgr']):.2f}",
        transform=ax.transAxes,
        fontsize=11,
        color="#0F172A",
    )
    ax.legend(
        loc="lower right",
        fontsize=8.5,
        frameon=True,
        facecolor="white",
        edgecolor="#CBD5E1",
        handlelength=3.2,
    )
    save_figure(fig, paths.plot_dir / output_name)


def _add_report_model_reference_lines(ax: plt.Axes) -> None:
    ax.axhline(0.0, color="#8A8A8A", linestyle="--", linewidth=1.1, zorder=0)
    ax.axhline(1.0, color="#DC2626", linestyle="--", linewidth=1.1, zorder=0)


def _format_report_curve_axes(
    ax: plt.Axes,
    title: str,
    weak_model: str,
    strong_model: str,
    cpt_point: tuple[float, float] | None = None,
) -> None:
    ax.set_xlim(-0.02, 1.02)
    y_values = [
        float(value)
        for line in ax.lines
        for value in line.get_ydata()
        if value is not None and not pd.isna(value)
    ]
    ax.set_ylim(min([-0.05, *y_values]) - 0.02, max([1.05, *y_values]) + 0.04)
    ax.set_xticks(np.linspace(0, 1, 6))
    ax.xaxis.set_major_formatter(lambda value, _position: f"{value:.0%}")
    y_ticks = [0.0, 1.0]
    y_tick_labels = [model_label(weak_model), model_label(strong_model)]
    if cpt_point is not None:
        cpt_y = cpt_point[1]
        insert_index = 1 if cpt_y < 1.0 else 2
        y_ticks.insert(insert_index, cpt_y)
        y_tick_labels.insert(insert_index, "CPT(50%)")
    ax.set_yticks(y_ticks)
    ax.set_yticklabels(y_tick_labels)
    finalize_axes(ax, title, f"% Calls to {model_label(strong_model)}", "")


def _cpt_plot_point(summary_row: pd.Series) -> tuple[float, float] | None:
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


def _apgr_curve_values(
    ordered_df: pd.DataFrame,
    cpt_point: tuple[float, float] | None,
) -> tuple[np.ndarray, np.ndarray]:
    sorted_df = ordered_df.sort_values("strong_call_rate")
    x_values = sorted_df["strong_call_rate"].to_numpy(dtype=float).copy()
    y_values = sorted_df["pgr"].fillna(0.0).to_numpy(dtype=float).copy()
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


def _add_cpt_reference(ax: plt.Axes, cpt_point: tuple[float, float] | None) -> None:
    if cpt_point is None:
        return
    cpt_x, cpt_y = cpt_point
    ax.plot([0.0, cpt_x], [cpt_y, cpt_y], color="#16A34A", linestyle="--", linewidth=1.0)
    ax.plot([cpt_x, cpt_x], [0.0, cpt_y], color="#16A34A", linestyle="--", linewidth=1.0)
    ax.scatter([cpt_x], [cpt_y], color="#16A34A", s=28, zorder=5)


def _report_curve_color(spec: CurveSpec) -> str:
    return REPORT_ROUTER_COLORS.get(
        spec.router_name,
        ROUTER_COLORS.get(spec.router_name, "#334155"),
    )


def _report_curve_linestyle(spec: CurveSpec) -> str:
    if spec.training_variant == "arena":
        return "--"
    return "-"


def _write_base_model_table(
    paths: ReportPaths,
    model_metrics_df: pd.DataFrame,
) -> None:
    rows: list[dict[str, object]] = []
    all_df = model_metrics_df[model_metrics_df["dataset"] == "all"].set_index(
        "model_name"
    )
    for model_name in MODEL_ORDER:
        model_df = model_metrics_df[model_metrics_df["model_name"] == model_name]
        mmlu_accuracy = _metric_value(model_df, "mmlu", "accuracy")
        gsm8k_accuracy = _metric_value(model_df, "gsm8k", "accuracy")
        estimated_cost = float(all_df.loc[model_name, "avg_estimated_cost_usd"])
        notes = "Observed average cost per successful cached generation"
        if model_name == "ministral-3b":
            notes = (
                "Observed average cost; GSM8K cache has 270 successful rows in "
                "baseline artifacts"
            )
        rows.append(
            {
                "Model": model_label(model_name),
                "Role": ROLES[model_name],
                "MMLU Accuracy": mmlu_accuracy,
                "GSM8K Accuracy": gsm8k_accuracy,
                "Estimated Cost": estimated_cost,
                "Notes": notes,
            }
        )
    table_df = pd.DataFrame(rows)
    _write_csv_and_markdown(
        paths,
        table_df,
        "table_01_base_model_accuracy_cost",
        percent_columns=("MMLU Accuracy", "GSM8K Accuracy"),
        currency_columns=("Estimated Cost",),
    )


def _metric_value(model_df: pd.DataFrame, dataset: str, column: str) -> float:
    values = model_df.loc[model_df["dataset"] == dataset, column]
    if values.empty:
        return float("nan")
    return float(values.iloc[0])


def _write_routing_opportunity_table(
    paths: ReportPaths,
    summary_df: pd.DataFrame,
) -> None:
    pairs = (
        ("mmlu", "ministral-3b", "gpt-5.4"),
        ("mmlu", "gpt-5.4-mini", "gpt-5.4"),
        ("gsm8k", "ministral-3b", "gpt-5.4"),
        ("gsm8k", "gpt-5.4-mini", "gpt-5.4"),
    )
    rows: list[dict[str, object]] = []
    for dataset, weak_model, strong_model in pairs:
        row = _single_router_row(
            summary_df,
            dataset,
            weak_model,
            strong_model,
            "oracle",
            "none",
        )
        rows.append(
            {
                "Dataset": dataset_label(dataset),
                "Weak model": model_label(weak_model),
                "Strong model": model_label(strong_model),
                "Weak accuracy": float(row["weak_accuracy"]),
                "Strong accuracy": float(row["strong_accuracy"]),
                "Accuracy gap": float(row["accuracy_gap"]),
                "Oracle APGR": float(row["apgr"]),
                "Oracle CPT(50%)": float(row["cpt_50"]),
                "Oracle CPT(80%)": float(row["cpt_80"]),
            }
        )
    table_df = pd.DataFrame(rows)
    _write_csv_and_markdown(
        paths,
        table_df,
        "table_02_routing_opportunity_by_pair",
        percent_columns=(
            "Weak accuracy",
            "Strong accuracy",
            "Accuracy gap",
            "Oracle CPT(50%)",
            "Oracle CPT(80%)",
        ),
        number_columns=("Oracle APGR",),
    )


def _single_router_row(
    df: pd.DataFrame,
    dataset: str,
    weak_model: str,
    strong_model: str,
    router_name: str,
    training_variant: str,
) -> pd.Series:
    selected_df = df[
        (df["dataset"] == dataset)
        & (df["weak_model"] == weak_model)
        & (df["strong_model"] == strong_model)
        & (df["router_name"] == router_name)
        & (df["training_variant"] == training_variant)
    ]
    if selected_df.empty:
        raise ValueError(
            "missing router row "
            f"dataset={dataset} pair={weak_model}->{strong_model} "
            f"router={router_name} variant={training_variant}"
        )
    return selected_df.iloc[0]


def _write_pair_result_table(
    paths: ReportPaths,
    improvements_df: pd.DataFrame,
    dataset: str,
    weak_model: str,
    strong_model: str,
    augmented_variant: str,
    output_stem: str,
) -> pd.DataFrame:
    specs = (
        ("random", "multi_seed_mean"),
        ("bert", "arena"),
        ("matrix_factorization", "arena"),
        ("sw_ranking", "arena"),
        ("bert", augmented_variant),
        ("matrix_factorization", augmented_variant),
        ("sw_ranking", augmented_variant),
    )
    rows: list[dict[str, object]] = []
    for router_name, training_variant in specs:
        row = _single_router_row(
            improvements_df,
            dataset,
            weak_model,
            strong_model,
            router_name,
            training_variant,
        )
        rows.append(_result_row(row))
    table_df = pd.DataFrame(rows)
    _write_csv_and_markdown(
        paths,
        table_df,
        output_stem,
        percent_columns=("CPT(50%)", "CPT(80%)", "Improvement"),
        number_columns=("APGR",),
        signed_percent_columns=("Improvement",),
    )
    return table_df


def _result_row(row: pd.Series) -> dict[str, object]:
    router_name = str(row["router_name"])
    training_variant = str(row["training_variant"])
    return {
        "Training data": TRAINING_LABELS.get(training_variant, training_variant),
        "Method": METHOD_LABELS.get(router_name, router_name),
        "CPT(50%)": float(row["cpt_50"]),
        "CPT(80%)": float(row["cpt_80"]),
        "APGR": float(row["apgr"]),
        "Improvement": float(row["apgr_improvement_over_random"]),
    }


def _write_mmlu_transfer_summary_table(
    paths: ReportPaths,
    improvements_df: pd.DataFrame,
) -> pd.DataFrame:
    specs = (
        ("gpt-5.4-mini", "gpt-5.4", "bert", "arena_gold"),
        ("gpt-5.4-nano", "gpt-5.4", "bert", "arena_gold"),
        ("gpt-5.4-nano", "gpt-5.4-mini", "matrix_factorization", "arena_gold"),
        ("ministral-3b", "gpt-5.4", "bert", "arena_gold"),
    )
    rows: list[dict[str, object]] = []
    for weak_model, strong_model, router_name, training_variant in specs:
        row = _single_router_row(
            improvements_df,
            "mmlu",
            weak_model,
            strong_model,
            router_name,
            training_variant,
        )
        rows.append(
            {
                "Model pair": f"{model_label(weak_model)} -> {model_label(strong_model)}",
                "Best router": (
                    f"{METHOD_LABELS[router_name]} "
                    f"{TRAINING_LABELS[training_variant]}"
                ),
                "APGR": float(row["apgr"]),
                "Random APGR": float(row["random_apgr"]),
                "Improvement": float(row["apgr_improvement_over_random"]),
                "CPT(50%)": float(row["cpt_50"]),
                "CPT(80%)": float(row["cpt_80"]),
            }
        )
    table_df = pd.DataFrame(rows)
    _write_csv_and_markdown(
        paths,
        table_df,
        "table_05_mmlu_model_pair_transfer",
        percent_columns=("Improvement", "CPT(50%)", "CPT(80%)"),
        number_columns=("APGR", "Random APGR"),
        signed_percent_columns=("Improvement",),
    )
    return table_df


def _write_paper_style_mmlu_table(
    paths: ReportPaths,
    summary_df: pd.DataFrame,
    improvements_df: pd.DataFrame,
) -> None:
    dataset = "mmlu"
    weak_model = "ministral-3b"
    strong_model = "gpt-5.4"
    row_specs = (
        ("D_arena", "bert", "arena"),
        ("D_arena", "matrix_factorization", "arena"),
        ("D_arena", "sw_ranking", "arena"),
        ("D_arena + D_gold", "bert", "arena_gold"),
        ("D_arena + D_gold", "matrix_factorization", "arena_gold"),
        ("D_arena + D_gold", "sw_ranking", "arena_gold"),
    )
    metric_rows: list[dict[str, object]] = []
    for training_label, router_name, training_variant in row_specs:
        row = _single_router_row(
            improvements_df,
            dataset,
            weak_model,
            strong_model,
            router_name,
            training_variant,
        )
        metric_rows.append(
            {
                "Training data": training_label,
                "Method": METHOD_LABELS[router_name],
                "CPT(50%)": float(row["cpt_50"]),
                "CPT(80%)": float(row["cpt_80"]),
                "APGR": float(row["apgr"]),
                "Improvement": float(row["apgr_improvement_over_random"]),
            }
        )
    best_by_group = _paper_table_best_metrics(metric_rows)
    random_summary = _single_router_row(
        summary_df,
        dataset,
        weak_model,
        strong_model,
        "random",
        "multi_seed_mean",
    )
    display_rows = [
        {
            "Training data": "",
            "Method": "Random (95% CI)",
            "CPT(50%)": _format_random_ci_percent(random_summary, "cpt_50"),
            "CPT(80%)": _format_random_ci_percent(random_summary, "cpt_80"),
            "APGR": _format_random_ci_decimal(random_summary, "apgr"),
            "Improvement": "(+0.0%)",
        }
    ]
    previous_training_label = ""
    for row in metric_rows:
        training_label = str(row["Training data"])
        display_training_label = (
            training_label if training_label != previous_training_label else ""
        )
        previous_training_label = training_label
        display_rows.append(
            {
                "Training data": display_training_label,
                "Method": row["Method"],
                "CPT(50%)": _format_paper_metric(
                    _format_percent(float(row["CPT(50%)"])),
                    bool(best_by_group[(training_label, "CPT(50%)")] == row["Method"]),
                ),
                "CPT(80%)": _format_paper_metric(
                    _format_percent(float(row["CPT(80%)"])),
                    bool(best_by_group[(training_label, "CPT(80%)")] == row["Method"]),
                ),
                "APGR": _format_paper_metric(
                    f"{float(row['APGR']):.3f}",
                    bool(best_by_group[(training_label, "APGR")] == row["Method"]),
                ),
                "Improvement": f"({_format_percent(float(row['Improvement']), signed=True)})",
            }
        )
    table_df = pd.DataFrame(display_rows)
    output_stem = "table_09_paper_style_mmlu_ministral3b_to_gpt54"
    table_df.to_csv(paths.table_dir / f"{output_stem}.csv", index=False)
    paths.table_dir.joinpath(f"{output_stem}.md").write_text(
        _dataframe_to_markdown(table_df),
        encoding="utf-8",
    )
    paths.table_dir.joinpath(f"{output_stem}.tex").write_text(
        _paper_style_table_to_latex(table_df),
        encoding="utf-8",
    )


def _paper_table_best_metrics(
    metric_rows: list[dict[str, object]],
) -> dict[tuple[str, str], str]:
    best: dict[tuple[str, str], str] = {}
    for training_label in sorted({str(row["Training data"]) for row in metric_rows}):
        group_rows = [
            row for row in metric_rows if str(row["Training data"]) == training_label
        ]
        for metric_name in ("CPT(50%)", "CPT(80%)"):
            best_row = min(group_rows, key=lambda row: float(row[metric_name]))
            best[(training_label, metric_name)] = str(best_row["Method"])
        best_row = max(group_rows, key=lambda row: float(row["APGR"]))
        best[(training_label, "APGR")] = str(best_row["Method"])
    return best


def _format_random_ci_percent(summary_row: pd.Series, metric_name: str) -> str:
    value = float(summary_row[metric_name]) * 100
    ci_low = float(summary_row[f"{metric_name}_ci_low"]) * 100
    ci_high = float(summary_row[f"{metric_name}_ci_high"]) * 100
    half_width = max(value - ci_low, ci_high - value)
    return f"{value:.2f}(±{half_width:.2f})%"


def _format_random_ci_decimal(summary_row: pd.Series, metric_name: str) -> str:
    value = float(summary_row[metric_name])
    ci_low = float(summary_row[f"{metric_name}_ci_low"])
    ci_high = float(summary_row[f"{metric_name}_ci_high"])
    half_width = max(value - ci_low, ci_high - value)
    return f"{value:.3f}(±{half_width:.3f})"


def _format_paper_metric(value: str, bold: bool) -> str:
    if bold:
        return f"**{value}**"
    return value


def _paper_style_table_to_latex(table_df: pd.DataFrame) -> str:
    lines = [
        "\\begin{table}[t]",
        "\\centering",
        "\\begin{tabular}{llrrrr}",
        "\\toprule",
        "Training data & Method & $CPT(50\\%)$ & $CPT(80\\%)$ & $APGR$ & Improvement \\\\",
        "\\midrule",
    ]
    for index, row in table_df.iterrows():
        if index == 1 or index == 4:
            lines.append("\\midrule")
        training_data = _latex_training_label(str(row["Training data"]))
        method = _latex_escape(str(row["Method"]))
        cpt_50 = _latex_metric(str(row["CPT(50%)"]))
        cpt_80 = _latex_metric(str(row["CPT(80%)"]))
        apgr = _latex_metric(str(row["APGR"]))
        improvement = _latex_escape(str(row["Improvement"]))
        lines.append(
            f"{training_data} & {method} & {cpt_50} & {cpt_80} & {apgr} & {improvement} \\\\"
        )
    lines.extend(
        [
            "\\bottomrule",
            "\\end{tabular}",
            "\\caption{MMLU routing results for the practical Ministral 3B to GPT-5.4 pair.}",
            "\\label{tab:mmlu-practical-paper-style}",
            "\\end{table}",
            "",
        ]
    )
    return "\n".join(lines)


def _latex_training_label(value: str) -> str:
    if value == "D_arena":
        return "$\\mathcal{D}_{\\mathrm{arena}}$"
    if value == "D_arena + D_gold":
        return "$\\mathcal{D}_{\\mathrm{arena}} + \\mathcal{D}_{\\mathrm{gold}}$"
    return _latex_escape(value)


def _latex_metric(value: str) -> str:
    if value.startswith("**") and value.endswith("**"):
        return f"\\textbf{{{_latex_escape(value[2:-2])}}}"
    return _latex_escape(value)


def _latex_escape(value: str) -> str:
    return (
        value.replace("\\", "\\textbackslash{}")
        .replace("±", "$\\pm$")
        .replace("&", "\\&")
        .replace("%", "\\%")
        .replace("_", "\\_")
    )


def _write_trend_comparison_table(paths: ReportPaths) -> None:
    table_df = pd.DataFrame(
        [
            {
                "Paper trend": "MMLU improves with D_gold augmentation",
                "Our corresponding result": (
                    "BERT with D_arena + D_gold improves the main MMLU pair"
                ),
                "Agreement?": "Yes",
                "Interpretation": (
                    "In-domain MMLU preference data transfers most cleanly."
                ),
            },
            {
                "Paper trend": "GSM8K improves with D_judge augmentation",
                "Our corresponding result": (
                    "Only Matrix Factorization with D_arena + D_judge improves "
                    "the main GSM8K pair"
                ),
                "Agreement?": "Partial",
                "Interpretation": (
                    "Arithmetic-heavy transfer is less reliable for newer outputs."
                ),
            },
            {
                "Paper trend": "Arena-only routers can be near random or worse",
                "Our corresponding result": (
                    "Arena-only results vary by method and pair, including "
                    "negative APGR deltas"
                ),
                "Agreement?": "Yes",
                "Interpretation": "General preference data is not always enough.",
            },
            {
                "Paper trend": "Router gains depend on target distribution",
                "Our corresponding result": (
                    "MMLU transfers better than GSM8K and model pairs differ"
                ),
                "Agreement?": "Yes",
                "Interpretation": "Routing quality is benchmark- and pair-dependent.",
            },
        ]
    )
    _write_csv_and_markdown(paths, table_df, "table_07_comparison_to_routellm_trends")


def _write_similarity_benchmark_table(
    paths: ReportPaths,
    benchmark_similarity_df: pd.DataFrame,
) -> None:
    variants = {
        ("mmlu", "arena"),
        ("mmlu", "arena_gold"),
        ("gsm8k", "arena"),
        ("gsm8k", "arena_judge"),
    }
    rows: list[dict[str, object]] = []
    for _, row in benchmark_similarity_df.iterrows():
        key = (str(row["dataset"]), str(row["training_variant"]))
        if key not in variants:
            continue
        rows.append(
            {
                "Dataset": dataset_label(str(row["dataset"])),
                "Training data": TRAINING_LABELS.get(
                    str(row["training_variant"]),
                    str(row["training_variant"]),
                ),
                "Count": int(row["count"]),
                "Mean max cosine": float(row["mean"]),
                "Std": float(row["std"]),
                "P50": float(row["p50"]),
                "P90": float(row["p90"]),
                "P95": float(row["p95"]),
                "Max": float(row["max"]),
            }
        )
    table_df = pd.DataFrame(rows)
    _write_csv_and_markdown(
        paths,
        table_df,
        "table_08_dataset_similarity_benchmark_comparison",
        number_columns=("Mean max cosine", "Std", "P50", "P90", "P95", "Max"),
    )


def _write_csv_and_markdown(
    paths: ReportPaths,
    table_df: pd.DataFrame,
    output_stem: str,
    percent_columns: tuple[str, ...] = (),
    number_columns: tuple[str, ...] = (),
    signed_percent_columns: tuple[str, ...] = (),
    currency_columns: tuple[str, ...] = (),
) -> None:
    csv_path = paths.table_dir / f"{output_stem}.csv"
    md_path = paths.table_dir / f"{output_stem}.md"
    table_df.to_csv(csv_path, index=False)
    formatted_df = table_df.copy()
    for column in percent_columns:
        formatted_df[column] = formatted_df[column].map(
            lambda value: _format_percent(float(value), signed=column in signed_percent_columns)
        )
    for column in number_columns:
        formatted_df[column] = formatted_df[column].map(lambda value: f"{float(value):.3f}")
    for column in currency_columns:
        formatted_df[column] = formatted_df[column].map(lambda value: f"${float(value):.6f}")
    md_path.write_text(_dataframe_to_markdown(formatted_df), encoding="utf-8")


def _format_percent(value: float, signed: bool = False) -> str:
    prefix = ""
    if signed and value >= 0:
        prefix = "+"
    precision = 1 if signed else 2
    return f"{prefix}{value * 100:.{precision}f}%"


def _dataframe_to_markdown(table_df: pd.DataFrame) -> str:
    columns = [str(column) for column in table_df.columns]
    rows = [
        ["" if pd.isna(value) else str(value) for value in row]
        for row in table_df.to_numpy().tolist()
    ]
    widths = [
        max(len(column), *(len(row[index]) for row in rows)) if rows else len(column)
        for index, column in enumerate(columns)
    ]
    header = "| " + " | ".join(
        column.ljust(widths[index]) for index, column in enumerate(columns)
    ) + " |"
    separator = "| " + " | ".join("-" * widths[index] for index in range(len(columns))) + " |"
    body = [
        "| " + " | ".join(row[index].ljust(widths[index]) for index in range(len(columns))) + " |"
        for row in rows
    ]
    return "\n".join([header, separator, *body]) + "\n"


def _write_readme(paths: ReportPaths) -> None:
    generated_at = datetime.now(ZoneInfo("Europe/Istanbul")).isoformat(timespec="seconds")
    plot_files = sorted(path.name for path in paths.plot_dir.glob("*.png"))
    table_files = sorted(path.name for path in paths.table_dir.glob("*"))
    source_files = sorted(path.name for path in paths.source_dir.glob("*"))
    readme = [
        "# Report Artifacts",
        "",
        f"Generated at: {generated_at}",
        "",
        "These artifacts are the finalized visual and table basis for writing the final report. The report draft has not been written in this step.",
        "",
        "## Source Results",
        "",
        *[f"- `source_results/{file_name}`" for file_name in source_files],
        "",
        "## Final Plots",
        "",
        *[f"- `plots/{file_name}`" for file_name in plot_files],
        "",
        "## Final Tables",
        "",
        *[f"- `tables/{file_name}`" for file_name in table_files],
        "",
        "## Recommended Final Report Tables",
        "",
        "- Use `tables/table_01_base_model_accuracy_cost.*` for base model accuracy and cost.",
        "- Use `tables/table_02_routing_opportunity_by_pair.*` for oracle opportunity and weak/strong gaps.",
        "- Use `tables/table_09_paper_style_mmlu_ministral3b_to_gpt54.*` as the main paper-style MMLU results table.",
        "- Use `tables/table_06_gsm8k_ministral3b_to_gpt54.*` as the GSM8K robustness table if space allows.",
        "- Use `tables/table_08_dataset_similarity_benchmark_comparison.*` in the discussion/diagnostics section to support the transfer explanation.",
        "",
        "Supporting tables that should usually stay out of the final report unless extra space is available:",
        "",
        "- `tables/table_03_mmlu_ministral3b_to_gpt54.*`: source numbers already summarized by the paper-style table and Figure 3.",
        "- `tables/table_04_mmlu_mini_to_gpt54.*`: exact values behind Figure 4.",
        "- `tables/table_05_mmlu_model_pair_transfer.*`: exact values behind Figure 5.",
        "- `tables/table_07_comparison_to_routellm_trends.*`: useful planning/narrative checklist, not a necessary final-report table.",
        "",
        "## Notes",
        "",
        "- APGR uses the report-facing normalized trapezoidal AUC over PGR vs strong-call rate from `summary_metrics.csv` and `router_improvements.csv`.",
        "- CPT values use interpolated report-facing `cpt_50` and `cpt_80`, not exact first-reaching diagnostic CPT fields.",
        "- MMLU augmented router results use `arena_gold`; GSM8K augmented router results use `arena_judge`.",
        "- Legend suffix `(A)` denotes the aggregated/augmented training variant used for the report-facing result.",
        "- Main routing curves exclude oracle and individual random seeds; random is `multi_seed_mean`.",
        "- Cost values are observed estimates from cached successful generations. `ministral-3b` has an incomplete GSM8K cache in the baseline artifact, so its cost and GSM8K accuracy are based on 270 successful rows.",
        "- Figure 5 follows the report plan's selected MMLU rows, which emphasize report-facing transfer narrative rather than simply taking the maximum APGR row for every pair.",
    ]
    paths.report_dir.joinpath("README.md").write_text("\n".join(readme) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
