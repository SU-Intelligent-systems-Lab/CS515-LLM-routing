"""Shared plotting configuration for analysis and evaluation figures."""

from pathlib import Path

import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.axes import Axes
from matplotlib.figure import Figure

MODEL_COLORS: dict[str, str] = {
    "ministral-3b": "#8B5CF6",
    "gpt-5.4-nano": "#3B82F6",
    "gpt-5.4-mini": "#10B981",
    "gpt-5.4": "#EF4444",
}

DATASET_COLORS: dict[str, str] = {
    "mmlu": "#6366F1",
    "gsm8k": "#F59E0B",
    "all": "#475569",
}

OUTCOME_COLORS: dict[str, str] = {
    "both_correct": "#22C55E",
    "weak_only_correct": "#F97316",
    "strong_only_correct": "#3B82F6",
    "both_wrong": "#94A3B8",
}

ROUTER_COLORS: dict[str, str] = {
    "random": "#64748B",
    "random:multi_seed_mean": "#64748B",
    "sw_ranking": "#2563EB",
    "sw_ranking:arena": "#2563EB",
    "sw_ranking:arena_gold": "#7C3AED",
    "sw_ranking:arena_judge": "#7C3AED",
    "matrix_factorization": "#059669",
    "matrix_factorization:arena": "#059669",
    "matrix_factorization:arena_gold": "#D97706",
    "matrix_factorization:arena_judge": "#D97706",
    "bert": "#DB2777",
    "bert:arena": "#DB2777",
    "bert:arena_gold": "#9333EA",
    "bert:arena_judge": "#9333EA",
    "oracle": "#DC2626",
}

MODEL_LABELS: dict[str, str] = {
    "ministral-3b": "Ministral 3B",
    "gpt-5.4-nano": "GPT-5.4 Nano",
    "gpt-5.4-mini": "GPT-5.4 Mini",
    "gpt-5.4": "GPT-5.4",
}

DATASET_LABELS: dict[str, str] = {
    "mmlu": "MMLU",
    "gsm8k": "GSM8K",
    "all": "All",
}

OUTCOME_LABELS: dict[str, str] = {
    "both_correct": "Both correct",
    "weak_only_correct": "Weak only correct",
    "strong_only_correct": "Strong only correct",
    "both_wrong": "Both wrong",
}

ROUTER_LABELS: dict[str, str] = {
    "random": "Random",
    "sw_ranking": "SW Ranking",
    "matrix_factorization": "Matrix Factorization",
    "bert": "BERT",
    "oracle": "Oracle",
}


def apply_plot_theme() -> None:
    """Apply consistent plot styling for project figures."""
    sns.set_theme(
        context="paper",
        style="whitegrid",
        font_scale=1.1,
        rc={
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#CBD5E1",
            "axes.labelcolor": "#0F172A",
            "xtick.color": "#0F172A",
            "ytick.color": "#0F172A",
            "grid.color": "#E2E8F0",
            "grid.linewidth": 0.8,
            "legend.frameon": False,
        },
    )


def model_label(model_name: str) -> str:
    """Return a display label for a configured model name."""
    return MODEL_LABELS.get(model_name, model_name)


def dataset_label(dataset: str) -> str:
    """Return a display label for a dataset name."""
    return DATASET_LABELS.get(dataset, dataset)


def outcome_label(outcome: str) -> str:
    """Return a display label for a pairwise outcome name."""
    return OUTCOME_LABELS.get(outcome, outcome)


def router_label(router_name: str) -> str:
    """Return a display label for a router name."""
    return ROUTER_LABELS.get(router_name, router_name)


def pair_slug(weak_model: str, strong_model: str) -> str:
    """Return a stable filename slug for a weak/strong pair."""
    return f"{_short_model_slug(weak_model)}_to_{_short_model_slug(strong_model)}"


def finalize_axes(ax: Axes, title: str, xlabel: str, ylabel: str) -> None:
    """Apply common title, labels, and spine styling to one axes."""
    ax.set_title(title, fontweight="bold", color="#0F172A", pad=10)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    sns.despine(ax=ax, left=False, bottom=False)


def save_figure(fig: Figure, path: Path) -> None:
    """Save a figure with consistent layout and resolution."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _short_model_slug(model_name: str) -> str:
    """Map project model names to compact filename slugs."""
    if model_name.endswith("-nano"):
        return "nano"
    if model_name.endswith("-mini"):
        return "mini"
    if model_name == "gpt-5.4":
        return "full"
    return model_name.replace(".", "_").replace("-", "_")
