"""Router plotting policy helpers shared by evaluation figures."""

import pandas as pd

from routellm.plotting_config import router_label
from routellm.routers.random import RANDOM_MULTI_SEED_VARIANT, RANDOM_ROUTER_NAME
from routellm.routers.random.index import is_random_seed_variant


def main_comparison_curve_df(curve_df: pd.DataFrame) -> pd.DataFrame:
    """Keep only rows used in paper-style all-router curve comparisons."""
    keep_mask = curve_df.apply(is_main_comparison_row, axis=1)
    return curve_df[keep_mask].copy()


def main_comparison_summary_df(summary_df: pd.DataFrame) -> pd.DataFrame:
    """Keep only rows used in paper-style all-router summary comparisons."""
    if summary_df.empty:
        return summary_df
    keep_mask = summary_df.apply(is_main_comparison_row, axis=1)
    return summary_df[keep_mask].copy()


def is_main_comparison_row(row: pd.Series) -> bool:
    """Return whether a row belongs in all-router comparison plots."""
    router_name = str(row["router_name"])
    training_variant = str(row["training_variant"])
    dataset = str(row["dataset"])
    if router_name == RANDOM_ROUTER_NAME:
        return training_variant == RANDOM_MULTI_SEED_VARIANT
    if router_name == "oracle":
        return False
    if router_name not in {"sw_ranking", "matrix_factorization", "bert"}:
        return True
    if dataset == "mmlu":
        return training_variant == "arena_gold"
    if dataset == "gsm8k":
        return training_variant == "arena_judge"
    return training_variant in {"arena_gold", "arena_judge"}


def series_key(router_name: str, training_variant: str) -> str:
    """Return a stable plotting key for one router curve."""
    if training_variant == "none":
        return router_name
    return f"{router_name}:{training_variant}"


def curve_label(router_name: str, training_variant: str) -> str:
    """Return a legend label that distinguishes SW-ranking variants."""
    if router_name == RANDOM_ROUTER_NAME and training_variant == RANDOM_MULTI_SEED_VARIANT:
        return "Random (mean)"
    if router_name == RANDOM_ROUTER_NAME and is_random_seed_variant(training_variant):
        return f"Random ({training_variant.removeprefix('seed_')})"
    if router_name == "sw_ranking" and training_variant in {"arena_gold", "arena_judge"}:
        return "SW Ranking (A)"
    if router_name == "sw_ranking" and training_variant == "arena":
        return "SW Ranking"
    if router_name == "matrix_factorization" and training_variant in {"arena_gold", "arena_judge"}:
        return "Matrix Factorization (A)"
    if router_name == "matrix_factorization" and training_variant == "arena":
        return "Matrix Factorization"
    if router_name == "bert" and training_variant in {"arena_gold", "arena_judge"}:
        return "BERT (A)"
    if router_name == "bert" and training_variant == "arena":
        return "BERT"
    if training_variant != "none":
        return f"{router_label(router_name)} ({training_variant})"
    return router_label(router_name)


def label_from_series_key(plot_series_key: str) -> str:
    """Return a legend label from a serialized plotting key."""
    if ":" not in plot_series_key:
        return router_label(plot_series_key)
    router_name, training_variant = plot_series_key.split(":", maxsplit=1)
    return curve_label(router_name, training_variant)
