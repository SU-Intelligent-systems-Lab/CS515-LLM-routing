"""Official RouteLLM-style weighted Elo helpers for SW-ranking.

The upstream RouteLLM SW router uses pairwise logistic Elo estimation with
special tie handling, then clusters global model ratings into dynamic-programmed
tiers. This module mirrors those computations without depending on sklearn, so
the reproduction keeps the same project dependency footprint.
"""

import math

import numpy as np
import pandas as pd

ELO_SCALE = 400.0
ELO_BASE = 10.0
ELO_INIT_RATING = 1000.0
ELO_LOG_BASE = math.log(ELO_BASE)
ELO_MAX_ITERATIONS = 100
ELO_TOLERANCE = 1e-8
ELO_RIDGE = 1e-8
ELO_MAX_STEP_NORM = 25.0


def compute_tiers(model_ratings: pd.Series, num_tiers: int) -> dict[str, int]:
    """Cluster sorted model Elo ratings into tiers using RouteLLM's DP rule."""
    if num_tiers <= 0:
        raise ValueError("num_tiers must be positive")
    if model_ratings.empty:
        raise ValueError("model_ratings must not be empty")

    rating_values = list(model_ratings.values)
    model_names = [str(model_name) for model_name in model_ratings.index]
    num_models = len(model_ratings)

    # dp[i, j, t] stores the minimum within-tier variance objective for models
    # i..j split into t+1 contiguous tiers. This follows the official utility.
    dp = np.zeros((num_models, num_models, num_tiers), dtype=np.float64)
    dp_split = np.zeros((num_models, num_models, num_tiers), dtype=np.int64)
    for start in range(num_models):
        for end in range(start + 1, num_models):
            dp[start, end, 0] = float(np.var(rating_values[start : end + 1]))

    for tier in range(1, num_tiers):
        for start in range(num_models):
            for end in range(start + 1, num_models):
                dp[start, end, tier] = 1_000_000_000.0
                for split in range(start, end):
                    candidate = dp[start, split, tier - 1] + dp[split + 1, end, 0]
                    if candidate < dp[start, end, tier]:
                        dp_split[start, end, tier] = split
                        dp[start, end, tier] = candidate

    current_end = num_models
    split_indices: list[int] = []
    for tier in range(num_tiers - 1, 0, -1):
        split = int(dp_split[0, current_end - 1, tier])
        split_indices.append(split)
        current_end = split + 1

    model_to_tier: dict[str, int] = {}
    current_start = 0
    for tier_index, split_index in enumerate(split_indices[::-1] + [num_models - 1]):
        for model_index in range(current_start, split_index + 1):
            model_to_tier[model_names[model_index]] = tier_index
        current_start = split_index + 1
    return model_to_tier


def compute_elo_mle_with_tie(
    battles: pd.DataFrame,
    sample_weight: np.ndarray | None = None,
) -> pd.Series:
    """Estimate Elo scores with the official RouteLLM tie encoding.

    Upstream RouteLLM duplicates each battle. A decisive A win becomes two A-win
    logistic examples, a decisive B win becomes two B-win examples, and a tie
    becomes one A-win plus one B-win example. The resulting pairwise logistic
    MLE is identifiable only up to a constant offset, so this implementation
    fixes the final model coefficient to zero; Elo differences and tiering are
    unchanged by that gauge choice.
    """
    if battles.empty:
        raise ValueError("battles must not be empty")
    required_columns = {"model_a", "model_b", "winner"}
    missing_columns = required_columns.difference(set(battles.columns))
    if missing_columns:
        missing_text = ", ".join(sorted(missing_columns))
        raise ValueError(f"Missing Elo battle columns: {missing_text}")

    model_names = pd.concat([battles["model_a"], battles["model_b"]]).unique()
    model_to_index = {model_name: index for index, model_name in enumerate(model_names)}
    model_a = battles["model_a"].map(model_to_index).to_numpy(dtype=np.int64)
    model_b = battles["model_b"].map(model_to_index).to_numpy(dtype=np.int64)
    winners = battles["winner"].astype(str).to_numpy()
    weights = _sample_weights(sample_weight, len(battles))

    duplicated_model_a = np.concatenate([model_a, model_a])
    duplicated_model_b = np.concatenate([model_b, model_b])
    labels = np.zeros(len(battles) * 2, dtype=np.float64)
    labels[: len(battles)] = (winners == "model_a").astype(np.float64)
    labels[len(battles) :] = (winners == "model_a").astype(np.float64)
    tie_mask = (winners == "tie") | (winners == "tie (bothbad)")
    labels[: len(battles)][tie_mask] = 1.0
    labels[len(battles) :][tie_mask] = 0.0
    duplicated_weights = np.concatenate([weights, weights])

    coefficients = _fit_pairwise_logistic(
        model_a=duplicated_model_a,
        model_b=duplicated_model_b,
        labels=labels,
        sample_weight=duplicated_weights,
        num_models=len(model_names),
    )
    elo_scores = ELO_SCALE * coefficients + ELO_INIT_RATING
    if "llama-2-70b-chat" in model_to_index:
        elo_scores += 1082.0 - elo_scores[model_to_index["llama-2-70b-chat"]]
    return pd.Series(elo_scores, index=model_names).sort_values(ascending=False)


def compute_elo_mle_with_tie_arrays(
    model_a: np.ndarray,
    model_b: np.ndarray,
    winner_codes: np.ndarray,
    num_models: int,
    sample_weight: np.ndarray | None = None,
) -> np.ndarray:
    """Estimate Elo scores from pre-indexed arrays using official tie handling."""
    if len(model_a) == 0:
        raise ValueError("model_a must not be empty")
    if len(model_a) != len(model_b) or len(model_a) != len(winner_codes):
        raise ValueError("model_a, model_b, and winner_codes must have the same length")
    weights = _sample_weights(sample_weight, len(model_a))
    duplicated_model_a = np.concatenate([model_a, model_a]).astype(np.int64, copy=False)
    duplicated_model_b = np.concatenate([model_b, model_b]).astype(np.int64, copy=False)
    labels = np.zeros(len(model_a) * 2, dtype=np.float64)
    model_a_win_mask = winner_codes == 1
    tie_mask = winner_codes == 0
    labels[: len(model_a)] = model_a_win_mask.astype(np.float64)
    labels[len(model_a) :] = model_a_win_mask.astype(np.float64)
    labels[: len(model_a)][tie_mask] = 1.0
    labels[len(model_a) :][tie_mask] = 0.0
    duplicated_weights = np.concatenate([weights, weights])
    coefficients = _fit_pairwise_logistic(
        model_a=duplicated_model_a,
        model_b=duplicated_model_b,
        labels=labels,
        sample_weight=duplicated_weights,
        num_models=num_models,
    )
    return ELO_SCALE * coefficients + ELO_INIT_RATING


def strong_win_probability(weak_score: float, strong_score: float) -> float:
    """Return the official Elo probability that the strong anchor wins."""
    weak_winrate = 1.0 / (1.0 + ELO_BASE ** ((strong_score - weak_score) / ELO_SCALE))
    return float(1.0 - weak_winrate)


def _sample_weights(sample_weight: np.ndarray | None, num_rows: int) -> np.ndarray:
    """Return validated sample weights for the original battle rows."""
    if sample_weight is None:
        return np.ones(num_rows, dtype=np.float64)
    weights = np.asarray(sample_weight, dtype=np.float64)
    if weights.shape != (num_rows,):
        raise ValueError(f"sample_weight must have shape ({num_rows},)")
    return weights


def _fit_pairwise_logistic(
    model_a: np.ndarray,
    model_b: np.ndarray,
    labels: np.ndarray,
    sample_weight: np.ndarray,
    num_models: int,
) -> np.ndarray:
    """Fit pairwise logistic coefficients with damped Newton updates."""
    if num_models == 1:
        return np.zeros(1, dtype=np.float64)

    # Fix the last coefficient at zero. The official sklearn solve has the same
    # free additive constant; anchoring only chooses one representative solution.
    num_free = num_models - 1
    coefficients = np.zeros(num_free, dtype=np.float64)
    for _ in range(ELO_MAX_ITERATIONS):
        logits = _pairwise_logits(coefficients, model_a, model_b, num_free)
        probabilities = _sigmoid(logits)
        residual = sample_weight * (probabilities - labels)
        curvature = sample_weight * probabilities * (1.0 - probabilities)

        gradient = np.zeros(num_free, dtype=np.float64)
        hessian = np.zeros((num_free, num_free), dtype=np.float64)
        _accumulate_gradient_hessian(
            gradient=gradient,
            hessian=hessian,
            model_a=model_a,
            model_b=model_b,
            residual=residual,
            curvature=curvature,
            num_free=num_free,
        )
        hessian += ELO_RIDGE * np.eye(num_free)
        step = np.linalg.solve(hessian, gradient)
        step_norm = float(np.linalg.norm(step))
        if step_norm > ELO_MAX_STEP_NORM:
            step *= ELO_MAX_STEP_NORM / step_norm
        coefficients -= step
        if float(np.linalg.norm(step)) < ELO_TOLERANCE:
            break

    return np.concatenate([coefficients, np.zeros(1, dtype=np.float64)])


def _pairwise_logits(
    coefficients: np.ndarray,
    model_a: np.ndarray,
    model_b: np.ndarray,
    num_free: int,
) -> np.ndarray:
    """Return log(BASE) * (coef_a - coef_b) for all examples."""
    coef_a = np.where(model_a < num_free, coefficients[np.minimum(model_a, num_free - 1)], 0.0)
    coef_b = np.where(model_b < num_free, coefficients[np.minimum(model_b, num_free - 1)], 0.0)
    return ELO_LOG_BASE * (coef_a - coef_b)


def _accumulate_gradient_hessian(
    gradient: np.ndarray,
    hessian: np.ndarray,
    model_a: np.ndarray,
    model_b: np.ndarray,
    residual: np.ndarray,
    curvature: np.ndarray,
    num_free: int,
) -> None:
    """Accumulate X.T r and X.T W X for sparse pairwise design rows."""
    free_a_mask = model_a < num_free
    free_b_mask = model_b < num_free
    diagonal_indices = np.diag_indices(num_free)
    if np.any(free_a_mask):
        gradient += ELO_LOG_BASE * np.bincount(
            model_a[free_a_mask],
            weights=residual[free_a_mask],
            minlength=num_free,
        )
        hessian[diagonal_indices] += ELO_LOG_BASE**2 * np.bincount(
            model_a[free_a_mask],
            weights=curvature[free_a_mask],
            minlength=num_free,
        )
    if np.any(free_b_mask):
        gradient -= ELO_LOG_BASE * np.bincount(
            model_b[free_b_mask],
            weights=residual[free_b_mask],
            minlength=num_free,
        )
        hessian[diagonal_indices] += ELO_LOG_BASE**2 * np.bincount(
            model_b[free_b_mask],
            weights=curvature[free_b_mask],
            minlength=num_free,
        )

    free_pair_mask = free_a_mask & free_b_mask
    if np.any(free_pair_mask):
        offdiag_weight = -(ELO_LOG_BASE**2) * curvature[free_pair_mask]
        np.add.at(
            hessian,
            (model_a[free_pair_mask], model_b[free_pair_mask]),
            offdiag_weight,
        )
        np.add.at(
            hessian,
            (model_b[free_pair_mask], model_a[free_pair_mask]),
            offdiag_weight,
        )


def _sigmoid(values: np.ndarray) -> np.ndarray:
    """Return numerically stable sigmoid values."""
    clipped_values = np.clip(values, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-clipped_values))
