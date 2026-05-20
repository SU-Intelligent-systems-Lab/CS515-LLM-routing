"""Runtime conversion from canonical pairwise rows to router-training rows."""

import logging
from collections import Counter
from dataclasses import dataclass

from routellm.dataset.train.load_train_dataset import load_train_dataset
from routellm.dataset.train.specs import TrainingSource, TrainingVariant
from routellm.models import OrientedPreferenceSample, PairwisePreferenceSample
from routellm.routers.tiers import get_arena_model_class, normalize_model_name

LOGGER = logging.getLogger(__name__)
JUDGE_GOLD_STRONG_MODEL = "gpt-4-1106-preview"
JUDGE_GOLD_WEAK_MODEL = "mixtral-8x7b-instruct-v0.1"


@dataclass(frozen=True)
class OrientedPreferenceLoadResult:
    """Loaded oriented preferences plus diagnostics for metadata/reporting."""

    rows: list[OrientedPreferenceSample]
    total_rows: int
    retained_rows: int
    skipped_missing_embedding: int
    skipped_invalid_pair: int
    skipped_invalid_outcome: int
    label_distribution: dict[str, int]


def load_oriented_preferences(
    variant: TrainingVariant,
) -> list[OrientedPreferenceSample]:
    """Load paper-valid oriented preferences for a training variant."""
    return load_oriented_preferences_with_stats(variant).rows


def load_oriented_preferences_with_stats(
    variant: TrainingVariant,
) -> OrientedPreferenceLoadResult:
    """Load and orient a variant while retaining skip and label statistics."""
    pairwise_rows = load_train_dataset(variant)
    oriented_rows: list[OrientedPreferenceSample] = []
    skipped_missing_embedding = 0
    skipped_invalid_pair = 0
    skipped_invalid_outcome = 0

    for row in pairwise_rows:
        if row.prompt_embedding is None:
            skipped_missing_embedding += 1
            continue
        label = _validated_label(row)
        if label is None:
            skipped_invalid_outcome += 1
            continue
        oriented_row = _orient_row(row, label)
        if oriented_row is None:
            skipped_invalid_pair += 1
            continue
        oriented_rows.append(oriented_row)

    label_counts = Counter(row.label for row in oriented_rows)
    label_distribution = {label: label_counts.get(label, 0) for label in _LABELS}
    LOGGER.info(
        "loaded oriented preferences variant=%s total=%s retained=%s "
        "missing_embedding=%s invalid_pair=%s invalid_outcome=%s labels=%s",
        variant.value,
        len(pairwise_rows),
        len(oriented_rows),
        skipped_missing_embedding,
        skipped_invalid_pair,
        skipped_invalid_outcome,
        label_distribution,
    )
    return OrientedPreferenceLoadResult(
        rows=oriented_rows,
        total_rows=len(pairwise_rows),
        retained_rows=len(oriented_rows),
        skipped_missing_embedding=skipped_missing_embedding,
        skipped_invalid_pair=skipped_invalid_pair,
        skipped_invalid_outcome=skipped_invalid_outcome,
        label_distribution=label_distribution,
    )


_LABELS: tuple[str, str, str] = ("strong_wins", "weak_wins", "tie")


def _validated_label(row: PairwisePreferenceSample) -> str | None:
    """Return the raw winner side if exactly one winner flag is active."""
    outcomes = [row.winner_model_a, row.winner_model_b, row.winner_tie]
    if sum(int(outcome) for outcome in outcomes) != 1:
        LOGGER.warning("skipping invalid outcome flags sample_id=%s", row.id)
        return None
    if row.winner_model_a:
        return "model_a"
    if row.winner_model_b:
        return "model_b"
    return "tie"


def _orient_row(
    row: PairwisePreferenceSample,
    raw_label: str,
) -> OrientedPreferenceSample | None:
    """Orient one persisted row as strong-vs-weak according to its source."""
    if row.source == TrainingSource.ARENA.value:
        strong_side, weak_side = _arena_strong_weak_sides(row)
    elif row.source in {TrainingSource.JUDGE.value, TrainingSource.GOLD.value}:
        strong_side, weak_side = _fixed_augmented_strong_weak_sides(row)
    else:
        LOGGER.warning("skipping unsupported training source sample_id=%s source=%s", row.id, row.source)
        return None

    if strong_side is None or weak_side is None:
        return None

    return OrientedPreferenceSample(
        id=row.id,
        source=row.source,
        prompt=row.prompt,
        prompt_embedding=row.prompt_embedding or [],
        strong_model=_model_for_side(row, strong_side),
        weak_model=_model_for_side(row, weak_side),
        label=_oriented_label(raw_label, strong_side, weak_side),
    )


def _arena_strong_weak_sides(
    row: PairwisePreferenceSample,
) -> tuple[str | None, str | None]:
    """Return strong and weak sides for paper-valid Arena tier pairs."""
    class_a = get_arena_model_class(row.model_a)
    class_b = get_arena_model_class(row.model_b)
    if class_a == "strong" and class_b == "weak":
        return "model_a", "model_b"
    if class_b == "strong" and class_a == "weak":
        return "model_b", "model_a"
    return None, None


def _fixed_augmented_strong_weak_sides(
    row: PairwisePreferenceSample,
) -> tuple[str | None, str | None]:
    """Return strong and weak sides for RouteLLM's fixed augmented pair."""
    model_a = normalize_model_name(row.model_a)
    model_b = normalize_model_name(row.model_b)
    if model_a == JUDGE_GOLD_STRONG_MODEL and model_b == JUDGE_GOLD_WEAK_MODEL:
        return "model_a", "model_b"
    if model_b == JUDGE_GOLD_STRONG_MODEL and model_a == JUDGE_GOLD_WEAK_MODEL:
        return "model_b", "model_a"
    LOGGER.warning(
        "skipping augmented row with unexpected pair sample_id=%s model_a=%s model_b=%s",
        row.id,
        row.model_a,
        row.model_b,
    )
    return None, None


def _model_for_side(row: PairwisePreferenceSample, side: str) -> str:
    """Return the model name stored on a persisted model side."""
    if side == "model_a":
        return normalize_model_name(row.model_a)
    return normalize_model_name(row.model_b)


def _oriented_label(raw_label: str, strong_side: str, weak_side: str) -> str:
    """Map a persisted side winner into a strong/weak/tie training target."""
    if raw_label == strong_side:
        return "strong_wins"
    if raw_label == weak_side:
        return "weak_wins"
    return "tie"
