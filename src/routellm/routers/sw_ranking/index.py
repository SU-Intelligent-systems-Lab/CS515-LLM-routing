"""Build and load official SW-ranking weighted-Elo inference indexes."""

import argparse
import json
import logging
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from routellm.config import Settings, get_settings
from routellm.dataset.train.common import configure_logging
from routellm.dataset.train.load_train_dataset import load_train_dataset
from routellm.dataset.train.specs import TrainingVariant
from routellm.models import PairwisePreferenceSample
from routellm.routers.sw_ranking.elo import compute_elo_mle_with_tie, compute_tiers
from routellm.routers.tiers import normalize_model_name

LOGGER = logging.getLogger(__name__)
DEFAULT_SW_WEIGHT_BASE = 10.0
DEFAULT_NUM_TIERS = 10
OFFICIAL_SW_IMPLEMENTATION = "official_weighted_elo"
STRONG_ANCHOR_MODEL = "gpt-4-1106-preview"
WEAK_ANCHOR_MODEL = "mixtral-8x7b-instruct-v0.1"
INDEX_FILENAME = "index.npz"
METADATA_FILENAME = "metadata.json"


@dataclass(frozen=True)
class SWRankingIndex:
    """Loaded official SW-ranking index arrays and metadata."""

    normalized_embeddings: np.ndarray
    tier_model_a: np.ndarray
    tier_model_b: np.ndarray
    winner_codes: np.ndarray
    metadata: dict[str, object]


@dataclass(frozen=True)
class PairwiseBattleLoadResult:
    """Full pairwise battle rows retained for official SW-ranking."""

    battles: pd.DataFrame
    embeddings: np.ndarray
    total_rows: int
    retained_rows: int
    skipped_missing_embedding: int
    skipped_invalid_outcome: int
    winner_distribution: dict[str, int]
    model_distribution: dict[str, int]


def sw_ranking_checkpoint_dir(settings: Settings, variant: TrainingVariant) -> Path:
    """Return the official SW-ranking checkpoint directory for one variant."""
    return settings.checkpoint_dir / "sw_ranking" / variant.value


def build_sw_ranking_index(
    variant: TrainingVariant,
    weight_base: float = DEFAULT_SW_WEIGHT_BASE,
    num_tiers: int = DEFAULT_NUM_TIERS,
    force: bool = False,
) -> Path:
    """Create the official weighted-Elo/tier SW-ranking index."""
    settings = get_settings()
    output_dir = sw_ranking_checkpoint_dir(settings, variant)
    index_path = output_dir / INDEX_FILENAME
    metadata_path = output_dir / METADATA_FILENAME
    if _valid_existing_index(index_path, metadata_path) and not force:
        LOGGER.info("official SW-ranking index exists, skipping path=%s", output_dir)
        return output_dir

    load_result = load_pairwise_battles_with_stats(variant)
    if load_result.battles.empty:
        raise ValueError(f"No full pairwise rows retained for variant={variant.value}")

    model_ratings = compute_elo_mle_with_tie(load_result.battles)
    model_to_tier = compute_tiers(model_ratings, num_tiers=num_tiers)
    _validate_anchor_tiers(model_to_tier)

    tier_model_a = load_result.battles["model_a"].map(model_to_tier).to_numpy(dtype=np.int16)
    tier_model_b = load_result.battles["model_b"].map(model_to_tier).to_numpy(dtype=np.int16)
    winner_codes = load_result.battles["winner"].map(_winner_code).to_numpy(dtype=np.int8)
    normalized_embeddings = _l2_normalize(load_result.embeddings)
    tier_distribution = _tier_distribution(tier_model_a, tier_model_b, num_tiers)

    output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        index_path,
        normalized_embeddings=normalized_embeddings,
        tier_model_a=tier_model_a,
        tier_model_b=tier_model_b,
        winner_codes=winner_codes,
    )
    metadata = {
        "implementation": OFFICIAL_SW_IMPLEMENTATION,
        "router_name": "sw_ranking",
        "training_variant": variant.value,
        "embedding_model": settings.embedding_model_name,
        "weight_base": weight_base,
        "num_tiers": num_tiers,
        "strong_anchor": STRONG_ANCHOR_MODEL,
        "weak_anchor": WEAK_ANCHOR_MODEL,
        "strong_anchor_tier": model_to_tier[STRONG_ANCHOR_MODEL],
        "weak_anchor_tier": model_to_tier[WEAK_ANCHOR_MODEL],
        "model_to_tier": model_to_tier,
        "tier_distribution": tier_distribution,
        "global_model_ratings": {
            str(model_name): float(rating)
            for model_name, rating in model_ratings.items()
        },
        "num_training_rows": load_result.total_rows,
        "num_retained_rows": load_result.retained_rows,
        "winner_distribution": load_result.winner_distribution,
        "model_distribution": load_result.model_distribution,
        "skipped_missing_embedding": load_result.skipped_missing_embedding,
        "skipped_invalid_outcome": load_result.skipped_invalid_outcome,
    }
    with metadata_path.open("w", encoding="utf-8") as output_file:
        json.dump(metadata, output_file, indent=2)
    LOGGER.info(
        "wrote official SW-ranking index variant=%s rows=%s tiers=%s path=%s",
        variant.value,
        load_result.retained_rows,
        num_tiers,
        output_dir,
    )
    return output_dir


def load_sw_ranking_index(checkpoint_dir: Path) -> SWRankingIndex:
    """Load an official SW-ranking index and validate its metadata."""
    index_path = checkpoint_dir / INDEX_FILENAME
    metadata_path = checkpoint_dir / METADATA_FILENAME
    if not index_path.exists() or not metadata_path.exists():
        raise FileNotFoundError(f"Missing SW-ranking index files under {checkpoint_dir}")
    with metadata_path.open("r", encoding="utf-8") as input_file:
        metadata = json.load(input_file)
    if metadata.get("implementation") != OFFICIAL_SW_IMPLEMENTATION:
        raise ValueError(
            "SW-ranking index is not official_weighted_elo; rebuild with "
            "`uv run python -m routellm.routers.sw_ranking.index --force`"
        )
    index = np.load(index_path)
    return SWRankingIndex(
        normalized_embeddings=index["normalized_embeddings"].astype(np.float32, copy=False),
        tier_model_a=index["tier_model_a"].astype(np.int16, copy=False),
        tier_model_b=index["tier_model_b"].astype(np.int16, copy=False),
        winner_codes=index["winner_codes"].astype(np.int8, copy=False),
        metadata=metadata,
    )


def load_pairwise_battles_with_stats(variant: TrainingVariant) -> PairwiseBattleLoadResult:
    """Load full pairwise rows for official SW-ranking without tier filtering."""
    pairwise_rows = load_train_dataset(variant)
    battle_rows: list[dict[str, object]] = []
    embeddings: list[list[float]] = []
    skipped_missing_embedding = 0
    skipped_invalid_outcome = 0
    for row in pairwise_rows:
        if row.prompt_embedding is None:
            skipped_missing_embedding += 1
            continue
        winner = _winner(row)
        if winner is None:
            skipped_invalid_outcome += 1
            continue
        model_a = normalize_model_name(row.model_a)
        model_b = normalize_model_name(row.model_b)
        battle_rows.append({"model_a": model_a, "model_b": model_b, "winner": winner})
        embeddings.append(row.prompt_embedding)

    battles = pd.DataFrame(battle_rows, columns=["model_a", "model_b", "winner"])
    winner_counts = Counter(str(row["winner"]) for row in battle_rows)
    model_counts = Counter(str(row["model_a"]) for row in battle_rows)
    model_counts.update(str(row["model_b"]) for row in battle_rows)
    LOGGER.info(
        "loaded full pairwise battles variant=%s total=%s retained=%s "
        "missing_embedding=%s invalid_outcome=%s winners=%s models=%s",
        variant.value,
        len(pairwise_rows),
        len(battle_rows),
        skipped_missing_embedding,
        skipped_invalid_outcome,
        dict(winner_counts),
        len(model_counts),
    )
    return PairwiseBattleLoadResult(
        battles=battles,
        embeddings=np.asarray(embeddings, dtype=np.float32),
        total_rows=len(pairwise_rows),
        retained_rows=len(battle_rows),
        skipped_missing_embedding=skipped_missing_embedding,
        skipped_invalid_outcome=skipped_invalid_outcome,
        winner_distribution={
            "model_a": winner_counts.get("model_a", 0),
            "model_b": winner_counts.get("model_b", 0),
            "tie": winner_counts.get("tie", 0),
        },
        model_distribution=dict(sorted(model_counts.items())),
    )


def _valid_existing_index(index_path: Path, metadata_path: Path) -> bool:
    """Return whether an existing index already uses the official implementation."""
    if not index_path.exists() or not metadata_path.exists():
        return False
    with metadata_path.open("r", encoding="utf-8") as input_file:
        metadata = json.load(input_file)
    return metadata.get("implementation") == OFFICIAL_SW_IMPLEMENTATION


def _validate_anchor_tiers(model_to_tier: dict[str, int]) -> None:
    """Ensure the official anchor models are represented in the tier map."""
    missing_anchors = [
        model_name
        for model_name in (STRONG_ANCHOR_MODEL, WEAK_ANCHOR_MODEL)
        if model_name not in model_to_tier
    ]
    if missing_anchors:
        missing_text = ", ".join(missing_anchors)
        raise ValueError(f"SW-ranking anchor models missing from model_to_tier: {missing_text}")


def _winner(row: PairwisePreferenceSample) -> str | None:
    """Return official winner strings for one full pairwise row."""
    outcomes = [row.winner_model_a, row.winner_model_b, row.winner_tie]
    if sum(int(outcome) for outcome in outcomes) != 1:
        return None
    if row.winner_model_a:
        return "model_a"
    if row.winner_model_b:
        return "model_b"
    return "tie"


def _winner_code(winner: str) -> int:
    """Map winner strings into compact persisted codes."""
    if winner == "model_a":
        return 1
    if winner == "model_b":
        return -1
    return 0


def _tier_distribution(
    tier_model_a: np.ndarray,
    tier_model_b: np.ndarray,
    num_tiers: int,
) -> dict[str, int]:
    """Return how often each tier appears on either battle side."""
    counts = np.bincount(
        np.concatenate([tier_model_a.astype(np.int64), tier_model_b.astype(np.int64)]),
        minlength=num_tiers,
    )
    return {str(tier): int(count) for tier, count in enumerate(counts)}


def _l2_normalize(matrix: np.ndarray) -> np.ndarray:
    """Return row-normalized vectors with zero rows left unchanged."""
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    safe_norms = np.where(norms == 0.0, 1.0, norms)
    return matrix / safe_norms


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--variant",
        choices=[variant.value for variant in TrainingVariant],
        required=True,
    )
    parser.add_argument("--weight-base", type=float, default=DEFAULT_SW_WEIGHT_BASE)
    parser.add_argument("--num-tiers", type=int, default=DEFAULT_NUM_TIERS)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> None:
    """Run official SW-ranking index construction."""
    configure_logging()
    args = parse_args()
    build_sw_ranking_index(
        variant=TrainingVariant(args.variant),
        weight_base=float(args.weight_base),
        num_tiers=int(args.num_tiers),
        force=bool(args.force),
    )


if __name__ == "__main__":
    main()
