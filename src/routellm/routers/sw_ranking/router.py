"""Official RouteLLM similarity-weighted ranking router.

The paper SW-ranking method does not reduce the training set to a binary
strong/weak label. For each evaluation prompt it reweights every full pairwise
training battle by embedding similarity, solves a local weighted Elo problem
over model tiers, and converts the official GPT-4/Mixtral anchor tier ratings
into a strong-win probability. That probability is then reused to route the
actual GPT-5.4 weak/strong pair in this reproduction.
"""

from pathlib import Path

import numpy as np
from routellm.models import EvaluationSample, RouterPrediction
from routellm.routers.base import BaseRouter
from routellm.routers.sw_ranking.elo import (
    compute_elo_mle_with_tie_arrays,
    strong_win_probability,
)
from routellm.routers.sw_ranking.index import (
    DEFAULT_SW_WEIGHT_BASE,
    OFFICIAL_SW_IMPLEMENTATION,
    load_sw_ranking_index,
)

SW_RANKING_ROUTER_NAME = "sw_ranking"


class SWRankingRouter(BaseRouter):
    """Score prompts with official weighted-Elo/tier SW-ranking."""

    def __init__(
        self,
        training_variant: str,
        normalized_embeddings: np.ndarray,
        tier_model_a: np.ndarray,
        tier_model_b: np.ndarray,
        winner_codes: np.ndarray,
        strong_anchor_tier: int,
        weak_anchor_tier: int,
        num_tiers: int,
        weight_base: float = DEFAULT_SW_WEIGHT_BASE,
    ) -> None:
        """Initialize a loaded official SW-ranking index."""
        super().__init__(SW_RANKING_ROUTER_NAME, training_variant)
        self.normalized_embeddings = normalized_embeddings.astype(np.float32, copy=False)
        self.tier_model_a = tier_model_a.astype(np.int16, copy=False)
        self.tier_model_b = tier_model_b.astype(np.int16, copy=False)
        self.winner_codes = winner_codes.astype(np.int8, copy=False)
        self.strong_anchor_tier = int(strong_anchor_tier)
        self.weak_anchor_tier = int(weak_anchor_tier)
        self.num_tiers = int(num_tiers)
        self.weight_base = float(weight_base)
        self._validate_index_shapes()

    @classmethod
    def load(cls, checkpoint_dir: Path) -> "SWRankingRouter":
        """Load an official SW-ranking router from an index directory."""
        index = load_sw_ranking_index(checkpoint_dir)
        metadata = index.metadata
        if metadata.get("implementation") != OFFICIAL_SW_IMPLEMENTATION:
            raise ValueError("SWRankingRouter requires an official_weighted_elo index")
        return cls(
            training_variant=str(metadata["training_variant"]),
            normalized_embeddings=index.normalized_embeddings,
            tier_model_a=index.tier_model_a,
            tier_model_b=index.tier_model_b,
            winner_codes=index.winner_codes,
            strong_anchor_tier=int(metadata["strong_anchor_tier"]),
            weak_anchor_tier=int(metadata["weak_anchor_tier"]),
            num_tiers=int(metadata["num_tiers"]),
            weight_base=float(metadata.get("weight_base", DEFAULT_SW_WEIGHT_BASE)),
        )

    def score(self, prompt: str, prompt_embedding: list[float] | None) -> float:
        """Return official SW-ranking P(strong anchor beats weak anchor | prompt)."""
        del prompt
        if prompt_embedding is None:
            raise ValueError("SW-ranking requires an evaluation prompt embedding")
        query_matrix = np.asarray([prompt_embedding], dtype=np.float32)
        return float(self._score_query_matrix(query_matrix)[0])

    def score_batch(
        self,
        samples: list[EvaluationSample],
        embeddings: dict[str, list[float]],
        weak_model: str,
        strong_model: str,
    ) -> list[RouterPrediction]:
        """Score evaluation samples while preserving actual routed pair metadata."""
        scored_samples = [sample for sample in samples if sample.id in embeddings]
        if not scored_samples:
            return []
        query_matrix = np.asarray([embeddings[sample.id] for sample in scored_samples], dtype=np.float32)
        scores = self._score_query_matrix(query_matrix)
        predictions: list[RouterPrediction] = []
        for sample, score in zip(scored_samples, scores, strict=True):
            predictions.append(
                RouterPrediction(
                    sample_id=sample.id,
                    dataset=sample.dataset,
                    router_name=self.router_name,
                    training_variant=self.training_variant,
                    weak_model=weak_model,
                    strong_model=strong_model,
                    score_strong=float(score),
                )
            )
        return predictions

    def _score_query_matrix(self, query_matrix: np.ndarray) -> np.ndarray:
        """Compute one official weighted-Elo score per query embedding row."""
        normalized_queries = _l2_normalize(query_matrix)
        similarities = self.normalized_embeddings @ normalized_queries.T
        scores = np.empty(similarities.shape[1], dtype=np.float32)
        for column in range(similarities.shape[1]):
            weights = self._weights_for_query(similarities[:, column])
            scores[column] = self._score_weighted_tier_battles(weights)
        return scores

    def _weights_for_query(self, similarities: np.ndarray) -> np.ndarray:
        """Return official `10 * 10 ** (similarity / max_similarity)` weights."""
        max_similarity = float(np.max(similarities))
        if max_similarity <= 0.0:
            raise ValueError("SW-ranking max similarity must be positive")
        return (
            self.weight_base
            * np.power(self.weight_base, similarities.astype(np.float64) / max_similarity)
        )

    def _score_weighted_tier_battles(self, weights: np.ndarray) -> float:
        """Solve local weighted Elo over tier-pair battles and score anchors."""
        local_ratings = compute_elo_mle_with_tie_arrays(
            model_a=self.tier_model_a.astype(np.int64, copy=False),
            model_b=self.tier_model_b.astype(np.int64, copy=False),
            winner_codes=self.winner_codes,
            num_models=self.num_tiers,
            sample_weight=weights,
        )
        if self.weak_anchor_tier >= len(local_ratings):
            raise ValueError(f"weak anchor tier missing from local Elo: {self.weak_anchor_tier}")
        if self.strong_anchor_tier >= len(local_ratings):
            raise ValueError(f"strong anchor tier missing from local Elo: {self.strong_anchor_tier}")
        score = strong_win_probability(
            weak_score=float(local_ratings[self.weak_anchor_tier]),
            strong_score=float(local_ratings[self.strong_anchor_tier]),
        )
        if score < 0.0 or score > 1.0:
            raise ValueError(f"SW-ranking score outside [0, 1]: {score}")
        return score

    def _validate_index_shapes(self) -> None:
        """Validate that all persisted per-row arrays describe the same battles."""
        row_count = len(self.normalized_embeddings)
        if len(self.tier_model_a) != row_count:
            raise ValueError("tier_model_a length must match embeddings")
        if len(self.tier_model_b) != row_count:
            raise ValueError("tier_model_b length must match embeddings")
        if len(self.winner_codes) != row_count:
            raise ValueError("winner_codes length must match embeddings")
        if self.strong_anchor_tier < 0 or self.strong_anchor_tier >= self.num_tiers:
            raise ValueError("strong anchor tier is outside configured tier range")
        if self.weak_anchor_tier < 0 or self.weak_anchor_tier >= self.num_tiers:
            raise ValueError("weak anchor tier is outside configured tier range")
        all_tiers = np.concatenate([self.tier_model_a, self.tier_model_b])
        if not np.any(all_tiers == self.strong_anchor_tier):
            raise ValueError("strong anchor tier is absent from tier-pair battles")
        if not np.any(all_tiers == self.weak_anchor_tier):
            raise ValueError("weak anchor tier is absent from tier-pair battles")
def _l2_normalize(matrix: np.ndarray) -> np.ndarray:
    """Return row-normalized vectors with zero rows left unchanged."""
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    safe_norms = np.where(norms == 0.0, 1.0, norms)
    return matrix / safe_norms
