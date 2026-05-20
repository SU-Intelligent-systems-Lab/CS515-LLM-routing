"""Sanity tests for official SW-ranking."""

import unittest

import numpy as np
import pandas as pd

from routellm.routers.sw_ranking.elo import (
    compute_elo_mle_with_tie,
    compute_elo_mle_with_tie_arrays,
    strong_win_probability,
)
from routellm.routers.sw_ranking.router import SWRankingRouter


class OfficialWeightedEloTest(unittest.TestCase):
    """Validate official weighted-Elo/tier scoring invariants."""

    def test_elo_prefers_consistent_winner(self) -> None:
        """A model with repeated wins should receive a higher Elo score."""
        battles = pd.DataFrame(
            {
                "model_a": ["strong", "strong", "strong"],
                "model_b": ["weak", "weak", "weak"],
                "winner": ["model_a", "model_a", "model_a"],
            }
        )
        ratings = compute_elo_mle_with_tie(battles)
        self.assertGreater(float(ratings["strong"]), float(ratings["weak"]))

    def test_ties_keep_tier_scores_close(self) -> None:
        """Tie-only rows should not silently become strong wins."""
        ratings = compute_elo_mle_with_tie_arrays(
            model_a=np.asarray([0, 0, 0], dtype=np.int64),
            model_b=np.asarray([1, 1, 1], dtype=np.int64),
            winner_codes=np.asarray([0, 0, 0], dtype=np.int8),
            num_models=2,
        )
        self.assertAlmostEqual(float(ratings[0]), float(ratings[1]), places=5)

    def test_official_router_scores_anchor_probability(self) -> None:
        """Official router should return a bounded score above half when anchor tier wins."""
        router = SWRankingRouter(
            training_variant="test",
            normalized_embeddings=np.asarray([[1.0, 0.0], [1.0, 0.0]], dtype=np.float32),
            tier_model_a=np.asarray([0, 0], dtype=np.int16),
            tier_model_b=np.asarray([1, 1], dtype=np.int16),
            winner_codes=np.asarray([1, 1], dtype=np.int8),
            strong_anchor_tier=0,
            weak_anchor_tier=1,
            num_tiers=2,
        )
        score = router.score("prompt", [1.0, 0.0])
        self.assertGreater(score, 0.5)
        self.assertLessEqual(score, 1.0)

    def test_strong_win_probability_bounds(self) -> None:
        """Elo conversion should stay in probability range."""
        score = strong_win_probability(weak_score=900.0, strong_score=1100.0)
        self.assertGreater(score, 0.0)
        self.assertLess(score, 1.0)


if __name__ == "__main__":
    unittest.main()
