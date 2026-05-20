"""Tests for the Matrix Factorization router."""

import unittest

import torch

from routellm.models import EvaluationSample
from routellm.routers.matrix_factorization import STRONG_ANCHOR_MODEL, WEAK_ANCHOR_MODEL
from routellm.routers.matrix_factorization.model import MatrixFactorizationModel
from routellm.routers.matrix_factorization.router import MatrixFactorizationRouter


class MatrixFactorizationRouterTest(unittest.TestCase):
    """Validate MF model scoring and anchor-based routing metadata."""

    def test_score_pair_returns_one_logit_per_row(self) -> None:
        """MF score_pair should return batch-shaped pair logits."""
        model = MatrixFactorizationModel(
            embedding_dim=3,
            num_models=2,
            model_embedding_dim=4,
        )
        query_embeddings = torch.ones((2, 3), dtype=torch.float32)
        strong_model_ids = torch.tensor([0, 0], dtype=torch.long)
        weak_model_ids = torch.tensor([1, 1], dtype=torch.long)

        logits = model.score_pair(query_embeddings, strong_model_ids, weak_model_ids)

        self.assertEqual(tuple(logits.shape), (2,))

    def test_router_scores_anchor_pair_but_preserves_served_pair(self) -> None:
        """GPT-5.4 served model names should not be required in the MF vocab."""
        model = MatrixFactorizationModel(
            embedding_dim=3,
            num_models=2,
            model_embedding_dim=4,
        )
        router = MatrixFactorizationRouter(
            training_variant="arena",
            model=model,
            model_vocab={STRONG_ANCHOR_MODEL: 0, WEAK_ANCHOR_MODEL: 1},
            embedding_dim=3,
        )
        sample = EvaluationSample(
            id="mmlu:test",
            dataset="mmlu",
            split="test",
            prompt="Question?",
            gold_answer="A",
        )

        predictions = router.score_batch(
            samples=[sample],
            embeddings={"mmlu:test": [0.1, 0.2, 0.3]},
            weak_model="gpt-5.4-nano",
            strong_model="gpt-5.4-mini",
        )

        self.assertEqual(len(predictions), 1)
        self.assertEqual(predictions[0].weak_model, "gpt-5.4-nano")
        self.assertEqual(predictions[0].strong_model, "gpt-5.4-mini")
        self.assertGreaterEqual(predictions[0].score_strong, 0.0)
        self.assertLessEqual(predictions[0].score_strong, 1.0)


if __name__ == "__main__":
    unittest.main()
