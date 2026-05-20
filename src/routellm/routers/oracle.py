"""Non-deployable oracle router for routed-evaluation upper bounds."""

from routellm.models import EvaluationSample, LLMInferenceResult, RouterPrediction
from routellm.routers.base import BaseRouter
from routellm.routers.random import DEFAULT_BASELINE_VARIANT

ORACLE_ROUTER_NAME = "oracle"


class OracleRouter(BaseRouter):
    """Score samples by the true weak/strong correctness relation."""

    def __init__(
        self,
        weak_results: dict[str, LLMInferenceResult],
        strong_results: dict[str, LLMInferenceResult],
        training_variant: str = DEFAULT_BASELINE_VARIANT,
    ) -> None:
        """Initialize the oracle with cached weak and strong outcomes."""
        super().__init__(ORACLE_ROUTER_NAME, training_variant)
        self.weak_results = weak_results
        self.strong_results = strong_results

    def score(self, prompt: str, prompt_embedding: list[float] | None) -> float:
        """Oracle scores need sample IDs, so use score_batch instead."""
        del prompt, prompt_embedding
        raise NotImplementedError("OracleRouter requires sample IDs; call score_batch")

    def score_batch(
        self,
        samples: list[EvaluationSample],
        embeddings: dict[str, list[float]],
        weak_model: str,
        strong_model: str,
    ) -> list[RouterPrediction]:
        """Score strong-only as 1.0, ties as 0.5, and weak-only as 0.0."""
        del embeddings
        predictions: list[RouterPrediction] = []
        for sample in samples:
            weak_result = self.weak_results.get(sample.id)
            strong_result = self.strong_results.get(sample.id)
            if (
                weak_result is None
                or strong_result is None
                or weak_result.is_correct is None
                or strong_result.is_correct is None
            ):
                continue
            score = _oracle_score(
                weak_correct=weak_result.is_correct,
                strong_correct=strong_result.is_correct,
            )
            predictions.append(
                RouterPrediction(
                    sample_id=sample.id,
                    dataset=sample.dataset,
                    router_name=self.router_name,
                    training_variant=self.training_variant,
                    weak_model=weak_model,
                    strong_model=strong_model,
                    score_strong=score,
                )
            )
        return predictions


def _oracle_score(weak_correct: bool, strong_correct: bool) -> float:
    """Return the exact oracle ordering for binary correctness outcomes."""
    if strong_correct and not weak_correct:
        return 1.0
    if strong_correct == weak_correct:
        return 0.5
    return 0.0
