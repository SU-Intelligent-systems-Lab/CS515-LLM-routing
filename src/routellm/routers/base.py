"""Base interface for RouteLLM-style query routers."""

from abc import ABC, abstractmethod
from pathlib import Path

from routellm.models import EvaluationSample, RouterPrediction


class BaseRouter(ABC):
    """Router that scores how strongly a prompt should be sent to the strong model."""

    router_name: str
    training_variant: str

    def __init__(self, router_name: str, training_variant: str) -> None:
        """Initialize common router metadata."""
        self.router_name = router_name
        self.training_variant = training_variant

    @abstractmethod
    def score(self, prompt: str, prompt_embedding: list[float] | None) -> float:
        """Return a probability-like score for routing the prompt to the strong model."""

    def score_batch(
        self,
        samples: list[EvaluationSample],
        embeddings: dict[str, list[float]],
        weak_model: str,
        strong_model: str,
    ) -> list[RouterPrediction]:
        """Score evaluation samples and return persistable router predictions."""
        predictions: list[RouterPrediction] = []
        for sample in samples:
            predictions.append(
                RouterPrediction(
                    sample_id=sample.id,
                    dataset=sample.dataset,
                    router_name=self.router_name,
                    training_variant=self.training_variant,
                    weak_model=weak_model,
                    strong_model=strong_model,
                    score_strong=self.score(sample.prompt, embeddings.get(sample.id)),
                )
            )
        return predictions

    def save(self, output_dir: Path) -> None:
        """Persist router state if the implementation has trainable parameters."""
        output_dir.mkdir(parents=True, exist_ok=True)

    @classmethod
    def load(cls, checkpoint_dir: Path) -> "BaseRouter":
        """Load a router checkpoint."""
        raise NotImplementedError(f"{cls.__name__} does not implement checkpoint loading")
