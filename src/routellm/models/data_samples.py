"""Pydantic data contracts for datasets and evaluation artifacts."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class StrictBaseModel(BaseModel):
    """Base model that rejects unexpected fields in persisted artifacts."""

    model_config = ConfigDict(extra="forbid")


class PairwisePreferenceSample(StrictBaseModel):
    """Canonical RouteLLM-style pairwise preference training sample."""

    id: str
    source: str
    prompt: str
    model_a: str
    model_b: str
    winner_model_a: bool
    winner_model_b: bool
    winner_tie: bool
    prompt_embedding: list[float] | None = None

    @field_validator("prompt_embedding")
    @classmethod
    def validate_prompt_embedding(cls, value: list[float] | None) -> list[float] | None:
        """Reject empty embeddings while allowing missing embeddings."""
        if value is not None and len(value) == 0:
            raise ValueError("prompt_embedding cannot be empty when provided")
        return value

    @model_validator(mode="after")
    def validate_single_outcome(self) -> "PairwisePreferenceSample":
        """Ensure the battle has exactly one recorded outcome."""
        outcomes = [self.winner_model_a, self.winner_model_b, self.winner_tie]
        if sum(int(outcome) for outcome in outcomes) != 1:
            raise ValueError("PairwisePreferenceSample must have exactly one winner flag")
        return self


class EvaluationMetadata(StrictBaseModel):
    """Typed metadata for evaluation samples from MMLU and GSM8K."""

    subject: str | None = None
    answer_index: int | None = None
    answer_letter: str | None = None
    choices: list[str] | None = None
    original_answer: str | None = None


class EvaluationSample(StrictBaseModel):
    """Standardized evaluation sample before model inference."""

    id: str
    dataset: str
    split: str
    prompt: str
    gold_answer: str
    metadata: EvaluationMetadata = Field(default_factory=EvaluationMetadata)


class LLMInferenceResult(StrictBaseModel):
    """Cached LLM response and grading result for one evaluation sample."""

    sample_id: str
    dataset: str
    model_name: str
    prompt: str
    raw_response: str
    parsed_answer: str | None = None
    gold_answer: str
    is_correct: bool | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    estimated_cost_usd: float | None = None
    created_at: str


class OrientedPreferenceSample(StrictBaseModel):
    """Preference sample oriented as strong-vs-weak for router training."""

    id: str
    source: str
    prompt: str
    prompt_embedding: list[float]
    strong_model: str
    weak_model: str
    label: Literal["strong_wins", "weak_wins", "tie"]

    @field_validator("prompt_embedding")
    @classmethod
    def validate_prompt_embedding(cls, value: list[float]) -> list[float]:
        """Require embeddings for oriented router-training samples."""
        if len(value) == 0:
            raise ValueError("prompt_embedding cannot be empty")
        return value


class EvaluationEmbeddingResult(StrictBaseModel):
    """Cached embedding for an evaluation prompt."""

    sample_id: str
    dataset: str
    embedding_model: str
    embedding: list[float]
    created_at: str


class RouterPrediction(StrictBaseModel):
    """Saved router score for one evaluation sample."""

    sample_id: str
    dataset: str
    router_name: str
    training_variant: str
    weak_model: str
    strong_model: str
    score_strong: float

    @field_validator("score_strong")
    @classmethod
    def validate_score(cls, value: float) -> float:
        """Keep router scores in probability-like range."""
        if value < 0.0 or value > 1.0:
            raise ValueError("score_strong must be between 0.0 and 1.0")
        return value


class RoutedEvaluationResult(StrictBaseModel):
    """Single point on a routed call-performance curve."""

    dataset: str
    router_name: str
    training_variant: str
    weak_model: str
    strong_model: str
    strong_call_rate: float
    raw_accuracy: float
    pgr: float | None = None
    num_samples: int

    @field_validator("strong_call_rate", "raw_accuracy")
    @classmethod
    def validate_unit_interval(cls, value: float) -> float:
        """Validate metrics that must be inside [0, 1]."""
        if value < 0.0 or value > 1.0:
            raise ValueError("Metric must be between 0.0 and 1.0")
        return value

    @field_validator("num_samples")
    @classmethod
    def validate_num_samples(cls, value: int) -> int:
        """Require at least one evaluated sample."""
        if value <= 0:
            raise ValueError("num_samples must be positive")
        return value


class RoutedCurvePoint(StrictBaseModel):
    """Single point on a routed call-performance curve."""

    dataset: str
    router_name: str
    training_variant: str
    weak_model: str
    strong_model: str
    target_strong_call_rate: float
    strong_call_rate: float
    routed_accuracy: float
    weak_accuracy: float
    strong_accuracy: float
    pgr: float | None
    num_samples: int

    @field_validator(
        "target_strong_call_rate",
        "strong_call_rate",
        "routed_accuracy",
        "weak_accuracy",
        "strong_accuracy",
    )
    @classmethod
    def validate_unit_interval(cls, value: float) -> float:
        """Validate metrics that must be inside [0, 1]."""
        if value < 0.0 or value > 1.0:
            raise ValueError("Metric must be between 0.0 and 1.0")
        return value

    @field_validator("num_samples")
    @classmethod
    def validate_num_samples(cls, value: int) -> int:
        """Require at least one evaluated sample."""
        if value <= 0:
            raise ValueError("num_samples must be positive")
        return value


class RouterSummaryMetrics(StrictBaseModel):
    """Summary metrics for one router call-performance curve."""

    dataset: str
    router_name: str
    training_variant: str
    weak_model: str
    strong_model: str
    weak_accuracy: float
    strong_accuracy: float
    accuracy_gap: float
    apgr: float | None
    apgr_decile_mean: float | None = None
    apgr_trapezoidal: float | None = None
    cpt_50: float | None
    cpt_50_pgr: float | None = None
    cpt_50_exact: float | None = None
    cpt_50_exact_pgr: float | None = None
    cpt_50_interp: float | None = None
    cpt_80: float | None
    cpt_80_pgr: float | None = None
    cpt_80_exact: float | None = None
    cpt_80_exact_pgr: float | None = None
    cpt_80_interp: float | None = None
    num_samples: int

    @field_validator("weak_accuracy", "strong_accuracy")
    @classmethod
    def validate_accuracy(cls, value: float) -> float:
        """Validate accuracies that must be inside [0, 1]."""
        if value < 0.0 or value > 1.0:
            raise ValueError("accuracy must be between 0.0 and 1.0")
        return value

    @field_validator("num_samples")
    @classmethod
    def validate_num_samples(cls, value: int) -> int:
        """Require at least one evaluated sample."""
        if value <= 0:
            raise ValueError("num_samples must be positive")
        return value
