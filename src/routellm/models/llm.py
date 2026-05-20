"""Typed models for LLM service responses and cost accounting."""

from pydantic import BaseModel, ConfigDict, field_validator


class FoundryChatResponse(BaseModel):
    """Normalized Responses API output details."""

    model_config = ConfigDict(frozen=True)

    raw_response: str
    input_tokens: int | None = None
    output_tokens: int | None = None


class FoundryEmbeddingResponse(BaseModel):
    """Normalized embedding response details."""

    model_config = ConfigDict(frozen=True)

    embedding: list[float]
    input_tokens: int | None = None

    @field_validator("embedding")
    @classmethod
    def validate_embedding(cls, value: list[float]) -> list[float]:
        """Reject empty embeddings from the model service."""
        if not value:
            raise ValueError("embedding cannot be empty")
        return value


class TokenUsage(BaseModel):
    """Token usage returned by a model service response."""

    model_config = ConfigDict(frozen=True)

    input_tokens: int | None = None
    output_tokens: int | None = None


class ModelPricing(BaseModel):
    """Per-million-token pricing for one model."""

    model_config = ConfigDict(frozen=True)

    input_cost_per_million_tokens: float | None = None
    output_cost_per_million_tokens: float | None = None
