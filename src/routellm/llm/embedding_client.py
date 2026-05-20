"""Foundry embedding client for evaluation prompt caches."""

from datetime import UTC, datetime

from openai import OpenAI
from openai.types import CreateEmbeddingResponse

from routellm.config import Settings, get_settings
from routellm.llm.foundry_client import build_foundry_openai_client
from routellm.models import (
    EvaluationEmbeddingResult,
    EvaluationSample,
    FoundryEmbeddingResponse,
)


class FoundryEmbeddingClient:
    """Client for Foundry OpenAI v1 embedding deployments."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.client: OpenAI = build_foundry_openai_client(self.settings)

    def embed(self, sample: EvaluationSample) -> EvaluationEmbeddingResult:
        """Embed one evaluation prompt and package it as a cached result."""
        response = self.embed_text(sample.prompt)
        return EvaluationEmbeddingResult(
            sample_id=sample.id,
            dataset=sample.dataset,
            embedding_model=self.settings.embedding_model_name,
            embedding=response.embedding,
            created_at=datetime.now(UTC).isoformat(),
        )

    def embed_text(self, text: str) -> FoundryEmbeddingResponse:
        """Return an embedding vector and token usage for one text string."""
        deployment_name = (
            self.settings.azure_openai_embedding_deployment
            or self.settings.embedding_model_name
        )
        response = self.client.embeddings.create(
            model=deployment_name,
            input=text,
        )
        return _parse_embedding_response(response)


def _parse_embedding_response(response: CreateEmbeddingResponse) -> FoundryEmbeddingResponse:
    """Extract the first embedding vector and usage from an embeddings response."""
    if not response.data:
        raise ValueError("Embedding response had no data rows")

    embedding = [float(value) for value in response.data[0].embedding]
    input_tokens = response.usage.prompt_tokens if response.usage is not None else None

    return FoundryEmbeddingResponse(embedding=embedding, input_tokens=input_tokens)
