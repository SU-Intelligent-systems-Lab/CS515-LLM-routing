"""Paper bilinear Matrix Factorization model for RouteLLM routing."""

import torch
from torch import nn


class MatrixFactorizationModel(nn.Module):
    """Score model/query quality with the paper's bilinear MF equation."""

    def __init__(
        self,
        embedding_dim: int,
        num_models: int,
        model_embedding_dim: int,
    ) -> None:
        """Initialize learned model embeddings plus query projection."""
        super().__init__()
        self.embedding_dim = int(embedding_dim)
        self.num_models = int(num_models)
        self.model_embedding_dim = int(model_embedding_dim)
        self.model_embedding = nn.Embedding(num_models, model_embedding_dim)
        self.query_projection = nn.Linear(embedding_dim, model_embedding_dim)
        self.output_layer = nn.Linear(model_embedding_dim, 1, bias=False)

    def forward(
        self,
        query_embedding: torch.Tensor,
        model_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Return delta(M, q) for each query/model row."""
        projected_query = self.query_projection(query_embedding)
        model_vector = self.model_embedding(model_ids)
        interaction = model_vector * projected_query
        return self.output_layer(interaction).squeeze(-1)

    def score_pair(
        self,
        query_embedding: torch.Tensor,
        strong_model_ids: torch.Tensor,
        weak_model_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Return delta(strong, q) - delta(weak, q)."""
        strong_score = self.forward(query_embedding, strong_model_ids)
        weak_score = self.forward(query_embedding, weak_model_ids)
        return strong_score - weak_score
