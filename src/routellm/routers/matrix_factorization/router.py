"""Inference router for paper bilinear Matrix Factorization checkpoints."""

import json
from pathlib import Path
from typing import cast

import torch

from routellm.models import EvaluationSample, RouterPrediction
from routellm.routers.base import BaseRouter
from routellm.routers.matrix_factorization import (
    MATRIX_FACTORIZATION_IMPLEMENTATION,
    MATRIX_FACTORIZATION_ROUTER_NAME,
    METADATA_FILENAME,
    MODEL_FILENAME,
    MODEL_VOCAB_FILENAME,
    STRONG_ANCHOR_MODEL,
    WEAK_ANCHOR_MODEL,
)
from routellm.routers.matrix_factorization.model import MatrixFactorizationModel


class MatrixFactorizationRouter(BaseRouter):
    """Score prompts with the paper GPT-4/Mixtral anchor MF signal."""

    def __init__(
        self,
        training_variant: str,
        model: MatrixFactorizationModel,
        model_vocab: dict[str, int],
        embedding_dim: int,
        strong_anchor: str = STRONG_ANCHOR_MODEL,
        weak_anchor: str = WEAK_ANCHOR_MODEL,
    ) -> None:
        """Initialize a loaded MF router."""
        super().__init__(MATRIX_FACTORIZATION_ROUTER_NAME, training_variant)
        self.model = model.eval()
        self.model_vocab = model_vocab
        self.embedding_dim = int(embedding_dim)
        self.strong_anchor = strong_anchor
        self.weak_anchor = weak_anchor
        self._validate_loaded_state()

    @classmethod
    def load(cls, checkpoint_dir: Path) -> "MatrixFactorizationRouter":
        """Load an MF router checkpoint."""
        metadata_path = checkpoint_dir / METADATA_FILENAME
        model_vocab_path = checkpoint_dir / MODEL_VOCAB_FILENAME
        model_path = checkpoint_dir / MODEL_FILENAME
        if not metadata_path.exists() or not model_vocab_path.exists() or not model_path.exists():
            raise FileNotFoundError(
                "Missing MF checkpoint files under "
                f"{checkpoint_dir}. Run `uv run python -m "
                "routellm.routers.matrix_factorization.train --variant <variant>` first."
            )
        with metadata_path.open("r", encoding="utf-8") as input_file:
            metadata = json.load(input_file)
        if metadata.get("implementation") != MATRIX_FACTORIZATION_IMPLEMENTATION:
            raise ValueError("MF checkpoint implementation is not paper_bilinear_mf")
        with model_vocab_path.open("r", encoding="utf-8") as input_file:
            loaded_vocab = json.load(input_file)
        model_vocab = {
            str(model_name): int(model_id)
            for model_name, model_id in cast(dict[str, object], loaded_vocab).items()
        }
        embedding_dim = int(metadata["embedding_dim"])
        model_embedding_dim = int(metadata["model_embedding_dim"])
        model = MatrixFactorizationModel(
            embedding_dim=embedding_dim,
            num_models=len(model_vocab),
            model_embedding_dim=model_embedding_dim,
        )
        state_dict = torch.load(model_path, map_location="cpu", weights_only=True)
        model.load_state_dict(cast(dict[str, torch.Tensor], state_dict))
        return cls(
            training_variant=str(metadata["training_variant"]),
            model=model,
            model_vocab=model_vocab,
            embedding_dim=embedding_dim,
            strong_anchor=str(metadata.get("strong_anchor", STRONG_ANCHOR_MODEL)),
            weak_anchor=str(metadata.get("weak_anchor", WEAK_ANCHOR_MODEL)),
        )

    def score(self, prompt: str, prompt_embedding: list[float] | None) -> float:
        """Return sigmoid(delta(strong anchor, q) - delta(weak anchor, q))."""
        del prompt
        if prompt_embedding is None:
            raise ValueError("Matrix Factorization requires an evaluation prompt embedding")
        if len(prompt_embedding) != self.embedding_dim:
            raise ValueError(
                "MF prompt embedding dimension mismatch "
                f"expected={self.embedding_dim} actual={len(prompt_embedding)}"
            )
        query_embedding = torch.tensor([prompt_embedding], dtype=torch.float32)
        strong_model_ids = torch.tensor([self.model_vocab[self.strong_anchor]], dtype=torch.long)
        weak_model_ids = torch.tensor([self.model_vocab[self.weak_anchor]], dtype=torch.long)
        with torch.no_grad():
            logit = self.model.score_pair(
                query_embedding,
                strong_model_ids,
                weak_model_ids,
            )
            score = float(torch.sigmoid(logit)[0].item())
        if score < 0.0 or score > 1.0:
            raise ValueError(f"MF score outside [0, 1]: {score}")
        return score

    def score_batch(
        self,
        samples: list[EvaluationSample],
        embeddings: dict[str, list[float]],
        weak_model: str,
        strong_model: str,
    ) -> list[RouterPrediction]:
        """Score samples with anchors while preserving actual routed pair metadata."""
        scored_samples = [sample for sample in samples if sample.id in embeddings]
        if not scored_samples:
            return []
        query_matrix = torch.tensor(
            [embeddings[sample.id] for sample in scored_samples],
            dtype=torch.float32,
        )
        if query_matrix.shape[1] != self.embedding_dim:
            raise ValueError(
                "MF prompt embedding dimension mismatch "
                f"expected={self.embedding_dim} actual={query_matrix.shape[1]}"
            )
        strong_model_ids = torch.full(
            (len(scored_samples),),
            self.model_vocab[self.strong_anchor],
            dtype=torch.long,
        )
        weak_model_ids = torch.full(
            (len(scored_samples),),
            self.model_vocab[self.weak_anchor],
            dtype=torch.long,
        )
        with torch.no_grad():
            logits = self.model.score_pair(query_matrix, strong_model_ids, weak_model_ids)
            scores = torch.sigmoid(logits).tolist()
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

    def _validate_loaded_state(self) -> None:
        """Validate anchor IDs and model dimensions for a loaded checkpoint."""
        missing_anchors = [
            model_name
            for model_name in (self.strong_anchor, self.weak_anchor)
            if model_name not in self.model_vocab
        ]
        if missing_anchors:
            missing_text = ", ".join(missing_anchors)
            raise ValueError(f"MF anchor models missing from model vocabulary: {missing_text}")
        if self.model.embedding_dim != self.embedding_dim:
            raise ValueError("MF checkpoint embedding dimension does not match model")
        if self.model.num_models != len(self.model_vocab):
            raise ValueError("MF model vocabulary size does not match embedding table")
