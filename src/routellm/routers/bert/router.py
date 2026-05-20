"""Inference router for paper BERT-base classifier checkpoints."""

import json
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from transformers.tokenization_utils_base import BatchEncoding, PreTrainedTokenizerBase

from routellm.models import EvaluationSample, RouterPrediction
from routellm.routers.base import BaseRouter
from routellm.routers.bert import (
    BERT_IMPLEMENTATION,
    BERT_ROUTER_NAME,
    METADATA_FILENAME,
    MODEL_DIRNAME,
    TOKENIZER_DIRNAME,
)


class BERTRouter(BaseRouter):
    """Score prompts with a fine-tuned prompt-only BERT classifier."""

    def __init__(
        self,
        training_variant: str,
        model: torch.nn.Module,
        tokenizer: PreTrainedTokenizerBase,
        max_sequence_length: int,
        device: torch.device,
    ) -> None:
        """Initialize a loaded BERT router checkpoint."""
        super().__init__(BERT_ROUTER_NAME, training_variant)
        self.model = model.eval().to(device)
        self.tokenizer = tokenizer
        self.max_sequence_length = int(max_sequence_length)
        self.device = device

    @classmethod
    def load(cls, checkpoint_dir: Path) -> "BERTRouter":
        """Load a BERT router checkpoint."""
        metadata_path = checkpoint_dir / METADATA_FILENAME
        model_path = checkpoint_dir / MODEL_DIRNAME
        tokenizer_path = checkpoint_dir / TOKENIZER_DIRNAME
        if not metadata_path.exists() or not model_path.exists() or not tokenizer_path.exists():
            raise FileNotFoundError(
                "Missing BERT checkpoint files under "
                f"{checkpoint_dir}. Run `uv run python -m "
                "routellm.routers.bert.train --variant <variant>` first."
            )
        with metadata_path.open("r", encoding="utf-8") as input_file:
            metadata = json.load(input_file)
        if metadata.get("implementation") != BERT_IMPLEMENTATION:
            raise ValueError("BERT checkpoint implementation is not paper_bert_base_binary_classifier")
        model = AutoModelForSequenceClassification.from_pretrained(model_path)
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
        return cls(
            training_variant=str(metadata["training_variant"]),
            model=model,
            tokenizer=tokenizer,
            max_sequence_length=int(metadata["max_sequence_length"]),
            device=_device(),
        )

    def score(self, prompt: str, prompt_embedding: list[float] | None) -> float:
        """Return sigmoid(W h_CLS + b) for one prompt-only query."""
        del prompt_embedding
        scores = self._score_prompts([prompt])
        return scores[0]

    def score_batch(
        self,
        samples: list[EvaluationSample],
        embeddings: dict[str, list[float]],
        weak_model: str,
        strong_model: str,
    ) -> list[RouterPrediction]:
        """Score evaluation prompts while preserving evaluated pair metadata."""
        del embeddings
        scores = self._score_prompts([sample.prompt for sample in samples])
        return [
            RouterPrediction(
                sample_id=sample.id,
                dataset=sample.dataset,
                router_name=self.router_name,
                training_variant=self.training_variant,
                weak_model=weak_model,
                strong_model=strong_model,
                score_strong=score,
            )
            for sample, score in zip(samples, scores, strict=True)
        ]

    def _score_prompts(self, prompts: list[str], batch_size: int = 32) -> list[float]:
        """Score prompts in small batches."""
        scores: list[float] = []
        with torch.no_grad():
            for start in range(0, len(prompts), batch_size):
                prompt_batch = prompts[start : start + batch_size]
                encoded = self.tokenizer(
                    prompt_batch,
                    max_length=self.max_sequence_length,
                    padding=True,
                    truncation=True,
                    return_tensors="pt",
                )
                input_batch = _to_device(encoded, self.device)
                outputs = self.model(**input_batch)
                logits = outputs.logits.squeeze(-1)
                batch_scores = torch.sigmoid(logits).detach().cpu().tolist()
                scores.extend(float(score) for score in batch_scores)
        return scores


def _to_device(encoded: BatchEncoding, device: torch.device) -> BatchEncoding:
    """Move tokenizer tensors to the router device."""
    return BatchEncoding(
        {
            key: value.to(device)
            for key, value in encoded.items()
            if isinstance(value, torch.Tensor)
        }
    )


def _device() -> torch.device:
    """Return the best available local torch device."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
