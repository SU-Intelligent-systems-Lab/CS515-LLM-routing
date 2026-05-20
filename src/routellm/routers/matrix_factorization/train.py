"""Train the paper bilinear Matrix Factorization router."""

import argparse
import json
import logging
import random
from collections import Counter
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from routellm.config import Settings, get_settings
from routellm.dataset.train.common import configure_logging
from routellm.dataset.train.specs import TrainingVariant
from routellm.models import OrientedPreferenceSample
from routellm.routers.data import load_oriented_preferences_with_stats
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
from routellm.routers.tiers import normalize_model_name

LOGGER = logging.getLogger(__name__)
DEFAULT_EPOCHS = 10
DEFAULT_BATCH_SIZE = 64
DEFAULT_LEARNING_RATE = 3e-4
DEFAULT_WEIGHT_DECAY = 1e-5
DEFAULT_MODEL_EMBEDDING_DIM = 128
DEFAULT_SEED = 42
LABEL_TARGETS: dict[str, float] = {
    "strong_wins": 1.0,
    "tie": 0.5,
    "weak_wins": 0.0,
}


@dataclass(frozen=True)
class MFTrainingTensors:
    """Tensorized MF training rows plus metadata needed for checkpointing."""

    query_embeddings: torch.Tensor
    strong_model_ids: torch.Tensor
    weak_model_ids: torch.Tensor
    labels: torch.Tensor
    model_vocab: dict[str, int]
    embedding_dim: int
    label_distribution: dict[str, int]


def matrix_factorization_checkpoint_dir(
    settings: Settings,
    variant: TrainingVariant,
) -> Path:
    """Return the MF checkpoint directory for one training variant."""
    return settings.checkpoint_dir / "matrix_factorization" / variant.value


def train_matrix_factorization(
    variant: TrainingVariant,
    epochs: int = DEFAULT_EPOCHS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    learning_rate: float = DEFAULT_LEARNING_RATE,
    weight_decay: float = DEFAULT_WEIGHT_DECAY,
    model_embedding_dim: int = DEFAULT_MODEL_EMBEDDING_DIM,
    seed: int = DEFAULT_SEED,
    force: bool = False,
) -> Path:
    """Train and persist one MF checkpoint."""
    settings = get_settings()
    output_dir = matrix_factorization_checkpoint_dir(settings, variant)
    if _valid_existing_checkpoint(output_dir) and not force:
        LOGGER.info("MF checkpoint exists, skipping path=%s", output_dir)
        return output_dir
    _validate_positive_hyperparameters(
        epochs=epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        model_embedding_dim=model_embedding_dim,
    )
    _set_random_seeds(seed)
    load_result = load_oriented_preferences_with_stats(variant)
    tensors = _tensorize_rows(load_result.rows)
    dataset = TensorDataset(
        tensors.query_embeddings,
        tensors.strong_model_ids,
        tensors.weak_model_ids,
        tensors.labels,
    )
    generator = torch.Generator()
    generator.manual_seed(seed)
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        generator=generator,
    )
    model = MatrixFactorizationModel(
        embedding_dim=tensors.embedding_dim,
        num_models=len(tensors.model_vocab),
        model_embedding_dim=model_embedding_dim,
    )
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay,
    )
    final_train_loss = _train_epochs(
        model=model,
        dataloader=dataloader,
        criterion=criterion,
        optimizer=optimizer,
        epochs=epochs,
    )
    _write_checkpoint(
        output_dir=output_dir,
        model=model,
        model_vocab=tensors.model_vocab,
        metadata={
            "router_name": MATRIX_FACTORIZATION_ROUTER_NAME,
            "implementation": MATRIX_FACTORIZATION_IMPLEMENTATION,
            "training_variant": variant.value,
            "embedding_model": settings.embedding_model_name,
            "embedding_dim": tensors.embedding_dim,
            "model_embedding_dim": model_embedding_dim,
            "batch_size": batch_size,
            "learning_rate": learning_rate,
            "weight_decay": weight_decay,
            "epochs": epochs,
            "seed": seed,
            "num_training_rows": load_result.total_rows,
            "num_retained_rows": load_result.retained_rows,
            "skipped_missing_embedding": load_result.skipped_missing_embedding,
            "skipped_invalid_pair": load_result.skipped_invalid_pair,
            "skipped_invalid_outcome": load_result.skipped_invalid_outcome,
            "label_distribution": tensors.label_distribution,
            "model_vocab_size": len(tensors.model_vocab),
            "model_vocab": tensors.model_vocab,
            "strong_anchor": STRONG_ANCHOR_MODEL,
            "weak_anchor": WEAK_ANCHOR_MODEL,
            "final_train_loss": final_train_loss,
            "created_at": datetime.now(UTC).isoformat(),
        },
    )
    LOGGER.info(
        "wrote MF checkpoint variant=%s rows=%s vocab=%s loss=%.6f path=%s",
        variant.value,
        len(dataset),
        len(tensors.model_vocab),
        final_train_loss,
        output_dir,
    )
    return output_dir


def _valid_existing_checkpoint(output_dir: Path) -> bool:
    """Return whether all MF checkpoint files already exist."""
    return (
        (output_dir / MODEL_FILENAME).exists()
        and (output_dir / MODEL_VOCAB_FILENAME).exists()
        and (output_dir / METADATA_FILENAME).exists()
    )


def _validate_positive_hyperparameters(
    epochs: int,
    batch_size: int,
    learning_rate: float,
    weight_decay: float,
    model_embedding_dim: int,
) -> None:
    """Validate training hyperparameters before loading data."""
    if epochs <= 0:
        raise ValueError("epochs must be positive")
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if learning_rate <= 0.0:
        raise ValueError("learning_rate must be positive")
    if weight_decay < 0.0:
        raise ValueError("weight_decay cannot be negative")
    if model_embedding_dim <= 0:
        raise ValueError("model_embedding_dim must be positive")


def _set_random_seeds(seed: int) -> None:
    """Set Python, NumPy, and torch seeds."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _tensorize_rows(rows: list[OrientedPreferenceSample]) -> MFTrainingTensors:
    """Validate and convert oriented rows into torch tensors."""
    if not rows:
        raise ValueError("No oriented preference rows retained for MF training")
    embedding_dim = len(rows[0].prompt_embedding)
    if embedding_dim == 0:
        raise ValueError("MF prompt embeddings cannot be empty")
    model_vocab = _build_model_vocab(rows)
    _validate_anchors(model_vocab)

    query_embeddings: list[list[float]] = []
    strong_model_ids: list[int] = []
    weak_model_ids: list[int] = []
    labels: list[float] = []
    label_counts = Counter(row.label for row in rows)
    for row in rows:
        if len(row.prompt_embedding) != embedding_dim:
            raise ValueError(
                "Inconsistent prompt embedding dimension "
                f"sample_id={row.id} expected={embedding_dim} actual={len(row.prompt_embedding)}"
            )
        if row.label not in LABEL_TARGETS:
            raise ValueError(f"Unsupported MF label sample_id={row.id} label={row.label}")
        strong_model = normalize_model_name(row.strong_model)
        weak_model = normalize_model_name(row.weak_model)
        query_embeddings.append(row.prompt_embedding)
        strong_model_ids.append(model_vocab[strong_model])
        weak_model_ids.append(model_vocab[weak_model])
        labels.append(LABEL_TARGETS[row.label])

    return MFTrainingTensors(
        query_embeddings=torch.tensor(query_embeddings, dtype=torch.float32),
        strong_model_ids=torch.tensor(strong_model_ids, dtype=torch.long),
        weak_model_ids=torch.tensor(weak_model_ids, dtype=torch.long),
        labels=torch.tensor(labels, dtype=torch.float32),
        model_vocab=model_vocab,
        embedding_dim=embedding_dim,
        label_distribution={
            "strong_wins": label_counts.get("strong_wins", 0),
            "tie": label_counts.get("tie", 0),
            "weak_wins": label_counts.get("weak_wins", 0),
        },
    )


def _build_model_vocab(rows: list[OrientedPreferenceSample]) -> dict[str, int]:
    """Build a deterministic model vocabulary from oriented model IDs."""
    model_names = sorted(
        {
            normalize_model_name(row.strong_model)
            for row in rows
        }
        | {
            normalize_model_name(row.weak_model)
            for row in rows
        }
    )
    return {model_name: index for index, model_name in enumerate(model_names)}


def _validate_anchors(model_vocab: dict[str, int]) -> None:
    """Ensure paper anchor model IDs are trainable MF model IDs."""
    missing_anchors = [
        model_name
        for model_name in (STRONG_ANCHOR_MODEL, WEAK_ANCHOR_MODEL)
        if model_name not in model_vocab
    ]
    if missing_anchors:
        missing_text = ", ".join(missing_anchors)
        raise ValueError(f"MF anchor models missing from model vocabulary: {missing_text}")


def _train_epochs(
    model: MatrixFactorizationModel,
    dataloader: DataLoader[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
    criterion: nn.BCEWithLogitsLoss,
    optimizer: torch.optim.Optimizer,
    epochs: int,
) -> float:
    """Run MF training and return the final average loss."""
    final_average_loss = 0.0
    model.train()
    for epoch_index in range(epochs):
        total_loss = 0.0
        total_rows = 0
        for query_embedding, strong_model_ids, weak_model_ids, labels in dataloader:
            optimizer.zero_grad(set_to_none=True)
            logits = model.score_pair(query_embedding, strong_model_ids, weak_model_ids)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            batch_size = len(labels)
            total_loss += float(loss.item()) * batch_size
            total_rows += batch_size
        final_average_loss = total_loss / total_rows
        LOGGER.info(
            "MF epoch %s/%s average_train_loss=%.6f",
            epoch_index + 1,
            epochs,
            final_average_loss,
        )
    return final_average_loss


def _write_checkpoint(
    output_dir: Path,
    model: MatrixFactorizationModel,
    model_vocab: dict[str, int],
    metadata: dict[str, object],
) -> None:
    """Persist MF weights, model vocabulary, and metadata."""
    output_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), output_dir / MODEL_FILENAME)
    with (output_dir / MODEL_VOCAB_FILENAME).open("w", encoding="utf-8") as output_file:
        json.dump(model_vocab, output_file, indent=2)
    with (output_dir / METADATA_FILENAME).open("w", encoding="utf-8") as output_file:
        json.dump(metadata, output_file, indent=2)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--variant",
        choices=[variant.value for variant in TrainingVariant],
        required=True,
    )
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--learning-rate", type=float, default=DEFAULT_LEARNING_RATE)
    parser.add_argument("--weight-decay", type=float, default=DEFAULT_WEIGHT_DECAY)
    parser.add_argument("--model-embedding-dim", type=int, default=DEFAULT_MODEL_EMBEDDING_DIM)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> None:
    """Run MF training."""
    configure_logging()
    args = parse_args()
    train_matrix_factorization(
        variant=TrainingVariant(args.variant),
        epochs=int(args.epochs),
        batch_size=int(args.batch_size),
        learning_rate=float(args.learning_rate),
        weight_decay=float(args.weight_decay),
        model_embedding_dim=int(args.model_embedding_dim),
        seed=int(args.seed),
        force=bool(args.force),
    )


if __name__ == "__main__":
    main()
