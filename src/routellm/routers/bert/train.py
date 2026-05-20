"""Fine-tune the paper BERT-base classifier router."""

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
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from transformers.tokenization_utils_base import BatchEncoding, PreTrainedTokenizerBase

from routellm.config import Settings, get_settings
from routellm.dataset.train.common import configure_logging
from routellm.dataset.train.specs import TrainingVariant
from routellm.models import OrientedPreferenceSample
from routellm.routers.bert import (
    BERT_BASE_MODEL_NAME,
    BERT_IMPLEMENTATION,
    BERT_ROUTER_NAME,
    METADATA_FILENAME,
    MODEL_DIRNAME,
    TOKENIZER_DIRNAME,
)
from routellm.routers.data import load_oriented_preferences_with_stats

LOGGER = logging.getLogger(__name__)
DEFAULT_MAX_SEQUENCE_LENGTH = 512
DEFAULT_BATCH_SIZE = 16
DEFAULT_LEARNING_RATE = 1e-5
DEFAULT_WEIGHT_DECAY = 0.01
DEFAULT_MAX_STEPS = 2_000
DEFAULT_SEED = 42
PAPER_TIE_TARGET = 0.0
LOSS_LOG_EVERY_STEPS = 50
LABEL_TARGETS: dict[str, float] = {
    "strong_wins": 1.0,
    "tie": PAPER_TIE_TARGET,
    "weak_wins": 0.0,
}


@dataclass(frozen=True)
class BERTTrainingRows:
    """BERT training text rows and scalar labels."""

    prompts: list[str]
    labels: list[float]
    label_distribution: dict[str, int]


class BERTPreferenceDataset(Dataset[dict[str, torch.Tensor]]):
    """Torch dataset that tokenizes prompt-only BERT router inputs."""

    def __init__(
        self,
        prompts: list[str],
        labels: list[float],
        tokenizer: PreTrainedTokenizerBase,
        max_sequence_length: int,
    ) -> None:
        """Store prompt-only rows and tokenizer settings."""
        self.prompts = prompts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_sequence_length = max_sequence_length

    def __len__(self) -> int:
        """Return number of training rows."""
        return len(self.prompts)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        """Return one tokenized prompt and scalar BCE label."""
        encoded = self.tokenizer(
            self.prompts[index],
            max_length=self.max_sequence_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        item = {
            key: value.squeeze(0)
            for key, value in encoded.items()
            if isinstance(value, torch.Tensor)
        }
        item["labels"] = torch.tensor(self.labels[index], dtype=torch.float32)
        return item


def bert_checkpoint_dir(settings: Settings, variant: TrainingVariant) -> Path:
    """Return the BERT checkpoint directory for one training variant."""
    return settings.checkpoint_dir / "bert" / variant.value


def train_bert_router(
    variant: TrainingVariant,
    base_model_name: str = BERT_BASE_MODEL_NAME,
    max_sequence_length: int = DEFAULT_MAX_SEQUENCE_LENGTH,
    batch_size: int = DEFAULT_BATCH_SIZE,
    learning_rate: float = DEFAULT_LEARNING_RATE,
    weight_decay: float = DEFAULT_WEIGHT_DECAY,
    max_steps: int = DEFAULT_MAX_STEPS,
    seed: int = DEFAULT_SEED,
    tie_target: float = PAPER_TIE_TARGET,
    limit_training_rows: int | None = None,
    force: bool = False,
) -> Path:
    """Fine-tune and persist one BERT router checkpoint."""
    settings = get_settings()
    output_dir = bert_checkpoint_dir(settings, variant)
    if _valid_existing_checkpoint(output_dir) and not force:
        LOGGER.info("BERT checkpoint exists, skipping path=%s", output_dir)
        return output_dir

    _validate_training_args(
        max_sequence_length=max_sequence_length,
        batch_size=batch_size,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        max_steps=max_steps,
        tie_target=tie_target,
        limit_training_rows=limit_training_rows,
    )
    _set_random_seeds(seed)

    load_result = load_oriented_preferences_with_stats(variant)
    rows = load_result.rows
    if limit_training_rows is not None:
        rows = rows[:limit_training_rows]
    training_rows = _training_rows(rows, tie_target)
    if not training_rows.prompts:
        raise ValueError("No BERT training rows retained")

    tokenizer = AutoTokenizer.from_pretrained(base_model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        base_model_name,
        num_labels=1,
        ignore_mismatched_sizes=True,
    )
    device = _device()
    model.to(device)

    dataset = BERTPreferenceDataset(
        prompts=training_rows.prompts,
        labels=training_rows.labels,
        tokenizer=tokenizer,
        max_sequence_length=max_sequence_length,
    )
    generator = torch.Generator()
    generator.manual_seed(seed)
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        generator=generator,
    )
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay,
    )
    train_loss_history = _train_steps(
        model=model,
        dataloader=dataloader,
        criterion=criterion,
        optimizer=optimizer,
        max_steps=max_steps,
        device=device,
    )
    actual_train_steps = len(train_loss_history)
    tie_count = training_rows.label_distribution["tie"]
    metadata = {
        "router_name": BERT_ROUTER_NAME,
        "implementation": BERT_IMPLEMENTATION,
        "base_model_name": base_model_name,
        "training_variant": variant.value,
        "max_sequence_length": max_sequence_length,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "weight_decay": weight_decay,
        "max_steps": max_steps,
        "actual_train_steps": actual_train_steps,
        "seed": seed,
        "num_training_rows": load_result.total_rows,
        "num_retained_rows": load_result.retained_rows,
        "num_used_rows": len(training_rows.prompts),
        "skipped_missing_embedding": load_result.skipped_missing_embedding,
        "skipped_invalid_pair": load_result.skipped_invalid_pair,
        "skipped_invalid_outcome": load_result.skipped_invalid_outcome,
        "label_distribution": training_rows.label_distribution,
        "tie_target": tie_target,
        "tie_fraction": tie_count / len(training_rows.prompts),
        "tie_policy": _tie_policy_name(tie_target),
        "train_loss_history": train_loss_history,
        "is_smoke_test": limit_training_rows is not None or max_steps < DEFAULT_MAX_STEPS,
        "created_at": datetime.now(UTC).isoformat(),
    }
    _write_checkpoint(output_dir, model, tokenizer, metadata)
    LOGGER.info(
        "wrote BERT checkpoint variant=%s rows=%s steps=%s final_loss=%.6f path=%s",
        variant.value,
        len(training_rows.prompts),
        actual_train_steps,
        train_loss_history[-1],
        output_dir,
    )
    return output_dir


def _valid_existing_checkpoint(output_dir: Path) -> bool:
    """Return whether all BERT checkpoint artifacts already exist."""
    return (
        (output_dir / MODEL_DIRNAME).exists()
        and (output_dir / TOKENIZER_DIRNAME).exists()
        and (output_dir / METADATA_FILENAME).exists()
    )


def _validate_training_args(
    max_sequence_length: int,
    batch_size: int,
    learning_rate: float,
    weight_decay: float,
    max_steps: int,
    tie_target: float,
    limit_training_rows: int | None,
) -> None:
    """Validate BERT training hyperparameters."""
    if max_sequence_length <= 0:
        raise ValueError("max_sequence_length must be positive")
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if learning_rate <= 0.0:
        raise ValueError("learning_rate must be positive")
    if weight_decay < 0.0:
        raise ValueError("weight_decay cannot be negative")
    if max_steps <= 0:
        raise ValueError("max_steps must be positive")
    if tie_target < 0.0 or tie_target > 1.0:
        raise ValueError("tie_target must be in [0, 1]")
    if limit_training_rows is not None and limit_training_rows <= 0:
        raise ValueError("limit_training_rows must be positive")


def _set_random_seeds(seed: int) -> None:
    """Set Python, NumPy, and torch seeds."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _training_rows(
    rows: list[OrientedPreferenceSample],
    tie_target: float,
) -> BERTTrainingRows:
    """Convert oriented preference rows into prompt-only BERT rows."""
    label_targets = {**LABEL_TARGETS, "tie": tie_target}
    prompts: list[str] = []
    labels: list[float] = []
    label_counts = Counter(row.label for row in rows)
    for row in rows:
        if row.label not in label_targets:
            raise ValueError(f"Unsupported BERT label sample_id={row.id} label={row.label}")
        prompts.append(row.prompt)
        labels.append(label_targets[row.label])
    return BERTTrainingRows(
        prompts=prompts,
        labels=labels,
        label_distribution={
            "strong_wins": label_counts.get("strong_wins", 0),
            "tie": label_counts.get("tie", 0),
            "weak_wins": label_counts.get("weak_wins", 0),
        },
    )


def _train_steps(
    model: torch.nn.Module,
    dataloader: DataLoader[dict[str, torch.Tensor]],
    criterion: nn.BCEWithLogitsLoss,
    optimizer: torch.optim.Optimizer,
    max_steps: int,
    device: torch.device,
) -> list[float]:
    """Run BERT fine-tuning for a fixed number of optimizer steps."""
    train_loss_history: list[float] = []
    model.train()
    dataloader_iter = iter(dataloader)
    for step in range(1, max_steps + 1):
        try:
            batch = next(dataloader_iter)
        except StopIteration:
            dataloader_iter = iter(dataloader)
            batch = next(dataloader_iter)
        input_batch = _input_batch(batch, device)
        labels = batch["labels"].to(device)
        optimizer.zero_grad(set_to_none=True)
        outputs = model(**input_batch)
        logits = outputs.logits.squeeze(-1)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()
        loss_value = float(loss.item())
        train_loss_history.append(loss_value)
        if step == 1 or step % LOSS_LOG_EVERY_STEPS == 0 or step == max_steps:
            LOGGER.info("BERT step %s/%s train_loss=%.6f", step, max_steps, loss_value)
    return train_loss_history


def _input_batch(
    batch: dict[str, torch.Tensor],
    device: torch.device,
) -> BatchEncoding:
    """Move model input tensors to the selected device."""
    return BatchEncoding(
        {
            key: value.to(device)
            for key, value in batch.items()
            if key != "labels"
        }
    )


def _device() -> torch.device:
    """Return the best available local torch device."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _tie_policy_name(tie_target: float) -> str:
    """Name the tie-target policy for checkpoint metadata."""
    if tie_target == 0.0:
        return "paper_tie_as_weak_win"
    if tie_target == 0.5:
        return "soft_tie"
    if tie_target == 1.0:
        return "tie_as_strong_win"
    return "custom_tie_target"


def _write_checkpoint(
    output_dir: Path,
    model: torch.nn.Module,
    tokenizer: PreTrainedTokenizerBase,
    metadata: dict[str, object],
) -> None:
    """Persist model, tokenizer, and metadata."""
    output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output_dir / MODEL_DIRNAME)
    tokenizer.save_pretrained(output_dir / TOKENIZER_DIRNAME)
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
    parser.add_argument("--base-model-name", default=BERT_BASE_MODEL_NAME)
    parser.add_argument("--max-sequence-length", type=int, default=DEFAULT_MAX_SEQUENCE_LENGTH)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--learning-rate", type=float, default=DEFAULT_LEARNING_RATE)
    parser.add_argument("--weight-decay", type=float, default=DEFAULT_WEIGHT_DECAY)
    parser.add_argument("--max-steps", type=int, default=DEFAULT_MAX_STEPS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--tie-target",
        type=float,
        default=PAPER_TIE_TARGET,
        help="Target used for tie rows. Default 0.0 matches the paper tie-as-weak policy.",
    )
    parser.add_argument(
        "--limit-training-rows",
        type=int,
        default=None,
        help="Optional smoke-test row limit. Checkpoints with this set are marked non-final.",
    )
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> None:
    """Run BERT router fine-tuning."""
    configure_logging()
    args = parse_args()
    train_bert_router(
        variant=TrainingVariant(args.variant),
        base_model_name=str(args.base_model_name),
        max_sequence_length=int(args.max_sequence_length),
        batch_size=int(args.batch_size),
        learning_rate=float(args.learning_rate),
        weight_decay=float(args.weight_decay),
        max_steps=int(args.max_steps),
        seed=int(args.seed),
        tie_target=float(args.tie_target),
        limit_training_rows=args.limit_training_rows,
        force=bool(args.force),
    )


if __name__ == "__main__":
    main()
