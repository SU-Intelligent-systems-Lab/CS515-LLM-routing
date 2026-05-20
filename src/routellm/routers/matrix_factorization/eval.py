"""Generate Matrix Factorization router prediction caches."""

import argparse
import logging

from routellm.config import Settings, get_settings
from routellm.dataset.eval.load_eval_dataset import (
    EvaluationDatasetName,
    load_eval_dataset,
)
from routellm.dataset.train.common import configure_logging
from routellm.dataset.train.specs import TrainingVariant
from routellm.llm.eval_prompts import embedding_cache_path
from routellm.models import EvaluationEmbeddingResult
from routellm.routers.matrix_factorization.router import MatrixFactorizationRouter
from routellm.routers.matrix_factorization.train import matrix_factorization_checkpoint_dir
from routellm.routers.pairs import active_model_pairs
from routellm.routers.paths import router_prediction_path
from routellm.utils.jsonl import read_jsonl, write_jsonl

LOGGER = logging.getLogger(__name__)


def generate_matrix_factorization_predictions(
    dataset: EvaluationDatasetName,
    variant: TrainingVariant,
    weak_model: str,
    strong_model: str,
    force: bool,
) -> None:
    """Generate MF predictions for one dataset, variant, and model pair."""
    settings = get_settings()
    checkpoint_dir = matrix_factorization_checkpoint_dir(settings, variant)
    router = MatrixFactorizationRouter.load(checkpoint_dir)
    samples = load_eval_dataset(dataset)
    embeddings = _load_embeddings(settings, dataset.value)
    output_path = router_prediction_path(
        data_dir=settings.data_dir,
        dataset=dataset.value,
        router_name=router.router_name,
        training_variant=variant.value,
        weak_model=weak_model,
        strong_model=strong_model,
    )
    if output_path.exists() and not force:
        LOGGER.info("prediction cache exists, skipping path=%s", output_path)
        return
    predictions = router.score_batch(samples, embeddings, weak_model, strong_model)
    rows_written = write_jsonl(output_path, predictions)
    LOGGER.info(
        "wrote MF predictions dataset=%s variant=%s pair=%s->%s rows=%s path=%s",
        dataset.value,
        variant.value,
        weak_model,
        strong_model,
        rows_written,
        output_path,
    )


def _load_embeddings(settings: Settings, dataset: str) -> dict[str, list[float]]:
    """Load evaluation embeddings keyed by sample ID."""
    path = embedding_cache_path(settings, dataset)
    if not path.exists():
        raise FileNotFoundError(f"Missing evaluation embedding cache: {path}")
    rows = read_jsonl(path, EvaluationEmbeddingResult)
    return {row.sample_id: row.embedding for row in rows}


def _default_variants(dataset: EvaluationDatasetName) -> list[TrainingVariant]:
    """Return paper-aligned MF variants for an evaluation dataset."""
    if dataset == EvaluationDatasetName.MMLU:
        return [TrainingVariant.ARENA, TrainingVariant.ARENA_GOLD]
    return [TrainingVariant.ARENA, TrainingVariant.ARENA_JUDGE]


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    settings = get_settings()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        choices=[EvaluationDatasetName.MMLU.value, EvaluationDatasetName.GSM8K.value],
        required=True,
    )
    parser.add_argument(
        "--variant",
        choices=[variant.value for variant in TrainingVariant],
        default=None,
        help="Training variant. Defaults to both paper variants for the dataset.",
    )
    parser.add_argument("--weak-model", default=None)
    parser.add_argument("--strong-model", default=None)
    parser.add_argument("--force", action="store_true")
    parser.add_argument(
        "--models",
        nargs="+",
        default=list(settings.model_names),
        help="Used to infer all active pairs when weak/strong are not provided.",
    )
    return parser.parse_args()


def main() -> None:
    """Run MF prediction generation."""
    configure_logging()
    args = parse_args()
    dataset = EvaluationDatasetName(args.dataset)
    variants = (
        [TrainingVariant(args.variant)]
        if args.variant is not None
        else _default_variants(dataset)
    )
    if args.weak_model is not None and args.strong_model is not None:
        pairs = [(str(args.weak_model), str(args.strong_model))]
    elif args.weak_model is None and args.strong_model is None:
        pairs = active_model_pairs(list(args.models))
    else:
        raise ValueError("--weak-model and --strong-model must be provided together")
    for variant in variants:
        for weak_model, strong_model in pairs:
            generate_matrix_factorization_predictions(
                dataset=dataset,
                variant=variant,
                weak_model=weak_model,
                strong_model=strong_model,
                force=bool(args.force),
            )


if __name__ == "__main__":
    main()
