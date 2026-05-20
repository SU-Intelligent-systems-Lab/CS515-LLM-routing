"""Generate random-router prediction caches."""

import argparse
import logging

from routellm.config import get_settings
from routellm.dataset.eval.load_eval_dataset import (
    EvaluationDatasetName,
    load_eval_dataset,
)
from routellm.dataset.train.common import configure_logging
from routellm.routers.pairs import active_model_pairs
from routellm.routers.paths import router_prediction_path
from routellm.routers.random.index import (
    DEFAULT_BASELINE_VARIANT,
    RANDOM_ROUTER_NAME,
    random_seed_variant,
)
from routellm.routers.random.router import RandomRouter
from routellm.utils.jsonl import write_jsonl

LOGGER = logging.getLogger(__name__)


def generate_random_predictions(
    dataset: EvaluationDatasetName,
    weak_model: str,
    strong_model: str,
    seed: int,
    training_variant: str,
    force: bool,
) -> None:
    """Generate one random-router prediction file."""
    settings = get_settings()
    output_path = router_prediction_path(
        data_dir=settings.data_dir,
        dataset=dataset.value,
        router_name=RANDOM_ROUTER_NAME,
        training_variant=training_variant,
        weak_model=weak_model,
        strong_model=strong_model,
    )
    if output_path.exists() and not force:
        LOGGER.info("prediction cache exists, skipping path=%s", output_path)
        return
    router = RandomRouter(seed=seed, training_variant=training_variant)
    predictions = router.score_batch(load_eval_dataset(dataset), {}, weak_model, strong_model)
    rows_written = write_jsonl(output_path, predictions)
    LOGGER.info(
        "wrote random predictions dataset=%s variant=%s seed=%s pair=%s->%s rows=%s path=%s",
        dataset.value,
        training_variant,
        seed,
        weak_model,
        strong_model,
        rows_written,
        output_path,
    )


def _parse_dataset_args(values: list[str]) -> list[EvaluationDatasetName]:
    """Convert CLI dataset values into enum values."""
    if "all" in values:
        return [EvaluationDatasetName.MMLU, EvaluationDatasetName.GSM8K]
    return [EvaluationDatasetName(value) for value in values]


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    settings = get_settings()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=["all", EvaluationDatasetName.MMLU.value, EvaluationDatasetName.GSM8K.value],
        default=["all"],
    )
    parser.add_argument("--seed", type=int, default=settings.random_seed)
    parser.add_argument("--seed-count", type=int, default=50)
    parser.add_argument("--single-seed-variant", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--models", nargs="+", default=list(settings.model_names))
    return parser.parse_args()


def main() -> None:
    """Run random-router prediction generation."""
    configure_logging()
    args = parse_args()
    if int(args.seed_count) <= 0:
        raise ValueError("--seed-count must be positive")
    pairs = active_model_pairs(list(args.models))
    for dataset in _parse_dataset_args(args.datasets):
        for weak_model, strong_model in pairs:
            if bool(args.single_seed_variant):
                generate_random_predictions(
                    dataset=dataset,
                    weak_model=weak_model,
                    strong_model=strong_model,
                    seed=int(args.seed),
                    training_variant=DEFAULT_BASELINE_VARIANT,
                    force=bool(args.force),
                )
            else:
                for seed_offset in range(int(args.seed_count)):
                    seed = int(args.seed) + seed_offset
                    generate_random_predictions(
                        dataset=dataset,
                        weak_model=weak_model,
                        strong_model=strong_model,
                        seed=seed,
                        training_variant=random_seed_variant(seed),
                        force=bool(args.force),
                    )


if __name__ == "__main__":
    main()
