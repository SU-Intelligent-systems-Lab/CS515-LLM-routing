"""Generate router prediction caches for evaluation datasets."""

import argparse
import logging

from routellm.config import Settings, get_settings
from routellm.dataset.eval.load_eval_dataset import (
    EvaluationDatasetName,
    load_eval_dataset,
)
from routellm.dataset.train.common import configure_logging
from routellm.dataset.train.specs import TrainingVariant
from routellm.llm.eval_prompts import embedding_cache_path, generation_cache_path
from routellm.models import (
    EvaluationEmbeddingResult,
    EvaluationSample,
    LLMInferenceResult,
    RouterPrediction,
)
from routellm.routers.bert import BERT_ROUTER_NAME
from routellm.routers.bert.router import BERTRouter
from routellm.routers.bert.train import bert_checkpoint_dir
from routellm.routers.matrix_factorization import MATRIX_FACTORIZATION_ROUTER_NAME
from routellm.routers.matrix_factorization.router import MatrixFactorizationRouter
from routellm.routers.matrix_factorization.train import matrix_factorization_checkpoint_dir
from routellm.routers.oracle import ORACLE_ROUTER_NAME, OracleRouter
from routellm.routers.pairs import active_model_pairs, parse_model_pair_values
from routellm.routers.paths import router_prediction_path
from routellm.routers.random import (
    DEFAULT_BASELINE_VARIANT,
    RANDOM_ROUTER_NAME,
    RandomRouter,
    random_seed_variant,
)
from routellm.routers.random.index import is_random_seed_variant
from routellm.routers.sw_ranking.index import build_sw_ranking_index
from routellm.routers.sw_ranking.router import SWRankingRouter, SW_RANKING_ROUTER_NAME
from routellm.utils.jsonl import read_jsonl, write_jsonl

LOGGER = logging.getLogger(__name__)
ROUTER_CHOICES: tuple[str, ...] = (
    RANDOM_ROUTER_NAME,
    ORACLE_ROUTER_NAME,
    SW_RANKING_ROUTER_NAME,
    MATRIX_FACTORIZATION_ROUTER_NAME,
    BERT_ROUTER_NAME,
)


def generate_router_predictions(
    datasets: list[EvaluationDatasetName],
    model_names: list[str],
    requested_pairs: list[tuple[str, str]] | None,
    router_names: list[str],
    seed: int,
    random_seed_count: int,
    include_single_seed_random: bool,
    force: bool,
) -> None:
    """Generate prediction JSONL artifacts for selected routers."""
    settings = get_settings()
    pairs = active_model_pairs(model_names, requested_pairs)
    if not pairs:
        raise ValueError("No active weak/strong model pairs found for the configured models")
    if random_seed_count <= 0:
        raise ValueError("random_seed_count must be positive")

    for dataset in datasets:
        samples = load_eval_dataset(dataset)
        embeddings = _load_embeddings(settings, dataset.value)
        generation_rows = _load_generation_rows(settings, dataset.value, model_names)
        LOGGER.info(
            "generating router predictions dataset=%s samples=%s routers=%s pairs=%s",
            dataset.value,
            len(samples),
            router_names,
            pairs,
        )
        for weak_model, strong_model in pairs:
            for router_name in router_names:
                for training_variant in _router_training_variants(
                    router_name=router_name,
                    dataset=dataset,
                    seed=seed,
                    random_seed_count=random_seed_count,
                    include_single_seed_random=include_single_seed_random,
                ):
                    output_path = router_prediction_path(
                        data_dir=settings.data_dir,
                        dataset=dataset.value,
                        router_name=router_name,
                        training_variant=training_variant,
                        weak_model=weak_model,
                        strong_model=strong_model,
                    )
                    if output_path.exists() and not force:
                        LOGGER.info("prediction cache exists, skipping path=%s", output_path)
                        continue
                    predictions = _generate_pair_predictions(
                        router_name=router_name,
                        training_variant=training_variant,
                        samples=samples,
                        embeddings=embeddings,
                        weak_model=weak_model,
                        strong_model=strong_model,
                        generation_rows=generation_rows,
                        seed=seed,
                        settings=settings,
                    )
                    if not predictions:
                        LOGGER.warning(
                            "no router predictions generated router=%s variant=%s "
                            "dataset=%s pair=%s->%s; not writing empty cache",
                            router_name,
                            training_variant,
                            dataset.value,
                            weak_model,
                            strong_model,
                        )
                        continue
                    count = write_jsonl(output_path, predictions)
                    LOGGER.info(
                        "wrote router predictions router=%s variant=%s dataset=%s "
                        "pair=%s->%s rows=%s path=%s",
                        router_name,
                        training_variant,
                        dataset.value,
                        weak_model,
                        strong_model,
                        count,
                        output_path,
                    )


def _generate_pair_predictions(
    router_name: str,
    training_variant: str,
    samples: list[EvaluationSample],
    embeddings: dict[str, list[float]],
    weak_model: str,
    strong_model: str,
    generation_rows: dict[tuple[str, str], dict[str, LLMInferenceResult]],
    seed: int,
    settings: Settings,
) -> list[RouterPrediction]:
    """Generate predictions for one router and weak/strong pair."""
    if router_name == RANDOM_ROUTER_NAME:
        variant_seed = _seed_for_random_variant(training_variant, seed)
        router = RandomRouter(seed=variant_seed, training_variant=training_variant)
        return router.score_batch(samples, embeddings, weak_model, strong_model)
    if router_name == ORACLE_ROUTER_NAME:
        dataset = str(samples[0].dataset) if samples else ""
        router = OracleRouter(
            weak_results=generation_rows.get((dataset, weak_model), {}),
            strong_results=generation_rows.get((dataset, strong_model), {}),
            training_variant=training_variant,
        )
        return router.score_batch(samples, embeddings, weak_model, strong_model)
    if router_name == SW_RANKING_ROUTER_NAME:
        variant = TrainingVariant(training_variant)
        checkpoint_dir = build_sw_ranking_index(variant=variant)
        router = SWRankingRouter.load(checkpoint_dir)
        return router.score_batch(samples, embeddings, weak_model, strong_model)
    if router_name == MATRIX_FACTORIZATION_ROUTER_NAME:
        variant = TrainingVariant(training_variant)
        checkpoint_dir = matrix_factorization_checkpoint_dir(settings, variant)
        router = MatrixFactorizationRouter.load(checkpoint_dir)
        return router.score_batch(samples, embeddings, weak_model, strong_model)
    if router_name == BERT_ROUTER_NAME:
        variant = TrainingVariant(training_variant)
        checkpoint_dir = bert_checkpoint_dir(settings, variant)
        router = BERTRouter.load(checkpoint_dir)
        return router.score_batch(samples, embeddings, weak_model, strong_model)
    raise ValueError(f"Unsupported router: {router_name}")


def _router_training_variants(
    router_name: str,
    dataset: EvaluationDatasetName,
    seed: int,
    random_seed_count: int,
    include_single_seed_random: bool,
) -> list[str]:
    """Return prediction variants required for one router and dataset."""
    if router_name == RANDOM_ROUTER_NAME:
        variants = [
            random_seed_variant(seed + seed_offset)
            for seed_offset in range(random_seed_count)
        ]
        if include_single_seed_random:
            return [DEFAULT_BASELINE_VARIANT, *variants]
        return variants
    if router_name not in {
        SW_RANKING_ROUTER_NAME,
        MATRIX_FACTORIZATION_ROUTER_NAME,
        BERT_ROUTER_NAME,
    }:
        return [DEFAULT_BASELINE_VARIANT]
    if dataset == EvaluationDatasetName.MMLU:
        return [TrainingVariant.ARENA.value, TrainingVariant.ARENA_GOLD.value]
    return [TrainingVariant.ARENA.value, TrainingVariant.ARENA_JUDGE.value]


def _seed_for_random_variant(training_variant: str, default_seed: int) -> int:
    """Return the seed encoded in a random variant or the default seed."""
    if not is_random_seed_variant(training_variant):
        return default_seed
    return int(training_variant.removeprefix("seed_"))


def _load_embeddings(settings: Settings, dataset: str) -> dict[str, list[float]]:
    """Load evaluation prompt embeddings keyed by sample ID."""
    path = embedding_cache_path(settings, dataset)
    if not path.exists():
        LOGGER.warning("embedding cache missing dataset=%s path=%s", dataset, path)
        return {}
    rows = read_jsonl(path, EvaluationEmbeddingResult)
    return {row.sample_id: row.embedding for row in rows}


def _load_generation_rows(
    settings: Settings,
    dataset: str,
    model_names: list[str],
) -> dict[tuple[str, str], dict[str, LLMInferenceResult]]:
    """Load cached generations keyed by dataset/model and sample ID."""
    rows_by_key: dict[tuple[str, str], dict[str, LLMInferenceResult]] = {}
    for model_name in model_names:
        path = generation_cache_path(settings, dataset, model_name)
        if not path.exists():
            LOGGER.warning(
                "generation cache missing dataset=%s model=%s path=%s",
                dataset,
                model_name,
                path,
            )
            rows_by_key[(dataset, model_name)] = {}
            continue
        rows = read_jsonl(path, LLMInferenceResult)
        rows_by_key[(dataset, model_name)] = {row.sample_id: row for row in rows}
    return rows_by_key


def _parse_dataset_args(values: list[str]) -> list[EvaluationDatasetName]:
    """Convert CLI dataset values into enum values."""
    if "all" in values:
        return [EvaluationDatasetName.MMLU, EvaluationDatasetName.GSM8K]
    return [EvaluationDatasetName(value) for value in values]


def _parse_router_args(values: list[str]) -> list[str]:
    """Convert CLI router values into router names."""
    if "all" in values:
        return list(ROUTER_CHOICES)
    return values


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
    parser.add_argument(
        "--routers",
        nargs="+",
        choices=["all", *ROUTER_CHOICES],
        default=["all"],
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=list(settings.model_names),
        help="Logical model names to use for weak/strong pairs. Defaults to MODEL_NAMES.",
    )
    parser.add_argument(
        "--pairs",
        nargs="+",
        default=None,
        help="Optional weak:strong pair filters, for example ministral-3b:gpt-5.4.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=settings.random_seed,
        help="First seed for deterministic random-router predictions.",
    )
    parser.add_argument(
        "--random-seed-count",
        type=int,
        default=50,
        help="Number of random seeds to materialize for paper-style random CIs.",
    )
    parser.add_argument(
        "--include-single-seed-random",
        action="store_true",
        help="Also write the legacy random/none prediction files.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing router prediction artifacts.",
    )
    return parser.parse_args()


def main() -> None:
    """Run router prediction generation."""
    configure_logging()
    args = parse_args()
    generate_router_predictions(
        datasets=_parse_dataset_args(args.datasets),
        model_names=list(args.models),
        requested_pairs=parse_model_pair_values(args.pairs),
        router_names=_parse_router_args(args.routers),
        seed=args.seed,
        random_seed_count=int(args.random_seed_count),
        include_single_seed_random=bool(args.include_single_seed_random),
        force=bool(args.force),
    )


if __name__ == "__main__":
    main()
