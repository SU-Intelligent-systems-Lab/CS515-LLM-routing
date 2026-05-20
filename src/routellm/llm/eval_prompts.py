"""Run idempotent LLM generation and embedding caches for evaluation samples."""

import argparse
import logging
import time
from pathlib import Path
from typing import TypeVar

from pydantic import BaseModel

from routellm.config import Settings, get_settings
from routellm.dataset.eval.load_eval_dataset import (
    EvaluationDatasetName,
    load_eval_dataset,
)
from routellm.dataset.train.common import configure_logging
from routellm.llm.embedding_client import FoundryEmbeddingClient
from routellm.llm.foundry_openai_client import FoundryChatClient
from routellm.models import EvaluationEmbeddingResult, LLMInferenceResult
from routellm.utils.jsonl import append_jsonl, read_jsonl, write_jsonl

LOGGER = logging.getLogger(__name__)
ModelT = TypeVar("ModelT", bound=BaseModel)


def generation_cache_path(settings: Settings, dataset: str, model_name: str) -> Path:
    """Return the cached generation path for one dataset/model pair."""
    return settings.data_dir / "eval" / "generations" / dataset / f"{model_name}.jsonl"


def embedding_cache_path(settings: Settings, dataset: str) -> Path:
    """Return the cached embedding path for one dataset."""
    return (
        settings.data_dir
        / "eval"
        / "embeddings"
        / dataset
        / f"{settings.embedding_model_name}.jsonl"
    )


def run_eval_inference(
    datasets: list[EvaluationDatasetName],
    model_names: list[str],
    limit: int | None,
    skip_generations: bool,
    skip_embeddings: bool,
    force: bool,
) -> None:
    """Run missing generation and embedding requests sample by sample."""
    settings = get_settings()

    start_time = time.monotonic()
    chat_client = None if skip_generations else FoundryChatClient(settings)
    embedding_client = None if skip_embeddings else FoundryEmbeddingClient(settings)

    total_requested_generations = 0
    total_failed_generations = 0
    total_requested_embeddings = 0
    total_failed_embeddings = 0

    for dataset in datasets:
        samples = load_eval_dataset(dataset)
        selected_samples = samples[: _limit_for_dataset(settings, dataset, limit)]
        dataset_value = dataset.value
        LOGGER.info(
            "loaded evaluation samples dataset=%s total_rows=%s selected_rows=%s",
            dataset_value,
            len(samples),
            len(selected_samples),
        )

        generation_existing_ids: dict[str, set[str]] = {}
        generation_buffers: dict[Path, list[LLMInferenceResult]] = {}
        if not skip_generations:
            for model_name in model_names:
                output_path = generation_cache_path(settings, dataset_value, model_name)
                existing_rows = _read_existing(output_path, LLMInferenceResult)
                if force:
                    selected_sample_ids = {sample.id for sample in selected_samples}
                    retained_rows = [
                        row
                        for row in existing_rows
                        if row.dataset != dataset_value
                        or row.model_name != model_name
                        or row.sample_id not in selected_sample_ids
                    ]
                    if len(retained_rows) != len(existing_rows):
                        retained_count = write_jsonl(output_path, retained_rows)
                        LOGGER.info(
                            "force removed generation rows dataset=%s model=%s "
                            "removed_rows=%s retained_rows=%s path=%s",
                            dataset_value,
                            model_name,
                            len(existing_rows) - retained_count,
                            retained_count,
                            output_path,
                        )
                        existing_rows = retained_rows
                generation_existing_ids[model_name] = {
                    row.sample_id
                    for row in existing_rows
                    if row.dataset == dataset_value and row.model_name == model_name
                }
                generation_buffers[output_path] = []
                LOGGER.info(
                    "generation cache dataset=%s model=%s existing_rows=%s path=%s",
                    dataset_value,
                    model_name,
                    len(existing_rows),
                    output_path,
                )

        existing_embedding_ids: set[str] = set()
        embedding_output_path = embedding_cache_path(settings, dataset_value)
        embedding_buffer: list[EvaluationEmbeddingResult] = []
        if not skip_embeddings:
            existing_embedding_rows = _read_existing(
                embedding_output_path,
                EvaluationEmbeddingResult,
            )
            existing_embedding_ids = {
                row.sample_id
                for row in existing_embedding_rows
                if row.dataset == dataset_value
                and row.embedding_model == settings.embedding_model_name
            }
            LOGGER.info(
                "embedding cache dataset=%s existing_rows=%s path=%s",
                dataset_value,
                len(existing_embedding_rows),
                embedding_output_path,
            )

        save_every = max(1, settings.inference_save_every_samples)
        for sample_index, sample in enumerate(selected_samples, start=1):
            if embedding_client is not None and sample.id not in existing_embedding_ids:
                try:
                    embedding_result = embedding_client.embed(sample)
                    embedding_buffer.append(embedding_result)
                    existing_embedding_ids.add(sample.id)
                    total_requested_embeddings += 1
                except Exception:
                    total_failed_embeddings += 1
                    LOGGER.exception(
                        "embedding request failed dataset=%s sample_id=%s",
                        dataset_value,
                        sample.id,
                    )

            if chat_client is not None:
                for model_name in model_names:
                    if sample.id in generation_existing_ids[model_name]:
                        continue
                    try:
                        generation_result = chat_client.generate(sample, model_name)
                        output_path = generation_cache_path(
                            settings, dataset_value, model_name
                        )
                        generation_buffers[output_path].append(generation_result)
                        generation_existing_ids[model_name].add(sample.id)
                        total_requested_generations += 1
                    except Exception:
                        total_failed_generations += 1
                        LOGGER.exception(
                            "generation request failed dataset=%s sample_id=%s model=%s",
                            dataset_value,
                            sample.id,
                            model_name,
                        )

            if sample_index % save_every == 0:
                _flush_caches(
                    generation_buffers, embedding_output_path, embedding_buffer
                )

        _flush_caches(generation_buffers, embedding_output_path, embedding_buffer)

    elapsed_seconds = time.monotonic() - start_time
    LOGGER.info(
        "finished inference requested_generations=%s failed_generations=%s "
        "requested_embeddings=%s failed_embeddings=%s elapsed_seconds=%.2f",
        total_requested_generations,
        total_failed_generations,
        total_requested_embeddings,
        total_failed_embeddings,
        elapsed_seconds,
    )


def _flush_caches(
    generation_buffers: dict[Path, list[LLMInferenceResult]],
    embedding_output_path: Path,
    embedding_buffer: list[EvaluationEmbeddingResult],
) -> None:
    """Flush buffered cache rows to JSONL files."""
    for output_path, rows in generation_buffers.items():
        if rows:
            rows_written = append_jsonl(output_path, rows)
            LOGGER.info("saved generation rows=%s path=%s", rows_written, output_path)
            rows.clear()
    if embedding_buffer:
        rows_written = append_jsonl(embedding_output_path, embedding_buffer)
        LOGGER.info(
            "saved embedding rows=%s path=%s", rows_written, embedding_output_path
        )
        embedding_buffer.clear()


def _read_existing(path: Path, model_type: type[ModelT]) -> list[ModelT]:
    """Read an existing JSONL cache file or return an empty list."""
    if not path.exists():
        return []
    return read_jsonl(path, model_type)


def _limit_for_dataset(
    settings: Settings,
    dataset: EvaluationDatasetName,
    explicit_limit: int | None,
) -> int:
    """Resolve the effective sample limit for a dataset."""
    if explicit_limit is not None:
        return explicit_limit
    if dataset == EvaluationDatasetName.MMLU:
        return settings.eval_sample_limit_mmlu
    if dataset == EvaluationDatasetName.GSM8K:
        return settings.eval_sample_limit_gsm8k
    raise ValueError(f"Unsupported dataset: {dataset}")


def _parse_dataset_args(values: list[str]) -> list[EvaluationDatasetName]:
    """Convert CLI dataset values into enum values."""
    if "all" in values:
        return [EvaluationDatasetName.MMLU, EvaluationDatasetName.GSM8K]
    return [EvaluationDatasetName(value) for value in values]


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for evaluation inference."""
    settings = get_settings()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=[
            "all",
            EvaluationDatasetName.MMLU.value,
            EvaluationDatasetName.GSM8K.value,
        ],
        default=["all"],
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=list(settings.model_names),
        help="Logical model names to run. Defaults to MODEL_NAMES.",
    )
    parser.add_argument(
        "--limit", type=int, default=None, help="Optional per-dataset limit."
    )
    parser.add_argument("--skip-generations", action="store_true")
    parser.add_argument("--skip-embeddings", action="store_true")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Regenerate selected generation rows, replacing existing rows first.",
    )
    return parser.parse_args()


def main() -> None:
    """Run cloud inference and embedding cache construction."""
    configure_logging()
    args = parse_args()
    run_eval_inference(
        datasets=_parse_dataset_args(args.datasets),
        model_names=list(args.models),
        limit=args.limit,
        skip_generations=bool(args.skip_generations),
        skip_embeddings=bool(args.skip_embeddings),
        force=bool(args.force),
    )


if __name__ == "__main__":
    main()
