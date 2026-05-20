"""Generic constructor used by the three RouteLLM training sources."""

import logging
import time

from routellm.config import get_settings
from routellm.dataset.train.common import (
    build_pairwise_samples,
    configure_logging,
    load_parquet,
)
from routellm.dataset.train.specs import (
    TrainingSource,
    get_training_source_spec,
    processed_train_path,
    raw_train_path,
)
from routellm.utils.jsonl import write_jsonl

LOGGER = logging.getLogger(__name__)


def construct_training_source(source: TrainingSource, force: bool) -> None:
    """Build a normalized pairwise JSONL file for one training source."""
    settings = get_settings()
    spec = get_training_source_spec(source)
    output_path = processed_train_path(settings.processed_data_dir, spec.processed_filename)
    if output_path.exists() and not force:
        LOGGER.info("skipping existing processed output=%s", output_path)
        return

    start_time = time.monotonic()
    battles_path = raw_train_path(settings.raw_data_dir, spec.raw_filename)
    embeddings_path = raw_train_path(settings.raw_data_dir, spec.embeddings_raw_filename)
    battles = load_parquet(battles_path)
    embeddings = load_parquet(embeddings_path)
    samples = build_pairwise_samples(battles, embeddings, source=source.value)
    rows_written = write_jsonl(output_path, samples)
    elapsed_seconds = time.monotonic() - start_time
    LOGGER.info(
        "constructed source=%s input_rows=%s output=%s rows_written=%s elapsed_seconds=%.2f",
        source.value,
        len(battles),
        output_path,
        rows_written,
        elapsed_seconds,
    )


def run_construct_cli(source: TrainingSource) -> None:
    """Run a source constructor with the shared --force argument."""
    import argparse

    configure_logging()
    parser = argparse.ArgumentParser(description=f"Construct {source.value} JSONL.")
    parser.add_argument("--force", action="store_true", help="Overwrite existing JSONL output.")
    args = parser.parse_args()
    construct_training_source(source=source, force=args.force)
