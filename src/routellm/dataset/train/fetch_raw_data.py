"""Fetch RouteLLM training datasets from Hugging Face and cache as parquet."""

import argparse
import logging
import time
from pathlib import Path

from datasets import Dataset, load_dataset

from routellm.config import get_settings
from routellm.dataset.train.common import configure_logging
from routellm.dataset.train.specs import TRAINING_SOURCE_SPECS, raw_train_path

LOGGER = logging.getLogger(__name__)


def fetch_dataset_to_parquet(dataset_name: str, output_path: Path, force: bool) -> bool:
    """Fetch a Hugging Face train split to parquet.

    Returns True when a file is written and False when an existing artifact is
    reused. The function intentionally fetches once and writes locally so later
    constructors do not depend on network access.
    """
    if output_path.exists() and not force:
        LOGGER.info("skipping existing parquet output=%s", output_path)
        return False

    output_path.parent.mkdir(parents=True, exist_ok=True)
    LOGGER.info("fetching dataset=%s output=%s", dataset_name, output_path)
    dataset = load_dataset(dataset_name, split="train")
    if not isinstance(dataset, Dataset):
        raise TypeError(f"Expected a Dataset train split for {dataset_name}")
    dataset.to_parquet(str(output_path))
    LOGGER.info("wrote rows=%s output=%s", dataset.num_rows, output_path)
    return True


def fetch_all_raw_training_data(force: bool) -> None:
    """Fetch all paper-required RouteLLM training and embedding datasets."""
    settings = get_settings()
    start_time = time.monotonic()
    written_count = 0
    skipped_count = 0

    for spec in TRAINING_SOURCE_SPECS:
        raw_output = raw_train_path(settings.raw_data_dir, spec.raw_filename)
        embeddings_output = raw_train_path(
            settings.raw_data_dir,
            spec.embeddings_raw_filename,
        )
        if fetch_dataset_to_parquet(spec.dataset_name, raw_output, force):
            written_count += 1
        else:
            skipped_count += 1
        if fetch_dataset_to_parquet(spec.embeddings_dataset_name, embeddings_output, force):
            written_count += 1
        else:
            skipped_count += 1

    elapsed_seconds = time.monotonic() - start_time
    LOGGER.info(
        "raw fetch complete written=%s skipped=%s elapsed_seconds=%.2f",
        written_count,
        skipped_count,
        elapsed_seconds,
    )


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for raw data fetching."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="Overwrite existing parquet files.")
    return parser.parse_args()


def main() -> None:
    """Run raw training data fetch from the command line."""
    configure_logging()
    args = parse_args()
    fetch_all_raw_training_data(force=args.force)


if __name__ == "__main__":
    main()
