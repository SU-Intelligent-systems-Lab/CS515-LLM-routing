"""Build the exact paper-aligned training variants.

The project intentionally creates only:

- arena
- arena_judge
- arena_gold

It does not create arena_judge_gold by default because that is not one of the
main reported training conditions in the paper plan.
"""

import argparse
import logging
import time
from collections.abc import Iterable
from pathlib import Path

from routellm.config import get_settings
from routellm.dataset.train.common import configure_logging
from routellm.dataset.train.specs import (
    TrainingSource,
    TrainingVariant,
    get_training_source_spec,
    processed_train_path,
    variant_train_path,
)
from routellm.models import PairwisePreferenceSample
from routellm.utils.jsonl import read_jsonl, write_jsonl

LOGGER = logging.getLogger(__name__)


def _source_path(processed_data_dir: Path, source: TrainingSource) -> Path:
    spec = get_training_source_spec(source)
    return processed_train_path(processed_data_dir, spec.processed_filename)


def _load_sources(
    processed_data_dir: Path,
    sources: Iterable[TrainingSource],
) -> list[PairwisePreferenceSample]:
    rows: list[PairwisePreferenceSample] = []
    for source in sources:
        path = _source_path(processed_data_dir, source)
        if not path.exists():
            raise FileNotFoundError(f"Processed source is missing: {path}")
        source_rows = read_jsonl(path, PairwisePreferenceSample)
        LOGGER.info("loaded source=%s rows=%s path=%s", source.value, len(source_rows), path)
        rows.extend(source_rows)
    return rows


def build_training_variants(force: bool) -> None:
    """Build all training variants required by the project plan."""
    settings = get_settings()
    start_time = time.monotonic()
    variant_sources: dict[TrainingVariant, tuple[TrainingSource, ...]] = {
        TrainingVariant.ARENA: (TrainingSource.ARENA,),
        TrainingVariant.ARENA_JUDGE: (TrainingSource.ARENA, TrainingSource.JUDGE),
        TrainingVariant.ARENA_GOLD: (TrainingSource.ARENA, TrainingSource.GOLD),
    }

    written_count = 0
    skipped_count = 0
    for variant, sources in variant_sources.items():
        output_path = variant_train_path(settings.processed_data_dir, variant)
        if output_path.exists() and not force:
            LOGGER.info("skipping existing variant=%s output=%s", variant.value, output_path)
            skipped_count += 1
            continue

        rows = _load_sources(settings.processed_data_dir, sources)
        rows_written = write_jsonl(output_path, rows)
        LOGGER.info(
            "wrote variant=%s sources=%s rows=%s output=%s",
            variant.value,
            ",".join(source.value for source in sources),
            rows_written,
            output_path,
        )
        written_count += 1

    elapsed_seconds = time.monotonic() - start_time
    LOGGER.info(
        "variant build complete written=%s skipped=%s elapsed_seconds=%.2f",
        written_count,
        skipped_count,
        elapsed_seconds,
    )


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for variant construction."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="Overwrite existing variant files.")
    return parser.parse_args()


def main() -> None:
    """Run training variant construction from the command line."""
    configure_logging()
    args = parse_args()
    build_training_variants(force=args.force)


if __name__ == "__main__":
    main()
