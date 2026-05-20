"""Build a fixed-seed GSM8K evaluation subset from the held-out test split."""

import argparse
import logging
import random
import time

from datasets import Dataset, load_dataset

from routellm.config import get_settings
from routellm.dataset.eval.load_eval_dataset import EvaluationDatasetName, eval_dataset_path
from routellm.dataset.eval.prompts import build_gsm8k_prompt
from routellm.dataset.train.common import configure_logging
from routellm.models import EvaluationMetadata, EvaluationSample
from routellm.utils.jsonl import write_jsonl

LOGGER = logging.getLogger(__name__)


def extract_gsm8k_gold_answer(answer_text: str) -> str:
    """Extract the official final numeric answer from a GSM8K solution string."""
    if "####" not in answer_text:
        raise ValueError("GSM8K answer does not contain the expected #### delimiter")
    return answer_text.rsplit("####", maxsplit=1)[1].strip()


def _build_candidate_samples(dataset: Dataset) -> list[EvaluationSample]:
    """Convert GSM8K test rows into standardized evaluation samples."""
    samples: list[EvaluationSample] = []
    for index, row in enumerate(dataset):
        question = str(row["question"])
        answer_text = str(row["answer"])
        samples.append(
            EvaluationSample(
                id=f"gsm8k:test:{index}",
                dataset=EvaluationDatasetName.GSM8K.value,
                split="test",
                prompt=build_gsm8k_prompt(question),
                gold_answer=extract_gsm8k_gold_answer(answer_text),
                metadata=EvaluationMetadata(original_answer=answer_text),
            )
        )
    return samples


def build_gsm8k_eval_dataset(limit: int, force: bool) -> None:
    """Build a deterministic GSM8K test subset for final held-out evaluation."""
    settings = get_settings()
    output_path = eval_dataset_path(EvaluationDatasetName.GSM8K, settings.processed_data_dir)
    if output_path.exists() and not force:
        LOGGER.info("skipping existing GSM8K evaluation output=%s", output_path)
        return

    start_time = time.monotonic()
    raw_dataset = load_dataset("gsm8k", "main", split="test")
    if not isinstance(raw_dataset, Dataset):
        raise TypeError("Expected GSM8K test split to be a Dataset")
    candidates = _build_candidate_samples(raw_dataset)
    if len(candidates) < limit:
        raise ValueError(f"GSM8K has only {len(candidates)} samples, below requested limit {limit}")

    rng = random.Random(settings.random_seed)
    rng.shuffle(candidates)
    selected = candidates[:limit]
    rows_written = write_jsonl(output_path, selected)
    elapsed_seconds = time.monotonic() - start_time
    LOGGER.info(
        "built GSM8K eval raw_rows=%s rows_written=%s output=%s elapsed_seconds=%.2f",
        len(candidates),
        rows_written,
        output_path,
        elapsed_seconds,
    )


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for GSM8K evaluation construction."""
    settings = get_settings()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=settings.eval_sample_limit_gsm8k)
    parser.add_argument("--force", action="store_true", help="Overwrite existing GSM8K eval file.")
    return parser.parse_args()


def main() -> None:
    """Run GSM8K evaluation dataset construction."""
    configure_logging()
    args = parse_args()
    build_gsm8k_eval_dataset(limit=args.limit, force=args.force)


if __name__ == "__main__":
    main()
