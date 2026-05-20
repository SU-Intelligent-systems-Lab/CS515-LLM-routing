"""Build a leakage-filtered MMLU evaluation subset."""

import argparse
import logging
import random
import time

from datasets import Dataset, load_dataset

from routellm.config import get_settings
from routellm.dataset.eval.leakage_checks import is_prompt_leaked, load_normalized_gold_prompts
from routellm.dataset.eval.load_eval_dataset import EvaluationDatasetName, eval_dataset_path
from routellm.dataset.eval.prompts import build_mmlu_prompt
from routellm.dataset.train.common import configure_logging
from routellm.dataset.train.specs import TrainingSource, get_training_source_spec, processed_train_path
from routellm.models import EvaluationMetadata, EvaluationSample
from routellm.utils.jsonl import write_jsonl

LOGGER = logging.getLogger(__name__)

ANSWER_LETTERS: tuple[str, str, str, str] = ("A", "B", "C", "D")


def _build_candidate_samples(dataset: Dataset) -> list[EvaluationSample]:
    """Convert MMLU rows into standardized evaluation samples before filtering."""
    samples: list[EvaluationSample] = []
    for index, row in enumerate(dataset):
        choices_value = row["choices"]
        if not isinstance(choices_value, list):
            raise ValueError("MMLU choices must be a list")
        choices = [str(choice) for choice in choices_value]
        answer_index = int(row["answer"])
        answer_letter = ANSWER_LETTERS[answer_index]
        samples.append(
            EvaluationSample(
                id=f"mmlu:test:{index}",
                dataset=EvaluationDatasetName.MMLU.value,
                split="test",
                prompt=build_mmlu_prompt(str(row["question"]), choices),
                gold_answer=answer_letter,
                metadata=EvaluationMetadata(
                    subject=str(row["subject"]),
                    answer_index=answer_index,
                    answer_letter=answer_letter,
                    choices=choices,
                ),
            )
        )
    return samples


def build_mmlu_eval_dataset(limit: int, force: bool) -> None:
    """Build a fixed-seed MMLU evaluation subset with D_gold leakage exclusion."""
    settings = get_settings()
    output_path = eval_dataset_path(EvaluationDatasetName.MMLU, settings.processed_data_dir)
    if output_path.exists() and not force:
        LOGGER.info("skipping existing MMLU evaluation output=%s", output_path)
        return

    start_time = time.monotonic()
    gold_spec = get_training_source_spec(TrainingSource.GOLD)
    d_gold_path = processed_train_path(settings.processed_data_dir, gold_spec.processed_filename)
    normalized_gold_prompts = load_normalized_gold_prompts(d_gold_path)
    LOGGER.info("loaded D_gold leakage prompts count=%s path=%s", len(normalized_gold_prompts), d_gold_path)

    raw_dataset = load_dataset("cais/mmlu", "all", split="test")
    if not isinstance(raw_dataset, Dataset):
        raise TypeError("Expected MMLU test split to be a Dataset")
    candidates = _build_candidate_samples(raw_dataset)
    filtered = [
        sample
        for sample in candidates
        if not is_prompt_leaked(sample.prompt, normalized_gold_prompts)
    ]
    if len(filtered) < limit:
        raise ValueError(f"MMLU has only {len(filtered)} non-leaked samples, below requested limit {limit}")

    rng = random.Random(settings.random_seed)
    rng.shuffle(filtered)
    selected = filtered[:limit]
    rows_written = write_jsonl(output_path, selected)
    elapsed_seconds = time.monotonic() - start_time
    LOGGER.info(
        "built MMLU eval raw_rows=%s leaked_rows=%s rows_written=%s output=%s elapsed_seconds=%.2f",
        len(candidates),
        len(candidates) - len(filtered),
        rows_written,
        output_path,
        elapsed_seconds,
    )


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for MMLU evaluation construction."""
    settings = get_settings()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=settings.eval_sample_limit_mmlu)
    parser.add_argument("--force", action="store_true", help="Overwrite existing MMLU eval file.")
    return parser.parse_args()


def main() -> None:
    """Run MMLU evaluation dataset construction."""
    configure_logging()
    args = parse_args()
    build_mmlu_eval_dataset(limit=args.limit, force=args.force)


if __name__ == "__main__":
    main()
