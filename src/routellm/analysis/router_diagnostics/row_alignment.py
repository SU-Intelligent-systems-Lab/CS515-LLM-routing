"""Training row-to-embedding alignment diagnostics.

This module validates that raw RouteLLM training rows, released embedding
tables, and processed JSONL rows align by row order. It is deliberately an
analysis diagnostic, not router code, because both SW-ranking and future MF
training depend on the same cached prompt embeddings.
"""

import argparse
import hashlib
import logging
import math
import random
import re
import shutil
import time
from collections import defaultdict
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from routellm.config import Settings, get_settings
from routellm.dataset.train.common import (
    MIN_ROUTE_PROMPT_LENGTH,
    coerce_bool,
    configure_logging,
    load_parquet,
)
from routellm.dataset.train.specs import (
    TRAINING_SOURCE_SPECS,
    TrainingSource,
    get_training_source_spec,
    processed_train_path,
    raw_train_path,
)
from routellm.models import PairwisePreferenceSample
from routellm.utils.jsonl import read_jsonl
from routellm.utils.text import extract_first_turn_text

LOGGER = logging.getLogger(__name__)
PROMPT_TEXT_COLUMNS: tuple[str, ...] = (
    "prompt",
    "text",
    "query",
    "input",
    "content",
    "prompt_text",
)
RANDOM_EXAMPLE_COUNT = 3
RANDOM_SEED = 42


@dataclass(frozen=True)
class RowAlignmentResult:
    """Dataframes produced by row-alignment diagnostics."""

    summary: pd.DataFrame
    examples: pd.DataFrame


@dataclass(frozen=True)
class DiagnosticOutputPaths:
    """Timestamped and latest output directories for direct CLI runs."""

    run_dir: Path
    latest_dir: Path


@dataclass(frozen=True)
class SourceAlignmentData:
    """Loaded and replayed data for one training source."""

    source: TrainingSource
    raw_rows: int
    embedding_rows: int
    processed_rows: list[PairwisePreferenceSample]
    replayed_battles: pd.DataFrame
    embeddings: pd.DataFrame
    embedding_prompt_column: str | None


def run_row_alignment_diagnostics(
    output_dir: Path,
    settings: Settings,
    sources: list[TrainingSource] | None = None,
) -> RowAlignmentResult:
    """Write row-alignment CSV and Markdown artifacts."""
    start_time = time.monotonic()
    output_dir.mkdir(parents=True, exist_ok=True)
    selected_sources = sources or [
        TrainingSource.ARENA,
        TrainingSource.GOLD,
        TrainingSource.JUDGE,
    ]
    summary_rows: list[dict[str, object]] = []
    example_rows: list[dict[str, object]] = []
    for source in selected_sources:
        source_data = _load_source_alignment_data(settings, source)
        duplicate_audit = _duplicate_embedding_audit(source_data.processed_rows)
        prompt_match = _prompt_text_match_counts(source_data)
        summary_rows.append(
            _summary_row(
                source_data=source_data,
                duplicate_audit=duplicate_audit,
                prompt_match=prompt_match,
            )
        )
        example_rows.extend(_example_rows(source_data))
    summary = pd.DataFrame(summary_rows)
    examples = pd.DataFrame(example_rows)
    summary.to_csv(output_dir / "row_alignment_summary.csv", index=False)
    examples.to_csv(output_dir / "row_alignment_examples.csv", index=False)
    _write_report(output_dir / "row_alignment_report.md", summary)
    LOGGER.info(
        "finished row-alignment diagnostics sources=%s elapsed_seconds=%.2f",
        [source.value for source in selected_sources],
        time.monotonic() - start_time,
    )
    return RowAlignmentResult(summary=summary, examples=examples)


def _load_source_alignment_data(
    settings: Settings,
    source: TrainingSource,
) -> SourceAlignmentData:
    """Load raw, embedding, and processed artifacts for one source."""
    spec = get_training_source_spec(source)
    raw_path = raw_train_path(settings.raw_data_dir, spec.raw_filename)
    embedding_path = raw_train_path(settings.raw_data_dir, spec.embeddings_raw_filename)
    processed_path = processed_train_path(settings.processed_data_dir, spec.processed_filename)
    raw_battles = load_parquet(raw_path)
    embeddings = load_parquet(embedding_path)
    processed_rows = read_jsonl(processed_path, PairwisePreferenceSample)
    replayed_battles = _replay_constructor_filtering(raw_battles)
    return SourceAlignmentData(
        source=source,
        raw_rows=len(raw_battles),
        embedding_rows=len(embeddings),
        processed_rows=processed_rows,
        replayed_battles=replayed_battles,
        embeddings=embeddings,
        embedding_prompt_column=_embedding_prompt_column(embeddings),
    )


def _replay_constructor_filtering(raw_battles: pd.DataFrame) -> pd.DataFrame:
    """Replay the constructor's first-turn extraction and short-prompt filter."""
    prepared = raw_battles.copy()
    prepared["prompt"] = prepared["prompt"].apply(extract_first_turn_text)
    return prepared[
        prepared["prompt"].apply(len) >= MIN_ROUTE_PROMPT_LENGTH
    ].reset_index(drop=True)


def _summary_row(
    source_data: SourceAlignmentData,
    duplicate_audit: dict[str, int],
    prompt_match: dict[str, object],
) -> dict[str, object]:
    """Return one row-alignment summary row."""
    processed_rows = len(source_data.processed_rows)
    processed_embedding_rows = sum(
        1
        for row in source_data.processed_rows
        if row.prompt_embedding is not None
    )
    rows_after_filtering = len(source_data.replayed_battles)
    row_count_match = (
        rows_after_filtering == source_data.embedding_rows
        and rows_after_filtering == processed_rows
        and processed_rows == processed_embedding_rows
    )
    status = _alignment_status(
        source_data=source_data,
        row_count_match=row_count_match,
        processed_replay_mismatch_count=_processed_replay_mismatch_count(source_data),
        prompt_text_mismatch_count=int(prompt_match["prompt_text_mismatch_count"]),
        duplicate_groups_different_prompt=duplicate_audit["duplicate_groups_different_prompt"],
    )
    return {
        "source": source_data.source.value,
        "raw_rows": source_data.raw_rows,
        "embedding_rows": source_data.embedding_rows,
        "processed_rows": processed_rows,
        "rows_after_replayed_filtering": rows_after_filtering,
        "processed_embedding_rows": processed_embedding_rows,
        "row_count_match": row_count_match,
        "prompt_text_match_available": bool(prompt_match["prompt_text_match_available"]),
        "prompt_text_match_count": int(prompt_match["prompt_text_match_count"]),
        "prompt_text_mismatch_count": int(prompt_match["prompt_text_mismatch_count"]),
        "prompt_text_mismatch_rate": float(prompt_match["prompt_text_mismatch_rate"]),
        "duplicate_embedding_count": duplicate_audit["duplicate_embedding_count"],
        "duplicate_embedding_groups": duplicate_audit["duplicate_embedding_groups"],
        "duplicate_groups_same_prompt": duplicate_audit["duplicate_groups_same_prompt"],
        "duplicate_groups_different_prompt": duplicate_audit["duplicate_groups_different_prompt"],
        "status": status,
    }


def _alignment_status(
    source_data: SourceAlignmentData,
    row_count_match: bool,
    processed_replay_mismatch_count: int,
    prompt_text_mismatch_count: int,
    duplicate_groups_different_prompt: int,
) -> str:
    """Return valid, suspicious, or invalid for one source."""
    if not row_count_match:
        return "invalid_row_count_mismatch"
    if source_data.source == TrainingSource.ARENA:
        if source_data.raw_rows != 57_477 or len(source_data.replayed_battles) != 55_361:
            return "invalid_arena_replay_count"
    if source_data.source in {TrainingSource.GOLD, TrainingSource.JUDGE}:
        if source_data.raw_rows != source_data.embedding_rows:
            return "invalid_raw_embedding_count_mismatch"
    if processed_replay_mismatch_count > 0:
        return "invalid_processed_raw_row_order_mismatch"
    if prompt_text_mismatch_count > 0:
        return "suspicious_prompt_text_mismatch"
    if duplicate_groups_different_prompt > 0:
        return "suspicious_duplicate_embeddings_different_prompts"
    return "valid"


def _processed_replay_mismatch_count(source_data: SourceAlignmentData) -> int:
    """Return processed rows whose metadata does not match replayed raw row order."""
    compare_count = min(len(source_data.processed_rows), len(source_data.replayed_battles))
    mismatch_count = abs(len(source_data.processed_rows) - len(source_data.replayed_battles))
    for index in range(compare_count):
        processed = source_data.processed_rows[index]
        replayed = source_data.replayed_battles.iloc[index]
        expected_id = f"{source_data.source.value}:{replayed['id']}"
        if processed.id != expected_id:
            mismatch_count += 1
            continue
        if processed.prompt != str(replayed["prompt"]):
            mismatch_count += 1
            continue
        if processed.model_a != str(replayed["model_a"]):
            mismatch_count += 1
            continue
        if processed.model_b != str(replayed["model_b"]):
            mismatch_count += 1
            continue
        if processed.winner_model_a != coerce_bool(replayed["winner_model_a"]):
            mismatch_count += 1
            continue
        if processed.winner_model_b != coerce_bool(replayed["winner_model_b"]):
            mismatch_count += 1
            continue
        if processed.winner_tie != coerce_bool(replayed["winner_tie"]):
            mismatch_count += 1
    return mismatch_count


def _prompt_text_match_counts(source_data: SourceAlignmentData) -> dict[str, object]:
    """Compare processed prompts to embedding-table prompt text when available."""
    prompt_column = source_data.embedding_prompt_column
    if prompt_column is None:
        return {
            "prompt_text_match_available": False,
            "prompt_text_match_count": 0,
            "prompt_text_mismatch_count": 0,
            "prompt_text_mismatch_rate": 0.0,
        }
    compare_count = min(len(source_data.processed_rows), len(source_data.embeddings))
    match_count = 0
    mismatch_count = 0
    for index in range(compare_count):
        processed_prompt = _normalize_prompt_for_alignment(source_data.processed_rows[index].prompt)
        embedding_prompt = _normalize_prompt_for_alignment(source_data.embeddings.iloc[index][prompt_column])
        if processed_prompt == embedding_prompt:
            match_count += 1
        else:
            mismatch_count += 1
    mismatch_rate = 0.0 if compare_count == 0 else mismatch_count / compare_count
    return {
        "prompt_text_match_available": True,
        "prompt_text_match_count": match_count,
        "prompt_text_mismatch_count": mismatch_count,
        "prompt_text_mismatch_rate": mismatch_rate,
    }


def _duplicate_embedding_audit(
    processed_rows: list[PairwisePreferenceSample],
) -> dict[str, int]:
    """Audit exact duplicate processed embeddings and prompt consistency."""
    digest_to_indices: dict[bytes, list[int]] = defaultdict(list)
    for index, row in enumerate(processed_rows):
        if row.prompt_embedding is None:
            continue
        digest = _embedding_digest(row.prompt_embedding)
        digest_to_indices[digest].append(index)
    duplicate_groups = [
        indices for indices in digest_to_indices.values()
        if len(indices) > 1
    ]
    same_prompt_groups = 0
    different_prompt_groups = 0
    for indices in duplicate_groups:
        normalized_prompts = {
            _normalize_prompt_for_alignment(processed_rows[index].prompt)
            for index in indices
        }
        if len(normalized_prompts) == 1:
            same_prompt_groups += 1
        else:
            different_prompt_groups += 1
    duplicate_embedding_count = sum(len(indices) - 1 for indices in duplicate_groups)
    return {
        "duplicate_embedding_count": duplicate_embedding_count,
        "duplicate_embedding_groups": len(duplicate_groups),
        "duplicate_groups_same_prompt": same_prompt_groups,
        "duplicate_groups_different_prompt": different_prompt_groups,
    }


def _embedding_digest(embedding: list[float]) -> bytes:
    """Return a stable digest for an exact embedding vector."""
    vector = np.asarray(embedding, dtype=np.float32)
    return hashlib.blake2b(vector.tobytes(), digest_size=16).digest()


def _example_rows(source_data: SourceAlignmentData) -> list[dict[str, object]]:
    """Return first/middle/last/random examples for one source."""
    processed_count = len(source_data.processed_rows)
    if processed_count == 0:
        return []
    indices = _example_indices(processed_count)
    rows: list[dict[str, object]] = []
    for index in indices:
        processed = source_data.processed_rows[index]
        embedding_prompt_prefix = ""
        prompt_match: bool | str = ""
        if source_data.embedding_prompt_column is not None and index < len(source_data.embeddings):
            embedding_prompt = str(source_data.embeddings.iloc[index][source_data.embedding_prompt_column])
            embedding_prompt_prefix = _prefix(embedding_prompt)
            prompt_match = (
                _normalize_prompt_for_alignment(processed.prompt)
                == _normalize_prompt_for_alignment(embedding_prompt)
            )
        rows.append(
            {
                "source": source_data.source.value,
                "row_index": index,
                "processed_id": processed.id,
                "prompt_prefix": _prefix(processed.prompt),
                "model_a": processed.model_a,
                "model_b": processed.model_b,
                "winner_model_a": processed.winner_model_a,
                "winner_model_b": processed.winner_model_b,
                "winner_tie": processed.winner_tie,
                "embedding_norm": _embedding_norm(processed.prompt_embedding),
                "embedding_prompt_prefix": embedding_prompt_prefix,
                "prompt_match": prompt_match,
            }
        )
    return rows


def _example_indices(processed_count: int) -> list[int]:
    """Return deterministic first/middle/last/random example indices."""
    base_indices = {0, processed_count // 2, processed_count - 1}
    rng = random.Random(RANDOM_SEED)
    while len(base_indices) < min(processed_count, 3 + RANDOM_EXAMPLE_COUNT):
        base_indices.add(rng.randrange(processed_count))
    return sorted(base_indices)


def _embedding_norm(embedding: list[float] | None) -> float:
    """Return the L2 norm of one embedding."""
    if embedding is None:
        return math.nan
    vector = np.asarray(embedding, dtype=np.float32)
    return float(np.linalg.norm(vector))


def _embedding_prompt_column(embeddings: pd.DataFrame) -> str | None:
    """Return a likely prompt/text column from the embedding table if one exists."""
    columns_by_lowercase = {column.lower(): column for column in embeddings.columns}
    for candidate in PROMPT_TEXT_COLUMNS:
        if candidate in columns_by_lowercase:
            return columns_by_lowercase[candidate]
    return None


def _normalize_prompt_for_alignment(value: object) -> str:
    """Normalize prompt text for exact alignment matching."""
    return re.sub(r"\s+", " ", str(value).strip().lower())


def _prefix(text: str, max_chars: int = 220) -> str:
    """Return a compact single-line prompt prefix for examples."""
    collapsed = re.sub(r"\s+", " ", text.strip())
    if len(collapsed) <= max_chars:
        return collapsed
    return collapsed[: max_chars - 3].rstrip() + "..."


def _write_report(output_path: Path, summary: pd.DataFrame) -> None:
    """Write a Markdown report explaining alignment status by source."""
    lines = [
        "# Row Alignment Report",
        "",
        f"Generated at: {datetime.now(UTC).isoformat()}",
        "",
        "This report validates row-order alignment between raw battle rows, released "
        "embedding parquet files, and processed `PairwisePreferenceSample` JSONL rows.",
        "",
    ]
    for _, row in summary.iterrows():
        lines.extend(_source_report_lines(row))
    output_path.write_text("\n".join(lines), encoding="utf-8")


def _source_report_lines(row: pd.Series) -> list[str]:
    """Return Markdown lines for one source row."""
    source = str(row["source"])
    status = str(row["status"])
    if source == TrainingSource.ARENA.value:
        replay_text = (
            f"D_arena replayed preprocessing maps raw_rows={int(row['raw_rows'])} "
            f"to rows_after_replayed_filtering={int(row['rows_after_replayed_filtering'])}; "
            "the expected RouteLLM alignment target is 57,477 -> 55,361."
        )
    else:
        replay_text = (
            f"{source} row counts are raw={int(row['raw_rows'])}, "
            f"embeddings={int(row['embedding_rows'])}, "
            f"processed={int(row['processed_rows'])}."
        )
    if bool(row["prompt_text_match_available"]):
        prompt_text = (
            f"Embedding prompt text is available; mismatch rate is "
            f"{float(row['prompt_text_mismatch_rate']):.4%}."
        )
    else:
        prompt_text = "Embedding parquet has no prompt/text column, so text matching is unavailable."
    duplicate_text = (
        f"Duplicate audit: duplicate_embeddings={int(row['duplicate_embedding_count'])}, "
        f"groups={int(row['duplicate_embedding_groups'])}, "
        f"same_prompt_groups={int(row['duplicate_groups_same_prompt'])}, "
        f"different_prompt_groups={int(row['duplicate_groups_different_prompt'])}."
    )
    verdict = _source_verdict(status)
    return [
        f"## {source}",
        "",
        f"- Status: `{status}`. {verdict}",
        f"- {replay_text}",
        f"- Row-count match across replayed rows, embedding rows, and processed embedding rows: "
        f"{bool(row['row_count_match'])}.",
        f"- {prompt_text}",
        f"- {duplicate_text}",
        "",
    ]


def _source_verdict(status: str) -> str:
    """Return human-readable verdict for a source status."""
    if status == "valid":
        return "Alignment is valid for downstream router training."
    if status.startswith("invalid"):
        return "Alignment is not valid and must be fixed before MF training."
    return (
        "Row counts align, but one diagnostic is suspicious and should be inspected "
        "before treating embeddings as fully clean."
    )


def _build_output_paths(settings: Settings) -> DiagnosticOutputPaths:
    """Return timestamped and latest output directories for direct runs."""
    run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    base_dir = settings.data_dir / "analysis" / "router_diagnostics"
    return DiagnosticOutputPaths(
        run_dir=base_dir / "runs" / run_id,
        latest_dir=base_dir / "latest",
    )


def _publish_latest(run_dir: Path, latest_dir: Path) -> None:
    """Merge standalone row-alignment diagnostics into the latest folder."""
    if not latest_dir.exists():
        shutil.copytree(run_dir, latest_dir)
        return
    for source_path in run_dir.rglob("*"):
        relative_path = source_path.relative_to(run_dir)
        target_path = latest_dir / relative_path
        if source_path.is_dir():
            target_path.mkdir(parents=True, exist_ok=True)
            continue
        target_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source_path, target_path)


def _parse_source_args(values: list[str]) -> list[TrainingSource]:
    """Convert CLI source arguments into enum values."""
    if "all" in values:
        return [TrainingSource.ARENA, TrainingSource.GOLD, TrainingSource.JUDGE]
    return [TrainingSource(value) for value in values]


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for row-alignment diagnostics."""
    source_choices = ["all", *[spec.source.value for spec in TRAINING_SOURCE_SPECS]]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sources",
        nargs="+",
        choices=source_choices,
        default=["all"],
    )
    return parser.parse_args()


def main() -> None:
    """Run standalone row-alignment diagnostics and publish latest artifacts."""
    configure_logging()
    settings = get_settings()
    args = parse_args()
    output_paths = _build_output_paths(settings)
    run_row_alignment_diagnostics(
        output_dir=output_paths.run_dir,
        settings=settings,
        sources=_parse_source_args(args.sources),
    )
    _publish_latest(output_paths.run_dir, output_paths.latest_dir)


if __name__ == "__main__":
    main()
