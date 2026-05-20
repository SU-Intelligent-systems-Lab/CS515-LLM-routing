"""JSONL serialization helpers for Pydantic artifacts."""

from collections.abc import Iterable
from pathlib import Path
from typing import TypeVar

from pydantic import BaseModel

ModelT = TypeVar("ModelT", bound=BaseModel)


def write_jsonl(path: Path, rows: Iterable[BaseModel]) -> int:
    """Write Pydantic rows as JSONL and return the number of rows written."""
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as output_file:
        for row in rows:
            output_file.write(row.model_dump_json())
            output_file.write("\n")
            count += 1
    return count


def append_jsonl(path: Path, rows: Iterable[BaseModel]) -> int:
    """Append Pydantic rows as JSONL and return the number of rows written."""
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("a", encoding="utf-8") as output_file:
        for row in rows:
            output_file.write(row.model_dump_json())
            output_file.write("\n")
            count += 1
    return count


def read_jsonl(path: Path, model_type: type[ModelT]) -> list[ModelT]:
    """Load JSONL rows into the requested Pydantic model type."""
    rows: list[ModelT] = []
    with path.open("r", encoding="utf-8") as input_file:
        for line_number, line in enumerate(input_file, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                rows.append(model_type.model_validate_json(stripped))
            except ValueError as exc:
                raise ValueError(f"Invalid JSONL row {line_number} in {path}") from exc
    return rows
