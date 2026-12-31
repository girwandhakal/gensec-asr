"""Shared atomic file writing, hashing, and CSV output helpers."""

from __future__ import annotations

import csv
import hashlib
import json
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path


def sha256_file(path: Path) -> str:
    """Stream-hash a file with SHA-256."""
    if not path.is_file():
        raise ValueError(f"Missing {path}. Restore the input file and rerun the stage.")
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_write_text(path: Path, text: str) -> None:
    """Write text to a sibling temporary file, then atomically replace `path`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(f"{path.suffix}.tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def atomic_write_json(path: Path, payload: object, *, indent: int | None = 2, allow_nan: bool = True) -> None:
    """Serialize JSON and atomically replace `path`."""
    atomic_write_text(path, json.dumps(payload, ensure_ascii=False, indent=indent, allow_nan=allow_nan))


def write_csv(
    path: Path,
    rows: Sequence[Mapping[str, object]],
    columns: Iterable[str] | None = None,
    *,
    serialize_nested: bool = False,
) -> None:
    """Write rows to CSV, creating parent directories and optionally JSON-encoding nested values."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = (
        list(columns)
        if columns is not None
        else list(dict.fromkeys(key for row in rows for key in row))
    )
    temporary = path.with_suffix(f"{path.suffix}.tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            if serialize_nested:
                writer.writerow(
                    {
                        col: json.dumps(row[col]) if isinstance(row.get(col), (dict, list)) else row.get(col, "")
                        for col in fieldnames
                    }
                )
            else:
                writer.writerow({col: row.get(col, "") for col in fieldnames})
    temporary.replace(path)
