"""Standard-library helpers for atomic file I/O and simple validation.

Model dependencies live in separate worker processes.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile


def atomic_json(path: Path, value) -> None:
    """Write ``value`` as JSON to ``path`` atomically via a temporary file and rename."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as handle:
        json.dump(value, handle, indent=2, allow_nan=False)
        handle.write("\n")
        tmp = handle.name
    os.replace(tmp, path)


def write_jsonl(path: Path, records: list[dict]) -> None:
    """Write ``records`` as newline-delimited JSON to ``path`` atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as handle:
        for row in records:
            handle.write(json.dumps(row, allow_nan=False) + "\n")
        tmp = handle.name
    os.replace(tmp, path)


def read_jsonl(path: Path) -> list[dict]:
    """Return the JSON objects parsed from ``path``, one per nonblank line."""
    with path.open() as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_csv(path: Path, records: list[dict], fields: list[str]) -> None:
    """Write ``records`` as CSV to ``path`` atomically, using ``fields`` as the column order."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", newline="", dir=path.parent, delete=False) as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)
        tmp = handle.name
    os.replace(tmp, path)


def file_hash(path: Path) -> str:
    """Return the SHA-256 hex digest of a file's contents."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fingerprint(value) -> str:
    """Return a stable SHA-256 hex digest of a JSON-serializable value."""
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def safe_id(value: str) -> str:
    """Validate that ``value`` is a safe identifier and return it unchanged."""
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,149}", value):
        raise ValueError(
            f"Unsafe target_id: {value!r}; use letters, digits, underscore, dot or hyphen"
        )
    return value


def validate_sequence(sequence: str, length: int | None = None) -> str:
    """Validate that ``sequence`` contains only A/C/G/U and optionally matches ``length``."""
    if not sequence or set(sequence) - set("ACGU"):
        raise ValueError("Sequence must be nonempty and contain uppercase A/C/G/U only")
    if length is not None and len(sequence) != length:
        raise ValueError(f"Sequence length {len(sequence)} does not match target length {length}")
    return sequence
