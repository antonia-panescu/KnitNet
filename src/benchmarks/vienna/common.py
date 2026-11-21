#!/usr/bin/env python3
"""Shared contracts and utilities for target definitions, Vienna folds, events, and cells."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import date
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import subprocess
import tempfile
from typing import Any, Callable, Iterable, Mapping, Sequence

from src.benchmarks.vienna import EXPERIMENT_ID

ENTRY_DATE = date.today().isoformat()
CHECKPOINT_MINUTES = (0, 5, 10, 15, 30, 45, 60)
SEARCH_SECONDS = 3600.0
RNA_ALPHABET = frozenset("ACGU")
DOT_BRACKET_ALPHABET = frozenset(".()")


def sha256(path: Path) -> str:
    """Return the SHA-256 hex digest of the file at ``path``."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def stable_seed(*parts: object) -> int:
    """Derive a reproducible pseudo-random seed by hashing ``parts``."""
    payload = "\x1f".join(map(str, parts)).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big") % (2**31 - 1)


def choice_with_uniform_fallback(
    original_choice: Callable[..., Any],
    *,
    on_fallback: Callable[[], None] | None = None,
) -> Callable[..., Any]:
    """Preserve a released ``choice`` call, using its uniform fallback for invalid p.

    SAMFEO and FastDesign already attempt an unweighted draw when their
    Boltzmann probabilities fail.  Some released branches nevertheless
    re-raise the original numerical exception after making that draw.  This
    wrapper changes only non-finite, negative, or zero-mass probability
    vectors to ``p=None``. Valid vectors retain their relative probabilities.
    """

    def choose(
        values: Any,
        size: Any = None,
        replace: bool = True,
        p: Any = None,
    ) -> Any:
        probabilities = p
        if p is not None:
            weights = [float(value) for value in p]
            total = math.fsum(weights)
            invalid = (
                not weights
                or not math.isfinite(total)
                or total <= 0.0
                or any(not math.isfinite(value) or value < 0.0 for value in weights)
            )
            if invalid:
                probabilities = None
                if on_fallback is not None:
                    on_fallback()
            else:
                probabilities = [value / total for value in weights]
        return original_choice(values, size=size, replace=replace, p=probabilities)

    return choose


def rift_official_preprocess_outputs(stage: Path, index: int) -> tuple[Path, Path]:
    """Return the paths hard-coded by both pinned RIFT-VAE preprocessors."""
    temporary = stage / "Pre-processed/tmp_pkl"
    return temporary / f"{index}.npz", temporary / f"{index}.pkl.gz"


def atomic_json(path: Path, value: Mapping[str, Any]) -> None:
    """Write ``value`` as JSON to ``path`` atomically, via a temporary file and fsync."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(value, handle, indent=2, sort_keys=True, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def append_jsonl(path: Path, value: Mapping[str, Any]) -> None:
    """Append ``value`` as one JSON line to ``path``, flushing and fsyncing."""
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(value, sort_keys=True, allow_nan=False)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(encoded + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Return the parsed JSON objects from each line of ``path``, or an empty list if missing."""
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def validate_structure(structure: str) -> None:
    """Validate that ``structure`` is a well-formed, pseudoknot-free dot-bracket string."""
    if not structure or set(structure) - DOT_BRACKET_ALPHABET:
        raise ValueError("The ViennaRNA benchmark accepts pseudoknot-free structures only")
    depth = 0
    for char in structure:
        depth += char == "("
        depth -= char == ")"
        if depth < 0:
            raise ValueError("Closing parenthesis precedes its opener")
    if depth:
        raise ValueError("Unbalanced dot-bracket structure")


def pair_set(structure: str) -> set[tuple[int, int]]:
    """Return the set of base-pair index tuples encoded by a dot-bracket structure."""
    validate_structure(structure)
    stack: list[int] = []
    pairs: set[tuple[int, int]] = set()
    for index, char in enumerate(structure):
        if char == "(":
            stack.append(index)
        elif char == ")":
            pairs.add((stack.pop(), index))
    return pairs


def pair_jaccard(target: str, predicted: str) -> float:
    """Return the Jaccard similarity between the base pairs of two structures."""
    expected, observed = pair_set(target), pair_set(predicted)
    union = expected | observed
    return 1.0 if not union else len(expected & observed) / len(union)


def paired_position_mcc(target: str, predicted: str) -> float:
    """Return the Matthews correlation coefficient between two structures' paired positions."""
    if len(target) != len(predicted):
        raise ValueError("MCC structures differ in length")
    expected_pairs, observed_pairs = pair_set(target), pair_set(predicted)
    expected = {index for pair in expected_pairs for index in pair}
    observed = {index for pair in observed_pairs for index in pair}
    universe = set(range(len(target)))
    tp = len(expected & observed)
    fp = len(observed - expected)
    fn = len(expected - observed)
    tn = len(universe - (expected | observed))
    denominator = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    if denominator == 0:
        return 1.0 if expected == observed else 0.0
    return (tp * tn - fp * fn) / denominator


@dataclass(frozen=True)
class Target:
    """Design target with its structure, dataset identity, and provenance."""

    dataset: str
    target_id: str
    target_name: str
    structure: str
    length: int
    source: str
    source_index: int

    def validate(self) -> None:
        """Validate the target's structure and confirm its recorded length matches it."""
        validate_structure(self.structure)
        if self.length != len(self.structure):
            raise ValueError(f"Length mismatch for {self.dataset}/{self.target_id}")


def load_targets(path: Path, *, expected_count: int | None = None) -> list[Target]:
    """Load targets from a CSV file at ``path``, validating each and rejecting duplicate ids."""
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    targets = [
        Target(
            dataset=str(row["dataset"]),
            target_id=str(row["target_id"]),
            target_name=str(row["target_name"]),
            structure=str(row["structure"]),
            length=int(row["length"]),
            source=str(row["source"]),
            source_index=int(row["source_index"]),
        )
        for row in rows
    ]
    for target in targets:
        target.validate()
    identities = [(target.dataset, target.target_id) for target in targets]
    if len(identities) != len(set(identities)):
        raise ValueError(f"Duplicate target identity in {path}")
    if expected_count is not None and len(targets) != expected_count:
        raise ValueError(f"Expected {expected_count} targets in {path}, found {len(targets)}")
    return targets


class ViennaRNA264:
    """Strict CLI wrapper around the isolated RNAfold 2.6.4 binary."""

    def __init__(self, binary: Path) -> None:
        """Resolve ``binary`` and verify it reports RNAfold version 2.6.4."""
        self.binary = binary.resolve()
        if not self.binary.is_file():
            raise FileNotFoundError(self.binary)
        version = subprocess.run(
            [str(self.binary), "--version"], check=True, capture_output=True, text=True
        ).stdout.strip()
        if not re.search(r"\b2\.6\.4\b", version):
            raise RuntimeError(f"Expected RNAfold 2.6.4, observed: {version!r}")

    def fold(self, sequence: str) -> tuple[str, float]:
        """Fold ``sequence`` with the wrapped RNAfold binary and return its structure and energy."""
        sequence = sequence.strip().upper().replace("T", "U")
        if not sequence or set(sequence) - RNA_ALPHABET:
            raise ValueError("Sequence must contain only A/C/G/U")
        completed = subprocess.run(
            [str(self.binary), "--noPS", "--dangles=2", "-T", "37.0"],
            input=sequence + "\n",
            check=True,
            capture_output=True,
            text=True,
        )
        lines = [line.strip() for line in completed.stdout.splitlines() if line.strip()]
        if len(lines) < 2:
            raise RuntimeError(f"Unexpected RNAfold output: {completed.stdout!r}")
        match = re.match(r"^([.()]+)\s+\(\s*([-+0-9.eE]+)\s*\)$", lines[-1])
        if not match:
            raise RuntimeError(f"Could not parse RNAfold output: {lines[-1]!r}")
        structure, energy = match.group(1), float(match.group(2))
        if len(structure) != len(sequence):
            raise RuntimeError("RNAfold returned the wrong structure length")
        return structure, energy


@dataclass(frozen=True)
class Observation:
    """Record of a single scored candidate observed during a benchmark search."""

    search_elapsed_seconds: float
    sequence: str
    predicted_structure: str
    energy_kcal_mol: float | None
    exact: int
    pair_jaccard: float
    paired_position_mcc: float
    logical_calls: int
    physical_folds: int
    model_forwards: int
    source: str


class CellRecorder:
    """Durable event recorder with a first-exact-or-horizon contract."""

    def __init__(
        self,
        *,
        output_dir: Path,
        identity: Mapping[str, Any],
        target_structure: str,
        horizon_seconds: float = SEARCH_SECONDS,
    ) -> None:
        """Create the recorder for one benchmark cell and write its ``cell.json`` metadata."""
        self.output_dir = output_dir
        self.identity = dict(identity)
        self.target_structure = target_structure
        self.horizon_seconds = float(horizon_seconds)
        self.events_path = output_dir / "events.jsonl"
        self._events: list[Observation] = []
        self._first_exact: float | None = None
        self._best: Observation | None = None
        output_dir.mkdir(parents=True, exist_ok=True)
        atomic_json(
            output_dir / "cell.json",
            {
                "experiment_id": EXPERIMENT_ID,
                "entry_date": ENTRY_DATE,
                **self.identity,
                "target_structure": target_structure,
                "horizon_seconds": self.horizon_seconds,
            },
        )

    @property
    def solved(self) -> bool:
        """Whether an observation has exactly matched the target structure."""
        return self._first_exact is not None

    @property
    def observation_count(self) -> int:
        """Number of durably recorded oracle observations in this cell."""
        return len(self._events)

    def observe(
        self,
        *,
        search_elapsed_seconds: float,
        sequence: str,
        predicted_structure: str,
        energy_kcal_mol: float | None = None,
        logical_calls: int = 0,
        physical_folds: int = 0,
        model_forwards: int = 0,
        source: str = "candidate",
    ) -> Observation:
        """Validate, score, and durably record one candidate sequence observation."""
        elapsed = float(search_elapsed_seconds)
        if elapsed < 0 or elapsed > self.horizon_seconds + 1e-6:
            raise ValueError("Observation lies outside the registered search clock")
        if self._events and elapsed < self._events[-1].search_elapsed_seconds:
            raise ValueError("Observation times must be monotone")
        sequence = sequence.upper().replace("T", "U")
        if len(sequence) != len(self.target_structure) or set(sequence) - RNA_ALPHABET:
            raise ValueError("Invalid candidate sequence")
        if len(predicted_structure) != len(self.target_structure):
            raise ValueError("Predicted structure length differs from target")
        exact = int(predicted_structure == self.target_structure)
        event = Observation(
            search_elapsed_seconds=elapsed,
            sequence=sequence,
            predicted_structure=predicted_structure,
            energy_kcal_mol=energy_kcal_mol,
            exact=exact,
            pair_jaccard=pair_jaccard(self.target_structure, predicted_structure),
            paired_position_mcc=paired_position_mcc(self.target_structure, predicted_structure),
            logical_calls=int(logical_calls),
            physical_folds=int(physical_folds),
            model_forwards=int(model_forwards),
            source=source,
        )
        if self._first_exact is None and exact:
            self._first_exact = elapsed
        if self._best is None or (
            event.exact,
            event.pair_jaccard,
            event.paired_position_mcc,
            -event.search_elapsed_seconds,
        ) > (
            self._best.exact,
            self._best.pair_jaccard,
            self._best.paired_position_mcc,
            -self._best.search_elapsed_seconds,
        ):
            self._best = event
        self._events.append(event)
        append_jsonl(self.events_path, {"type": "observation", **asdict(event)})
        return event

    def finalize(
        self,
        *,
        setup_seconds: float,
        search_seconds: float,
        total_seconds: float,
        generation_first_exact_seconds: float | None = None,
        extra_summary: Mapping[str, Any] | None = None,
        allow_empty: bool = False,
    ) -> dict[str, Any]:
        """Write checkpoints, a summary, and a completion marker, then return the summary."""
        if (not self._events or self._best is None) and not allow_empty:
            raise RuntimeError("Cannot finalize a cell without an oracle-scored observation")
        if search_seconds > self.horizon_seconds + 1.0:
            raise RuntimeError("Search exceeded the registered horizon")
        checkpoints = checkpoint_rows(self._events, self.horizon_seconds)
        write_csv(self.output_dir / "checkpoints.csv", checkpoints)
        logical_calls = max((event.logical_calls for event in self._events), default=0)
        physical_folds = max((event.physical_folds for event in self._events), default=0)
        model_forwards = max((event.model_forwards for event in self._events), default=0)
        summary = {
            "experiment_id": EXPERIMENT_ID,
            "entry_date": ENTRY_DATE,
            **self.identity,
            "status": "complete",
            "solved": int(self.solved),
            "first_exact_seconds": self._first_exact,
            "capped_tts_seconds": (
                min(self._first_exact, self.horizon_seconds)
                if self._first_exact is not None
                else self.horizon_seconds
            ),
            "generation_first_exact_seconds": generation_first_exact_seconds,
            "best": asdict(self._best) if self._best is not None else None,
            "logical_calls": logical_calls,
            "physical_folds": physical_folds,
            "model_forwards": model_forwards,
            "setup_seconds": float(setup_seconds),
            "search_seconds": float(search_seconds),
            "total_seconds": float(total_seconds),
            "checkpoint_minutes": list(CHECKPOINT_MINUTES),
        }
        if extra_summary:
            overlap = set(summary) & set(extra_summary)
            if overlap:
                raise ValueError(f"Extra summary fields overwrite core fields: {sorted(overlap)}")
            summary.update(extra_summary)
        atomic_json(self.output_dir / "summary.json", summary)
        atomic_json(
            self.output_dir / "COMPLETE.json",
            {
                "experiment_id": EXPERIMENT_ID,
                "entry_date": ENTRY_DATE,
                "summary_sha256": sha256(self.output_dir / "summary.json"),
            },
        )
        return summary


def checkpoint_rows(
    events: Sequence[Observation], horizon_seconds: float = SEARCH_SECONDS
) -> list[dict[str, Any]]:
    """Return one summary row per checkpoint minute describing the best observation so far."""
    rows: list[dict[str, Any]] = []
    best: Observation | None = None
    first_exact: float | None = None
    event_index = 0
    for minute in CHECKPOINT_MINUTES:
        boundary = min(float(minute * 60), horizon_seconds)
        while (
            event_index < len(events)
            and events[event_index].search_elapsed_seconds <= boundary + 1e-9
        ):
            event = events[event_index]
            if first_exact is None and event.exact:
                first_exact = event.search_elapsed_seconds
            if best is None or (
                event.exact,
                event.pair_jaccard,
                event.paired_position_mcc,
                -event.search_elapsed_seconds,
            ) > (
                best.exact,
                best.pair_jaccard,
                best.paired_position_mcc,
                -best.search_elapsed_seconds,
            ):
                best = event
            event_index += 1
        if best is None:
            # Some released solvers (notably NEMO) initialize a partial sequence
            # and have no oracle-scorable native candidate at t=0.
            rows.append(
                {
                    "checkpoint_minutes": minute,
                    "solved": 0,
                    "first_exact_seconds": None,
                    "best_pair_jaccard": None,
                    "paired_position_mcc": None,
                    "sequence": None,
                    "predicted_structure": None,
                    "logical_calls": 0,
                    "physical_folds": 0,
                    "model_forwards": 0,
                }
            )
            continue
        rows.append(
            {
                "checkpoint_minutes": minute,
                "solved": int(first_exact is not None and first_exact <= boundary + 1e-9),
                "first_exact_seconds": first_exact,
                "best_pair_jaccard": best.pair_jaccard,
                "paired_position_mcc": best.paired_position_mcc,
                "sequence": best.sequence,
                "predicted_structure": best.predicted_structure,
                "logical_calls": best.logical_calls,
                "physical_folds": best.physical_folds,
                "model_forwards": best.model_forwards,
            }
        )
    return rows


def write_csv(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    """Write ``rows`` to a CSV file at ``path`` atomically, using the first row's field order."""
    values = list(rows)
    if not values:
        raise ValueError("Refusing to write an empty CSV")
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(values[0])
    temporary = path.with_name(f".{path.name}.{random.randrange(2**32):08x}.tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(values)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def mark_unsupported(
    output_dir: Path,
    *,
    identity: Mapping[str, Any],
    reason: str,
    target_specific: bool = True,
) -> None:
    """Record that a benchmark cell is unsupported, writing an UNSUPPORTED status file."""
    output_dir.mkdir(parents=True, exist_ok=True)
    atomic_json(
        output_dir / "UNSUPPORTED.json",
        {
            "experiment_id": EXPERIMENT_ID,
            "entry_date": ENTRY_DATE,
            **identity,
            "status": "unsupported",
            "reason": reason,
            "target_specific": bool(target_specific),
            "solved": 0,
            "capped_tts_seconds": SEARCH_SECONDS,
        },
    )
