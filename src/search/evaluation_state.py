"""Shared state, verified-time events, and result aggregation for a fixed benchmark evaluation."""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import pickle

from src.search.structures import canonical_pair_set


class DeadlineReached(Exception):
    """Raised when the configured time budget is exhausted during scoring."""


def sha256(path):
    """Return the hex-encoded SHA-256 digest of the file at ``path``."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def save_pickle(path, value):
    """Write ``value`` to ``path`` as a pickle, atomically via a temporary file."""
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as handle:
        pickle.dump(value, handle, protocol=pickle.HIGHEST_PROTOCOL)
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def load_pickle(path):
    """Load and return a pickled value from ``path``."""
    # Only self-authored local runtime checkpoints are accepted by the runner.
    with Path(path).open("rb") as handle:
        return pickle.load(handle)


def fold_quality(target, predicted):
    """Return whether ``predicted``'s pair set exactly matches ``target``, and their overlap ratio."""
    truth, actual = canonical_pair_set(target), canonical_pair_set(predicted)
    union = truth | actual
    return truth == actual, len(truth & actual) / len(union) if union else 1.0


def root_candidates(target, sequences, folds):
    """Build root ``Candidate`` objects from generated sequences and their fold results."""
    from src.search.trajectory_memory import Candidate

    result = []
    for index, (seq, fold) in enumerate(zip(sequences, folds, strict=True)):
        _, score = fold_quality(target, fold.predicted_structure)
        residual = tuple(
            sorted(canonical_pair_set(target) ^ canonical_pair_set(fold.predicted_structure))
        )
        identity = f"root_{index:03d}"
        result.append(
            Candidate(
                identity,
                seq,
                fold.predicted_structure,
                residual,
                len(residual),
                score,
                float(fold.min_constraint_margin),
                tuple(fold.constraint_margins),
                identity,
                "s0",
                "",
                "root",
                0,
                0,
                0,
            )
        )
    return result


def root_population(roots):
    """Return up to 32 unique-sequence root candidate IDs, ranked by priority."""
    # Same sequence deduplication and five-field scalar ranking as the base search.
    unique = {}
    for root in roots:
        if root.sequence not in unique or root.priority > unique[root.sequence].priority:
            unique[root.sequence] = root
    return [r.id for r in sorted(unique.values(), key=lambda r: r.priority, reverse=True)[:32]]


def read_events(path):
    """Return the JSON records at ``path`` as a list, or an empty list if it does not exist."""
    path = Path(path)
    if not path.exists():
        return []
    events = []
    with path.open() as handle:
        for line in handle:
            # A torn final record is not silently converted into a missing result.
            events.append(json.loads(line))
    return events


class VerifiedEvents:
    """Append-only log of verified scoring events for one target, replayable across resumes."""

    def __init__(self, path, target, clock):
        """Load existing events from ``path`` and open it for appending."""
        self.path, self.target, self.clock = Path(path), target, clock
        self.events = read_events(path)
        self.handle = self.path.open("a", buffering=1)

    def record(self, sequences, folds, *, elapsed=None, **counts):
        """Score ``sequences``/``folds`` and append one event keyed on the best-scoring result."""
        now = self.clock.elapsed() if elapsed is None else elapsed
        rows = [
            (seq, fold, *fold_quality(self.target, fold.predicted_structure))
            for seq, fold in zip(sequences, folds, strict=True)
        ]
        seq, fold, exact, best = max(rows, key=lambda row: row[3])
        event = dict(
            elapsed_seconds=now,
            best_jaccard=best,
            exact=exact,
            sequence=seq,
            predicted_structure=fold.predicted_structure,
            **counts,
        )
        if self.events and now < self.events[-1]["elapsed_seconds"]:
            raise RuntimeError("Verified event timestamp moved backwards across resume")
        self.handle.write(json.dumps(event, allow_nan=False) + "\n")
        self.handle.flush()
        os.fsync(self.handle.fileno())
        self.events.append(event)

    def close(self):
        """Close the underlying file handle."""
        self.handle.close()


class TimedScorer:
    """Wrap a folding-oracle scorer to stamp each completed physical microbatch.

    Checking before every microbatch bounds overrun to one already-started batch.
    Outcomes arriving after the deadline remain logged but receive no budget credit.
    """

    def __init__(self, native, clock, events, limit, batch_size=8):
        """Wrap ``native``, logging batches through ``events`` until ``limit`` seconds elapse."""
        self.native, self.clock, self.events = native, clock, events
        self.limit, self.batch_size = limit, batch_size
        self.logical_calls = 0
        self.generator_forwards = 0
        self.generated_samples = 96

    def __getattr__(self, name):
        return getattr(self.native, name)

    def score(self, sequences):
        """Score ``sequences`` in timed batches, raising ``DeadlineReached`` past the time limit."""
        folds, flags = [], []
        for start in range(0, len(sequences), self.batch_size):
            if self.clock.elapsed() >= self.limit:
                raise DeadlineReached()
            chunk = sequences[start : start + self.batch_size]
            scored, physical = self.native.score(chunk)
            self.logical_calls += len(chunk)
            self.events.record(
                chunk,
                scored,
                logical_calls=self.logical_calls,
                physical_calls=self.physical_calls,
                model_forwards=self.batch_forwards,
                generator_forwards=self.generator_forwards,
                generated_samples=self.generated_samples,
            )
            folds.extend(scored)
            flags.extend(physical)
        return folds, flags


def checkpoint_state(engine, scorer, *, sample_cursor, binding, graph_item=None):
    """Return a serializable snapshot of engine, scorer, and RNG state for resuming a run."""
    import random
    import numpy as np
    import torch

    state = (
        None
        if engine is None
        else {
            k: v
            for k, v in vars(engine).items()
            if k not in {"scorer", "journal", "output_dir", "started"}
        }
    )
    return dict(
        schema_version=1,
        binding=binding,
        engine=state,
        cache=scorer.native.cache,
        descriptor=scorer.native.descriptor,
        physical_calls=scorer.physical_calls,
        batch_forwards=scorer.batch_forwards,
        logical_calls=scorer.logical_calls,
        generator_forwards=scorer.generator_forwards,
        generated_samples=scorer.generated_samples,
        sample_cursor=sample_cursor,
        graph_item=graph_item,
        rng_state=dict(
            python=random.getstate(),
            numpy=np.random.get_state(),
            torch_cpu=torch.random.get_rng_state(),
            torch_cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else [],
        ),
        elapsed_seconds=scorer.clock.elapsed(),
    )


def restore_state(payload, scorer, directory, binding):
    """Restore scorer and RNG state from ``payload`` and rebuild the search engine, if any."""
    import random
    import numpy as np
    import torch
    from src.search.ablations import Pat4AblationEngine
    from src.search.trajectory_engine import Journal

    if payload["binding"] != binding:
        raise RuntimeError("Resume checkpoint/config/target/root binding changed")
    if scorer.clock.elapsed() < payload["elapsed_seconds"]:
        raise RuntimeError("Resume clock is older than saved search state")
    scorer.native.cache = payload["cache"]
    scorer.native.descriptor = payload["descriptor"]
    # Keep charges for verified work newer than the search checkpoint, even if replayed.
    latest = scorer.events.events[-1] if scorer.events.events else {}
    for key in ("physical_calls", "batch_forwards"):
        event_key = "model_forwards" if key == "batch_forwards" else key
        setattr(scorer.native, key, max(payload[key], latest.get(event_key, 0)))
    for key in ("logical_calls", "generator_forwards", "generated_samples"):
        setattr(scorer, key, max(payload[key], latest.get(key, 0)))
    rng = payload["rng_state"]
    random.setstate(rng["python"])
    np.random.set_state(rng["numpy"])
    torch.random.set_rng_state(rng["torch_cpu"])
    if rng["torch_cuda"]:
        if len(rng["torch_cuda"]) != torch.cuda.device_count():
            raise RuntimeError("Resume CUDA RNG device count changed")
        torch.cuda.set_rng_state_all(rng["torch_cuda"])
    if payload["engine"] is None:
        return None
    engine = Pat4AblationEngine.__new__(Pat4AblationEngine)
    engine.__dict__.update(payload["engine"])
    engine.scorer, engine.output_dir = scorer, Path(directory)
    # Separate trace segment files make replayed candidate IDs unambiguous.
    segment = len(scorer.clock.data["segments"])
    engine.journal = Journal(Path(directory) / f"trace_segment_{segment:03d}")
    import time

    engine.started = time.perf_counter() - scorer.clock.elapsed()
    return engine


def cell_metrics(events, horizon):
    """Compute solved status, time-to-solution, and AUC for one target's events up to ``horizon``."""
    eligible = [e for e in events if e["elapsed_seconds"] <= horizon]
    if not eligible:
        raise ValueError("Missing initial scored roots")
    first = min((e["elapsed_seconds"] for e in eligible if e["exact"]), default=math.inf)
    return dict(
        solved=int(math.isfinite(first)),
        first_exact_seconds=first if math.isfinite(first) else None,
        auc=max(0.0, 1 - first / horizon),
        restricted_tts_seconds=min(first, horizon),
        best_jaccard=max(e["best_jaccard"] for e in eligible),
    )


def aggregate_cells(cells, target_ids, horizons):
    """Aggregate per-target metrics across ``horizons``, validating ``cells`` against ``target_ids``."""
    if len(set(target_ids)) != len(target_ids) or not target_ids:
        raise ValueError("Registered target IDs must be nonempty and unique")
    if set(cells) - set(target_ids):
        raise ValueError("Unexpected target outside the registered panel")
    n = len(target_ids)
    result = []
    for horizon in horizons:
        known = []
        failures = pending = 0
        for target in target_ids:
            cell = cells.get(target)
            if cell is None:
                pending += 1
                continue
            events = cell["events"]
            values = cell_metrics(events, horizon)
            complete = cell["status"] == "complete" and (
                values["solved"]
                or cell.get("static", False)
                or cell.get("elapsed_seconds", 0) >= horizon
            )
            if not complete:
                failures += int(cell["status"] == "failed")
                pending += int(cell["status"] != "failed")
            known.append(values)
        valid = failures + pending == 0 and len(known) == n
        result.append(
            dict(
                horizon_seconds=horizon,
                target_count=n,
                solved=sum(v["solved"] for v in known),
                lower_bound=not valid,
                failed_targets=failures,
                unfinished_targets=pending,
                complete=valid,
                auc=sum(v["auc"] for v in known) / n if valid else None,
                restricted_tts_seconds=(
                    sum(v["restricted_tts_seconds"] for v in known) / n if valid else None
                ),
                mean_best_jaccard=sum(v["best_jaccard"] for v in known) / n if valid else None,
            )
        )
    return result
