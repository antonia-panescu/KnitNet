#!/usr/bin/env python3
"""Run PKProbDesign with a non-steering RibonanzaNet-SS (RNSS) observer."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.benchmarks.ribonanza.pkprobdesign_common import (  # noqa: E402
    released_benchmark_eligibility,
)
from src.benchmarks.ribonanza.arnaque import OutcomeLog  # noqa: E402
from src.utils.reproducibility import set_deterministic_mode  # noqa: E402
from src.utils.rna_utils import _get_ribonanza_model, predict_structures_batch  # noqa: E402

CHECKPOINTS = (0, 5, 10, 15, 30)
SOURCE_COMMIT = "27afdd054272dbda8a74c8aad156970a44c23cd8"
OBSERVER_BINARY_SHA256 = "ee1ab5a46dc418fbf016639dc2fcb611e18dc697f7c57f811fb3493a78632477"
OBSERVER_VENDOR_BINARY_SHA256 = "d602fb725866051c26ad6dc0ccf399500b1c840a8af8bfadac7ea1cf167bda78"
OBSERVER_FILE_SHA256 = {
    "src/SamplingDesignAPI.cpp": "d3e2607986f451acd6929e959f7f6babe7c8211cc5bd84ad63c47529f7d7a219",
    "vendor/SamplingDesign/src/main.cpp": "023be3ff15ba021ba1bff35def3c4a9336d6a0e67e3cb11856795ac8d4fa412f",
    "vendor/SamplingDesign/src/Sampling.cpp": "d646ac0111ae5f92695eea99b47c37e454b92ea9aa6f70b3f33f2f4d0cbc413c",
}
RELEASED_DEFAULTS = {
    "scaffold": "big",
    "generator": "optimization",
    "threads": 4,
    "samples_per_step": 15,
    "learning_rate": 0.01,
    "beamsize": 0,
    "reported_topk": 20,
    "final_distribution_samples": 30,
}


def arguments() -> argparse.Namespace:
    """Parse command-line arguments for one PKProbDesign benchmark cell."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--targets-csv", type=Path, required=True)
    parser.add_argument("--target-name", required=True)
    parser.add_argument("--panel", choices=("openknot57", "pseudobasepp339"), required=True)
    parser.add_argument("--seed", type=int, choices=(42, 731, 2718), required=True)
    parser.add_argument("--observer-repo", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--search-seconds", type=float, default=1800.0)
    parser.add_argument("--fold-batch-size", type=int, default=8)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--smoke", action="store_true")
    return parser.parse_args()


def sha256(path: Path) -> str:
    """Return the SHA-256 hex digest of a file's contents."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_text(path: Path, value: str) -> None:
    """Write ``value`` to ``path`` atomically via a temporary file plus rename."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", dir=path.parent, delete=False, encoding="utf-8"
    ) as handle:
        handle.write(value)
        handle.flush()
        os.fsync(handle.fileno())
        temporary = Path(handle.name)
    os.replace(temporary, path)


def target_row(args: argparse.Namespace) -> tuple[str, str]:
    """Return the (name, structure) row matching ``args.target_name`` in the targets CSV."""
    frame = pd.read_csv(args.targets_csv)
    selected = frame[frame["name"].astype(str) == args.target_name]
    if len(selected) != 1:
        raise RuntimeError("Target is missing or nonunique")
    return str(selected.iloc[0]["name"]), str(selected.iloc[0]["structure"])


def verify_observer(repo: Path) -> Path:
    """Verify the frozen PKProbDesign observer's commit and file hashes, returning its binary path.

    Raises:
        RuntimeError: If the checked-out commit or any binary/source hash does not match
            the frozen values recorded for the released observer.
    """
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
    if commit != SOURCE_COMMIT:
        raise RuntimeError("Frozen PKProbDesign source commit mismatch")
    binary = repo / "bin" / "samplingpkdesign"
    if sha256(binary) != OBSERVER_BINARY_SHA256:
        raise RuntimeError("Frozen PKProbDesign observer binary hash mismatch")
    if sha256(repo / "vendor" / "SamplingDesign" / "bin" / "main") != OBSERVER_VENDOR_BINARY_SHA256:
        raise RuntimeError("Frozen SamplingDesign observer binary hash mismatch")
    observed = {relative: sha256(repo / relative) for relative in OBSERVER_FILE_SHA256}
    if observed != OBSERVER_FILE_SHA256:
        raise RuntimeError("Frozen PKProbDesign observer source hash mismatch")
    return binary


def parse_event_line(line: str, target_length: int) -> tuple[str, object]:
    """Parse one line of the observer's candidate event stream into a (kind, payload) pair."""
    stripped = line.rstrip("\n")
    if stripped == "READY":
        return "ready", None
    fields = stripped.split("\t")
    if len(fields) == 4 and fields[0] == "CANDIDATE":
        step = int(fields[1])
        sequence = fields[2]
        if len(sequence) != target_length or set(sequence) - set("ACGU"):
            raise RuntimeError("Malformed PKProbDesign candidate event")
        return "candidate", (step, sequence, float(fields[3]))
    if len(fields) == 2 and fields[0] == "END":
        return "end", int(fields[1])
    raise RuntimeError(f"Malformed PKProbDesign observer event: {stripped!r}")


def empty_snapshot() -> dict[str, object]:
    """Return a zeroed checkpoint snapshot for use before any candidate has been observed."""
    return {
        "rnss_exact": 0,
        "best_pair_jaccard": 0.0,
        "representative_paired_position_mcc": 0.0,
        "representative_sequence": "",
        "representative_predicted_structure": "",
        "last_completion_seconds": 0.0,
        "logical_rnss_calls": 0,
        "physical_rnss_calls": 0,
        "model_forwards": 0,
    }


def signal_group(process: subprocess.Popen[bytes], action: int) -> None:
    """Send signal ``action`` to the process's group, ignoring an already-exited process."""
    try:
        os.killpg(process.pid, action)
    except ProcessLookupError:
        pass


def terminate_group(process: subprocess.Popen[bytes]) -> None:
    """Terminate the process's group, escalating from SIGTERM to SIGKILL if needed."""
    if process.poll() is not None:
        return
    signal_group(process, signal.SIGTERM)
    try:
        process.wait(timeout=1.0)
    except subprocess.TimeoutExpired:
        signal_group(process, signal.SIGKILL)
        process.wait(timeout=5.0)


def main() -> None:
    """Run one PKProbDesign benchmark cell.

    Launches the frozen observer, scores its native candidates against RNSS, and writes
    checkpoint and summary files to the output directory.
    """
    args = arguments()
    if not args.smoke and not math.isclose(args.search_seconds, 1800.0):
        raise RuntimeError("Production PKProbDesign must use the frozen 30-minute horizon")
    if not args.smoke and args.device != "cuda":
        raise RuntimeError(
            "Production PKProbDesign observer must use the frozen CUDA RNSS endpoint"
        )
    if args.smoke and not 0 < args.search_seconds <= 60:
        raise RuntimeError("Smoke horizon must be at most 60 seconds")
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise RuntimeError("Refusing an existing nonempty PKProbDesign cell")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    name, target = target_row(args)
    eligible, reason = released_benchmark_eligibility(target)
    if not eligible:
        atomic_text(
            args.output_dir / "UNSUPPORTED.json",
            json.dumps(
                {
                    "entry_date": "2026-09-10",
                    "method": "PKProbDesign",
                    "panel": args.panel,
                    "seed": args.seed,
                    "arm": "native",
                    "target_name": name,
                    "reason": reason,
                },
                indent=2,
                sort_keys=True,
            )
            + "\n",
        )
        return
    observer_repo = args.observer_repo.resolve()
    binary = verify_observer(observer_repo)
    set_deterministic_mode(args.seed, warn_only=False)
    # This solver has no scored initial sequence. Load RibonanzaNet-SS explicitly so the
    # benchmark timer does not charge model startup to its first native proposal batch.
    _get_ribonanza_model(device=args.device)

    event_path = args.output_dir / "native_candidate_events.tsv"
    raw_path = args.output_dir / "solver_transcript.log"
    outcomes = OutcomeLog(target, args.output_dir / "candidate_journal.jsonl", args.fold_batch_size)
    command = [
        str(binary),
        "--dot-bracket",
        target,
        "--scaffold",
        "big",
        "--generator",
        "optimization",
        "--threads",
        "4",
        "--samples",
        "15",
        "--iterations",
        "2000000000",
        "--sample-from-dist",
        "30",
        "--topk",
        "20",
        "--seed",
        str(args.seed),
        "--verbose",
        "--output-format",
        "tsv",
    ]
    configuration = {
        "entry_date": "2026-09-10",
        "method": "PKProbDesign",
        "source_commit": SOURCE_COMMIT,
        "observer_binary_sha256": OBSERVER_BINARY_SHA256,
        "observer_vendor_binary_sha256": OBSERVER_VENDOR_BINARY_SHA256,
        "observer_file_sha256": OBSERVER_FILE_SHA256,
        "targets_csv": str(args.targets_csv.resolve()),
        "targets_sha256": sha256(args.targets_csv),
        "target_name": name,
        "panel": args.panel,
        "seed": args.seed,
        "arm": "native",
        "search_seconds": args.search_seconds,
        "released_defaults": RELEASED_DEFAULTS,
        "source_target_eligibility": "released strict-density-2 decomposition plus documented benchmark turn >= 3",
        "rnss_observer": "non-steering; released factorized-support objective, distribution updates, sampling, initialization, and RNG remain unchanged",
        "observer_instrumentation": "child emits already-objective-scored native samples to a durable event journal and SIGSTOPs while RNSS observes the batch",
        "wallclock_adaptation": "released iteration ceiling replaced by the preregistered timer beginning after native distribution initialization; first RNSS exact also stops the process",
        "learned_initialization": "n/a: the released top-level sequence input is an output candidate after optimization, not a distribution initializer",
        "command_without_target": command[:2] + command[3:],
    }
    atomic_text(
        args.output_dir / "configuration.json",
        json.dumps(configuration, indent=2, sort_keys=True) + "\n",
    )

    environment = os.environ.copy()
    environment["H130_PKPROB_EVENT_LOG"] = str(event_path)
    started: float | None = None
    solver_candidates = 0
    stop_reason = "native_termination"
    pending: list[tuple[int, str, float]] = []
    event_offset = 0
    process: subprocess.Popen[bytes] | None = None
    with raw_path.open("wb") as raw:
        process = subprocess.Popen(
            command,
            cwd=observer_repo,
            env=environment,
            stdout=raw,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            done = False
            while not done:
                elapsed = 0.0 if started is None else time.perf_counter() - started
                if started is not None and elapsed >= args.search_seconds:
                    stop_reason = "wallclock"
                    break
                if event_path.exists():
                    with event_path.open("r", encoding="utf-8") as events:
                        events.seek(event_offset)
                        lines = events.readlines()
                        event_offset = events.tell()
                    for line in lines:
                        kind, payload = parse_event_line(line, len(target))
                        if kind == "ready":
                            if started is not None:
                                raise RuntimeError("Duplicate PKProbDesign READY event")
                            started = time.perf_counter()
                            time.sleep(0.03)
                            signal_group(process, signal.SIGCONT)
                        elif kind == "candidate":
                            if started is None:
                                raise RuntimeError("Candidate before PKProbDesign READY event")
                            pending.append(payload)  # type: ignore[arg-type]
                        else:
                            step = int(payload)
                            if not pending or any(item[0] != step for item in pending):
                                raise RuntimeError("Malformed PKProbDesign candidate batch")
                            before_fold = time.perf_counter() - started  # type: ignore[operator]
                            if before_fold >= args.search_seconds:
                                stop_reason = "wallclock"
                                done = True
                                break
                            sequences = [item[1] for item in pending]
                            structures = predict_structures_batch(
                                sequences,
                                device=args.device,
                                fold_batch_size=args.fold_batch_size,
                            )
                            completion = time.perf_counter() - started  # type: ignore[operator]
                            if completion > args.search_seconds:
                                stop_reason = "wallclock"
                                done = True
                                break
                            solver_candidates += len(sequences)
                            exact = outcomes.record(
                                sequences, structures, completion, "search", step
                            )
                            pending = []
                            if exact:
                                stop_reason = "rnss_exact"
                                done = True
                                break
                            time.sleep(0.03)
                            signal_group(process, signal.SIGCONT)
                return_code = process.poll()
                if return_code is not None:
                    if started is None:
                        raise RuntimeError(
                            f"PKProbDesign exited before READY with status {return_code}"
                        )
                    if pending:
                        raise RuntimeError("PKProbDesign exited with an incomplete event batch")
                    stop_reason = "native_termination"
                    break
                time.sleep(0.02)
        finally:
            terminate_group(process)
    if started is None:
        raise RuntimeError("PKProbDesign never initialized its native distribution")

    elapsed_seconds = time.perf_counter() - started
    checkpoint_rows = []
    for minutes in CHECKPOINTS:
        boundary = min(minutes * 60.0, args.search_seconds)
        eligible_rows = [
            row for row in outcomes.rows if float(row["completion_seconds"]) <= boundary + 1e-9
        ]
        snapshot = outcomes.snapshot(boundary) if eligible_rows else empty_snapshot()
        snapshot["checkpoint_minutes"] = minutes
        checkpoint_rows.append(snapshot)
    atomic_text(
        args.output_dir / "observations.csv",
        pd.DataFrame(outcomes.rows).to_csv(index=False, lineterminator="\n"),
    )
    atomic_text(
        args.output_dir / "checkpoints.csv",
        pd.DataFrame(checkpoint_rows).to_csv(index=False, lineterminator="\n"),
    )
    exact_times = [
        float(row["completion_seconds"]) for row in outcomes.rows if int(row["rnss_exact"])
    ]
    final = checkpoint_rows[-1]
    summary = {
        "entry_date": "2026-09-10",
        "status": "complete",
        "method": "PKProbDesign",
        "panel": args.panel,
        "seed": args.seed,
        "arm": "native",
        "target_name": name,
        "search_horizon_seconds": args.search_seconds,
        "stop_reason": stop_reason,
        "elapsed_seconds": elapsed_seconds,
        "solver_candidates": solver_candidates,
        "rnss_exact": final["rnss_exact"],
        "best_pair_jaccard": final["best_pair_jaccard"],
        "representative_paired_position_mcc": final["representative_paired_position_mcc"],
        "logical_rnss_calls": final["logical_rnss_calls"],
        "physical_rnss_calls": final["physical_rnss_calls"],
        "model_forwards": final["model_forwards"],
        "first_exact_seconds": min(exact_times) if exact_times else None,
        "qualification_only": bool(args.smoke),
    }
    atomic_text(
        args.output_dir / "summary.json",
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
    )


if __name__ == "__main__":
    main()
