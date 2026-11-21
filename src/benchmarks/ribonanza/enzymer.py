#!/usr/bin/env python3
"""Run released Enzymer search with a non-steering RibonanzaNet-SS (RNSS) observer."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import random
import signal
import subprocess
import sys
import tempfile
import time

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.benchmarks.ribonanza.arnaque import OutcomeLog  # noqa: E402
from src.utils.reproducibility import set_deterministic_mode  # noqa: E402
from src.utils.rna_utils import predict_structures_batch  # noqa: E402

CHECKPOINTS = (0, 5, 10, 15, 30)
SOURCE_COMMIT = "30aaa06686d1bdaee5dc4fe7f69488a8dabaf9bf"
SOURCE_SHA256 = "164a2cc0cab722f076f8f230f0a0e41cfe21485fe72f76da22677cb4ebbfa468"
PORT_SHA256 = "3f3a4f8c665dea73c7af07df721f475fb950b181b8d73999174faccf5cc7ccfa"
NUPACK_PROFILES = {
    "h130_3_0": {
        "version": "3.0 bundled release rebuilt for Linux",
        "build": "CC=gcc -D_GNU_SOURCE; CXX=g++ -D_GNU_SOURCE; serial build",
        "binary_sha256": {
            "energy": "0f19cf2bb0cf41f99c6be9b195d8a1142baa513f22132e0978b5684bce26591c",
            "pairs": "f09c210ed5c8d7e2bcd9026860695e1a4f78b17c7fcfa7d2a12c49a32fdf6a7c",
            "prob": "5e42240ca100b702d99f11578194bb505209da7de9b2a08c755c15d34ba9ed73",
        },
    },
    "release_3_2_2": {
        "version": "3.2.2 documented frozen-release environment",
        "build": "staged CMake build; dynamically linked glibc/libm",
        "binary_sha256": {
            "energy": "95c80d2dfe65568e9192bc0c815c29fc5100f51414089a359232db11ee51b68d",
            "pairs": "a8da6f4d42c340a6c286514caed84783fd0b8f6a2a106989b42ab1cd7bcf8068",
            "prob": "6469bc33a8d2c5c3b96875c602554db95a3c9a3d5ae4a7ae674aa76aeddfd386",
        },
    },
}


class ExactSolved(Exception):
    """Stop Enzymer after the first RNSS-exact search candidate."""


class TimeExpired(Exception):
    """Stop Enzymer at the registered wall-clock boundary."""


def arguments() -> argparse.Namespace:
    """Parse and return command-line arguments for the Enzymer benchmark run."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--targets-csv", type=Path, required=True)
    parser.add_argument("--target-name", required=True)
    parser.add_argument("--panel", choices=("openknot57", "pseudobasepp339"), required=True)
    parser.add_argument("--seed", type=int, choices=(42, 731, 2718), required=True)
    parser.add_argument("--arm", choices=("native", "knitnet_roots"), required=True)
    parser.add_argument("--knitnet-scored-csv", type=Path)
    parser.add_argument("--source-repo", type=Path, required=True)
    parser.add_argument("--ported-module", type=Path, required=True)
    parser.add_argument("--nupack-home", type=Path, required=True)
    parser.add_argument(
        "--nupack-profile",
        choices=tuple(NUPACK_PROFILES),
        default="h130_3_0",
    )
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
    """Write text to ``path`` atomically via a temporary file and rename."""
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
    """Return the name and structure of the single target row matching ``args.target_name``."""
    frame = pd.read_csv(args.targets_csv)
    selected = frame[frame["name"].astype(str) == args.target_name]
    if len(selected) != 1:
        raise RuntimeError("Target is missing or nonunique")
    return str(selected.iloc[0]["name"]), str(selected.iloc[0]["structure"])


def ranked_root(args: argparse.Namespace) -> tuple[str, str]:
    """Return the best-ranked frozen KnitNet root sequence and its predicted structure."""
    if args.knitnet_scored_csv is None:
        raise RuntimeError("Learned-root arm requires the frozen KnitNet scored pool")
    frame = pd.read_csv(args.knitnet_scored_csv)
    group = frame[frame.target_id.astype(str) == args.target_name]
    if len(group) != 96:
        raise RuntimeError("Learned-root arm requires exactly 96 KnitNet roots")
    row = group.sort_values(
        ["pair_jaccard", "paired_position_mcc", "sample_idx"],
        ascending=[False, False, True],
        kind="stable",
    ).iloc[0]
    return str(row.generated_sequence), str(row.predicted_structure)


def load_port(path: Path):
    """Load the frozen Enzymer Python 3 port after verifying its checksum."""
    if sha256(path) != PORT_SHA256:
        raise RuntimeError("Frozen Enzymer Python-3 port hash mismatch")
    spec = importlib.util.spec_from_file_location("enzymer_h130_frozen", path)
    if spec is None or spec.loader is None:
        raise RuntimeError("Could not load frozen Enzymer port")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def verify_source_and_nupack(
    source: Path,
    nupack: Path,
    profile: str = "h130_3_0",
) -> dict[str, str]:
    """Verify the frozen Enzymer source and NUPACK binaries against pinned checksums."""
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=source, text=True).strip()
    if commit != SOURCE_COMMIT or sha256(source / "simulation.py") != SOURCE_SHA256:
        raise RuntimeError("Frozen Enzymer source mismatch")
    expected = NUPACK_PROFILES[profile]["binary_sha256"]
    observed = {name: sha256(nupack / "bin" / name) for name in expected}
    if observed != expected:
        raise RuntimeError("Frozen Linux NUPACK binary mismatch")
    return observed


def nupack_recognizes(target: str, nupack: Path) -> tuple[bool, str]:
    """Apply the same NUPACK pseudoknot classifier used by Enzymer."""
    with tempfile.TemporaryDirectory(prefix="h130_enzymer_classify_") as temporary:
        prefix = Path(temporary) / "case"
        prefix.with_suffix(".in").write_text(
            "A" * len(target) + "\n" + target + "\n", encoding="utf-8"
        )
        environment = os.environ.copy()
        environment["NUPACKHOME"] = str(nupack)
        result = subprocess.run(
            [
                str(nupack / "bin" / "prob"),
                "-pseudo",
                "-dangles",
                "all",
                "-material",
                "rna1999",
                "-T",
                "37",
                str(prefix),
            ],
            text=True,
            capture_output=True,
            env=environment,
            check=False,
        )
    transcript = result.stdout + "\n" + result.stderr
    recognized = result.returncode == 0 and "Unclassified" not in transcript
    reason = (
        "recognized"
        if recognized
        else (
            f"NUPACK pseudoknot classifier rc={result.returncode}: "
            + " ".join(transcript.split())[-800:]
        )
    )
    return recognized, reason


class SearchController:
    """Score Enzymer's proposals with RNSS for observation and enforce the time limit."""

    def __init__(
        self,
        target: str,
        initial_sequence: str,
        initial_objective: dict[str, object],
        outcomes: OutcomeLog,
        args: argparse.Namespace,
    ) -> None:
        """Initialize the controller for ``target`` with the initial sequence and objective."""
        self.target = target
        self.initial_sequence = initial_sequence
        self.initial_objective = initial_objective
        self.outcomes = outcomes
        self.args = args
        self.started: float | None = None
        self.first_objective_pending = True
        self.candidates = 0

    def start(self) -> None:
        """Record the search start time and arm the wall-clock timer on the first call."""
        if self.started is None:
            self.started = time.perf_counter()
            signal.setitimer(signal.ITIMER_REAL, self.args.search_seconds)

    def elapsed(self) -> float:
        """Return seconds elapsed since the search started, or 0.0 if not yet started."""
        return 0.0 if self.started is None else time.perf_counter() - self.started

    def evaluate(self, original, call_args: tuple[object, ...]):
        """Return Enzymer's native NUPACK objective after also scoring the sequence with RNSS.

        Raises on an exact match against the target or on wall-clock timeout.
        """
        sequence = str(call_args[2])
        if self.first_objective_pending:
            if sequence != self.initial_sequence:
                raise RuntimeError("Enzymer initial objective cache sequence mismatch")
            self.first_objective_pending = False
            self.start()
            return self.initial_objective
        if self.elapsed() >= self.args.search_seconds:
            raise TimeExpired
        result = original(*call_args)
        if self.elapsed() >= self.args.search_seconds:
            raise TimeExpired
        predicted = predict_structures_batch(
            [sequence],
            device=self.args.device,
            fold_batch_size=self.args.fold_batch_size,
        )[0]
        completion = self.elapsed()
        if completion > self.args.search_seconds:
            raise TimeExpired
        self.candidates += 1
        exact = self.outcomes.record([sequence], [predicted], completion, "search", self.candidates)
        if exact:
            raise ExactSolved
        return result


def alarm_handler(unused_signum, unused_frame) -> None:
    """Raise ``TimeExpired`` when the search's wall-clock alarm fires."""
    raise TimeExpired


def main() -> None:
    """Run one Enzymer benchmark cell and write its configuration, checkpoints, and summary."""
    args = arguments()
    if not args.smoke and not math.isclose(args.search_seconds, 1800.0):
        raise RuntimeError("Production Enzymer must use the frozen 30-minute horizon")
    if not args.smoke and args.device != "cuda":
        raise RuntimeError("Production Enzymer observer must use the frozen CUDA RNSS endpoint")
    if args.smoke and not 0 < args.search_seconds <= 60:
        raise RuntimeError("Smoke horizon must be at most 60 seconds")
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise RuntimeError("Refusing an existing nonempty Enzymer cell")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    name, target = target_row(args)
    source = args.source_repo.resolve()
    nupack = args.nupack_home.resolve()
    binaries = verify_source_and_nupack(source, nupack, args.nupack_profile)
    recognized, reason = nupack_recognizes(target, nupack)
    if not recognized:
        atomic_text(
            args.output_dir / "UNSUPPORTED.json",
            json.dumps(
                {
                    "entry_date": (
                        "2026-09-21" if args.nupack_profile == "release_3_2_2" else "2026-09-10"
                    ),
                    "method": (
                        "Enzymer-NUPACK-3.2.2"
                        if args.nupack_profile == "release_3_2_2"
                        else "Enzymer"
                    ),
                    "panel": args.panel,
                    "seed": args.seed,
                    "arm": args.arm,
                    "target_name": name,
                    "reason": reason,
                },
                indent=2,
                sort_keys=True,
            )
            + "\n",
        )
        return
    simulation = load_port(args.ported_module.resolve())
    set_deterministic_mode(args.seed, warn_only=False)
    random.seed(args.seed)
    np.random.seed(args.seed)
    simulation.random.seed(args.seed)
    simulation.np.random.seed(args.seed)
    simulation.NUPACK = str(nupack)
    simulation.DANGLES = "all"
    simulation.structure = target
    simulation.MATERIAL = "rna1999"
    simulation.template = "o" * len(target)
    simulation.TEMPERATURE = " -T 37"
    simulation.MAX_ITERATIONS = 2_000_000_000
    simulation.target_normalized_ensemble_defect = -1.0
    os.environ["NUPACKHOME"] = str(nupack)

    original_init = simulation.init_seed_with_motifs
    original_single = simulation.evaluate_sequence_ensemble_defect_single_objective
    original_multi = simulation.evaluate_sequence
    with tempfile.TemporaryDirectory(prefix="h130_enzymer_cell_") as cell_cwd:
        cell_path = Path(cell_cwd)
        (cell_path / "temp").mkdir()
        native_sequence, constrain = original_init(
            target, simulation.template, simulation.SEED_GC, "-pseudo"
        )
        expected_root_structure = None
        if args.arm == "native":
            initial_sequence = native_sequence
            released_seed_parameter = ""
        else:
            initial_sequence, expected_root_structure = ranked_root(args)
            released_seed_parameter = initial_sequence
        previous_cwd = Path.cwd()
        try:
            os.chdir(cell_path)
            initial_objective = original_single("ENZ00001.ss", target, initial_sequence, constrain)
            initial_prediction = predict_structures_batch(
                [initial_sequence],
                device=args.device,
                fold_batch_size=args.fold_batch_size,
            )[0]
            if (
                expected_root_structure is not None
                and initial_prediction != expected_root_structure
            ):
                raise RuntimeError("Frozen KnitNet root does not reproduce under RNSS")
            outcomes = OutcomeLog(
                target,
                args.output_dir / "candidate_journal.jsonl",
                args.fold_batch_size,
            )
            initial_exact = outcomes.record(
                [initial_sequence], [initial_prediction], 0.0, "initialization", 0
            )
            initial_logical = outcomes.logical_calls
            initial_physical = outcomes.physical_calls
            initial_forwards = outcomes.model_forwards
            controller = SearchController(
                target, initial_sequence, initial_objective, outcomes, args
            )
            simulation.init_seed_with_motifs = (
                lambda unused_target, unused_motifs, unused_gc, unused_option: (
                    native_sequence,
                    constrain,
                )
            )
            simulation.evaluate_sequence_ensemble_defect_single_objective = (
                lambda *call_args: controller.evaluate(original_single, call_args)
            )
            simulation.evaluate_sequence = lambda *call_args: controller.evaluate(
                original_multi, call_args
            )
            old_handler = signal.signal(signal.SIGALRM, alarm_handler)
            stop_reason = "initial_rnss_exact" if initial_exact else "native_termination"
            if not initial_exact:
                try:
                    simulation.ensemble_defect_optimization_with_dynamic_mutation(
                        "ENZ00001.ss",
                        target,
                        simulation.template,
                        simulation.SEED_GC,
                        released_seed_parameter,
                        -1.0,
                    )
                except ExactSolved:
                    stop_reason = "rnss_exact"
                except TimeExpired:
                    stop_reason = "wallclock"
                finally:
                    signal.setitimer(signal.ITIMER_REAL, 0)
                    signal.signal(signal.SIGALRM, old_handler)
        finally:
            os.chdir(previous_cwd)

    configuration = {
        "entry_date": "2026-09-21" if args.nupack_profile == "release_3_2_2" else "2026-09-10",
        "method": "Enzymer-NUPACK-3.2.2" if args.nupack_profile == "release_3_2_2" else "Enzymer",
        "source_commit": SOURCE_COMMIT,
        "source_sha256": SOURCE_SHA256,
        "python3_port_sha256": PORT_SHA256,
        "python3_port_repairs": [
            "lib2to3 syntax conversion",
            "tab expansion",
            "synchronous close of discarded os.popen handles to preserve Python-2 wait semantics",
            "explicit None guard for the optional partner-index bound check",
        ],
        "nupack_profile": args.nupack_profile,
        "nupack_version": NUPACK_PROFILES[args.nupack_profile]["version"],
        "nupack_build_flags": NUPACK_PROFILES[args.nupack_profile]["build"],
        "nupack_binary_sha256": binaries,
        "targets_csv": str(args.targets_csv.resolve()),
        "targets_sha256": sha256(args.targets_csv),
        "target_name": name,
        "panel": args.panel,
        "seed": args.seed,
        "arm": args.arm,
        "search_seconds": args.search_seconds,
        "released_defaults": {
            "target_gc": 0.5,
            "dangles": "all",
            "energy_model": "rna1999",
            "temperature_celsius": 37,
            "design_template": "o" * len(target),
            "mutation_strategy": "dynamic defect-weighted mutation",
        },
        "rnss_observer": "non-steering; NUPACK ensemble defect and pair probabilities remain Enzymer's search objective",
        "wallclock_adaptation": "released iteration and ensemble-defect stopping thresholds replaced by the preregistered 1800-second or first-RNSS-exact boundary",
        "initialization_timing": "native seed construction, initial NUPACK objective, and initial RNSS scoring excluded before the first search proposal",
        "learned_swap": "released documented explicit seed parameter receives best-ranked KnitNet root",
        "source_target_eligibility": (
            f"{NUPACK_PROFILES[args.nupack_profile]['version']} prob -pseudo classifier"
        ),
        "isolated_working_directory": True,
    }
    if args.arm == "knitnet_roots":
        configuration["knitnet_scored_csv"] = str(args.knitnet_scored_csv.resolve())
        configuration["knitnet_scored_csv_sha256"] = sha256(args.knitnet_scored_csv)
    atomic_text(
        args.output_dir / "configuration.json",
        json.dumps(configuration, indent=2, sort_keys=True) + "\n",
    )
    checkpoint_rows = []
    for minutes in CHECKPOINTS:
        snapshot = outcomes.snapshot(min(minutes * 60.0, args.search_seconds))
        snapshot["checkpoint_minutes"] = minutes
        snapshot["logical_rnss_calls"] -= initial_logical
        snapshot["physical_rnss_calls"] -= initial_physical
        snapshot["model_forwards"] -= initial_forwards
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
        float(row["completion_seconds"])
        for row in outcomes.rows
        if int(row["rnss_exact"]) and float(row["completion_seconds"]) <= args.search_seconds
    ]
    final = checkpoint_rows[-1]
    summary = {
        "entry_date": "2026-09-21" if args.nupack_profile == "release_3_2_2" else "2026-09-10",
        "status": "complete",
        "method": "Enzymer-NUPACK-3.2.2" if args.nupack_profile == "release_3_2_2" else "Enzymer",
        "panel": args.panel,
        "seed": args.seed,
        "arm": args.arm,
        "target_name": name,
        "search_horizon_seconds": args.search_seconds,
        "stop_reason": stop_reason,
        "elapsed_seconds": controller.elapsed(),
        "solver_candidates": controller.candidates,
        "rnss_exact": final["rnss_exact"],
        "best_pair_jaccard": final["best_pair_jaccard"],
        "representative_paired_position_mcc": final["representative_paired_position_mcc"],
        "logical_rnss_calls": final["logical_rnss_calls"],
        "physical_rnss_calls": final["physical_rnss_calls"],
        "model_forwards": final["model_forwards"],
        "initial_rnss_calls_excluded": initial_logical,
        "first_exact_seconds": min(exact_times) if exact_times else None,
        "qualification_only": bool(args.smoke),
    }
    atomic_text(
        args.output_dir / "summary.json",
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
    )


if __name__ == "__main__":
    main()
