#!/usr/bin/env python3
"""Run released antaRNA operators against RibonanzaNet-SS (RNSS) under a fixed time budget."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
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

from src.benchmarks.ribonanza.arnaque import OutcomeLog  # noqa: E402
from src.utils.reproducibility import set_deterministic_mode  # noqa: E402
from src.utils.rna_utils import _get_ribonanza_model, predict_structures_batch  # noqa: E402

CHECKPOINTS = (0, 5, 10, 15, 30)
SOURCE_COMMIT = "13e3d7eca926a2fda601a0c3d45e71c1ccc81018"
SOURCE_SHA256 = "1bd5681aeaba56007c3a55675b5fc01710e187eccd2bf8e8639cc5cbd6daa036"
PORT_SHA256 = "3ac28d0d2bba2f00d6dd29b4752931211abf10ce3710b569c64ac73ffed9ba80"
PK_OPTIMIZED_PRESET = {
    "alpha": 1.0,
    "beta": 0.1,
    "evaporation_rate": 0.2,
    "structure_weight": 0.1,
    "gc_weight": 1.0,
    "sequence_weight": 50,
    "convergence_count": 100,
}


class ExactSolved(Exception):
    """Stop the released search immediately after an RNSS-exact candidate."""


class TimeExpired(Exception):
    """Stop without admitting a candidate completed after the time boundary."""


def alarm_handler(unused_signum, unused_frame) -> None:
    """Raise ``TimeExpired`` when the search's wall-clock alarm fires."""
    raise TimeExpired


def arguments() -> argparse.Namespace:
    """Parse and return command-line arguments for the antaRNA benchmark run."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--targets-csv", type=Path, required=True)
    parser.add_argument("--target-name", required=True)
    parser.add_argument("--panel", choices=("openknot57", "pseudobasepp339"), required=True)
    parser.add_argument("--seed", type=int, choices=(42, 731, 2718), required=True)
    parser.add_argument("--source-repo", type=Path, required=True)
    parser.add_argument("--ported-module", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--search-seconds", type=float, default=1800.0)
    parser.add_argument("--fold-batch-size", type=int, default=8)
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--pk-optimized-preset",
        action="store_true",
        help="Enable the released -pkPar pseudoknot-optimized parameter preset.",
    )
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


def load_port(path: Path):
    """Load the frozen antaRNA Python 3 port after verifying its checksum."""
    if sha256(path) != PORT_SHA256:
        raise RuntimeError("Frozen antaRNA Python-3 port hash mismatch")
    spec = importlib.util.spec_from_file_location("antarna_h130_frozen", path)
    if spec is None or spec.loader is None:
        raise RuntimeError("Could not load frozen antaRNA port")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def observed_pk_preset(params) -> dict[str, object]:
    """Return the ant-colony pseudoknot-preset parameters read from ``params``."""
    return {
        "alpha": params.alpha,
        "beta": params.beta,
        "evaporation_rate": params.ER,
        "structure_weight": params.Cstrweight,
        "gc_weight": params.Cgcweight,
        "sequence_weight": params.Cseqweight,
        "convergence_count": params.ConvergenceCount,
    }


class RnssController:
    """Fold antaRNA candidates with RNSS and enforce the search wall-clock limit."""

    def __init__(self, target: str, args: argparse.Namespace) -> None:
        """Initialize timing state and the outcome log for ``target``."""
        self.target = target
        self.args = args
        self.started: float | None = None
        self.outcomes = OutcomeLog(
            target,
            args.output_dir / "candidate_journal.jsonl",
            args.fold_batch_size,
        )
        self.candidates = 0

    def start(self) -> None:
        """Record the search start time on the first call."""
        if self.started is None:
            self.started = time.perf_counter()

    def elapsed(self) -> float:
        """Return seconds elapsed since the search started, or 0.0 if not yet started."""
        if self.started is None:
            return 0.0
        return time.perf_counter() - self.started

    def fold(self, sequence: str) -> str:
        """Fold a candidate with RNSS, log the outcome, and raise on exact match or timeout."""
        if self.started is None:
            raise RuntimeError("antaRNA proposed a candidate before timer initialization")
        if self.elapsed() >= self.args.search_seconds:
            raise TimeExpired
        structure = predict_structures_batch(
            [sequence],
            device=self.args.device,
            fold_batch_size=self.args.fold_batch_size,
        )[0]
        completion = self.elapsed()
        if completion > self.args.search_seconds:
            raise TimeExpired
        self.candidates += 1
        exact = self.outcomes.record([sequence], [structure], completion, "search", self.candidates)
        if exact:
            raise ExactSolved
        return structure


def empty_snapshot() -> dict[str, object]:
    """Return a zero-valued checkpoint snapshot for a boundary with no recorded candidates."""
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


def main() -> None:
    """Run one antaRNA benchmark cell and write its configuration, checkpoints, and summary."""
    args = arguments()
    if not args.smoke and not math.isclose(args.search_seconds, 1800.0):
        raise RuntimeError("Production antaRNA must use the frozen 30-minute horizon")
    if not args.smoke and args.device != "cuda":
        raise RuntimeError("Production antaRNA must use the frozen CUDA RNSS callback")
    if args.smoke and not 0 < args.search_seconds <= 60:
        raise RuntimeError("Smoke horizon must be at most 60 seconds")
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise RuntimeError("Refusing an existing nonempty antaRNA cell")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    name, target = target_row(args)
    source_repo = args.source_repo.resolve()
    source_file = source_repo / "antarna" / "antarna.py"
    if (
        subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=source_repo, text=True).strip()
        != SOURCE_COMMIT
    ):
        raise RuntimeError("Frozen antaRNA source commit mismatch")
    if sha256(source_file) != SOURCE_SHA256:
        raise RuntimeError("Frozen antaRNA source file mismatch")
    antarna = load_port(args.ported_module.resolve())
    set_deterministic_mode(args.seed, warn_only=False)
    # The benchmark timer excludes process and model loading. antaRNA has no scored
    # initial sequence, so load RibonanzaNet-SS explicitly before its search starts.
    _get_ribonanza_model(device=args.device)
    controller = RnssController(target, args)

    # Presence checks and the unused RNAfold listener are bypassed because the
    # released IPKnot predictor callback is replaced by the pinned RNSS oracle.
    antarna.Variables.checkForViennaTools = lambda self: None
    antarna.Variables.checkForIPKnot = lambda self: None
    antarna.init_RNAfold = lambda *unused_args, **unused_kwargs: None
    antarna.getIPKnotStructure = controller.fold
    released_modify = antarna.applyTerrainModification

    def initialize_or_modify(params):
        first_initialization = controller.started is None
        result = released_modify(params)
        controller.start()
        if first_initialization:
            signal.setitimer(signal.ITIMER_REAL, args.search_seconds)
        return result

    antarna.applyTerrainModification = initialize_or_modify
    antarna.getUsedTime = lambda unused_start: controller.elapsed()

    hill = antarna.AntHill()
    hill.params.Cstr = target
    hill.params.Cseq = None
    hill.params.tGC = [0.5]
    hill.params.pseudoknots = True
    hill.params.pkprogram = "IPKnot"
    hill.params.pkparameter = args.pk_optimized_preset
    hill.params.seed = str(args.seed)
    hill.params.time = args.search_seconds
    hill.params.py = True
    hill.params.verbose = False
    hill.params.output_verbose = False
    hill.params.check()
    if hill.params.error != "0":
        atomic_text(
            args.output_dir / "UNSUPPORTED.json",
            json.dumps({"target_name": name, "reason": str(hill.params.error)}, indent=2) + "\n",
        )
        return
    if args.pk_optimized_preset:
        observed_preset = observed_pk_preset(hill.params)
        if observed_preset != PK_OPTIMIZED_PRESET:
            raise RuntimeError(
                f"Released antaRNA pseudoknot preset drift: "
                f"{observed_preset} != {PK_OPTIMIZED_PRESET}"
            )

    configuration = {
        "entry_date": "2026-09-21" if args.pk_optimized_preset else "2026-09-10",
        "method": "antaRNA-RNSS-pkPar" if args.pk_optimized_preset else "antaRNA",
        "source_commit": SOURCE_COMMIT,
        "source_sha256": SOURCE_SHA256,
        "python3_port_sha256": PORT_SHA256,
        "python3_port_repairs": [
            "lib2to3 syntax conversion",
            "tab expansion and one released mixed-indent repair",
            "integer conversion for one Python-2 cross-type terrain comparison",
        ],
        "targets_csv": str(args.targets_csv.resolve()),
        "targets_sha256": sha256(args.targets_csv),
        "target_name": name,
        "panel": args.panel,
        "seed": args.seed,
        "arm": "native",
        "search_seconds": args.search_seconds,
        "released_defaults": {
            "target_gc": 0.5,
            "colonies": 1,
            "ants_per_selection": 10,
            "improve_procedure": "s",
            "resets": 5,
            "convergence_count": hill.params.ConvergenceCount,
            "ants_terrain_convergence": 50,
            "pseudoknot_mode": True,
            "pseudoknot_optimized_preset": bool(args.pk_optimized_preset),
            "alpha": hill.params.alpha,
            "beta": hill.params.beta,
            "evaporation_rate": hill.params.ER,
            "structure_weight": hill.params.Cstrweight,
            "gc_weight": hill.params.Cgcweight,
            "sequence_weight": hill.params.Cseqweight,
        },
        "rnss_adaptation": "released IPKnot predicted-structure callback replaced by pinned RNSS; ant-colony operators and native terrain initialization unchanged",
        "wallclock_adaptation": "timer begins after released terrain initialization; native checks are retained and a hard signal enforces the preregistered 1800-second boundary",
        "learned_initialization": "n/a: released antaRNA exposes no sequence-initialization interface",
    }
    atomic_text(
        args.output_dir / "configuration.json",
        json.dumps(configuration, indent=2, sort_keys=True) + "\n",
    )
    stop_reason = "native_termination"
    old_handler = signal.signal(signal.SIGALRM, alarm_handler)
    try:
        hill.swarm()
    except ExactSolved:
        stop_reason = "rnss_exact"
    except TimeExpired:
        stop_reason = "wallclock"
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old_handler)
    if controller.started is None:
        raise RuntimeError("antaRNA never initialized its native terrain")

    checkpoint_rows = []
    for minutes in CHECKPOINTS:
        boundary = min(minutes * 60.0, args.search_seconds)
        eligible = [
            row
            for row in controller.outcomes.rows
            if float(row["completion_seconds"]) <= boundary + 1e-9
        ]
        snapshot = controller.outcomes.snapshot(boundary) if eligible else empty_snapshot()
        snapshot["checkpoint_minutes"] = minutes
        checkpoint_rows.append(snapshot)
    atomic_text(
        args.output_dir / "observations.csv",
        pd.DataFrame(controller.outcomes.rows).to_csv(index=False, lineterminator="\n"),
    )
    atomic_text(
        args.output_dir / "checkpoints.csv",
        pd.DataFrame(checkpoint_rows).to_csv(index=False, lineterminator="\n"),
    )
    exact_times = [
        float(row["completion_seconds"])
        for row in controller.outcomes.rows
        if int(row["rnss_exact"])
    ]
    final = checkpoint_rows[-1]
    summary = {
        "entry_date": "2026-09-21" if args.pk_optimized_preset else "2026-09-10",
        "status": "complete",
        "method": "antaRNA-RNSS-pkPar" if args.pk_optimized_preset else "antaRNA",
        "panel": args.panel,
        "seed": args.seed,
        "arm": "native",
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
        "first_exact_seconds": min(exact_times) if exact_times else None,
        "qualification_only": bool(args.smoke),
    }
    atomic_text(
        args.output_dir / "summary.json",
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
    )


if __name__ == "__main__":
    main()
