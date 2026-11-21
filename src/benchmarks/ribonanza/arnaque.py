#!/usr/bin/env python3
"""Run released aRNAque operators against RibonanzaNet-SS (RNSS) within a fixed time budget."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.evaluation.metrics import metrics  # noqa: E402
from src.utils.dotbracket import dotbracket_pair_set  # noqa: E402
from src.utils.reproducibility import set_deterministic_mode  # noqa: E402
from src.utils.rna_utils import predict_structures_batch  # noqa: E402

CHECKPOINTS = (0, 5, 10, 15, 30)
MUTATION_PARAMETERS = {
    "p_n": [0.7, 0.1, 0.1, 0.1],
    "p_c": [0.4, 0.5, 0.1, 0.0, 0.0, 0.0],
}


def arguments() -> argparse.Namespace:
    """Parse and return command-line arguments for the aRNAque benchmark run."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--targets-csv", type=Path, required=True)
    parser.add_argument("--target-name", required=True)
    parser.add_argument("--panel", choices=("openknot57", "pseudobasepp339"), required=True)
    parser.add_argument("--seed", type=int, choices=(42, 731, 2718), required=True)
    parser.add_argument("--arm", choices=("native", "knitnet_roots"), required=True)
    parser.add_argument("--knitnet-scored-csv", type=Path)
    parser.add_argument("--source-repo", type=Path, required=True)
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


def source_supported_target(target: str) -> str:
    """Serialize a canonical target with RNSS's pinned bracket convention.

    The released aRNAque initializer and mutation-position parser implement only
    ``()`` and ``[]`` as paired positions. A target is admitted only when arnie's
    canonical RNSS serializer can express its pair set using those two layers.
    This is notation conversion rather than topology repair. Non-representable
    targets remain unsolved in the full-panel denominator.
    """
    from arnie.utils import convert_bp_list_to_dotbracket

    target_pairs = dotbracket_pair_set(target, strict=True)
    pairs = [list(pair) for pair in sorted(target_pairs)]
    encoded = convert_bp_list_to_dotbracket(pairs, len(target))
    if set(encoded) - set(".()[]"):
        raise RuntimeError("Target pair set is not representable by aRNAque's two layers")
    if dotbracket_pair_set(encoded, strict=True) != target_pairs:
        raise RuntimeError("aRNAque target serialization changed the canonical pair set")
    return encoded


def ranked_roots(args: argparse.Namespace) -> pd.DataFrame:
    """Return the frozen KnitNet-generated root candidates for a target, sorted best-first."""
    if args.knitnet_scored_csv is None:
        raise RuntimeError("Learned-root arm requires the frozen KnitNet scored pool")
    frame = pd.read_csv(args.knitnet_scored_csv)
    group = frame[frame.target_id.astype(str) == args.target_name].copy()
    if len(group) != 96:
        raise RuntimeError("Learned-root arm requires exactly 96 KnitNet roots")
    return group.sort_values(
        ["pair_jaccard", "paired_position_mcc", "sample_idx"],
        ascending=[False, False, True],
        kind="stable",
    )


class OutcomeLog:
    """Score already-folded candidates against a target structure and log them to JSONL."""

    def __init__(self, target: str, journal: Path, fold_batch_size: int = 8) -> None:
        """Initialize the outcome log for ``target``, appending entries to ``journal``."""
        self.target = target
        self.journal = journal
        self.fold_batch_size = fold_batch_size
        self.rows: list[dict[str, object]] = []
        self.logical_calls = 0
        self.physical_calls = 0
        self.model_forwards = 0

    def record(
        self,
        sequences: list[str],
        structures: list[str],
        elapsed: float,
        phase: str,
        generation: int,
    ) -> bool:
        """Score, log, and return whether any of the new candidates matched the target exactly."""
        self.logical_calls += len(sequences)
        self.physical_calls += len(sequences)
        self.model_forwards += math.ceil(len(sequences) / self.fold_batch_size)
        new_rows = []
        for index, (sequence, structure) in enumerate(zip(sequences, structures, strict=True)):
            exact, jaccard, mcc = metrics(self.target, structure)
            row = {
                "completion_seconds": elapsed,
                "phase": phase,
                "generation": generation,
                "population_index": index,
                "sequence": sequence,
                "predicted_structure": structure,
                "rnss_exact": int(exact),
                "pair_jaccard": jaccard,
                "paired_position_mcc": mcc,
                "logical_rnss_calls": self.logical_calls,
                "physical_rnss_calls": self.physical_calls,
                "model_forwards": self.model_forwards,
            }
            self.rows.append(row)
            new_rows.append(row)
        with self.journal.open("a", encoding="utf-8") as handle:
            handle.write("".join(json.dumps(row, sort_keys=True) + "\n" for row in new_rows))
            handle.flush()
            os.fsync(handle.fileno())
        return any(int(row["rnss_exact"]) for row in new_rows)

    def snapshot(self, boundary: float) -> dict[str, object]:
        """Return a checkpoint summary of candidates observed up to ``boundary`` seconds."""
        eligible = [row for row in self.rows if float(row["completion_seconds"]) <= boundary + 1e-9]
        if not eligible:
            raise RuntimeError("Outcome log has no initialized population")
        representative = max(
            eligible,
            key=lambda row: (
                float(row["pair_jaccard"]),
                float(row["paired_position_mcc"]),
                -float(row["completion_seconds"]),
                -int(row["population_index"]),
            ),
        )
        last = eligible[-1]
        return {
            "rnss_exact": int(any(int(row["rnss_exact"]) for row in eligible)),
            "best_pair_jaccard": float(representative["pair_jaccard"]),
            "representative_paired_position_mcc": float(representative["paired_position_mcc"]),
            "representative_sequence": representative["sequence"],
            "representative_predicted_structure": representative["predicted_structure"],
            "last_completion_seconds": float(last["completion_seconds"]),
            "logical_rnss_calls": int(last["logical_rnss_calls"]),
            "physical_rnss_calls": int(last["physical_rnss_calls"]),
            "model_forwards": int(last["model_forwards"]),
        }


def predict(sequences: list[str], args: argparse.Namespace) -> list[str]:
    """Predict structures for ``sequences`` via RNSS using the configured batch size and device."""
    return predict_structures_batch(
        sequences, device=args.device, fold_batch_size=args.fold_batch_size
    )


def main() -> None:
    """Run one aRNAque benchmark cell and write its configuration, checkpoints, and summary."""
    args = arguments()
    if not args.smoke and not math.isclose(args.search_seconds, 1800.0):
        raise RuntimeError("Production aRNAque must use the frozen 30-minute horizon")
    if not args.smoke and args.device != "cuda":
        raise RuntimeError("Production aRNAque must use the frozen CUDA RNSS callback")
    if args.smoke and not 0 < args.search_seconds <= 60:
        raise RuntimeError("Smoke horizon must be at most 60 seconds")
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise RuntimeError("Refusing an existing nonempty aRNAque cell")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    name, target = target_row(args)
    try:
        solver_target = source_supported_target(target)
    except RuntimeError as error:
        atomic_text(
            args.output_dir / "UNSUPPORTED.json",
            json.dumps(
                {
                    "entry_date": "2026-09-10",
                    "method": "aRNAque",
                    "panel": args.panel,
                    "seed": args.seed,
                    "arm": args.arm,
                    "target_name": name,
                    "reason": str(error),
                },
                indent=2,
                sort_keys=True,
            )
            + "\n",
        )
        return
    source = args.source_repo.resolve()
    source_src = source / "src"
    sys.path.insert(0, str(source_src))
    import aRNAque as arnaque
    from utilities.Landscape import Landscape

    set_deterministic_mode(args.seed, warn_only=False)
    arnaque.random.seed(args.seed)
    landscape = Landscape(solver_target)
    positions = arnaque.get_bp_position(solver_target)
    positions["hairpins"] = []
    native = arnaque.init(100, landscape, constraints=None, npseed=args.seed)
    root_frame = None
    if args.arm == "native":
        initial_sequences = native
    else:
        root_frame = ranked_roots(args)
        initial_sequences = root_frame.generated_sequence.astype(str).tolist() + native[96:]
    if len(initial_sequences) != 100:
        raise RuntimeError("aRNAque initialization must contain 100 sequences")
    initial_structures = predict(initial_sequences, args)
    root_mismatches = 0
    if root_frame is not None:
        expected = root_frame.predicted_structure.astype(str).tolist()
        root_mismatches = sum(
            observed != frozen
            for observed, frozen in zip(initial_structures[:96], expected, strict=True)
        )
        if root_mismatches:
            raise RuntimeError("Frozen KnitNet roots do not reproduce under RNSS")
    initial_fitness = arnaque.hamming(initial_structures, landscape)
    population = pd.DataFrame(
        np.array(
            [
                initial_sequences,
                initial_structures,
                [0.0] * len(initial_sequences),
                initial_fitness,
                [0.0] * len(initial_sequences),
            ]
        ).T,
        columns=["RNA_sequence", "RNA_structure", "Mfes", "Fitness", "Evals"],
    )
    configuration = {
        "entry_date": "2026-09-10",
        "method": "aRNAque",
        "source_commit": subprocess_commit(source),
        "source_files": {
            relative: sha256(source / relative)
            for relative in (
                "src/aRNAque.py",
                "src/utilities/utility.py",
                "src/utilities/Landscape.py",
            )
        },
        "targets_csv": str(args.targets_csv.resolve()),
        "targets_sha256": sha256(args.targets_csv),
        "target_name": name,
        "canonical_target_structure": target,
        "source_target_structure": solver_target,
        "source_target_eligibility": (
            "RNSS/arnie canonical serialization uses only aRNAque-supported () and [] layers"
        ),
        "panel": args.panel,
        "seed": args.seed,
        "arm": args.arm,
        "search_seconds": args.search_seconds,
        "released_defaults": {
            "population_size": 100,
            "elite_size": 10,
            "selection": "F (released pseudoknot path)",
            "base_pair_distribution": "GC2",
            "mutation_count_distribution": "one paired and one unpaired site",
            "hairpin_boosting": False,
            "ensemble_defect_refinement": 0,
        },
        "rnss_adaptation": (
            "released ppfold predicted-structure callback replaced by pinned RNSS; "
            "released hamming fitness, evolutionary operators, and initialization unchanged"
        ),
        "wallclock_adaptation": "released generation ceiling replaced by the preregistered 1800-second boundary",
        "learned_swap": "first 96 native initializer slots replaced by ranked KnitNet roots; remaining four slots stay native",
        "curly_pair_fidelity": "released get_bp_position treats curly-bracket positions as unpaired; retained without repair",
    }
    if root_frame is not None:
        configuration["knitnet_scored_csv"] = str(args.knitnet_scored_csv.resolve())
        configuration["knitnet_scored_csv_sha256"] = sha256(args.knitnet_scored_csv)
    atomic_text(
        args.output_dir / "configuration.json",
        json.dumps(configuration, indent=2, sort_keys=True) + "\n",
    )
    outcomes = OutcomeLog(target, args.output_dir / "candidate_journal.jsonl", args.fold_batch_size)
    initial_exact = outcomes.record(initial_sequences, initial_structures, 0.0, "initialization", 0)
    initial_logical = outcomes.logical_calls
    initial_physical = outcomes.physical_calls
    initial_forwards = outcomes.model_forwards
    generation = 0
    started = time.perf_counter()
    while not initial_exact and time.perf_counter() - started < args.search_seconds:
        elite = arnaque.elite(population, 10, weight="Fitness")
        selected = arnaque.select(population, 100, "F")
        distribution = arnaque.gen_point_mutation_dist(100, positions, None)
        mutated = arnaque.mutate(
            selected,
            positions,
            MUTATION_PARAMETERS["p_n"],
            MUTATION_PARAMETERS["p_c"],
            distribution,
            None,
            False,
        ) + list(elite[:, 0])
        structures = predict(mutated, args)
        completion = time.perf_counter() - started
        if completion > args.search_seconds:
            break
        fitness = arnaque.hamming(structures, landscape)
        population = pd.DataFrame(
            np.array(
                [
                    mutated,
                    structures,
                    [0.0] * len(mutated),
                    fitness,
                    [0.0] * len(mutated),
                ]
            ).T,
            columns=["RNA_sequence", "RNA_structure", "Mfes", "Fitness", "Evals"],
        )
        generation += 1
        if outcomes.record(mutated, structures, completion, "search", generation):
            break
    rows = []
    for minutes in CHECKPOINTS:
        snapshot = outcomes.snapshot(min(minutes * 60.0, args.search_seconds))
        snapshot["checkpoint_minutes"] = minutes
        snapshot["logical_rnss_calls"] -= initial_logical
        snapshot["physical_rnss_calls"] -= initial_physical
        snapshot["model_forwards"] -= initial_forwards
        rows.append(snapshot)
    atomic_text(
        args.output_dir / "observations.csv",
        pd.DataFrame(outcomes.rows).to_csv(index=False, lineterminator="\n"),
    )
    atomic_text(
        args.output_dir / "checkpoints.csv",
        pd.DataFrame(rows).to_csv(index=False, lineterminator="\n"),
    )
    exact_times = [
        float(row["completion_seconds"])
        for row in outcomes.rows
        if int(row["rnss_exact"]) and float(row["completion_seconds"]) <= args.search_seconds
    ]
    final = rows[-1]
    summary = {
        "entry_date": "2026-09-10",
        "status": "complete",
        "method": "aRNAque",
        "panel": args.panel,
        "seed": args.seed,
        "arm": args.arm,
        "target_name": name,
        "search_horizon_seconds": args.search_seconds,
        "generations": generation,
        "rnss_exact": final["rnss_exact"],
        "best_pair_jaccard": final["best_pair_jaccard"],
        "representative_paired_position_mcc": final["representative_paired_position_mcc"],
        "logical_rnss_calls": final["logical_rnss_calls"],
        "physical_rnss_calls": final["physical_rnss_calls"],
        "model_forwards": final["model_forwards"],
        "initial_rnss_calls_excluded": initial_logical,
        "first_exact_seconds": min(exact_times) if exact_times else None,
        "scored_pool_fold_mismatch_count": root_mismatches,
        "qualification_only": bool(args.smoke),
    }
    atomic_text(
        args.output_dir / "summary.json",
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
    )


def subprocess_commit(repo: Path) -> str:
    """Return the current git HEAD commit hash of ``repo``."""
    import subprocess

    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()


if __name__ == "__main__":
    main()
