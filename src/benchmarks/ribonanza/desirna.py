#!/usr/bin/env python3
"""Run released DesiRNA search with an online, non-steering RibonanzaNet-SS (RNSS) observer."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import tempfile
import time

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.evaluation.metrics import metrics  # noqa: E402
from src.utils.reproducibility import set_deterministic_mode  # noqa: E402
from src.utils.rna_utils import predict_structures_batch  # noqa: E402

CHECKPOINTS = (0, 5, 10, 15, 30)


def arguments() -> argparse.Namespace:
    """Parse and return command-line arguments for the DesiRNA benchmark run."""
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
    id_column = "name" if "name" in frame.columns else "target_name"
    structure_column = "structure" if "structure" in frame.columns else "target_structure"
    selected = frame[frame[id_column].astype(str) == args.target_name]
    if len(selected) != 1:
        raise RuntimeError("Target is missing or nonunique")
    return str(selected.iloc[0][id_column]), str(selected.iloc[0][structure_column])


def learned_sequence(args: argparse.Namespace) -> str:
    """Return the best-ranked frozen KnitNet root sequence for a target."""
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
    return str(row.generated_sequence)


class Observer:
    """Score sequences against the target structure via RNSS without steering the search."""

    def __init__(
        self,
        target_structure: str,
        fold_batch_size: int,
        device: str = "cuda",
        journal_path: Path | None = None,
    ) -> None:
        """Initialize the observer for ``target_structure`` with an optional journal file."""
        self.target_structure = target_structure
        self.fold_batch_size = fold_batch_size
        self.device = device
        self.journal_path = journal_path
        self.cache: dict[str, tuple[str, bool, float, float]] = {}
        self.records: list[dict[str, object]] = []
        self.logical_calls = 0
        self.physical_calls = 0
        self.model_forwards = 0
        self.best: dict[str, object] | None = None

    def observe(self, sequences: list[str], elapsed: float, phase: str, step: int) -> bool:
        """Score ``sequences`` against the target, cache results, and return whether any are exact."""
        self.logical_calls += len(sequences)
        unseen = list(
            dict.fromkeys(sequence for sequence in sequences if sequence not in self.cache)
        )
        if unseen:
            predicted = predict_structures_batch(
                unseen, device=self.device, fold_batch_size=self.fold_batch_size
            )
            self.physical_calls += len(unseen)
            self.model_forwards += math.ceil(len(unseen) / self.fold_batch_size)
            for sequence, structure in zip(unseen, predicted, strict=True):
                exact, jaccard, mcc = metrics(self.target_structure, structure)
                self.cache[sequence] = (structure, exact, jaccard, mcc)
        exact_seen = False
        for replica, sequence in enumerate(sequences):
            structure, exact, jaccard, mcc = self.cache[sequence]
            record = {
                "completion_seconds": elapsed,
                "phase": phase,
                "solver_step": step,
                "replica": replica,
                "sequence": sequence,
                "predicted_structure": structure,
                "rnss_exact": int(exact),
                "pair_jaccard": jaccard,
                "paired_position_mcc": mcc,
                "logical_rnss_calls": self.logical_calls,
                "physical_rnss_calls": self.physical_calls,
                "model_forwards": self.model_forwards,
            }
            self.records.append(record)
            if self.best is None or (jaccard, mcc, -elapsed, -replica) > (
                float(self.best["pair_jaccard"]),
                float(self.best["paired_position_mcc"]),
                -float(self.best["completion_seconds"]),
                -int(self.best["replica"]),
            ):
                self.best = record
            exact_seen |= exact
        return exact_seen

    def append_recent(self, count: int) -> None:
        """Append the last ``count`` recorded rows to the journal file."""
        if self.journal_path is None:
            return
        payload = "".join(json.dumps(row, sort_keys=True) + "\n" for row in self.records[-count:])
        with self.journal_path.open("a", encoding="utf-8") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())

    def snapshot(self, boundary: float) -> dict[str, object]:
        """Return a checkpoint summary of candidates observed up to ``boundary`` seconds."""
        eligible = [
            row for row in self.records if float(row["completion_seconds"]) <= boundary + 1e-9
        ]
        if not eligible:
            raise RuntimeError("Observer has no initial state")
        representative = max(
            eligible,
            key=lambda row: (
                float(row["pair_jaccard"]),
                float(row["paired_position_mcc"]),
                -float(row["completion_seconds"]),
                -int(row["replica"]),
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


def main() -> None:
    """Run one DesiRNA benchmark cell and write its configuration, checkpoints, and summary."""
    args = arguments()
    if not args.smoke and not math.isclose(args.search_seconds, 1800.0):
        raise RuntimeError("Production DesiRNA must use the frozen 30-minute horizon")
    if not args.smoke and args.device != "cuda":
        raise RuntimeError("Production DesiRNA observer must use the frozen CUDA RNSS endpoint")
    if args.smoke and not 0 < args.search_seconds <= 60:
        raise RuntimeError("Smoke horizon must be at most 60 seconds")
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise RuntimeError("Refusing an existing nonempty DesiRNA cell")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    name, target_structure = target_row(args)
    source = args.source_repo.resolve()
    sys.path.insert(0, str(source))
    import DesiRNA as desirna
    import RNA
    from utils import energy_scores, replica_exchange_monte_carlo as remc
    from utils import sequence_utils, stats_inputs_outputs as sio

    desirna.script_path = str(source)
    set_deterministic_mode(args.seed, warn_only=False)
    random.seed(2137 + args.seed)
    RNA.params_load(str(source / "rna_turner1999.par"))
    options = desirna.DesignOptions(
        "h130_input.txt",
        10,
        int(args.search_seconds),
        "off",
        150,
        10,
        "off",
        "1999",
        100,
        [("Ed-Epf", 1.0)],
        "on",
        "",
        args.seed,
        "off",
        "one",
        10,
        "",
        None,
        0.7,
        0.0,
        {},
        "off",
        "off",
        None,
        "off",
    )
    options.add_nt_perc({"A": 15, "C": 30, "G": 30, "U": 15})
    options.add_oligo_state("none")
    options.add_alt_ss("off")
    options.add_pks("off" if set(target_structure).issubset(".()") else "on")
    options.add_rep_temps_shelfs(sequence_utils.get_rep_temps(options))
    options.add_outname("h130_desirna")
    input_file = sio.InputFile(name, target_structure, "N" * len(target_structure))
    nt_list = desirna.initialize_simulation(input_file)
    # Preserve the released initializer and its RNG side effects exactly.  The
    # released generate_sequences routine also emits a random comparison pool;
    # it is not used by REMC, but generating it changes the parent RNG state.
    previous_cwd = Path.cwd()
    try:
        os.chdir(args.output_dir)
        native_replicas = desirna.generate_sequences(nt_list, input_file, options)
    finally:
        os.chdir(previous_cwd)
    if args.arm == "native":
        replicas = native_replicas
    else:
        sequence = learned_sequence(args)
        replicas = []
        for index, temperature in enumerate(options.rep_temps_shelfs):
            item = energy_scores.score_sequence(sequence, input_file, options)
            item.get_replica_num(index + 1)
            item.get_temp_shelf(temperature)
            item.get_sim_step(0)
            replicas.append(item)
    configuration = {
        "entry_date": "2026-09-10",
        "method": "DesiRNA",
        "source_commit": subprocess_commit(source),
        "source_files": {
            relative: sha256(source / relative)
            for relative in (
                "DesiRNA.py",
                "utils/sequence_utils.py",
                "utils/replica_exchange_monte_carlo.py",
                "utils/energy_scores.py",
            )
        },
        "targets_csv": str(args.targets_csv.resolve()),
        "targets_sha256": sha256(args.targets_csv),
        "target_name": name,
        "panel": args.panel,
        "seed": args.seed,
        "arm": args.arm,
        "search_seconds": args.search_seconds,
        "released_defaults": {
            "replicas": 10,
            "exchange": 100,
            "parameter_set": "1999",
            "objective": "Ed-Epf:1.0",
            "targeted_mutations": "on",
            "replica_initialization": "same",
        },
        "rnss_observer": "non-steering; observes retained replica states after each REMC/exchange step",
        "learned_swap": "released single initial sequence replaced by best-ranked KnitNet root and replicated across the ten native temperature shelves",
    }
    if args.arm == "knitnet_roots":
        configuration["knitnet_scored_csv"] = str(args.knitnet_scored_csv.resolve())
        configuration["knitnet_scored_csv_sha256"] = sha256(args.knitnet_scored_csv)
    atomic_text(
        args.output_dir / "configuration.json",
        json.dumps(configuration, indent=2, sort_keys=True) + "\n",
    )
    journal = args.output_dir / "candidate_journal.jsonl"
    observer = Observer(target_structure, args.fold_batch_size, args.device, journal)
    initial_sequences = [item.sequence for item in replicas]
    initial_exact = observer.observe(initial_sequences, 0.0, "initialization", 0)
    observer.append_recent(len(initial_sequences))
    initial_logical = observer.logical_calls
    initial_physical = observer.physical_calls
    initial_forwards = observer.model_forwards
    stats = sio.Stats()
    started = time.perf_counter()
    step = 0
    while not initial_exact and time.perf_counter() - started < args.search_seconds:
        stats.update_global_step()
        replicas, stats = remc.mutate_sequence_re(replicas, nt_list, stats, options, input_file)
        replicas, stats = remc.replica_exchange(replicas, stats, options)
        step += 1
        for item in replicas:
            item.get_sim_step(stats.step)
        sequences = [item.sequence for item in replicas]
        elapsed_before_observer = time.perf_counter() - started
        if elapsed_before_observer >= args.search_seconds:
            break
        observer.observe(sequences, 0.0, "pending", step)
        completed = time.perf_counter() - started
        for row in observer.records[-len(sequences) :]:
            row["completion_seconds"] = completed
            row["phase"] = "search"
        observer.append_recent(len(sequences))
        if completed <= args.search_seconds and any(
            int(row["rnss_exact"]) for row in observer.records[-len(sequences) :]
        ):
            break
    rows = []
    for minutes in CHECKPOINTS:
        snapshot = observer.snapshot(min(minutes * 60.0, args.search_seconds))
        snapshot["checkpoint_minutes"] = minutes
        snapshot["logical_rnss_calls"] -= initial_logical
        snapshot["physical_rnss_calls"] -= initial_physical
        snapshot["model_forwards"] -= initial_forwards
        rows.append(snapshot)
    atomic_text(
        args.output_dir / "observations.csv",
        pd.DataFrame(observer.records).to_csv(index=False, lineterminator="\n"),
    )
    atomic_text(
        args.output_dir / "checkpoints.csv",
        pd.DataFrame(rows).to_csv(index=False, lineterminator="\n"),
    )
    final = rows[-1]
    exact_times = [
        float(row["completion_seconds"])
        for row in observer.records
        if int(row["rnss_exact"]) and float(row["completion_seconds"]) <= args.search_seconds
    ]
    summary = {
        "entry_date": "2026-09-10",
        "status": "complete",
        "method": "DesiRNA",
        "panel": args.panel,
        "seed": args.seed,
        "arm": args.arm,
        "target_name": name,
        "search_horizon_seconds": args.search_seconds,
        "solver_steps": step,
        **{
            key: final[key]
            for key in (
                "rnss_exact",
                "best_pair_jaccard",
                "representative_paired_position_mcc",
                "logical_rnss_calls",
                "physical_rnss_calls",
                "model_forwards",
            )
        },
        "initial_rnss_logical_calls_excluded": initial_logical,
        "initial_rnss_physical_calls_excluded": initial_physical,
        "first_exact_seconds": min(exact_times) if exact_times else None,
        "native_search_energy_evaluations": step * options.replicas * options.RE_attempt,
        "qualification_only": bool(args.smoke),
    }
    atomic_text(
        args.output_dir / "summary.json", json.dumps(summary, indent=2, sort_keys=True) + "\n"
    )


def subprocess_commit(repo: Path) -> str:
    """Return the current git HEAD commit hash of ``repo``."""
    import subprocess

    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()


if __name__ == "__main__":
    main()
