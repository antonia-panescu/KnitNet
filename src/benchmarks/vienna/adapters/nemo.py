"""NEMO official-source command adapter built against ViennaRNA 2.6.4."""

from __future__ import annotations

import csv
import os
from pathlib import Path
import re
import selectors
import signal
import subprocess
import time
from typing import Any, Mapping

import RNA

from src.benchmarks.vienna.common import CellRecorder, SEARCH_SECONDS


def terminate(process: subprocess.Popen[str]) -> None:
    """Terminate a subprocess, escalating from SIGTERM to SIGKILL if needed."""
    if process.poll() is not None:
        return
    os.killpg(process.pid, signal.SIGTERM)
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait(timeout=10)


def selected_knitnet_root(
    scratch_root: Path, cell: Mapping[str, Any], roots_path: Path | None = None
) -> tuple[str, str, float]:
    """Return the best-scoring KnitNet root sequence, its fold, and its energy for this target."""
    path = roots_path or (
        scratch_root
        / "runtime/cells/knitnet_union37m/native_b96"
        / str(cell["dataset"])
        / f"seed_{cell['seed']}"
        / str(cell["target_id"]).replace(":", "_")
        / "roots.csv"
    )
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 96:
        raise RuntimeError("NEMO learned arm requires exactly 96 frozen KnitNet roots")
    best = max(
        rows,
        key=lambda row: (
            int(row["vienna_exact"]),
            float(row["pair_jaccard"]),
            float(row["paired_position_mcc"]),
            -int(row["sample_idx"]),
        ),
    )
    return best["generated_sequence"], best["predicted_structure"], float(best["energy_kcal_mol"])


def run(
    cell: Mapping[str, Any],
    *,
    scratch_root: Path,
    search_seconds: float = SEARCH_SECONDS,
    knitnet_roots_path: Path | None = None,
) -> dict[str, Any]:
    """Run the NEMO baseline for one benchmark cell and return its summary record."""
    if cell["method"] != "nemo" or cell["arm"] not in ("native_60m", "knitnet_roots_60m"):
        raise RuntimeError("NEMO adapter received the wrong cell")
    if RNA.__version__ != "2.6.4":
        raise RuntimeError(f"NEMO observer requires ViennaRNA 2.6.4, observed {RNA.__version__}")
    output_dir = Path(str(cell["output_dir"]))
    if output_dir.exists() and any(output_dir.iterdir()):
        raise RuntimeError("Refusing a nonempty NEMO output cell")
    total_start = time.monotonic()
    RNA.params_load_RNA_Turner2004()
    RNA.cvar.temperature = 37.0
    RNA.cvar.dangles = 2
    binary = scratch_root / "build/nemo/nemo"
    source_root = scratch_root / "sources/nemo"
    if not binary.is_file():
        raise RuntimeError("NEMO ViennaRNA-2.6.4 binary has not been qualified")
    target = str(cell["target_structure"])
    command = ["stdbuf", "-oL", "-eL", str(binary), "-vvvv", "-i", "2000000000", target]
    learned: tuple[str, str, float] | None = None
    if cell["arm"] == "knitnet_roots_60m":
        learned = selected_knitnet_root(scratch_root, cell, knitnet_roots_path)
        command.append(learned[0])
    process = subprocess.Popen(
        command,
        cwd=source_root,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        start_new_session=True,
        env={**os.environ, "H131_SEED": str(cell["seed"]), "OMP_NUM_THREADS": "1"},
    )
    assert process.stdout is not None
    recorder = CellRecorder(
        output_dir=output_dir,
        identity={
            key: cell[key]
            for key in ("method", "arm", "dataset", "seed", "target_id", "target_name")
        },
        target_structure=target,
        horizon_seconds=search_seconds,
    )
    if learned is not None:
        recorder.observe(
            search_elapsed_seconds=0.0,
            sequence=learned[0],
            predicted_structure=learned[1],
            energy_kcal_mol=learned[2],
            logical_calls=0,
            physical_folds=0,
            model_forwards=0,
            source="nemo_selected_knitnet_initialization",
        )
    selector = selectors.DefaultSelector()
    selector.register(process.stdout, selectors.EVENT_READ)
    search_start: float | None = None
    setup_seconds: float | None = None
    calls = 0
    log_path = output_dir / "adapter.log"
    output_dir.mkdir(parents=True, exist_ok=True)

    def consume(line: str, log: Any) -> None:
        nonlocal search_start, setup_seconds, calls
        log.write(line)
        log.flush()
        stripped = line.strip()
        if search_start is None and line.startswith("   "):
            search_start = time.monotonic()
            setup_seconds = search_start - total_start
        match = re.match(r"^(?:----|NMC:)\s+([ACGU]+)", stripped)
        if match is None or search_start is None:
            return
        elapsed = time.monotonic() - search_start
        if elapsed > search_seconds:
            return
        sequence = match.group(1)
        predicted, energy = RNA.fold(sequence)
        calls += 1
        event = recorder.observe(
            search_elapsed_seconds=elapsed,
            sequence=sequence,
            predicted_structure=predicted,
            energy_kcal_mol=float(energy),
            logical_calls=calls,
            physical_folds=calls,
            model_forwards=0,
            source="nemo_nested_monte_carlo_candidate",
        )
        if event.exact:
            terminate(process)

    with log_path.open("w", encoding="utf-8") as log:
        while True:
            if search_start is not None and time.monotonic() - search_start >= search_seconds:
                terminate(process)
            ready = selector.select(timeout=0.25)
            for selected, _ in ready:
                line = selected.fileobj.readline()
                if line:
                    consume(line, log)
            if process.poll() is not None:
                # A fast NEMO solve can exit before the parent reaches its first
                # poll.  Drain the pipe after exit so those terminal candidates
                # are not mistaken for a failed initialization.
                for line in process.stdout:
                    consume(line, log)
                break
    if search_start is None or setup_seconds is None:
        terminate(process)
        raise RuntimeError("NEMO never completed native initialization")
    if process.poll() is None:
        terminate(process)
    return recorder.finalize(
        setup_seconds=setup_seconds,
        search_seconds=min(time.monotonic() - search_start, search_seconds),
        total_seconds=time.monotonic() - total_start,
    )
