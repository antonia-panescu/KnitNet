"""SamplingDesign command adapter with an external Vienna-2.6.4 observer."""

from __future__ import annotations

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

SAMPLE_SIZE = 2500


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


def distribution_assignment(line: str) -> list[tuple[int, str]] | None:
    """Parse one line of SamplingDesign's printed initial distribution into base assignments.

    Returns:
        The (position, base) assignments implied by the line's highest-probability choice,
        or None if the line does not match the expected format.
    """
    match = re.match(r"^(\([0-9, ]+\)|[0-9]+):\s+(.+)$", line.strip())
    if not match:
        return None
    positions = [int(value) for value in re.findall(r"\d+", match.group(1))]
    choices: list[tuple[str, float]] = []
    for item in match.group(2).split(","):
        fields = item.strip().split()
        if len(fields) != 2:
            return None
        choices.append((fields[0], float(fields[1])))
    token = max(enumerate(choices), key=lambda item: (item[1][1], -item[0]))[1][0]
    if len(token) != len(positions):
        # Base-pair tokens have two letters for two positions; single sites one.
        return None
    return list(zip(positions, token))


def run(
    cell: Mapping[str, Any], *, scratch_root: Path, search_seconds: float = SEARCH_SECONDS
) -> dict[str, Any]:
    """Run the SamplingDesign baseline for one benchmark cell and return its summary record."""
    if cell["method"] != "samplingdesign" or cell["arm"] != "native_60m":
        raise RuntimeError("SamplingDesign adapter received the wrong cell")
    if RNA.__version__ != "2.6.4":
        raise RuntimeError(
            f"SamplingDesign observer requires ViennaRNA 2.6.4, observed {RNA.__version__}"
        )
    output_dir = Path(str(cell["output_dir"]))
    if output_dir.exists() and any(output_dir.iterdir()):
        raise RuntimeError("Refusing a nonempty SamplingDesign output cell")
    total_start = time.monotonic()
    RNA.params_load_RNA_Turner2004()
    RNA.cvar.temperature = 37.0
    RNA.cvar.dangles = 2
    source_root = scratch_root / "sources/samplingdesign"
    binary = source_root / "bin/main"
    if not binary.is_file():
        raise RuntimeError("SamplingDesign binary has not been qualified")
    command = [
        "stdbuf",
        "-oL",
        "-eL",
        str(binary),
        "ncrna_design",
        "prob",
        "targeted",
        "0.75",
        "1",
        "1",
        "0",
        "0.9",
        "0.999",
        "0.01",
        "0",
        "0.5",
        "0",
        "20",
        "50",
        "2000000000",
        "1",
        "50",
        "250",
        "0",
        "0",
        str(SAMPLE_SIZE),
        "1",
        "0",
        "1",
        "1",
        str(cell["seed"]),
        "0",
        "1",
        "0",
    ]
    process = subprocess.Popen(
        command,
        cwd=source_root,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        start_new_session=True,
        env={**os.environ, "OMP_NUM_THREADS": "1"},
    )
    assert process.stdin is not None and process.stdout is not None
    process.stdin.write(str(cell["target_structure"]) + "\n")
    process.stdin.close()
    recorder = CellRecorder(
        output_dir=output_dir,
        identity={
            key: cell[key]
            for key in ("method", "arm", "dataset", "seed", "target_id", "target_name")
        },
        target_structure=str(cell["target_structure"]),
        horizon_seconds=search_seconds,
    )
    selector = selectors.DefaultSelector()
    selector.register(process.stdout, selectors.EVENT_READ)
    initial_distribution = False
    assignments: dict[int, str] = {}
    search_start: float | None = None
    setup_seconds: float | None = None
    current_step = -1
    expect_best_sample = False
    physical_folds = 0
    log_path = output_dir / "adapter.log"
    output_dir.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as log:
        while process.poll() is None:
            if search_start is not None and time.monotonic() - search_start >= search_seconds:
                terminate(process)
                break
            for selected, _ in selector.select(timeout=0.25):
                line = selected.fileobj.readline()
                if not line:
                    continue
                log.write(line)
                log.flush()
                stripped = line.strip()
                if stripped == "Initial Distribution":
                    initial_distribution = True
                    continue
                if initial_distribution and search_start is None:
                    assignment = distribution_assignment(stripped)
                    if assignment is not None:
                        assignments.update(assignment)
                        continue
                    if not stripped and assignments:
                        length = int(cell["target_length"])
                        if set(assignments) != set(range(length)):
                            raise RuntimeError(
                                "Could not reconstruct SamplingDesign native initialization"
                            )
                        sequence = "".join(assignments[index] for index in range(length))
                        predicted, energy = RNA.fold(sequence)
                        physical_folds += 1
                        recorder.observe(
                            search_elapsed_seconds=0.0,
                            sequence=sequence,
                            predicted_structure=predicted,
                            energy_kcal_mol=float(energy),
                            logical_calls=0,
                            physical_folds=0,
                            model_forwards=0,
                            source="samplingdesign_native_distribution_mode",
                        )
                        search_start = time.monotonic()
                        setup_seconds = search_start - total_start
                        if recorder.solved:
                            terminate(process)
                            break
                        continue
                step_match = re.match(r"^step:\s+(\d+),", stripped)
                if step_match:
                    current_step = int(step_match.group(1))
                    continue
                if stripped == "best samples":
                    expect_best_sample = True
                    continue
                candidate: str | None = None
                source = "samplingdesign_best_sample"
                max_match = re.match(r"^max-probability solution:\s+([ACGU]+)\s", stripped)
                if max_match:
                    candidate = max_match.group(1)
                    source = "samplingdesign_distribution_mode"
                elif expect_best_sample:
                    sample_match = re.match(r"^([ACGU]+)\s+[-+0-9.eE]+$", stripped)
                    expect_best_sample = False
                    if sample_match:
                        candidate = sample_match.group(1)
                if candidate is None or search_start is None:
                    continue
                elapsed = time.monotonic() - search_start
                if elapsed > search_seconds:
                    terminate(process)
                    break
                predicted, energy = RNA.fold(candidate)
                physical_folds += 1
                event = recorder.observe(
                    search_elapsed_seconds=elapsed,
                    sequence=candidate,
                    predicted_structure=predicted,
                    energy_kcal_mol=float(energy),
                    logical_calls=max(0, current_step + 1) * SAMPLE_SIZE,
                    physical_folds=physical_folds,
                    model_forwards=0,
                    source=source,
                )
                if event.exact:
                    terminate(process)
                    break
    if search_start is None or setup_seconds is None:
        terminate(process)
        raise RuntimeError("SamplingDesign never completed native initialization")
    if process.poll() is None:
        terminate(process)
    return recorder.finalize(
        setup_seconds=setup_seconds,
        search_seconds=min(time.monotonic() - search_start, search_seconds),
        total_seconds=time.monotonic() - total_start,
    )
