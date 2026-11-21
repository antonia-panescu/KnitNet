"""RNAiFold 3.2 / OR-Tools 7.3 adapter linked to ViennaRNA 2.6.4."""

from __future__ import annotations

import math
import os
from pathlib import Path
import selectors
import signal
import subprocess
import time
from typing import Any, Mapping

from src.benchmarks.vienna.common import (
    CellRecorder,
    SEARCH_SECONDS,
    ViennaRNA264,
)


def _terminate(process: subprocess.Popen[str]) -> None:
    if process.poll() is not None:
        return
    os.killpg(process.pid, signal.SIGTERM)
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait(timeout=10)


def run(
    cell: Mapping[str, Any], *, scratch_root: Path, search_seconds: float = SEARCH_SECONDS
) -> dict[str, Any]:
    """Run the RNAiFold baseline for one benchmark cell and return its summary record."""
    if cell["method"] != "rnaifold" or cell["arm"] != "native_60m":
        raise RuntimeError("RNAiFold adapter received the wrong cell")
    output_dir = Path(str(cell["output_dir"]))
    if output_dir.exists() and any(output_dir.iterdir()):
        raise RuntimeError("Refusing a nonempty RNAiFold output cell")
    binary = scratch_root / "build/rnaifold_vienna264_v2/RNAiFold"
    ortools_lib = scratch_root / "dependencies/or-tools_CentOS-7.6.1810-64bit_v7.3.7083/lib"
    rnafold = scratch_root / "environments/vienna264/install/bin/RNAfold"
    if not binary.is_file() or not ortools_lib.is_dir():
        raise RuntimeError("Qualified RNAiFold runtime is incomplete")
    oracle = ViennaRNA264(rnafold)

    output_dir.mkdir(parents=True, exist_ok=False)
    recorder = CellRecorder(
        output_dir=output_dir,
        identity={
            key: cell[key]
            for key in ("method", "arm", "dataset", "seed", "target_id", "target_name")
        },
        target_structure=str(cell["target_structure"]),
        horizon_seconds=search_seconds,
    )
    command = [
        str(binary),
        "-RNAscdstr",
        str(cell["target_structure"]),
        "-TimeLimit",
        str(int(math.ceil(search_seconds))),
        "-MAXsol",
        "1",
        "-RNAlibrary",
        "Vienna",
        "-EnergyModel",
        "2004",
        "-temp",
        "37",
        "-dangles",
        "2",
        "-MFEstructure",
        "1",
        "-ShowMeasures",
        "0",
        "-RandomAssignment",
        "0",
    ]
    environment = {
        **os.environ,
        "LD_LIBRARY_PATH": os.pathsep.join(
            (str(ortools_lib), os.environ.get("LD_LIBRARY_PATH", ""))
        ),
        "OMP_NUM_THREADS": "1",
    }
    total_start = time.monotonic()
    process = subprocess.Popen(
        command,
        cwd=binary.parent,
        env=environment,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        start_new_session=True,
    )
    assert process.stdout is not None
    selector = selectors.DefaultSelector()
    selector.register(process.stdout, selectors.EVENT_READ)
    search_start: float | None = None
    setup_seconds: float | None = None
    candidates = 0
    saw_terminal_message = False

    def handle_line(line: str) -> None:
        nonlocal search_start, setup_seconds, candidates, saw_terminal_message
        stripped = line.strip()
        if stripped.startswith("Init time:") and search_start is None:
            search_start = time.monotonic()
            setup_seconds = search_start - total_start
            return
        if stripped in ("No solution found.", "No possible solution."):
            saw_terminal_message = True
        if (
            search_start is not None
            and len(stripped) == int(cell["target_length"])
            and set(stripped) <= set("ACGU")
        ):
            elapsed = time.monotonic() - search_start
            if elapsed > search_seconds + 1e-6:
                return
            candidates += 1
            structure, energy = oracle.fold(stripped)
            recorder.observe(
                search_elapsed_seconds=min(elapsed, search_seconds),
                sequence=stripped,
                predicted_structure=structure,
                energy_kcal_mol=energy,
                logical_calls=candidates,
                physical_folds=candidates,
                model_forwards=0,
                source="rnaifold_emitted_solution_vienna264_rescore",
            )

    with (output_dir / "adapter.log").open("w", encoding="utf-8") as log:
        while process.poll() is None:
            if search_start is not None and time.monotonic() - search_start >= search_seconds:
                _terminate(process)
                break
            for selected, _ in selector.select(timeout=0.2):
                line = selected.fileobj.readline()
                if not line:
                    continue
                log.write(line)
                log.flush()
                handle_line(line)
                if recorder.solved:
                    _terminate(process)
                    break
        # Consume output already buffered at normal exit.
        for line in process.stdout:
            log.write(line)
            handle_line(line)
    selector.close()
    if process.poll() is None:
        _terminate(process)
    if search_start is None or setup_seconds is None:
        raise RuntimeError("RNAiFold never completed constraint initialization")
    if process.returncode not in (0, -signal.SIGTERM, -signal.SIGKILL):
        raise RuntimeError(f"RNAiFold exited with code {process.returncode}")
    if (
        not recorder.observation_count
        and not saw_terminal_message
        and time.monotonic() - search_start < search_seconds
    ):
        raise RuntimeError("RNAiFold exited without a solution or terminal search status")
    return recorder.finalize(
        setup_seconds=setup_seconds,
        search_seconds=min(time.monotonic() - search_start, search_seconds),
        total_seconds=time.monotonic() - total_start,
        allow_empty=True,
        extra_summary={
            "internal_vienna_version": "2.6.4-static",
            "ortools_version": "7.3.7083",
            "rng_replica_note": "released deterministic value heuristic has no seed interface",
            "internal_vienna_call_count": "not exposed by released implementation",
        },
    )
