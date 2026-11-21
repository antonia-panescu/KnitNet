"""Official LEARNA, Meta-LEARNA, and Meta-LEARNA-Adapt adapter for the ViennaRNA benchmark."""

from __future__ import annotations

import json
import os
from pathlib import Path
import selectors
import signal
import subprocess
import time
from typing import Any, Mapping

from src.benchmarks.vienna.common import CellRecorder, SEARCH_SECONDS

ROOT = Path(__file__).resolve().parents[4]
RUNNER = ROOT / "src/benchmarks/vienna/native/learna_runner.py"
BOOTSTRAP = ROOT / "src/benchmarks/vienna/native/learna_bootstrap"
READY_PREFIX = "H131_READY\t"
EVENT_PREFIX = "H131_EVENT\t"


def terminate(process: subprocess.Popen[str]) -> None:
    """Terminate the child process group, escalating from SIGTERM to SIGKILL if needed."""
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
    """Run the official LEARNA-family agent as a subprocess for one cell and return its summary."""
    method = str(cell["method"])
    if method not in ("learna", "meta_learna", "meta_learna_adapt") or cell["arm"] != "native_60m":
        raise RuntimeError("LEARNA-family adapter received the wrong cell")
    output_dir = Path(str(cell["output_dir"]))
    if output_dir.exists() and any(output_dir.iterdir()):
        raise RuntimeError("Refusing a nonempty LEARNA-family output cell")
    python = scratch_root / "environments/learna_tf14/bin/python"
    vienna_shim = scratch_root / "build/learna_vienna/libh131_vienna264.so"
    source_root = scratch_root / "sources/learna"
    if not python.is_file() or not RUNNER.is_file() or not vienna_shim.is_file():
        raise RuntimeError("Qualified LEARNA runtime is incomplete")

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
        str(python),
        "-u",
        str(RUNNER),
        "--source-root",
        str(source_root),
        "--method",
        method,
        "--target",
        str(cell["target_structure"]),
        "--seed",
        str(cell["seed"]),
        "--timeout",
        str(search_seconds),
    ]
    total_start = time.monotonic()
    process = subprocess.Popen(
        command,
        cwd=source_root,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        start_new_session=True,
        env={
            **os.environ,
            "PYTHONPATH": os.pathsep.join((str(BOOTSTRAP), str(source_root))),
            "H131_VIENNA_SHIM": str(vienna_shim),
            "PYTHONHASHSEED": str(cell["seed"]),
            "PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION": "python",
            "CUDA_VISIBLE_DEVICES": "",
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
        },
    )
    assert process.stdout is not None
    selector = selectors.DefaultSelector()
    selector.register(process.stdout, selectors.EVENT_READ)
    search_start: float | None = None
    setup_seconds: float | None = None
    calls = 0
    with (output_dir / "adapter.log").open("w", encoding="utf-8") as log:
        while process.poll() is None:
            if search_start is not None and time.monotonic() - search_start >= search_seconds:
                terminate(process)
                break
            for selected, _ in selector.select(timeout=0.2):
                line = selected.fileobj.readline()
                if not line:
                    continue
                log.write(line)
                log.flush()
                if line.startswith(READY_PREFIX):
                    if search_start is not None:
                        terminate(process)
                        raise RuntimeError("LEARNA emitted its ready marker twice")
                    ready = json.loads(line[len(READY_PREFIX) :])
                    if ready.get("vienna_version") != "2.6.4":
                        terminate(process)
                        raise RuntimeError("LEARNA child did not load ViennaRNA 2.6.4")
                    search_start = time.monotonic()
                    setup_seconds = search_start - total_start
                    continue
                if not line.startswith(EVENT_PREFIX):
                    continue
                if search_start is None:
                    terminate(process)
                    raise RuntimeError("LEARNA emitted a candidate before initialization")
                event = json.loads(line[len(EVENT_PREFIX) :])
                elapsed = float(event["search_elapsed_seconds"])
                if elapsed > search_seconds + 1e-6:
                    continue
                calls += 1
                observed = recorder.observe(
                    search_elapsed_seconds=min(elapsed, search_seconds),
                    sequence=str(event["sequence"]),
                    predicted_structure=str(event["predicted_structure"]),
                    energy_kcal_mol=float(event["energy_kcal_mol"]),
                    logical_calls=calls,
                    physical_folds=calls,
                    model_forwards=calls,
                    source=f"{method}_official_episode",
                )
                if observed.exact:
                    terminate(process)
                    break
    selector.close()
    if search_start is None or setup_seconds is None:
        terminate(process)
        raise RuntimeError("LEARNA did not finish official agent initialization")
    if recorder.observation_count == 0:
        terminate(process)
        raise RuntimeError("LEARNA produced no complete episode inside the horizon")
    if process.poll() is None:
        terminate(process)
    if process.returncode not in (0, -signal.SIGTERM, -signal.SIGKILL):
        raise RuntimeError(f"Official LEARNA child exited with code {process.returncode}")
    return recorder.finalize(
        setup_seconds=setup_seconds,
        search_seconds=min(time.monotonic() - search_start, search_seconds),
        total_seconds=time.monotonic() - total_start,
        extra_summary={"official_configuration": method},
    )
