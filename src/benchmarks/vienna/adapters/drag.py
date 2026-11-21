"""Adapter for the DRAG reinforcement-learning design baseline with fold-time instrumentation."""

from __future__ import annotations

import json
import os
from pathlib import Path
import selectors
import signal
import subprocess
import time
from typing import Any, Mapping

from src.benchmarks.vienna.common import CellRecorder, SEARCH_SECONDS, stable_seed

ROOT = Path(__file__).resolve().parents[4]
BOOTSTRAP = ROOT / "src/benchmarks/vienna/native/drag_bootstrap"


def _terminate(process: subprocess.Popen[str]) -> None:
    if process.poll() is not None:
        return
    os.killpg(process.pid, signal.SIGTERM)
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait(timeout=10)


def _new_observations(path: Path, offset: int) -> tuple[list[dict[str, Any]], int]:
    """Read newly appended JSON-lines observations from ``path`` since ``offset``."""
    if not path.is_file():
        return [], offset
    with path.open("r", encoding="utf-8") as handle:
        handle.seek(offset)
        lines = handle.readlines()
        new_offset = handle.tell()
    return [json.loads(line) for line in lines if line.strip()], new_offset


def run(
    cell: Mapping[str, Any], *, scratch_root: Path, search_seconds: float = SEARCH_SECONDS
) -> dict[str, Any]:
    """Run the DRAG baseline for one benchmark cell and return its summary record."""
    if cell["method"] != "drag" or cell["arm"] != "native_60m":
        raise RuntimeError("DRAG adapter received the wrong cell")
    output_dir = Path(str(cell["output_dir"]))
    if output_dir.exists() and any(output_dir.iterdir()):
        raise RuntimeError("Refusing a nonempty DRAG output cell")

    total_start = time.monotonic()
    source_root = scratch_root / "sources/drag"
    python = scratch_root / "environments/drag/bin/python"
    script = source_root / "design_epi_single.py"
    agent_dir = source_root / "model_param/1001_1"
    if not python.is_file() or not script.is_file() or not (agent_dir / "backbone.pth").is_file():
        raise RuntimeError("The qualified official DRAG runtime is incomplete")
    if not BOOTSTRAP.is_dir():
        raise RuntimeError("DRAG instrumentation is missing")

    output_dir.mkdir(parents=True, exist_ok=False)
    best_dir = output_dir / "best_design"
    best_dir.mkdir()
    done_path = output_dir / "done_log.csv"
    done_path.touch()
    observer_path = output_dir / "fold_observations.jsonl"
    adapter_log = output_dir / "adapter.log"

    recorder = CellRecorder(
        output_dir=output_dir,
        identity={
            key: cell[key]
            for key in ("method", "arm", "dataset", "seed", "target_id", "target_name")
        },
        target_structure=str(cell["target_structure"]),
        horizon_seconds=search_seconds,
    )
    search_start: float | None = None
    setup_seconds: float | None = None
    observer_offset = 0
    physical_folds = 0
    episode = 0

    def ingest() -> None:
        nonlocal observer_offset, physical_folds
        observations, observer_offset = _new_observations(observer_path, observer_offset)
        for observation in observations:
            physical_folds += 1
            if search_start is None:
                elapsed = 0.0
            else:
                elapsed = max(
                    0.0,
                    float(observation["monotonic_seconds"]) - search_start,
                )
            if elapsed > search_seconds + 1e-6:
                continue
            recorder.observe(
                search_elapsed_seconds=min(elapsed, search_seconds),
                sequence=str(observation["sequence"]),
                predicted_structure=str(observation["predicted_structure"]),
                energy_kcal_mol=float(observation["energy_kcal_mol"]),
                logical_calls=physical_folds,
                physical_folds=physical_folds,
                model_forwards=0,
                source="drag_official_RNA_fold",
            )

    with adapter_log.open("w", encoding="utf-8") as log:
        while not recorder.solved:
            if search_start is not None and time.monotonic() - search_start >= search_seconds:
                break
            episode += 1
            command = [
                str(python),
                "-u",
                str(script),
                "--structure",
                str(cell["target_structure"]),
                "--best_dir",
                str(best_dir),
                "--done_dir",
                str(done_path),
                "--agent_dir",
                str(agent_dir) + "/",
                "--episode",
                str(episode),
                "--step",
                "100",
                "--gpu_order",
                "0",
                "--n_traj",
                "0",
                "--n_step",
                "0",
                "--final_traj",
                "0",
                "--final_step",
                "0",
                "--use_task_pool",
                "--slack_threshold",
                "450",
                "--fold_version",
                "2",
                "--use_freeze",
            ]
            # This reproduces design.sh: every twentieth episode is a fresh
            # native initialization; intervening episodes resume best_design.
            if episode % 20:
                if episode > 1:
                    command.append("--load_best")
            else:
                command.extend(("--init_seed", "0"))
            episode_seed = stable_seed("H131-DRAG", int(cell["seed"]), episode)
            environment = {
                **os.environ,
                "PYTHONPATH": str(BOOTSTRAP),
                "H131_DRAG_OBSERVATIONS": str(observer_path),
                "H131_SEED": str(episode_seed),
                "H131_TARGET_LENGTH": str(cell["target_length"]),
                "OMP_NUM_THREADS": "1",
                "MKL_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1",
            }
            process = subprocess.Popen(
                command,
                cwd=source_root,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                start_new_session=True,
                env=environment,
            )
            assert process.stdout is not None
            selector = selectors.DefaultSelector()
            selector.register(process.stdout, selectors.EVENT_READ)
            while process.poll() is None:
                if search_start is not None and time.monotonic() - search_start >= search_seconds:
                    _terminate(process)
                    break
                ready = selector.select(timeout=0.2)
                for selected, _ in ready:
                    line = selected.fileobj.readline()
                    if not line:
                        continue
                    log.write(f"episode={episode} {line}")
                    log.flush()
                    if search_start is None and line.startswith("Agent loaded from "):
                        search_start = time.monotonic()
                        setup_seconds = search_start - total_start
                    ingest()
                    if search_start is not None and recorder.solved:
                        _terminate(process)
                        break
            ingest()
            selector.close()
            if process.poll() is None:
                _terminate(process)
            if search_start is None:
                raise RuntimeError("DRAG never completed its first model initialization")
            if process.returncode not in (0, 1, -signal.SIGTERM, -signal.SIGKILL):
                raise RuntimeError(
                    f"Official DRAG episode {episode} exited with code {process.returncode}"
                )

    if search_start is None or setup_seconds is None:
        raise RuntimeError("DRAG search clock was never opened")
    return recorder.finalize(
        setup_seconds=setup_seconds,
        search_seconds=min(time.monotonic() - search_start, search_seconds),
        total_seconds=time.monotonic() - total_start,
        extra_summary={"official_episode_count": episode},
    )
