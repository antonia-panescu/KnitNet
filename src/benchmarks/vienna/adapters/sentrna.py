"""Adapter running the released SentRNA pretrained-20t20f model ensemble."""

from __future__ import annotations

import json
import os
from pathlib import Path
import pickle
import signal
import subprocess
import time
from typing import Any, Mapping

from src.benchmarks.vienna.common import (
    CellRecorder,
    SEARCH_SECONDS,
    stable_seed,
)

ROOT = Path(__file__).resolve().parents[4]
BOOTSTRAP = ROOT / "src/benchmarks/vienna/native/sentrna_bootstrap"
PROXY = ROOT / "src/benchmarks/vienna/native/sentrna_rnafold_proxy.py"


def _terminate(process: subprocess.Popen[bytes]) -> None:
    if process.poll() is not None:
        return
    os.killpg(process.pid, signal.SIGTERM)
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait(timeout=10)


def _new_folds(path: Path, offset: int) -> tuple[list[dict[str, Any]], int]:
    """Read newly appended, complete JSON-lines fold records from ``path`` since ``offset``."""
    if not path.is_file():
        return [], offset
    with path.open("rb") as handle:
        handle.seek(offset)
        chunk = handle.read()
    last_newline = chunk.rfind(b"\n")
    if last_newline < 0:
        return [], offset
    complete = chunk[: last_newline + 1]
    end = offset + len(complete)
    return [json.loads(line.decode("utf-8")) for line in complete.splitlines() if line.strip()], end


def _load_python2_pickle(path: Path) -> Any:
    """Load a pickle file written under Python 2, using a Latin-1 fallback encoding."""
    with path.open("rb") as handle:
        return pickle.load(handle, encoding="latin1")


def run(
    cell: Mapping[str, Any], *, scratch_root: Path, search_seconds: float = SEARCH_SECONDS
) -> dict[str, Any]:
    """Run the SentRNA baseline for one benchmark cell and return its summary record."""
    if cell["method"] != "sentrna" or cell["arm"] != "native_60m":
        raise RuntimeError("SentRNA adapter received the wrong cell")
    output_dir = Path(str(cell["output_dir"]))
    if output_dir.exists() and any(output_dir.iterdir()):
        raise RuntimeError("Refusing a nonempty SentRNA output cell")

    total_start = time.monotonic()
    python = scratch_root / "environments/sentrna_py27/bin/python"
    runtime = scratch_root / "runtime/sentrna_official_eterna_patch_v2/SentRNA"
    runner = runtime / "run.py"
    manifest_path = scratch_root / "assets/sentrna_pretrained_20t20f_manifest.json"
    rnafold = scratch_root / "environments/vienna264/install/bin/RNAfold"
    rnaplot = scratch_root / "environments/vienna264/install/bin/RNAplot"
    for required in (python, runner, manifest_path, rnafold, rnaplot, PROXY):
        if not required.is_file():
            raise RuntimeError(f"Qualified SentRNA runtime is missing {required}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    models = manifest.get("models", [])
    if manifest.get("variant") != "pretrained-20t20f" or len(models) != 20:
        raise RuntimeError("Frozen SentRNA model manifest is invalid")
    for model in models:
        if not Path(model["path"]).is_dir():
            raise RuntimeError(f"Frozen SentRNA model is missing: {model['path']}")

    output_dir.mkdir(parents=True, exist_ok=False)
    work = output_dir / "work"
    work.mkdir()
    # The released Eterna patch keys its --noPS compatibility behavior on
    # this path fragment, so retain it in the instrumentation directory name.
    proxy_bin = output_dir / "instrumentation_ViennaRNA-2.6.4_bin"
    proxy_bin.mkdir()
    os.symlink(PROXY, proxy_bin / "RNAfold")
    fold_path = output_dir / "fold_observations.jsonl"
    child_log_path = output_dir / "child.log"
    input_path = work / "in.txt"
    input_path.write_text("inference    " + str(cell["target_structure"]) + "\n", encoding="utf-8")
    recorder = CellRecorder(
        output_dir=output_dir,
        identity={
            key: cell[key]
            for key in ("method", "arm", "dataset", "seed", "target_id", "target_name")
        },
        target_structure=str(cell["target_structure"]),
        horizon_seconds=search_seconds,
    )
    setup_seconds = time.monotonic() - total_start
    search_start = time.monotonic()
    fold_offset = 0
    physical_folds = 0
    model_forwards = 0
    completed_models = 0
    target_length = len(str(cell["target_structure"]))

    def ingest(source: str) -> None:
        nonlocal fold_offset, physical_folds
        folds, fold_offset = _new_folds(fold_path, fold_offset)
        for fold in folds:
            physical_folds += 1
            elapsed = max(0.0, float(fold["monotonic_seconds"]) - search_start)
            if elapsed > search_seconds + 1e-6:
                continue
            recorder.observe(
                search_elapsed_seconds=min(elapsed, search_seconds),
                sequence=str(fold["sequence"]),
                predicted_structure=str(fold["predicted_structure"]),
                energy_kcal_mol=float(fold["energy_kcal_mol"]),
                logical_calls=physical_folds,
                physical_folds=physical_folds,
                model_forwards=model_forwards,
                source=source,
            )

    def execute(command: list[str], stage: str, model_index: int) -> int:
        remaining = search_seconds - (time.monotonic() - search_start)
        if remaining <= 0:
            return -signal.SIGTERM
        environment = {
            **os.environ,
            "PATH": os.pathsep.join(
                (str(proxy_bin), str(rnafold.parent), os.environ.get("PATH", ""))
            ),
            "PYTHONPATH": os.pathsep.join(
                (str(BOOTSTRAP), str(runtime), str(python.parent.parent / "site-packages"))
            ),
            "H131_REAL_RNAFOLD": str(rnafold),
            "H131_SENTRNA_FOLDS": str(fold_path),
            "H131_SEED": str(stable_seed("H131-SentRNA", int(cell["seed"]), model_index, stage)),
            "PYTHONHASHSEED": str(cell["seed"]),
            "CUDA_VISIBLE_DEVICES": "",
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "TF_NUM_INTRAOP_THREADS": "1",
            "TF_NUM_INTEROP_THREADS": "1",
        }
        with child_log_path.open("ab") as child_log:
            child_log.write((f"\nSentRNA stage={stage} model_index={model_index}\n").encode())
            child_log.flush()
            process = subprocess.Popen(
                command,
                cwd=work,
                env=environment,
                stdout=child_log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            while process.poll() is None:
                ingest(f"sentrna_{stage}_model_{model_index}")
                if recorder.solved or time.monotonic() - search_start >= search_seconds:
                    _terminate(process)
                    break
                time.sleep(0.1)
            ingest(f"sentrna_{stage}_model_{model_index}")
        return int(process.returncode)

    for model_index, model in enumerate(models):
        if recorder.solved or time.monotonic() - search_start >= search_seconds:
            break
        model_forwards += 2 * target_length
        test_command = [
            str(python),
            "-u",
            str(runner),
            "--mode",
            "test",
            "--input_data",
            str(input_path),
            "--test_model",
            str(model["path"]),
            "--results_path",
            "nn.pkl",
            "--renderer",
            "rnaplot",
        ]
        returncode = execute(test_command, "nn", model_index)
        if recorder.solved:
            break
        if returncode != 0:
            if time.monotonic() - search_start >= search_seconds:
                break
            raise RuntimeError(f"SentRNA NN stage {model_index} exited {returncode}")
        nn_path = work / "test_results/nn.pkl"
        nn_output = _load_python2_pickle(nn_path)
        if not nn_output or len(nn_output[0]) != 4:
            raise RuntimeError("SentRNA NN stage emitted an invalid result pickle")
        refine_command = [
            str(python),
            "-u",
            str(runner),
            "--mode",
            "refine",
            "--input_data",
            str(nn_path),
            "--results_path",
            "refine.pkl",
        ]
        returncode = execute(refine_command, "refine", model_index)
        if recorder.solved:
            break
        if returncode != 0:
            if time.monotonic() - search_start >= search_seconds:
                break
            raise RuntimeError(f"SentRNA refine stage {model_index} exited {returncode}")
        refined_path = work / "refined/refine.pkl"
        refined = _load_python2_pickle(refined_path)
        if not refined or len(refined[0]) != 4:
            raise RuntimeError("SentRNA refine stage emitted an invalid result pickle")
        completed_models += 1

    if recorder.observation_count == 0:
        raise RuntimeError("SentRNA produced no ViennaRNA observations inside the horizon")
    return recorder.finalize(
        setup_seconds=setup_seconds,
        search_seconds=min(time.monotonic() - search_start, search_seconds),
        total_seconds=time.monotonic() - total_start,
        extra_summary={
            "official_variant": "pretrained-20t20f",
            "official_renderer": "rnaplot",
            "completed_models": completed_models,
            "frozen_model_count": len(models),
        },
    )
