#!/usr/bin/env python3
"""Run released MODENA with RibonanzaNet-SS (RNSS) as its exposed structural predictor."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.benchmarks.ribonanza.arnaque import OutcomeLog  # noqa: E402
from src.utils.reproducibility import set_deterministic_mode  # noqa: E402
from src.utils.rna_utils import _get_ribonanza_model, predict_structures_batch  # noqa: E402

CHECKPOINTS = (0, 5, 10, 15, 30)
MODENA_BINARY_SHA256 = "17c9fe73682aad6349887072e9d9d3e2a2ab4334c98286941b97222ad968cc08"
MODENA_ARCHIVE_SHA256 = "af4ffeca285ad3c7a24652e8778b808230246d6db492d93e6a36bb85e98100c2"
NATIVE_POPULATION_SIZE = 50
MAX_GENERATIONS = 9999
ALLOWED_TARGET = set(".()[]{}<>AaBbCcDdEe")


def arguments() -> argparse.Namespace:
    """Parse and return command-line arguments for the MODENA benchmark run."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--targets-csv", type=Path, required=True)
    parser.add_argument("--target-name", required=True)
    parser.add_argument("--panel", choices=("openknot57", "pseudobasepp339"), required=True)
    parser.add_argument("--seed", type=int, choices=(42, 731, 2718), required=True)
    parser.add_argument("--distribution-dir", type=Path, required=True)
    parser.add_argument("--predictor-client", type=Path, required=True)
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


def verify_distribution(directory: Path, client: Path) -> tuple[Path, str]:
    """Verify the frozen MODENA distribution against pinned checksums.

    Returns the verified binary path and the predictor client's SHA-256 hash, which is
    recorded but not checked against a pinned value.
    """
    binary = directory / "modena"
    archive = directory.parent / "modena0040_x86_64.tar.gz"
    if sha256(binary) != MODENA_BINARY_SHA256 or sha256(archive) != MODENA_ARCHIVE_SHA256:
        raise RuntimeError("Frozen MODENA distribution hash mismatch")
    client_hash = sha256(client)
    return binary, client_hash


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


class FoldService:
    """Serve sequential MODENA predictor calls from one persistent RNSS model."""

    def __init__(
        self, socket_path: Path, target: str, outcomes: OutcomeLog, args: argparse.Namespace
    ) -> None:
        """Bind a listening Unix-domain socket at ``socket_path`` and initialize service state."""
        self.socket_path = socket_path
        self.target = target
        self.outcomes = outcomes
        self.args = args
        self.server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.server.bind(str(socket_path))
        self.server.listen(1)
        self.server.settimeout(0.1)
        self.stop = threading.Event()
        self.initial_complete = threading.Event()
        self.exact = threading.Event()
        self.wallclock = threading.Event()
        self.started: float | None = None
        self.requests = 0
        self.search_candidates = 0
        self.initial_logical = 0
        self.initial_physical = 0
        self.initial_forwards = 0
        self.error: BaseException | None = None

    def elapsed(self) -> float:
        """Return seconds elapsed since the service started, or 0.0 if not yet started."""
        return 0.0 if self.started is None else time.perf_counter() - self.started

    def run(self) -> None:
        """Accept prediction requests over the socket and score candidates until stopped."""
        try:
            while not self.stop.is_set():
                try:
                    connection, _ = self.server.accept()
                except socket.timeout:
                    continue
                except OSError:
                    if self.stop.is_set():
                        return
                    raise
                with connection:
                    raw = b""
                    while not raw.endswith(b"\n"):
                        block = connection.recv(65536)
                        if not block:
                            raise RuntimeError("MODENA predictor client closed before request")
                        raw += block
                    payload = json.loads(raw)
                    sequence = str(payload["sequence"])
                    if len(sequence) != len(self.target) or set(sequence) - set("ACGU"):
                        raise RuntimeError("MODENA proposed a malformed RNA sequence")
                    self.requests += 1
                    initial = self.requests <= NATIVE_POPULATION_SIZE
                    # The controller may take a few milliseconds to terminate the
                    # child after an exact reply.  Never score a raced follow-up.
                    if not initial and self.exact.is_set():
                        continue
                    if not initial and (
                        self.started is None or self.elapsed() >= self.args.search_seconds
                    ):
                        self.wallclock.set()
                        continue
                    structure = predict_structures_batch(
                        [sequence],
                        device=self.args.device,
                        fold_batch_size=self.args.fold_batch_size,
                    )[0]
                    completion = 0.0 if initial else self.elapsed()
                    if not initial and completion > self.args.search_seconds:
                        self.wallclock.set()
                        continue
                    generation = (
                        0
                        if initial
                        else (
                            (self.requests - NATIVE_POPULATION_SIZE - 1) // NATIVE_POPULATION_SIZE
                            + 1
                        )
                    )
                    observed_exact = self.outcomes.record(
                        [sequence],
                        [structure],
                        completion,
                        "initialization" if initial else "search",
                        generation,
                    )
                    connection.sendall(
                        (
                            json.dumps(
                                {
                                    "sequence": sequence,
                                    "structure": structure,
                                }
                            )
                            + "\n"
                        ).encode()
                    )
                    if initial and self.requests == NATIVE_POPULATION_SIZE:
                        self.initial_logical = self.outcomes.logical_calls
                        self.initial_physical = self.outcomes.physical_calls
                        self.initial_forwards = self.outcomes.model_forwards
                        self.started = time.perf_counter()
                        self.initial_complete.set()
                        if any(int(row["rnss_exact"]) for row in self.outcomes.rows):
                            self.exact.set()
                    elif not initial:
                        self.search_candidates += 1
                        if observed_exact:
                            self.exact.set()
        except BaseException as error:  # surfaced by the controlling thread
            self.error = error
            self.stop.set()

    def close(self) -> None:
        """Stop the service loop and close the listening socket."""
        self.stop.set()
        self.server.close()


def signal_group(process: subprocess.Popen[bytes], action: int) -> None:
    """Send ``action`` to the process group of ``process``, ignoring it if already gone."""
    try:
        os.killpg(process.pid, action)
    except ProcessLookupError:
        pass


def terminate_group(process: subprocess.Popen[bytes]) -> None:
    """Terminate ``process``'s group gracefully, escalating to SIGKILL if it does not exit."""
    if process.poll() is not None:
        return
    signal_group(process, signal.SIGTERM)
    try:
        process.wait(timeout=1.0)
    except subprocess.TimeoutExpired:
        signal_group(process, signal.SIGKILL)
        process.wait(timeout=5.0)


def main() -> None:
    """Run one MODENA benchmark cell and write its configuration, checkpoints, and summary."""
    args = arguments()
    if not args.smoke and not math.isclose(args.search_seconds, 1800.0):
        raise RuntimeError("Production MODENA must use the frozen 30-minute horizon")
    if not args.smoke and args.device != "cuda":
        raise RuntimeError("Production MODENA must use the frozen CUDA RNSS predictor")
    if args.smoke and not 0 < args.search_seconds <= 60:
        raise RuntimeError("Smoke horizon must be at most 60 seconds")
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise RuntimeError("Refusing an existing nonempty MODENA cell")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    name, target = target_row(args)
    if len(target) < 10 or set(target) - ALLOWED_TARGET:
        atomic_text(
            args.output_dir / "UNSUPPORTED.json",
            json.dumps(
                {
                    "entry_date": "2026-09-10",
                    "method": "MODENA",
                    "panel": args.panel,
                    "seed": args.seed,
                    "arm": "native",
                    "target_name": name,
                    "reason": "target violates the released length or bracket alphabet",
                },
                indent=2,
                sort_keys=True,
            )
            + "\n",
        )
        return
    distribution = args.distribution_dir.resolve()
    predictor_client = args.predictor_client.resolve()
    binary, client_hash = verify_distribution(distribution, predictor_client)
    set_deterministic_mode(args.seed, warn_only=False)
    _get_ribonanza_model(device=args.device)
    outcomes = OutcomeLog(target, args.output_dir / "candidate_journal.jsonl", args.fold_batch_size)

    command_without_input = [
        str(binary),
        "-ipknot",
        "-f",
        "TARGET.in",
        "-r",
        str(args.seed),
        "-it",
        str(MAX_GENERATIONS),
    ]
    configuration = {
        "entry_date": "2026-09-10",
        "method": "MODENA",
        "distribution_version": "0.4.0 x86_64 (2012-09-29 bug-fix release)",
        "distribution_url": "https://rna.eit.hirosaki-u.ac.jp/modena/",
        "archive_sha256": MODENA_ARCHIVE_SHA256,
        "binary_sha256": MODENA_BINARY_SHA256,
        "predictor_client_sha256": client_hash,
        "targets_csv": str(args.targets_csv.resolve()),
        "targets_sha256": sha256(args.targets_csv),
        "target_name": name,
        "panel": args.panel,
        "seed": args.seed,
        "arm": "native",
        "search_seconds": args.search_seconds,
        "released_defaults": {
            "population_size": NATIVE_POPULATION_SIZE,
            "structural_crossover_nc": 1,
            "initial_random_seed_default_replaced_by_registered_seed": 12345,
            "multi_objective_genetic_operators": "released defaults",
            "maximum_generations_replaced_by_wallclock": MAX_GENERATIONS,
        },
        "rnss_adaptation": "released -ipknot structural-prediction executable interface replaced by pinned RNSS; released multi-objective fitness, initialization, and genetic operators unchanged",
        "persistent_predictor_service": "the compatibility executable preserves MODENA's per-candidate IPknot three-line stdout contract while one preloaded RNSS process serves calls",
        "timing": "50-sequence native initialization and initial RNSS scoring excluded; timer begins immediately after the 50th initial prediction and includes subsequent state update, proposal, predictor-client, RNSS, and logging time",
        "learned_initialization": "n/a: released MODENA 0.4.0 exposes sequence constraints but no initial-population sequence interface",
        "command_without_target_path": command_without_input,
    }
    atomic_text(
        args.output_dir / "configuration.json",
        json.dumps(configuration, indent=2, sort_keys=True) + "\n",
    )

    process: subprocess.Popen[bytes] | None = None
    stop_reason = "native_termination"
    terminal_elapsed = 0.0
    with tempfile.TemporaryDirectory(prefix="h130_modena_cell_") as temporary:
        work = Path(temporary)
        target_path = work / "target.in"
        target_path.write_text(target + "\n", encoding="utf-8")
        bin_path = work / "bin"
        bin_path.mkdir()
        (bin_path / "ipknot").symlink_to(predictor_client)
        socket_path = work / "rnss.sock"
        service = FoldService(socket_path, target, outcomes, args)
        service_thread = threading.Thread(target=service.run, daemon=True)
        service_thread.start()
        environment = os.environ.copy()
        environment["PATH"] = str(bin_path) + os.pathsep + environment.get("PATH", "")
        environment["H130_MODENA_RNSS_SOCKET"] = str(socket_path)
        command = [
            str(binary),
            "-ipknot",
            "-f",
            str(target_path),
            "-r",
            str(args.seed),
            "-it",
            str(MAX_GENERATIONS),
        ]
        transcript = args.output_dir / "solver_transcript.log"
        with transcript.open("wb") as raw:
            process = subprocess.Popen(
                command,
                cwd=work,
                env=environment,
                stdout=raw,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            try:
                while process.poll() is None:
                    if service.error is not None:
                        raise RuntimeError(
                            "MODENA RNSS predictor service failed"
                        ) from service.error
                    if service.exact.is_set():
                        stop_reason = (
                            "initial_rnss_exact" if service.search_candidates == 0 else "rnss_exact"
                        )
                        terminal_elapsed = service.elapsed()
                        break
                    if service.wallclock.is_set() or (
                        service.started is not None and service.elapsed() >= args.search_seconds
                    ):
                        stop_reason = "wallclock"
                        terminal_elapsed = min(service.elapsed(), args.search_seconds)
                        break
                    time.sleep(0.02)
                if process.poll() is not None:
                    if service.error is not None:
                        raise RuntimeError(
                            "MODENA RNSS predictor service failed"
                        ) from service.error
                    if not service.initial_complete.is_set():
                        raise RuntimeError(
                            f"MODENA exited before native initialization with status {process.returncode}"
                        )
                    stop_reason = "native_termination"
                    terminal_elapsed = service.elapsed()
            finally:
                terminate_group(process)
                service.close()
                service_thread.join(timeout=2.0)
    if not service.initial_complete.is_set() or service.started is None:
        raise RuntimeError("MODENA did not complete its released native population")

    checkpoint_rows = []
    for minutes in CHECKPOINTS:
        boundary = min(minutes * 60.0, args.search_seconds)
        snapshot = outcomes.snapshot(boundary) if outcomes.rows else empty_snapshot()
        snapshot["checkpoint_minutes"] = minutes
        snapshot["logical_rnss_calls"] -= service.initial_logical
        snapshot["physical_rnss_calls"] -= service.initial_physical
        snapshot["model_forwards"] -= service.initial_forwards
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
        float(row["completion_seconds"]) for row in outcomes.rows if int(row["rnss_exact"])
    ]
    final = checkpoint_rows[-1]
    summary = {
        "entry_date": "2026-09-10",
        "status": "complete",
        "method": "MODENA",
        "panel": args.panel,
        "seed": args.seed,
        "arm": "native",
        "target_name": name,
        "search_horizon_seconds": args.search_seconds,
        "stop_reason": stop_reason,
        "elapsed_seconds": terminal_elapsed,
        "native_population_size": NATIVE_POPULATION_SIZE,
        "solver_candidates": service.search_candidates,
        "rnss_exact": final["rnss_exact"],
        "best_pair_jaccard": final["best_pair_jaccard"],
        "representative_paired_position_mcc": final["representative_paired_position_mcc"],
        "logical_rnss_calls": final["logical_rnss_calls"],
        "physical_rnss_calls": final["physical_rnss_calls"],
        "model_forwards": final["model_forwards"],
        "initial_rnss_calls_excluded": service.initial_logical,
        "first_exact_seconds": min(exact_times) if exact_times else None,
        "qualification_only": bool(args.smoke),
    }
    atomic_text(
        args.output_dir / "summary.json",
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
    )


if __name__ == "__main__":
    main()
