"""A cell owns one cumulative compute clock across process/allocation lifetimes."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import threading
import time


def atomic_json(path, payload):
    """Write ``payload`` as JSON to ``path`` atomically, via a temp file and fsync."""

    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w") as handle:
        json.dump(payload, handle, allow_nan=False)
        handle.flush()
        os.fsync(handle.fileno())
    tmp.replace(path)


class CumulativeClock:
    """Persist active segments. Resume never derives its clock from model state.

    An unclosed segment requires a trustworthy terminal timestamp (the prior
    Slurm allocation's End). Its entire active interval is conservatively charged,
    including work beyond the last saved search checkpoint. Queue gaps are excluded.
    """

    def __init__(
        self, path, *, resume=False, terminal_end=None, monotonic=time.monotonic, wall=time.time
    ):
        """Load or start the persisted clock at ``path``.

        Args:
            path: File path for the persisted clock JSON.
            resume: Must be True if ``path`` already exists, and False otherwise.
            terminal_end: Trustworthy terminal timestamp used to close a resumed
                segment that was left unclosed.
            monotonic: Monotonic clock function, overridable for testing.
            wall: Wall-clock function, overridable for testing.

        Raises:
            RuntimeError: If ``resume`` does not match whether a clock file exists,
                or a resumed unclosed segment lacks a verified terminal end.
            ValueError: If the loaded cumulative elapsed time is not finite and
                non-negative.
        """

        self.path = Path(path)
        self.monotonic, self.wall = monotonic, wall
        self.lock = threading.RLock()
        self.stop_event = threading.Event()
        self.thread = None
        self.anchor = None
        self.data = {"schema_version": 1, "elapsed_seconds": 0.0, "segments": []}
        if self.path.exists():
            if not resume:
                raise RuntimeError("Existing cell clock: explicit resume required")
            self.data = json.loads(self.path.read_text())
            segment = self.data["segments"][-1] if self.data["segments"] else None
            if segment and segment["end_unix"] is None:
                if terminal_end is None or terminal_end < segment["last_unix"]:
                    raise RuntimeError("Unclosed segment needs a verified terminal allocation End")
                charged = max(
                    self.data["elapsed_seconds"],
                    segment["base_seconds"] + terminal_end - segment["start_unix"],
                )
                segment.update(
                    end_unix=terminal_end, end_seconds=charged, closure="conservative_slurm_end"
                )
                self.data["elapsed_seconds"] = charged
        elif resume:
            raise RuntimeError("Cannot resume without the cell's cumulative clock")
        if not math.isfinite(self.data["elapsed_seconds"]) or self.data["elapsed_seconds"] < 0:
            raise ValueError("Invalid cumulative elapsed time")

    def elapsed(self):
        """Return total elapsed seconds, including time since the current segment began."""

        with self.lock:
            if self.anchor is None:
                return self.data["elapsed_seconds"]
            return self.base + self.monotonic() - self.anchor

    def start(self, job_id=None, heartbeat_seconds=5):
        """Begin a new timed segment and optionally start a periodic flush heartbeat."""

        with self.lock:
            if self.anchor is not None:
                raise RuntimeError("Clock already running")
            self.base = self.data["elapsed_seconds"]
            self.anchor = self.monotonic()
            now = self.wall()
            self.data["segments"].append(
                dict(
                    base_seconds=self.base,
                    start_unix=now,
                    last_unix=now,
                    end_unix=None,
                    job_id=job_id,
                )
            )
            self.flush()
        if heartbeat_seconds:
            self.thread = threading.Thread(
                target=self._heartbeat, args=(heartbeat_seconds,), daemon=True
            )
            self.thread.start()

    def _heartbeat(self, interval):
        """Periodically flush state, terminating the process if persistence ever fails."""

        while not self.stop_event.wait(interval):
            try:
                self.flush()
            except Exception:
                # Timing persistence is required for valid continuation.
                os._exit(74)

    def flush(self):
        """Persist the current elapsed time and segment metadata to disk."""

        with self.lock:
            self.data["elapsed_seconds"] = self.elapsed()
            if self.anchor is not None:
                self.data["segments"][-1]["last_unix"] = self.wall()
            atomic_json(self.path, self.data)

    def close(self):
        """Stop the heartbeat, mark the current segment closed, and flush final state."""

        self.stop_event.set()
        if self.thread:
            self.thread.join(timeout=10)
            if self.thread.is_alive():
                raise RuntimeError("Clock persistence stalled")
        with self.lock:
            if self.anchor is not None:
                elapsed = self.elapsed()
                self.data["segments"][-1].update(
                    end_unix=self.wall(), end_seconds=elapsed, closure="clean"
                )
                self.data["elapsed_seconds"] = elapsed
                self.anchor = None
                self.flush()


def slurm_terminal_end(clock_path):
    """Read scheduler truth. Never accept a user-entered resume time offset."""
    import subprocess

    data = json.loads(Path(clock_path).read_text())
    if not data["segments"] or data["segments"][-1]["end_unix"] is not None:
        return None
    segment = data["segments"][-1]
    job_id = segment.get("job_id")
    if not job_id:
        raise RuntimeError("Unclean non-Slurm cell has no trustworthy segment end")
    result = subprocess.check_output(
        ["sacct", "-nP", "-j", job_id, "--format=JobID,State,End"],
        text=True,
        timeout=20,
        env={**os.environ, "SLURM_TIME_FORMAT": "%s"},
    )
    for line in result.splitlines():
        row = line.split("|")
        if row[0] == job_id and row[1].split()[0] in {
            "COMPLETED",
            "FAILED",
            "CANCELLED",
            "TIMEOUT",
            "OUT_OF_MEMORY",
            "NODE_FAIL",
            "PREEMPTED",
            "BOOT_FAIL",
            "DEADLINE",
        }:
            if row[2].isdigit():
                # Slurm End has integer-second resolution. Round up conservatively.
                return float(row[2]) + 1
    raise RuntimeError("Prior allocation is not terminal or has no usable End timestamp")
