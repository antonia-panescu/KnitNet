#!/usr/bin/env python3
"""Transparent RNAfold proxy used only to observe official SentRNA folds."""

import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time


def main() -> int:
    """Forward stdin to the real RNAfold binary and record its parsed fold output."""
    real = Path(os.environ["H131_REAL_RNAFOLD"]).resolve()
    observations = Path(os.environ["H131_SENTRNA_FOLDS"]).resolve()
    payload = sys.stdin.read()
    completed = subprocess.run(
        [str(real), *sys.argv[1:]], input=payload, universal_newlines=True,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
    )
    sys.stdout.write(completed.stdout)
    sys.stdout.flush()
    if completed.returncode:
        return completed.returncode
    sequence = next((line.strip().upper().replace("T", "U") for line in payload.splitlines() if line.strip()), "")
    lines = [line.strip() for line in completed.stdout.splitlines() if line.strip()]
    match = re.match(r"^([.()]+)\s+\(\s*([-+0-9.eE]+)\s*\)$", lines[-1] if lines else "")
    if not match:
        raise RuntimeError("SentRNA proxy could not parse RNAfold output")
    record = {
        "monotonic_seconds": time.monotonic(),
        "sequence": sequence,
        "predicted_structure": match.group(1),
        "energy_kcal_mol": float(match.group(2)),
    }
    observations.parent.mkdir(parents=True, exist_ok=True)
    with observations.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, sort_keys=True, allow_nan=False) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
