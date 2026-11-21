"""Deterministic, read-only instrumentation for official DRAG subprocesses.

Python imports ``sitecustomize`` before executing DRAG.  This module does not
alter DRAG's policy, environment, or search transitions: it fixes the declared
replicate seed, fixes the Vienna model parameters, and records the complete
sequences that DRAG itself submits to ``RNA.fold``.  The parent adapter uses
those observations for solve-time and best-so-far accounting.
"""

from __future__ import annotations

import json
import os
import random
import time


_observations = os.environ.get("H131_DRAG_OBSERVATIONS")
if _observations:
    _seed = int(os.environ["H131_SEED"])
    _target_length = int(os.environ["H131_TARGET_LENGTH"])

    random.seed(_seed)

    import numpy as np

    np.random.seed(_seed % (2**32))

    import torch

    torch.manual_seed(_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(_seed)

    import RNA

    if RNA.__version__ != "2.6.4":
        raise RuntimeError(
            "DRAG requires ViennaRNA 2.6.4, observed " + RNA.__version__
        )
    RNA.params_load_RNA_Turner2004()
    RNA.cvar.temperature = 37.0
    RNA.cvar.dangles = 2

    _official_fold = RNA.fold

    def _observed_fold(sequence, *args, **kwargs):
        result = _official_fold(sequence, *args, **kwargs)
        normalized = str(sequence).upper().replace("T", "U")
        if len(normalized) == _target_length and not set(normalized) - set("ACGU"):
            structure, energy = result
            record = {
                "monotonic_seconds": time.monotonic(),
                "sequence": normalized,
                "predicted_structure": str(structure),
                "energy_kcal_mol": float(energy),
            }
            encoded = (json.dumps(record, sort_keys=True) + "\n").encode("utf-8")
            descriptor = os.open(
                _observations, os.O_APPEND | os.O_CREAT | os.O_WRONLY, 0o600
            )
            try:
                os.write(descriptor, encoded)
            finally:
                os.close(descriptor)
        return result

    RNA.fold = _observed_fold
