"""Reproducibility utilities for deterministic RibonanzaNet folding and inference.

Call set_deterministic_mode() before any folding or model inference to ensure
reproducible results across runs. Without this, CuDNN non-deterministic ops
(e.g. atomicAdd in attention) produce different structures each run.

Note: deterministic mode may be ~10-20% slower due to CuDNN algorithm selection.
"""

import os
import random
import warnings

import numpy as np
import torch


def set_deterministic_mode(seed: int = 42, warn_only: bool = True) -> None:
    """Set all RNG seeds and enable deterministic PyTorch/CuDNN behaviour.

    Args:
        seed:      Integer seed for Python / NumPy / PyTorch / CUDA RNGs.
        warn_only: If True, operations that cannot be made deterministic will
                   emit a warning instead of raising an error. Set False to
                   hard-fail on any remaining non-deterministic op.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    # Disable CuDNN auto-tuner (benchmarks different algorithms per input shape,
    # which selects different kernels across runs).
    torch.backends.cudnn.benchmark = False

    # Force CuDNN to use deterministic algorithms.
    torch.backends.cudnn.deterministic = True

    # PyTorch >= 1.8: use_deterministic_algorithms raises/warns on non-det ops.
    try:
        torch.use_deterministic_algorithms(True, warn_only=warn_only)
    except TypeError:
        # Older PyTorch without warn_only parameter
        try:
            torch.use_deterministic_algorithms(True)
        except Exception:
            warnings.warn(
                "torch.use_deterministic_algorithms not available; "
                "CuDNN determinism only partially enforced."
            )

    # Required for deterministic scatter/gather ops on CUDA
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
