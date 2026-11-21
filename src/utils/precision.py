"""Floating-point precision constants and a finite-value helper.

``finite_or`` is used by the training module. ``TRAIN_PRECISION`` records the Lightning
Trainer precision set by ``trainer.precision`` in ``configs/train_rna.yaml``.
"""

import torch

# Lightning Trainer precision. configs/train_rna.yaml sets the value used for training.
TRAIN_PRECISION = "bf16-mixed"

# fp32 matmul precision applied by configure_runtime(). "high" selects TF32 on GPUs
# that support it. src/train.py sets its own matmul precision.
MATMUL_PRECISION = "high"


def configure_runtime() -> None:
    """Set the fp32 matmul precision to ``MATMUL_PRECISION`` when CUDA is available."""
    if torch.cuda.is_available():
        torch.set_float32_matmul_precision(MATMUL_PRECISION)


def finite_or(x: torch.Tensor, fallback: float) -> torch.Tensor:
    """Return x if all-finite, else a tensor of ``fallback`` with x's shape/dtype/device.

    Single replacement for the ad-hoc isnan/isinf->constant blocks. Under bf16 this
    is effectively a no-op. It remains as a cheap last-resort guard against bad data.
    """
    return x if torch.isfinite(x).all() else torch.full_like(x, fallback)
