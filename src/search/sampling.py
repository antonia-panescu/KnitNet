"""Sampling controls for frozen GraphDenoiser experiments.

The default GraphDenoiser sampler couples four distinct choices:

* The reverse-process time grid.
* The clean nucleotide conditional.
* The stay-mask/commit hazard.
* The order in which sampled nucleotide decisions are accepted.

This module lets those choices be varied independently for sampler ablations. It is
deliberately model-light: it contains configuration, schedule construction, and clean
four-nucleotide support shaping.  The stay-mask probability is added by the
partial-state transition kernel, after the token distribution has been shaped.
"""

from __future__ import annotations

from typing import Callable

import torch

_TIME_GRIDS = {"linear_time", "uniform_mask_mass", "early_dense", "late_dense"}


def build_time_grid(
    *,
    noise: Callable[[torch.Tensor], tuple[torch.Tensor, torch.Tensor]],
    sampling_eps: float,
    num_steps: int,
    mode: str,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Construct a descending reverse-process grid from time one to epsilon."""

    if mode not in _TIME_GRIDS:
        raise ValueError(f"Unknown time-grid mode {mode!r}")
    if num_steps <= 0:
        raise ValueError("num_steps must be positive")
    if not 0.0 < sampling_eps < 1.0:
        raise ValueError("sampling_eps must be in (0, 1)")

    progress = torch.linspace(0.0, 1.0, num_steps + 1, device=device, dtype=dtype)
    if mode == "early_dense":
        progress = progress.square()
    elif mode == "late_dense":
        progress = 1.0 - (1.0 - progress).square()

    if mode != "uniform_mask_mass":
        result = 1.0 - progress * (1.0 - sampling_eps)
        result[0] = 1.0
        result[-1] = sampling_eps
        return result

    # Numerically invert the checkpoint's learned noise schedule.  This avoids
    # assuming that sigma(t) is linear while keeping the implementation valid
    # for every existing KnitNet checkpoint.
    lookup_time = torch.linspace(
        sampling_eps,
        1.0,
        4097,
        device=device,
        dtype=dtype,
    )
    sigma, _ = noise(lookup_time)
    mask_mass = 1.0 - torch.exp(-sigma)
    if torch.any(mask_mass[1:] < mask_mass[:-1]):
        raise ValueError("uniform_mask_mass requires a monotone noise schedule")
    desired = torch.linspace(
        float(mask_mass[-1].item()),
        float(mask_mass[0].item()),
        num_steps + 1,
        device=device,
        dtype=dtype,
    )
    ascending_desired = desired.flip(0)
    right = torch.searchsorted(mask_mass, ascending_desired).clamp(1, len(mask_mass) - 1)
    left = right - 1
    left_mass = mask_mass[left]
    right_mass = mask_mass[right]
    fraction = (ascending_desired - left_mass) / (right_mass - left_mass).clamp_min(1.0e-12)
    ascending_time = lookup_time[left] + fraction * (lookup_time[right] - lookup_time[left])
    result = ascending_time.flip(0)
    result[0] = 1.0
    result[-1] = sampling_eps
    return result
