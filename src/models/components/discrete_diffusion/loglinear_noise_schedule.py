"""Loglinear noise schedule for MDLM-style discrete diffusion.

Implements the MDLM loglinear schedule:
  sigma(t) = -log(1 - (1 - eps) * t)
  dsigma_dt(t) = (1 - eps) / (1 - (1 - eps) * t)
"""

from __future__ import annotations

import torch
import torch.nn as nn


class LogLinearNoiseSchedule(nn.Module):
    """Loglinear noise schedule matching MDLM."""

    def __init__(self, eps: float = 1e-3) -> None:
        super().__init__()
        self.eps = eps

    def rate_noise(self, t: torch.Tensor) -> torch.Tensor:
        """Return dsigma/dt(t), the instantaneous noise rate."""
        return (1 - self.eps) / (1 - (1 - self.eps) * t)

    def total_noise(self, t: torch.Tensor) -> torch.Tensor:
        """Return sigma(t), the cumulative noise level."""
        return -torch.log1p(-(1 - self.eps) * t)

    def forward(self, t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return sigma(t) and dsigma_dt(t) for t in (0, 1]."""
        sigma = self.total_noise(t)
        dsigma_dt = self.rate_noise(t)
        return sigma, dsigma_dt
