from __future__ import annotations

import numpy as np
import torch


def vdp_true_numpy(z: np.ndarray, mu: float) -> np.ndarray:
    x = z[..., 0]
    y = z[..., 1]
    dx = y
    dy = mu * (1.0 - x * x) * y - x
    return np.stack([dx, dy], axis=-1)


def vdp_true_torch(z: torch.Tensor, mu: torch.Tensor) -> torch.Tensor:
    if mu.dim() == z.dim() - 1:
        mu = mu.unsqueeze(-1)
    x = z[..., 0]
    y = z[..., 1]
    mu_flat = mu.squeeze(-1)
    dx = y
    dy = mu_flat * (1.0 - x * x) * y - x
    return torch.stack([dx, dy], dim=-1)
