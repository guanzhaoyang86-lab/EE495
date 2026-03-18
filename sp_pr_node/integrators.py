from __future__ import annotations

import torch


def rk4_step(func, z: torch.Tensor, mu: torch.Tensor, dt: torch.Tensor) -> torch.Tensor:
    k1 = func(z, mu)
    k2 = func(z + 0.5 * dt * k1, mu)
    k3 = func(z + 0.5 * dt * k2, mu)
    k4 = func(z + dt * k3, mu)
    return z + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def integrate_rk4(func, z0: torch.Tensor, mu: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    if t.dim() != 1:
        raise ValueError("t must be a 1D tensor of time stamps")
    if z0.dim() != 2:
        raise ValueError("z0 must have shape (batch, state_dim)")

    z = z0
    traj = [z0]
    for i in range(t.numel() - 1):
        dt = t[i + 1] - t[i]
        z = rk4_step(func, z, mu, dt)
        traj.append(z)
    return torch.stack(traj, dim=1)
