from __future__ import annotations

import torch

from sp_pr_node.integrators import integrate_rk4


def test_integrate_rk4_linear_system() -> None:
    # dz/dt = z, exact solution z(t)=z0*exp(t)
    def func(z: torch.Tensor, mu: torch.Tensor) -> torch.Tensor:
        _ = mu
        return z

    z0 = torch.tensor([[1.0, -2.0]], dtype=torch.float32)
    mu = torch.tensor([[0.0]], dtype=torch.float32)
    t = torch.linspace(0.0, 1.0, 101)

    traj = integrate_rk4(func, z0, mu, t)
    z_end = traj[:, -1, :]
    target = z0 * torch.exp(torch.tensor(1.0))

    assert torch.allclose(z_end, target, atol=1e-3)
