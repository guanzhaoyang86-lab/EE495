from __future__ import annotations

import torch
import torch.nn as nn

from .integrators import integrate_rk4


class MLP(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, hidden_dim: int, num_layers: int = 3):
        super().__init__()
        if num_layers < 2:
            raise ValueError("num_layers must be >= 2")

        layers = [nn.Linear(in_dim, hidden_dim), nn.Tanh()]
        for _ in range(num_layers - 2):
            layers.extend([nn.Linear(hidden_dim, hidden_dim), nn.Tanh()])
        layers.append(nn.Linear(hidden_dim, out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class SPParameterizedNODE(nn.Module):
    """Structure-preserving parameterized NODE.

    dx/dt = y
    dy/dt = -x + mu * y * psi_theta(x, y, mu)
    """

    def __init__(
        self,
        hidden_dim: int = 64,
        num_layers: int = 3,
        mu_mean: float = 1.0,
        mu_std: float = 1.0,
    ):
        super().__init__()
        self.psi = MLP(in_dim=3, out_dim=1, hidden_dim=hidden_dim, num_layers=num_layers)

        mu_std_safe = mu_std if abs(mu_std) > 1e-8 else 1.0
        self.register_buffer("mu_mean", torch.tensor([mu_mean], dtype=torch.float32))
        self.register_buffer("mu_std", torch.tensor([mu_std_safe], dtype=torch.float32))

    def normalize_mu(self, mu: torch.Tensor) -> torch.Tensor:
        if mu.dim() == 1:
            mu = mu.unsqueeze(-1)
        return (mu - self.mu_mean) / self.mu_std

    def forward(self, z: torch.Tensor, mu: torch.Tensor) -> torch.Tensor:
        if z.shape[-1] != 2:
            raise ValueError("State dimension must be 2 for Van der Pol system")
        if mu.dim() == 1:
            mu = mu.unsqueeze(-1)

        x = z[..., 0]
        y = z[..., 1]
        mu_norm = self.normalize_mu(mu)

        inp = torch.cat([x.unsqueeze(-1), y.unsqueeze(-1), mu_norm], dim=-1)
        psi = self.psi(inp).squeeze(-1)

        dx = y
        dy = -x + mu.squeeze(-1) * y * psi
        return torch.stack([dx, dy], dim=-1)

    def trajectory(self, z0: torch.Tensor, mu: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return integrate_rk4(self.forward, z0, mu, t)
