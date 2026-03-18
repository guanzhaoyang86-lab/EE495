from __future__ import annotations

import torch

from sp_pr_node.model import SPParameterizedNODE


def test_structure_preserving_dx_equals_y() -> None:
    model = SPParameterizedNODE(hidden_dim=8, num_layers=3, mu_mean=1.0, mu_std=0.5)
    z = torch.tensor([[0.2, -1.3], [1.1, 0.7]], dtype=torch.float32)
    mu = torch.tensor([[1.0], [2.0]], dtype=torch.float32)

    dz = model(z, mu)
    assert torch.allclose(dz[:, 0], z[:, 1], atol=1e-7)
