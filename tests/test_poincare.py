from __future__ import annotations

import numpy as np
import torch

from sp_pr_node.poincare import extract_poincare_events_numpy, poincare_loss_batch


def test_extract_poincare_events_numpy() -> None:
    t = np.array([0.0, 1.0, 2.0], dtype=np.float32)
    z = np.array(
        [
            [-1.0, 0.2],
            [1.0, 0.6],
            [2.0, 0.7],
        ],
        dtype=np.float32,
    )
    ts, rs = extract_poincare_events_numpy(t, z)
    assert len(ts) == 1
    assert np.isclose(ts[0], 0.5)
    assert np.isclose(rs[0], 0.4)


def test_poincare_loss_modes_global_k_vs_legacy() -> None:
    t = torch.tensor([0.0, 1.0, 2.0, 3.0, 4.0], dtype=torch.float32)

    true_traj = torch.tensor(
        [
            [[-1.0, 1.0], [1.0, 1.0], [2.0, 1.0], [3.0, 1.0], [4.0, 1.0]],
            [[-1.0, 1.0], [1.0, 1.0], [-1.0, 1.0], [1.0, 1.0], [2.0, 1.0]],
        ],
        dtype=torch.float32,
    )
    pred_traj = torch.tensor(
        [
            [[-1.0, 3.0], [3.0, 3.0], [4.0, 3.0], [5.0, 3.0], [6.0, 3.0]],
            [[-1.0, 1.2], [1.0, 1.2], [-1.0, 1.2], [1.0, 1.2], [2.0, 1.2]],
        ],
        dtype=torch.float32,
    )

    loss_global, k_global = poincare_loss_batch(
        pred_traj=pred_traj,
        true_traj=true_traj,
        t=t,
        omega_t=1.0,
        omega_r=1.0,
        max_events=8,
        mode="global_k",
    )
    loss_legacy, k_legacy = poincare_loss_batch(
        pred_traj=pred_traj,
        true_traj=true_traj,
        t=t,
        omega_t=1.0,
        omega_r=1.0,
        max_events=8,
        mode="per_traj_mean",
    )

    assert k_global == 3
    assert k_legacy == 3
    assert torch.allclose(loss_global, torch.tensor(2.65 / 3.0), atol=1e-6)
    assert torch.allclose(loss_legacy, torch.tensor((2.25 + 0.2) / 2.0), atol=1e-6)
