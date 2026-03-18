from __future__ import annotations

from typing import List, Tuple

import numpy as np
import torch


def extract_poincare_events_numpy(t: np.ndarray, z: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    x = z[:, 0]
    y = z[:, 1]

    ts: List[float] = []
    rs: List[float] = []

    eps = 1e-12
    for i in range(len(t) - 1):
        x0, x1 = x[i], x[i + 1]
        y0, y1 = y[i], y[i + 1]
        if x0 < 0.0 and x1 >= 0.0 and y1 > 0.0 and abs(x1 - x0) > eps:
            alpha = -x0 / (x1 - x0)
            alpha = float(np.clip(alpha, 0.0, 1.0))
            tk = t[i] + alpha * (t[i + 1] - t[i])
            rk = y0 + alpha * (y1 - y0)
            ts.append(float(tk))
            rs.append(float(rk))

    return np.asarray(ts, dtype=np.float32), np.asarray(rs, dtype=np.float32)


def extract_poincare_events_torch(t: torch.Tensor, z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    if t.dim() != 1:
        raise ValueError("t must be 1D")
    if z.dim() != 2 or z.shape[1] != 2:
        raise ValueError("z must have shape (T, 2)")

    x0 = z[:-1, 0]
    x1 = z[1:, 0]
    y0 = z[:-1, 1]
    y1 = z[1:, 1]

    eps = 1e-12
    cross = (x0 < 0.0) & (x1 >= 0.0) & (y1 > 0.0) & (torch.abs(x1 - x0) > eps)
    if not torch.any(cross):
        empty = torch.empty(0, dtype=z.dtype, device=z.device)
        return empty, empty

    dt = t[1:] - t[:-1]
    alpha = (-x0[cross]) / (x1[cross] - x0[cross] + eps)
    alpha = torch.clamp(alpha, 0.0, 1.0)

    tk = t[:-1][cross] + alpha * dt[cross]
    rk = y0[cross] + alpha * (y1[cross] - y0[cross])
    return tk, rk


def poincare_loss_batch(
    pred_traj: torch.Tensor,
    true_traj: torch.Tensor,
    t: torch.Tensor,
    omega_t: float = 1.0,
    omega_r: float = 1.0,
    max_events: int = 8,
    mode: str = "global_k",
) -> tuple[torch.Tensor, int]:
    if pred_traj.shape != true_traj.shape:
        raise ValueError("pred_traj and true_traj must have the same shape")

    batch = pred_traj.shape[0]
    if mode not in {"global_k", "per_traj_mean"}:
        raise ValueError("mode must be one of {'global_k', 'per_traj_mean'}")

    losses: List[torch.Tensor] = []
    global_sum = pred_traj.new_tensor(0.0)
    matched_events = 0

    for b in range(batch):
        t_pred, r_pred = extract_poincare_events_torch(t, pred_traj[b])
        t_true, r_true = extract_poincare_events_torch(t, true_traj[b])

        k = min(t_pred.numel(), t_true.numel(), max_events)
        if k > 0:
            dt_abs = torch.abs(t_pred[:k] - t_true[:k])
            dr_abs = torch.abs(r_pred[:k] - r_true[:k])
            per_event = omega_t * dt_abs + omega_r * dr_abs
            global_sum = global_sum + torch.sum(per_event)
            losses.append(torch.mean(per_event))
            matched_events += int(k)

    if matched_events == 0:
        return pred_traj.new_tensor(0.0), 0

    if mode == "global_k":
        return global_sum / float(matched_events), matched_events
    return torch.mean(torch.stack(losses)), matched_events
