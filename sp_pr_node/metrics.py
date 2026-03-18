from __future__ import annotations

from typing import Dict

import numpy as np
import torch
import torch.nn.functional as F

from .poincare import extract_poincare_events_numpy


def trajectory_metrics(pred: torch.Tensor, target: torch.Tensor) -> Dict[str, float]:
    mse = F.mse_loss(pred, target).item()
    rmse = float(np.sqrt(mse))
    mae = F.l1_loss(pred, target).item()
    return {"traj_mse": mse, "traj_rmse": rmse, "traj_mae": mae}


def vector_field_mse(pred_dz: torch.Tensor, true_dz: torch.Tensor) -> float:
    return F.mse_loss(pred_dz, true_dz).item()


def poincare_metrics_numpy(
    t: np.ndarray,
    pred: np.ndarray,
    target: np.ndarray,
    max_events: int = 8,
) -> Dict[str, float]:
    dt_errors = []
    dr_errors = []
    matches = 0

    for i in range(pred.shape[0]):
        tp, rp = extract_poincare_events_numpy(t, pred[i])
        tt, rt = extract_poincare_events_numpy(t, target[i])
        k = min(len(tp), len(tt), max_events)
        if k > 0:
            dt_errors.append(np.mean(np.abs(tp[:k] - tt[:k])))
            dr_errors.append(np.mean(np.abs(rp[:k] - rt[:k])))
            matches += k

    if len(dt_errors) == 0:
        return {
            "poincare_dt_abs": float("nan"),
            "poincare_dr_abs": float("nan"),
            "poincare_matched_events": 0.0,
        }

    return {
        "poincare_dt_abs": float(np.mean(dt_errors)),
        "poincare_dr_abs": float(np.mean(dr_errors)),
        "poincare_matched_events": float(matches),
    }
