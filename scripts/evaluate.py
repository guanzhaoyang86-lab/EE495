#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Dict

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Keep matplotlib cache writable in sandboxed/CI environments.
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".mplconfig"))
os.environ.setdefault("XDG_CACHE_HOME", str(ROOT / ".cache"))
os.environ.setdefault("FC_CACHEDIR", str(ROOT / ".cache" / "fontconfig"))
(ROOT / ".mplconfig").mkdir(parents=True, exist_ok=True)
(ROOT / ".cache" / "fontconfig").mkdir(parents=True, exist_ok=True)

import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml

from sp_pr_node.data import build_loader
from sp_pr_node.metrics import poincare_metrics_numpy, trajectory_metrics, vector_field_mse
from sp_pr_node.model import SPParameterizedNODE
from sp_pr_node.utils import ensure_dir, save_json
from sp_pr_node.vdp import vdp_true_torch


def load_config(path: str) -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def pick_device(device_cfg: str) -> torch.device:
    if device_cfg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_cfg)


@torch.no_grad()
def rollout_dataset(model, dataset, device: torch.device):
    t = dataset.t.to(device)
    z = dataset.z.to(device)
    mu = dataset.mu.to(device)
    z0 = z[:, 0]

    pred = model.trajectory(z0, mu, t)

    seq_len = z.shape[1]
    z_flat = z.reshape(-1, 2)
    mu_flat = mu.unsqueeze(1).expand(-1, seq_len, -1).reshape(-1, 1)
    pred_dz = model(z_flat, mu_flat)
    true_dz = dataset.dz.to(device).reshape(-1, 2)

    return t.cpu().numpy(), z.cpu(), pred.cpu(), pred_dz.cpu(), true_dz.cpu()


def evaluate_split(model, dataset, device: torch.device) -> Dict[str, float]:
    t_np, z_true, z_pred, pred_dz, true_dz = rollout_dataset(model, dataset, device)

    traj = trajectory_metrics(z_pred, z_true)
    vf_mse = vector_field_mse(pred_dz, true_dz)
    pr = poincare_metrics_numpy(
        t=t_np,
        pred=z_pred.numpy(),
        target=z_true.numpy(),
        max_events=8,
    )

    out = {
        **traj,
        "vf_mse": vf_mse,
        **pr,
    }
    return out


def plot_examples(
    split_name: str,
    t_np: np.ndarray,
    z_true: torch.Tensor,
    z_pred: torch.Tensor,
    mu: torch.Tensor,
    out_dir: Path,
    num_samples: int,
) -> None:
    n = min(num_samples, z_true.shape[0])

    fig, axes = plt.subplots(nrows=n, ncols=2, figsize=(10, 3.5 * n), squeeze=False)
    for i in range(n):
        ax0 = axes[i, 0]
        ax1 = axes[i, 1]

        true_np = z_true[i].numpy()
        pred_np = z_pred[i].numpy()
        mui = float(mu[i].item())

        ax0.plot(true_np[:, 0], true_np[:, 1], label="True", linewidth=2)
        ax0.plot(pred_np[:, 0], pred_np[:, 1], "--", label="Pred", linewidth=2)
        ax0.set_title(f"{split_name} Phase (mu={mui:.2f})")
        ax0.set_xlabel("x")
        ax0.set_ylabel("y")
        ax0.grid(alpha=0.3)
        ax0.legend()

        ax1.plot(t_np, true_np[:, 0], label="x true", linewidth=2)
        ax1.plot(t_np, pred_np[:, 0], "--", label="x pred", linewidth=2)
        ax1.plot(t_np, true_np[:, 1], label="y true", linewidth=2)
        ax1.plot(t_np, pred_np[:, 1], "--", label="y pred", linewidth=2)
        ax1.set_title(f"{split_name} Time Series (mu={mui:.2f})")
        ax1.set_xlabel("t")
        ax1.grid(alpha=0.3)
        ax1.legend(ncol=2, fontsize=8)

    fig.tight_layout()
    fig.savefig(out_dir / f"{split_name}_examples.png", dpi=200)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate SP-PR-NODE")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--ckpt", type=str, default="checkpoints/best.pt")
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = pick_device(str(cfg["training"]["device"]))

    ckpt = torch.load(args.ckpt, map_location=device)
    model = SPParameterizedNODE(
        hidden_dim=int(cfg["model"]["hidden_dim"]),
        num_layers=int(cfg["model"]["num_layers"]),
        mu_mean=float(ckpt["mu_mean"]),
        mu_std=float(ckpt["mu_std"]),
    ).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    out_dir = ensure_dir(cfg["paths"]["result_dir"])

    split_paths = {
        "test_in": cfg["data"]["test_path"],
        "test_ood": cfg["data"]["test_ood_path"],
    }

    all_metrics = {}
    for name, p in split_paths.items():
        ds, _ = build_loader(p, batch_size=64, shuffle=False)
        metrics = evaluate_split(model, ds, device)
        all_metrics[name] = metrics

        t_np, z_true, z_pred, _, _ = rollout_dataset(model, ds, device)
        plot_examples(
            split_name=name,
            t_np=t_np,
            z_true=z_true,
            z_pred=z_pred,
            mu=ds.mu,
            out_dir=out_dir,
            num_samples=int(cfg["eval"]["plot_num_samples"]),
        )

    save_json(out_dir / "eval_metrics.json", all_metrics)
    print("Evaluation metrics:")
    for split, vals in all_metrics.items():
        print(split, vals)
    print(f"Saved outputs to {out_dir.resolve()}")


if __name__ == "__main__":
    main()
