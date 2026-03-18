#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, Tuple

import torch
import torch.nn.functional as F
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sp_pr_node.data import build_loader
from sp_pr_node.model import SPParameterizedNODE
from sp_pr_node.poincare import poincare_loss_batch
from sp_pr_node.utils import ensure_dir, save_json, set_seed
from sp_pr_node.vdp import vdp_true_torch


def pick_device(device_cfg: str) -> torch.device:
    if device_cfg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_cfg)


def compute_batch_losses(
    model: SPParameterizedNODE,
    batch: Dict[str, torch.Tensor],
    t: torch.Tensor,
    cfg: Dict,
) -> Tuple[torch.Tensor, Dict[str, float], int]:
    z0 = batch["z0"]
    mu = batch["mu"]
    z_true = batch["z"]
    dz_true = batch["dz"]

    z_pred = model.trajectory(z0, mu, t)

    traj_loss = F.mse_loss(z_pred, z_true)

    bsz, seq_len, _ = z_true.shape
    z_flat = z_true.reshape(bsz * seq_len, 2)
    mu_flat = mu.unsqueeze(1).expand(-1, seq_len, -1).reshape(bsz * seq_len, 1)
    dz_pred = model(z_flat, mu_flat)
    vf_loss = F.mse_loss(dz_pred, dz_true.reshape(bsz * seq_len, 2))

    pr_loss, matched_events = poincare_loss_batch(
        pred_traj=z_pred,
        true_traj=z_true,
        t=t,
        omega_t=float(cfg["training"]["omega_t"]),
        omega_r=float(cfg["training"]["omega_r"]),
        max_events=int(cfg["training"]["max_events"]),
        mode=str(cfg["training"].get("poincare_loss_mode", "global_k")),
    )

    loss = (
        float(cfg["training"]["lambda_traj"]) * traj_loss
        + float(cfg["training"]["lambda_vf"]) * vf_loss
        + float(cfg["training"]["lambda_pr"]) * pr_loss
    )

    metrics = {
        "traj": float(traj_loss.detach().item()),
        "vf": float(vf_loss.detach().item()),
        "pr": float(pr_loss.detach().item()),
        "total": float(loss.detach().item()),
    }
    return loss, metrics, matched_events


@torch.no_grad()
def evaluate(
    model: SPParameterizedNODE,
    loader,
    t: torch.Tensor,
    cfg: Dict,
    device: torch.device,
) -> Dict[str, float]:
    model.eval()
    sums = {"traj": 0.0, "vf": 0.0, "pr": 0.0, "total": 0.0}
    n_batches = 0
    event_count = 0

    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        loss, metrics, matched_events = compute_batch_losses(model, batch, t, cfg)
        for k in sums:
            sums[k] += metrics[k]
        n_batches += 1
        event_count += matched_events

    if n_batches == 0:
        return {"traj": 0.0, "vf": 0.0, "pr": 0.0, "total": 0.0, "events": 0.0}

    return {
        "traj": sums["traj"] / n_batches,
        "vf": sums["vf"] / n_batches,
        "pr": sums["pr"] / n_batches,
        "total": sums["total"] / n_batches,
        "events": float(event_count),
    }


def load_config(path: str) -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train SP-PR-NODE")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(int(cfg["seed"]))

    device = pick_device(str(cfg["training"]["device"]))
    ckpt_dir = ensure_dir(cfg["paths"]["checkpoint_dir"])
    result_dir = ensure_dir(cfg["paths"]["result_dir"])

    train_ds, train_loader = build_loader(
        cfg["data"]["train_path"],
        batch_size=int(cfg["training"]["batch_size"]),
        shuffle=True,
    )
    _, val_loader = build_loader(
        cfg["data"]["val_path"],
        batch_size=int(cfg["training"]["batch_size"]),
        shuffle=False,
    )

    t = train_ds.t.to(device)
    mu_train = train_ds.mu.squeeze(-1)
    mu_mean = float(mu_train.mean().item())
    mu_std = float(mu_train.std().item())

    model = SPParameterizedNODE(
        hidden_dim=int(cfg["model"]["hidden_dim"]),
        num_layers=int(cfg["model"]["num_layers"]),
        mu_mean=mu_mean,
        mu_std=mu_std,
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg["training"]["lr"]),
        weight_decay=float(cfg["training"]["weight_decay"]),
    )

    best_val = float("inf")
    patience = int(cfg["training"]["early_stopping_patience"])
    min_delta = float(cfg["training"]["min_delta"])
    bad_epochs = 0

    history = []
    epochs = int(cfg["training"]["epochs"])
    log_every = int(cfg["training"]["log_every"])
    grad_clip = float(cfg["training"]["grad_clip"])

    print(f"Device: {device}")
    print(f"Train samples: {len(train_ds)} | Val samples: {len(val_loader.dataset)}")

    for epoch in range(1, epochs + 1):
        model.train()
        sums = {"traj": 0.0, "vf": 0.0, "pr": 0.0, "total": 0.0}
        n_batches = 0
        events = 0

        for batch in train_loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            optimizer.zero_grad()

            loss, metrics, matched_events = compute_batch_losses(model, batch, t, cfg)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

            for k in sums:
                sums[k] += metrics[k]
            n_batches += 1
            events += matched_events

        train_metrics = {k: v / max(1, n_batches) for k, v in sums.items()}
        train_metrics["events"] = float(events)
        val_metrics = evaluate(model, val_loader, t, cfg, device)

        row = {
            "epoch": epoch,
            "train": train_metrics,
            "val": val_metrics,
        }
        history.append(row)

        if epoch % log_every == 0 or epoch == 1:
            print(
                f"Epoch {epoch:04d} | "
                f"train_total={train_metrics['total']:.6f} "
                f"val_total={val_metrics['total']:.6f} "
                f"train_pr={train_metrics['pr']:.6f} "
                f"val_pr={val_metrics['pr']:.6f}"
            )

        if val_metrics["total"] < best_val - min_delta:
            best_val = val_metrics["total"]
            bad_epochs = 0
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "mu_mean": mu_mean,
                    "mu_std": mu_std,
                    "config": cfg,
                    "best_val": best_val,
                    "epoch": epoch,
                },
                ckpt_dir / "best.pt",
            )
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                print(f"Early stopping at epoch {epoch}")
                break

    torch.save(
        {
            "model_state": model.state_dict(),
            "mu_mean": mu_mean,
            "mu_std": mu_std,
            "config": cfg,
            "best_val": best_val,
            "epoch": history[-1]["epoch"] if history else 0,
        },
        ckpt_dir / "last.pt",
    )

    save_json(result_dir / "train_history.json", {"history": history, "best_val": best_val})
    print(f"Best validation total loss: {best_val:.6f}")
    print(f"Saved best checkpoint to {(ckpt_dir / 'best.pt').resolve()}")


if __name__ == "__main__":
    main()
