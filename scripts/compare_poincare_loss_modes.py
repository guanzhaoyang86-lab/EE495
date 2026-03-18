#!/usr/bin/env python3
from __future__ import annotations

import argparse
import copy
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sp_pr_node.utils import ensure_dir, load_json, save_json


def load_config(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def save_yaml(path: Path, payload: Dict[str, Any]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(payload, f, sort_keys=False, allow_unicode=True)


def run_command(args: List[str]) -> None:
    print(" ".join(args))
    subprocess.run(args, check=True, cwd=ROOT)


def summarize_mode(mode: str, run_dir: Path) -> Dict[str, Any]:
    result_dir = run_dir / "results"
    metrics = load_json(result_dir / "eval_metrics.json")
    history = load_json(result_dir / "train_history.json")
    best_val = float(history["best_val"])

    out = {
        "mode": mode,
        "best_val": best_val,
        "test_in": metrics["test_in"],
        "test_ood": metrics["test_ood"],
        "paths": {
            "run_dir": str(run_dir),
            "best_ckpt": str(run_dir / "checkpoints" / "best.pt"),
            "eval_metrics": str(result_dir / "eval_metrics.json"),
        },
    }
    return out


def metric_diff(newer: Dict[str, Any], older: Dict[str, Any], split: str, key: str) -> float:
    return float(newer[split][key]) - float(older[split][key])


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare Poincare loss modes")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument(
        "--modes",
        nargs="+",
        default=["per_traj_mean", "global_k"],
        help="Loss modes to compare. Recommended order: legacy then strict.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        help="Override training/eval device for each run (default: cpu).",
    )
    parser.add_argument("--out_dir", type=str, default="results/poincare_mode_compare")
    parser.add_argument("--tag", type=str, default="")
    args = parser.parse_args()

    base_cfg = load_config(args.config)
    stamp = args.tag.strip() or datetime.now().strftime("%Y%m%d_%H%M%S")
    root_out = ensure_dir(Path(args.out_dir) / stamp)

    per_mode: Dict[str, Any] = {}
    for mode in args.modes:
        run_dir = ensure_dir(root_out / mode)
        cfg = copy.deepcopy(base_cfg)
        cfg.setdefault("training", {})
        cfg.setdefault("paths", {})
        cfg["training"]["poincare_loss_mode"] = mode
        cfg["training"]["device"] = args.device
        cfg["paths"]["checkpoint_dir"] = str(run_dir / "checkpoints")
        cfg["paths"]["result_dir"] = str(run_dir / "results")

        cfg_path = run_dir / "config.yaml"
        save_yaml(cfg_path, cfg)

        run_command([sys.executable, "scripts/train.py", "--config", str(cfg_path)])
        run_command(
            [
                sys.executable,
                "scripts/evaluate.py",
                "--config",
                str(cfg_path),
                "--ckpt",
                str(run_dir / "checkpoints" / "best.pt"),
            ]
        )
        per_mode[mode] = summarize_mode(mode, run_dir)

    summary: Dict[str, Any] = {"modes": per_mode, "diff": {}}
    if "per_traj_mean" in per_mode and "global_k" in per_mode:
        legacy = per_mode["per_traj_mean"]
        strict = per_mode["global_k"]
        summary["diff"] = {
            "best_val_global_minus_legacy": strict["best_val"] - legacy["best_val"],
            "test_in_traj_rmse_global_minus_legacy": metric_diff(strict, legacy, "test_in", "traj_rmse"),
            "test_ood_traj_rmse_global_minus_legacy": metric_diff(strict, legacy, "test_ood", "traj_rmse"),
            "test_in_poincare_dt_abs_global_minus_legacy": metric_diff(
                strict, legacy, "test_in", "poincare_dt_abs"
            ),
            "test_ood_poincare_dt_abs_global_minus_legacy": metric_diff(
                strict, legacy, "test_ood", "poincare_dt_abs"
            ),
            "test_in_poincare_dr_abs_global_minus_legacy": metric_diff(
                strict, legacy, "test_in", "poincare_dr_abs"
            ),
            "test_ood_poincare_dr_abs_global_minus_legacy": metric_diff(
                strict, legacy, "test_ood", "poincare_dr_abs"
            ),
        }

    save_json(root_out / "comparison_summary.json", summary)
    print(f"Saved comparison summary to {(root_out / 'comparison_summary.json').resolve()}")


if __name__ == "__main__":
    main()
