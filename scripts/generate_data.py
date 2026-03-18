#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Iterable

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sp_pr_node.utils import ensure_dir, save_json, set_seed
from sp_pr_node.vdp import vdp_true_numpy


def integrate_vdp_rk4(z0: np.ndarray, mu: float, t: np.ndarray) -> np.ndarray:
    z = np.zeros((len(t), 2), dtype=np.float32)
    z[0] = z0.astype(np.float32)
    for i in range(len(t) - 1):
        dt = t[i + 1] - t[i]
        zi = z[i]
        k1 = vdp_true_numpy(zi, mu)
        k2 = vdp_true_numpy(zi + 0.5 * dt * k1, mu)
        k3 = vdp_true_numpy(zi + 0.5 * dt * k2, mu)
        k4 = vdp_true_numpy(zi + dt * k3, mu)
        z[i + 1] = zi + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    return z


def sample_initial_conditions(n: int, rng: np.random.Generator) -> np.ndarray:
    x = rng.uniform(-3.0, 3.0, size=n)
    y = rng.uniform(-3.0, 3.0, size=n)
    return np.stack([x, y], axis=-1).astype(np.float32)


def build_split(
    mus: Iterable[float],
    n_per_mu: int,
    t: np.ndarray,
    seed: int,
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    z_list = []
    dz_list = []
    mu_list = []

    for mu in mus:
        z0s = sample_initial_conditions(n_per_mu, rng)
        for z0 in z0s:
            z = integrate_vdp_rk4(z0=z0, mu=float(mu), t=t)
            dz = vdp_true_numpy(z, float(mu)).astype(np.float32)
            z_list.append(z)
            dz_list.append(dz)
            mu_list.append(float(mu))

    z_arr = np.stack(z_list, axis=0).astype(np.float32)
    dz_arr = np.stack(dz_list, axis=0).astype(np.float32)
    mu_arr = np.asarray(mu_list, dtype=np.float32)

    idx = rng.permutation(len(mu_arr))
    z_arr = z_arr[idx]
    dz_arr = dz_arr[idx]
    mu_arr = mu_arr[idx]

    return {
        "t": t.astype(np.float32),
        "z": z_arr,
        "dz": dz_arr,
        "mu": mu_arr,
    }


def save_split(path: Path, payload: dict[str, np.ndarray]) -> None:
    np.savez_compressed(path, **payload)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Van der Pol trajectory data")
    parser.add_argument("--out_dir", type=str, default="data/processed")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--t_end", type=float, default=20.0)
    parser.add_argument("--dt", type=float, default=0.1)
    parser.add_argument("--train_per_mu", type=int, default=20)
    parser.add_argument("--val_per_mu", type=int, default=6)
    parser.add_argument("--test_per_mu", type=int, default=6)
    args = parser.parse_args()

    set_seed(args.seed)
    out_dir = ensure_dir(args.out_dir)

    t = np.arange(0.0, args.t_end + 1e-12, args.dt, dtype=np.float64)

    train_mus = [0.5, 1.0, 1.5, 2.0]
    val_mus = [0.5, 1.0, 1.5, 2.0]
    test_in_mus = [0.5, 1.0, 1.5, 2.0]
    test_ood_mus = [0.75, 1.25, 1.75, 2.5]

    train = build_split(train_mus, args.train_per_mu, t, seed=args.seed + 1)
    val = build_split(val_mus, args.val_per_mu, t, seed=args.seed + 2)
    test_in = build_split(test_in_mus, args.test_per_mu, t, seed=args.seed + 3)
    test_ood = build_split(test_ood_mus, args.test_per_mu, t, seed=args.seed + 4)

    save_split(out_dir / "train.npz", train)
    save_split(out_dir / "val.npz", val)
    save_split(out_dir / "test_in.npz", test_in)
    save_split(out_dir / "test_ood.npz", test_ood)

    meta = {
        "seed": args.seed,
        "t_end": args.t_end,
        "dt": args.dt,
        "train_mus": train_mus,
        "val_mus": val_mus,
        "test_in_mus": test_in_mus,
        "test_ood_mus": test_ood_mus,
        "train_num": int(train["z"].shape[0]),
        "val_num": int(val["z"].shape[0]),
        "test_in_num": int(test_in["z"].shape[0]),
        "test_ood_num": int(test_ood["z"].shape[0]),
    }
    save_json(out_dir / "meta.json", meta)

    print(f"Saved data to {out_dir.resolve()}")
    print(meta)


if __name__ == "__main__":
    main()
