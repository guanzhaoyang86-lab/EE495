from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


class VDPDataset(Dataset):
    def __init__(self, npz_path: str | Path):
        payload = np.load(npz_path)
        self.t = torch.from_numpy(payload["t"]).float()
        self.z = torch.from_numpy(payload["z"]).float()
        self.mu = torch.from_numpy(payload["mu"]).float().unsqueeze(-1)
        self.dz = torch.from_numpy(payload["dz"]).float()

    def __len__(self) -> int:
        return self.z.shape[0]

    def __getitem__(self, idx: int):
        z_traj = self.z[idx]
        return {
            "z0": z_traj[0],
            "mu": self.mu[idx],
            "z": z_traj,
            "dz": self.dz[idx],
        }


def build_loader(npz_path: str | Path, batch_size: int, shuffle: bool) -> Tuple[VDPDataset, DataLoader]:
    ds = VDPDataset(npz_path)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=shuffle)
    return ds, loader
