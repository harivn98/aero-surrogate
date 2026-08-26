"""
PyTorch Dataset that loads precomputed point clouds (data/processed/<id>.npy)
and their Cd label (data/raw/splits.csv), for a given split.
"""
import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


class DrivAerPointCloudDataset(Dataset):
    def __init__(self, processed_dir: str, splits_csv: str, split: str, augment: bool = False):
        df = pd.read_csv(splits_csv)
        self.df = df[df["split"] == split].reset_index(drop=True)
        self.processed_dir = processed_dir
        self.augment = augment
        if len(self.df) == 0:
            raise ValueError(f"No designs found for split='{split}' in {splits_csv}")

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        pts = np.load(os.path.join(self.processed_dir, f"{row['design_id']}.npy"))  # (N, 3)

        if self.augment:
            # light augmentation for the training split only: small rotation about
            # the vertical (z) axis + small jitter. Keeps physical plausibility
            # (cars stay upright) while adding some robustness.
            theta = np.random.uniform(0, 2 * np.pi) * 0.15  # small angle
            c, s = np.cos(theta), np.sin(theta)
            rot = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float32)
            pts = pts @ rot.T
            pts = pts + np.random.normal(0, 0.01, pts.shape).astype(np.float32)

        pts_t = torch.from_numpy(pts.astype(np.float32))          # (N, 3)
        cd_t = torch.tensor(float(row["Cd"]), dtype=torch.float32)
        return pts_t, cd_t
