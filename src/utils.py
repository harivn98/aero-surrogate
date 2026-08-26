"""
Shared utility functions: farthest point sampling, point-cloud normalization,
regression metrics, and reproducibility helpers.
"""
import random
import numpy as np
import torch


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device(preferred: str = "cuda") -> torch.device:
    if preferred == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def farthest_point_sampling(points: np.ndarray, n_samples: int) -> np.ndarray:
    """
    Vectorized farthest point sampling (numpy, CPU).
    points: (N, 3) array of vertex coordinates.
    Returns indices of the n_samples selected points.
    Used at preprocessing time (once per mesh), so CPU speed is fine.
    """
    n = points.shape[0]
    if n <= n_samples:
        # not enough vertices -> sample with replacement
        return np.random.choice(n, n_samples, replace=True)

    selected = np.zeros(n_samples, dtype=np.int64)
    distances = np.full(n, np.inf)
    # start from a random point for variety across designs
    farthest = np.random.randint(0, n)
    for i in range(n_samples):
        selected[i] = farthest
        centroid = points[farthest]
        dist = np.sum((points - centroid) ** 2, axis=1)
        distances = np.minimum(distances, dist)
        farthest = int(np.argmax(distances))
    return selected


def normalize_point_cloud(points: np.ndarray) -> np.ndarray:
    """Center at centroid and scale to fit inside the unit sphere."""
    centroid = points.mean(axis=0, keepdims=True)
    points = points - centroid
    scale = np.max(np.linalg.norm(points, axis=1))
    if scale > 0:
        points = points / scale
    return points.astype(np.float32)


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """MAE, RMSE, R^2, and max absolute error for a scalar regression target."""
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()
    err = y_true - y_pred
    mae = np.mean(np.abs(err))
    rmse = np.sqrt(np.mean(err ** 2))
    ss_res = np.sum(err ** 2)
    ss_tot = np.sum((y_true - y_true.mean()) ** 2)
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    max_err = np.max(np.abs(err))
    return {"MAE": float(mae), "RMSE": float(rmse), "R2": float(r2), "MaxAbsErr": float(max_err)}
