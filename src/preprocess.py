"""
Phase 2 - Preprocessing.

For every design in data/raw/aero_metadata.csv:
  1. Load the STL mesh with trimesh.
  2. Sample points on the mesh SURFACE (area-weighted) -- this gives a much
     more uniform, shape-representative cloud than just using raw vertices,
     which is important since STL vertex density varies a lot across a car
     body (e.g. dense around mirrors, sparse on flat panels).
  3. Farthest-point-sample down to a fixed `num_points` for a fixed-size
     tensor the network can batch.
  4. Normalize: center at centroid, scale into the unit sphere.
  5. Save as a single float32 .npy file per design.

Then builds a train/val/test split by design ID (never by point) and writes
split CSVs. A `--holdout-fraction` of designs with the most extreme values of
one geometric parameter (rear slant angle by default, if geo_parameters files
are present) are pulled OUT of train/val entirely and put in a separate
"ood_test" split, to mimic the generalization test the project spec asks for.

Usage:
    python src/preprocess.py --config config.yaml
"""
import argparse
import os
import numpy as np
import pandas as pd
import trimesh
import yaml
from tqdm import tqdm

from utils import farthest_point_sampling, normalize_point_cloud, set_seed


def sample_mesh_surface(mesh: trimesh.Trimesh, num_points: int, oversample: int = 4) -> np.ndarray:
    """Area-weighted surface sampling, then FPS down to num_points for even coverage."""
    n_over = min(num_points * oversample, 60000)  # cap for speed/RAM
    try:
        pts, _ = trimesh.sample.sample_surface(mesh, n_over)
    except Exception:
        # fall back to raw vertices if the mesh has sampling issues (non-watertight etc.)
        pts = np.asarray(mesh.vertices)
        if len(pts) < num_points:
            idx = np.random.choice(len(pts), num_points, replace=True)
            return pts[idx]
    idx = farthest_point_sampling(pts, num_points)
    return pts[idx]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, default="config.yaml")
    args = ap.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    set_seed(cfg["data"]["seed"])
    meta = pd.read_csv(cfg["data"]["labels_csv"])
    meta = meta.dropna(subset=["Cd"]).reset_index(drop=True)

    processed_dir = cfg["data"]["processed_dir"]
    os.makedirs(processed_dir, exist_ok=True)
    num_points = cfg["data"]["num_points"]

    ok_rows = []
    print(f"Preprocessing {len(meta)} designs -> {num_points}-point clouds ...")
    for _, row in tqdm(meta.iterrows(), total=len(meta)):
        design_id = row["design_id"]
        out_path = os.path.join(processed_dir, f"{design_id}.npy")
        if not os.path.exists(out_path):
            try:
                mesh = trimesh.load(row["stl_path"], force="mesh")
                pts = sample_mesh_surface(mesh, num_points)
                pts = normalize_point_cloud(pts)
                np.save(out_path, pts.astype(np.float32))
            except Exception as e:
                print(f"  [skip] {design_id}: {e}")
                continue
        ok_rows.append(row)

    meta_ok = pd.DataFrame(ok_rows).reset_index(drop=True)

    # ---- generalization holdout, based on a geometric parameter if available ----
    ood_ids = set()
    holdout_frac = 0.15
    param_col = None
    if "geo_params_path" in meta_ok.columns and meta_ok["geo_params_path"].notna().any():
        param_values = {}
        for _, row in meta_ok.iterrows():
            p = row.get("geo_params_path", "")
            if isinstance(p, str) and os.path.exists(p):
                try:
                    gdf = pd.read_csv(p)
                    # use the first numeric parameter column as the generalization axis
                    numeric_cols = gdf.select_dtypes("number").columns
                    if len(numeric_cols) > 0:
                        param_values[row["design_id"]] = float(gdf[numeric_cols[0]].iloc[0])
                        param_col = numeric_cols[0]
                except Exception:
                    pass
        if len(param_values) > 10:
            sorted_ids = sorted(param_values, key=param_values.get)
            n_hold = int(len(sorted_ids) * holdout_frac)
            # hold out the most EXTREME values (both tails) as an out-of-distribution test
            ood_ids = set(sorted_ids[: n_hold // 2] + sorted_ids[-(n_hold - n_hold // 2):])

    remaining = meta_ok[~meta_ok["design_id"].isin(ood_ids)].sample(frac=1.0, random_state=cfg["data"]["seed"])
    n = len(remaining)
    n_val = int(n * cfg["data"]["val_fraction"])
    n_test = int(n * cfg["data"]["test_fraction"])

    val_ids = set(remaining["design_id"].iloc[:n_val])
    test_ids = set(remaining["design_id"].iloc[n_val:n_val + n_test])
    train_ids = set(remaining["design_id"].iloc[n_val + n_test:])

    def split_of(design_id):
        if design_id in ood_ids:
            return "ood_test"
        if design_id in val_ids:
            return "val"
        if design_id in test_ids:
            return "test"
        return "train"

    meta_ok["split"] = meta_ok["design_id"].apply(split_of)
    split_path = os.path.join(os.path.dirname(cfg["data"]["labels_csv"]), "splits.csv")
    meta_ok[["design_id", "Cd", "split"]].to_csv(split_path, index=False)

    print("\nSplit summary:")
    print(meta_ok["split"].value_counts())
    if param_col is not None:
        print(f"(Generalization holdout 'ood_test' built from parameter column: {param_col})")
    print(f"\nWrote {split_path}")
    print(f"Point clouds written to {processed_dir}/")


if __name__ == "__main__":
    main()
