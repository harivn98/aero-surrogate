"""
Phase 5 - Design-space exploration demo (the customer-facing payoff).

We don't have the original CAD morphing tool used to generate DrivAerML, so
we can't morph a shape continuously ourselves. Instead we do the honest,
still-compelling version of this demo: take ONE geometric parameter (e.g. the
first numeric column in each design's geo_parameters_<i>.csv), sort all test
+ ood_test designs by that parameter's value, and plot:

    predicted Cd (from the trained surrogate) vs. parameter value
    overlaid with the real CFD ground-truth Cd for the same designs

This is exactly the plot a design-space-exploration tool like Neural
Concept's would produce for a "what happens to drag as I change parameter X"
question -- just built from existing morphs of that parameter rather than
freshly-generated ones.

Usage:
    python src/design_sweep.py --config config.yaml
"""
import argparse
import glob
import os
import numpy as np
import pandas as pd
import torch
import yaml
import matplotlib.pyplot as plt

from model import RegDGCNN
from utils import get_device


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, default="config.yaml")
    args = ap.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    device = get_device(cfg["train"]["device"])
    ckpt = torch.load(cfg["eval"]["checkpoint"], map_location=device)
    model = RegDGCNN(k=cfg["model"]["k"], emb_dims=cfg["model"]["emb_dims"],
                      dropout=cfg["model"]["dropout"]).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    raw_dir = cfg["data"]["raw_dir"]
    processed_dir = cfg["data"]["processed_dir"]
    splits_csv = os.path.join(raw_dir, "splits.csv")
    meta = pd.read_csv(cfg["data"]["labels_csv"])
    splits = pd.read_csv(splits_csv)
    meta = meta.merge(splits[["design_id", "split"]], on="design_id")

    # keep only designs with a parseable geo_parameters file, in test/ood_test
    rows = []
    param_name = None
    for _, row in meta[meta["split"].isin(["test", "ood_test"])].iterrows():
        gpath = row.get("geo_params_path", "")
        if not isinstance(gpath, str) or not os.path.exists(gpath):
            continue
        try:
            gdf = pd.read_csv(gpath)
            numeric_cols = gdf.select_dtypes("number").columns
            if len(numeric_cols) == 0:
                continue
            idx = cfg["sweep"]["parameter_index"]
            idx = min(idx, len(numeric_cols) - 1)
            param_name = numeric_cols[idx]
            param_val = float(gdf[param_name].iloc[0])
        except Exception:
            continue

        npy_path = os.path.join(processed_dir, f"{row['design_id']}.npy")
        if not os.path.exists(npy_path):
            continue
        rows.append({"design_id": row["design_id"], "param_val": param_val, "true_Cd": row["Cd"],
                      "npy_path": npy_path})

    if len(rows) < 3:
        print("Not enough designs with parseable geo_parameters files to build a sweep plot.")
        print("(This happens if geo_parameters_<i>.csv wasn't downloaded for enough runs -- "
              "re-run download_data.py, or lower --num-designs downloads' skip rate.)")
        return

    df = pd.DataFrame(rows).sort_values("param_val").reset_index(drop=True)

    preds = []
    with torch.no_grad():
        for _, row in df.iterrows():
            pts = np.load(row["npy_path"])
            pts_t = torch.from_numpy(pts.astype(np.float32)).unsqueeze(0).to(device)
            pred = model(pts_t).cpu().item()
            preds.append(pred)
    df["predicted_Cd"] = preds

    os.makedirs(cfg["eval"]["results_dir"], exist_ok=True)
    plt.figure(figsize=(7, 5))
    plt.plot(df["param_val"], df["predicted_Cd"], "o-", label="Surrogate prediction", color="tab:blue")
    plt.scatter(df["param_val"], df["true_Cd"], marker="x", s=70, color="tab:red",
                label="CFD ground truth", zorder=5)
    plt.xlabel(f"Geometric parameter: {param_name}")
    plt.ylabel("Drag coefficient (Cd)")
    plt.title("Design-space exploration: predicted vs. actual Cd\nacross existing morphs of one geometric parameter")
    plt.legend()
    plt.tight_layout()
    out_path = os.path.join(cfg["eval"]["results_dir"], "design_sweep.png")
    plt.savefig(out_path, dpi=150)
    plt.close()

    df.drop(columns=["npy_path"]).to_csv(os.path.join(cfg["eval"]["results_dir"], "design_sweep.csv"), index=False)
    mae = np.mean(np.abs(df["predicted_Cd"] - df["true_Cd"]))
    print(f"Design sweep over parameter '{param_name}', {len(df)} designs.")
    print(f"MAE on this sweep: {mae:.4f}")
    print(f"Plot saved to {out_path}")


if __name__ == "__main__":
    main()
