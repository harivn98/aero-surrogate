"""
Phase 4 - Evaluation.

- Test-set MAE / RMSE / R^2 for Cd prediction.
- Generalization test on the held-out "ood_test" split (extreme morphs of the
  chosen geometric parameter that never appeared in train/val).
- Per-shape inference time vs. a stated typical CFD runtime, which is the
  core value-proposition number for this whole project.
- Saves a predicted-vs-actual scatter plot and the training curves.

Usage:
    python src/evaluate.py --config config.yaml
"""
import argparse
import json
import os
import time
import numpy as np
import pandas as pd
import torch
import yaml
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader

from dataset import DrivAerPointCloudDataset
from model import RegDGCNN
from utils import get_device, regression_metrics

# Typical wall-clock time for one RANS CFD run of a car body on a modern
# workstation/HPC node, per the DrivAerNet/DrivAerML papers and common
# industry practice. Used only for the illustrative speed-up comparison.
TYPICAL_CFD_HOURS = 4.0


def evaluate_split(model, loader, device) -> dict:
    model.eval()
    all_true, all_pred = [], []
    with torch.no_grad():
        for pts, cd in loader:
            pts = pts.to(device)
            pred = model(pts).cpu().numpy()
            all_true.append(cd.numpy())
            all_pred.append(pred)
    all_true = np.concatenate(all_true)
    all_pred = np.concatenate(all_pred)
    return regression_metrics(all_true, all_pred), all_true, all_pred


def benchmark_inference_time(model, sample_pts: torch.Tensor, device, n_runs: int = 50) -> float:
    """Returns mean single-shape inference latency in milliseconds."""
    model.eval()
    sample_pts = sample_pts.unsqueeze(0).to(device)  # (1, N, 3)
    with torch.no_grad():
        for _ in range(5):  # warmup
            model(sample_pts)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(n_runs):
            model(sample_pts)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t1 = time.time()
    return (t1 - t0) / n_runs * 1000.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, default="config.yaml")
    args = ap.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    device = get_device(cfg["train"]["device"])
    os.makedirs(cfg["eval"]["results_dir"], exist_ok=True)

    ckpt = torch.load(cfg["eval"]["checkpoint"], map_location=device)
    model = RegDGCNN(k=cfg["model"]["k"], emb_dims=cfg["model"]["emb_dims"],
                      dropout=cfg["model"]["dropout"]).to(device)
    model.load_state_dict(ckpt["model_state"])
    print(f"Loaded checkpoint from epoch {ckpt['epoch']} (val MAE {ckpt['val_mae']:.4f})")

    splits_csv = os.path.join(os.path.dirname(cfg["data"]["labels_csv"]), "splits.csv")

    results = {}
    for split_name in ["test", "ood_test"]:
        try:
            ds = DrivAerPointCloudDataset(cfg["data"]["processed_dir"], splits_csv, split_name)
        except ValueError:
            print(f"(no designs in split '{split_name}', skipping)")
            continue
        loader = DataLoader(ds, batch_size=cfg["train"]["batch_size"], shuffle=False)
        metrics, y_true, y_pred = evaluate_split(model, loader, device)
        results[split_name] = metrics
        print(f"\n[{split_name}] n={len(ds)}  MAE={metrics['MAE']:.4f}  "
              f"RMSE={metrics['RMSE']:.4f}  R2={metrics['R2']:.3f}")

        plt.figure(figsize=(5, 5))
        lims = [min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())]
        plt.plot(lims, lims, "k--", alpha=0.5, label="perfect prediction")
        plt.scatter(y_true, y_pred, alpha=0.6, edgecolor="k", linewidth=0.3)
        plt.xlabel("CFD ground-truth Cd")
        plt.ylabel("Predicted Cd")
        plt.title(f"RegDGCNN Cd prediction -- {split_name} split (n={len(ds)})\nMAE={metrics['MAE']:.4f}  R2={metrics['R2']:.3f}")
        plt.tight_layout()
        plt.savefig(os.path.join(cfg["eval"]["results_dir"], f"pred_vs_true_{split_name}.png"), dpi=150)
        plt.close()

    # ---- inference-time benchmark (the core value-prop number) ----
    ds_test = DrivAerPointCloudDataset(cfg["data"]["processed_dir"], splits_csv, "test")
    sample_pts, _ = ds_test[0]
    latency_ms = benchmark_inference_time(model, sample_pts, device)
    speedup = (TYPICAL_CFD_HOURS * 3600 * 1000) / latency_ms
    print(f"\nInference latency: {latency_ms:.2f} ms/shape on {device}")
    print(f"Typical RANS CFD run assumed: {TYPICAL_CFD_HOURS} h")
    print(f"=> ~{speedup:,.0f}x faster than CFD for a single Cd estimate")
    results["inference_latency_ms"] = latency_ms
    results["assumed_cfd_hours"] = TYPICAL_CFD_HOURS
    results["approx_speedup_factor"] = speedup

    # ---- training curve plot, if history exists ----
    hist_path = os.path.join(cfg["train"]["checkpoint_dir"], "history.csv")
    if os.path.exists(hist_path):
        hist = pd.read_csv(hist_path)
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        axes[0].plot(hist["epoch"], hist["train_loss"], label="train")
        axes[0].plot(hist["epoch"], hist["val_loss"], label="val")
        axes[0].set_xlabel("epoch"); axes[0].set_ylabel("SmoothL1 loss"); axes[0].legend(); axes[0].set_title("Loss")

        axes[1].plot(hist["epoch"], hist["train_MAE"], label="train")
        axes[1].plot(hist["epoch"], hist["val_MAE"], label="val")
        axes[1].set_xlabel("epoch"); axes[1].set_ylabel("MAE (Cd)"); axes[1].legend(); axes[1].set_title("MAE")
        plt.tight_layout()
        plt.savefig(os.path.join(cfg["eval"]["results_dir"], "training_curves.png"), dpi=150)
        plt.close()

    with open(os.path.join(cfg["eval"]["results_dir"], "metrics.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nAll results written to {cfg['eval']['results_dir']}/")


if __name__ == "__main__":
    main()
