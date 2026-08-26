"""
Phase 3 - Train RegDGCNN to predict Cd from a point cloud.

Usage:
    python src/train.py --config config.yaml
"""
import argparse
import os
import time
import numpy as np
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader

from dataset import DrivAerPointCloudDataset
from model import RegDGCNN
from utils import get_device, regression_metrics, set_seed


def run_epoch(model, loader, optimizer, scaler, device, amp, train: bool, grad_clip=None):
    model.train(mode=train)
    criterion = nn.SmoothL1Loss()  # robust to outlier Cd values vs plain MSE
    total_loss = 0.0
    all_true, all_pred = [], []

    for pts, cd in loader:
        pts, cd = pts.to(device, non_blocking=True), cd.to(device, non_blocking=True)

        if train:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(train):
            with torch.autocast(device_type=device.type, enabled=amp):
                pred = model(pts)
                loss = criterion(pred, cd)

            if train:
                if amp:
                    scaler.scale(loss).backward()
                    if grad_clip:
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    if grad_clip:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                    optimizer.step()

        total_loss += loss.item() * pts.size(0)
        all_true.append(cd.detach().cpu().numpy())
        all_pred.append(pred.detach().cpu().numpy())

    all_true = np.concatenate(all_true)
    all_pred = np.concatenate(all_pred)
    metrics = regression_metrics(all_true, all_pred)
    metrics["loss"] = total_loss / len(loader.dataset)
    return metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, default="config.yaml")
    args = ap.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    set_seed(cfg["data"]["seed"])
    device = get_device(cfg["train"]["device"])
    print(f"Using device: {device}")

    splits_csv = os.path.join(os.path.dirname(cfg["data"]["labels_csv"]), "splits.csv")
    train_ds = DrivAerPointCloudDataset(cfg["data"]["processed_dir"], splits_csv, "train", augment=True)
    val_ds = DrivAerPointCloudDataset(cfg["data"]["processed_dir"], splits_csv, "val", augment=False)
    print(f"Train designs: {len(train_ds)} | Val designs: {len(val_ds)}")

    pin = device.type == "cuda"
    train_loader = DataLoader(train_ds, batch_size=cfg["train"]["batch_size"], shuffle=True,
                               num_workers=cfg["train"]["num_workers"], pin_memory=pin, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=cfg["train"]["batch_size"], shuffle=False,
                             num_workers=cfg["train"]["num_workers"], pin_memory=pin)

    model = RegDGCNN(k=cfg["model"]["k"], emb_dims=cfg["model"]["emb_dims"],
                      dropout=cfg["model"]["dropout"]).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["train"]["lr"],
                                   weight_decay=cfg["train"]["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg["train"]["epochs"])
    amp = cfg["train"]["amp"] and device.type == "cuda"
    scaler = torch.cuda.amp.GradScaler(enabled=amp)

    os.makedirs(cfg["train"]["checkpoint_dir"], exist_ok=True)
    best_val_mae = float("inf")
    patience_counter = 0
    history = []

    print("\nStarting training...\n")
    for epoch in range(1, cfg["train"]["epochs"] + 1):
        t0 = time.time()
        train_metrics = run_epoch(model, train_loader, optimizer, scaler, device, amp,
                                   train=True, grad_clip=cfg["train"]["grad_clip"])
        val_metrics = run_epoch(model, val_loader, optimizer, scaler, device, amp, train=False)
        scheduler.step()
        dt = time.time() - t0

        history.append({"epoch": epoch, **{f"train_{k}": v for k, v in train_metrics.items()},
                         **{f"val_{k}": v for k, v in val_metrics.items()}})

        if epoch % cfg["train"]["log_every"] == 0 or epoch == 1:
            print(f"[{epoch:3d}/{cfg['train']['epochs']}] "
                  f"train_loss={train_metrics['loss']:.4f} train_MAE={train_metrics['MAE']:.4f} | "
                  f"val_MAE={val_metrics['MAE']:.4f} val_R2={val_metrics['R2']:.3f} "
                  f"({dt:.1f}s)")

        if val_metrics["MAE"] < best_val_mae:
            best_val_mae = val_metrics["MAE"]
            patience_counter = 0
            torch.save({"model_state": model.state_dict(), "config": cfg, "epoch": epoch,
                        "val_mae": best_val_mae},
                       os.path.join(cfg["train"]["checkpoint_dir"], "best_model.pt"))
        else:
            patience_counter += 1
            if patience_counter >= cfg["train"]["early_stopping_patience"]:
                print(f"Early stopping at epoch {epoch} (no val improvement for "
                      f"{cfg['train']['early_stopping_patience']} epochs).")
                break

    import pandas as pd
    hist_path = os.path.join(cfg["train"]["checkpoint_dir"], "history.csv")
    pd.DataFrame(history).to_csv(hist_path, index=False)
    print(f"\nBest val MAE: {best_val_mae:.4f}")
    print(f"Best checkpoint: {cfg['train']['checkpoint_dir']}/best_model.pt")
    print(f"Training history: {hist_path}")


if __name__ == "__main__":
    main()
