"""
Downloads a subset of the DrivAerML dataset (Hugging Face: neashton/drivaerml).

Why DrivAerML and not the full DrivAerNet++ (8,150 designs / 39 TB):
  - DrivAerNet++ full geometry+CFD set is only distributed via Globus from
    Harvard Dataverse and is far too large for a laptop.
  - DrivAerML is public, gated-login-free, and each run exposes a direct
    HTTPS URL for just the STL mesh + force/moment CSV (no need to download
    the ~50GB volume field or ~500MB boundary VTU per run).
  - 500 total runs, license CC-BY-SA-4.0.

This script downloads, for each of the first `--num-designs` runs:
  - drivaer_<i>.stl          (~130-140 MB geometry)
  - force_mom_<i>.csv        (drag/lift coefficients, time-averaged)
  - geo_parameters_<i>.csv   (the 26-ish morphing parameters for that design)

and builds a single combined labels CSV at data/raw/aero_metadata.csv.

Usage:
    python src/download_data.py --num-designs 150 --out-dir data/raw
    python src/download_data.py --num-designs 150 --start 1   # runs 1..150
"""
import argparse
import csv
import os
import sys
import time
import requests
from tqdm import tqdm

BASE_URL = "https://huggingface.co/datasets/neashton/drivaerml/resolve/main"

# Runs known to be missing from the public release as of the last dataset
# update (see the HF dataset card "version history"). Skipped automatically.
KNOWN_MISSING_RUNS = {167, 211, 218, 221, 248, 282, 291, 295, 316, 325, 329, 364, 370, 376, 403, 473}


def download_file(url: str, dest_path: str, max_retries: int = 3) -> bool:
    if os.path.exists(dest_path) and os.path.getsize(dest_path) > 0:
        return True  # already downloaded, resume-friendly
    for attempt in range(max_retries):
        try:
            with requests.get(url, stream=True, timeout=60) as r:
                if r.status_code == 404:
                    return False
                r.raise_for_status()
                total = int(r.headers.get("content-length", 0))
                tmp_path = dest_path + ".part"
                with open(tmp_path, "wb") as f, tqdm(
                    total=total, unit="B", unit_scale=True, desc=os.path.basename(dest_path), leave=False
                ) as pbar:
                    for chunk in r.iter_content(chunk_size=1024 * 1024):
                        f.write(chunk)
                        pbar.update(len(chunk))
                os.rename(tmp_path, dest_path)
            return True
        except (requests.RequestException, IOError) as e:
            print(f"  retry {attempt + 1}/{max_retries} for {url}: {e}")
            time.sleep(3)
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--num-designs", type=int, default=150,
                     help="How many DrivAerML runs to download (max 500). "
                          "~135MB STL per run -> 150 runs is roughly 20GB.")
    ap.add_argument("--start", type=int, default=1, help="First run index (1-500)")
    ap.add_argument("--out-dir", type=str, default="data/raw")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    rows = []
    run_ids = []
    i = args.start
    while len(run_ids) < args.num_designs and i <= 500:
        if i not in KNOWN_MISSING_RUNS:
            run_ids.append(i)
        i += 1

    print(f"Downloading {len(run_ids)} DrivAerML runs into {args.out_dir}/ ...")
    for run_i in tqdm(run_ids, desc="Runs"):
        run_dir = os.path.join(args.out_dir, f"run_{run_i}")
        os.makedirs(run_dir, exist_ok=True)

        stl_url = f"{BASE_URL}/run_{run_i}/drivaer_{run_i}.stl"
        force_url = f"{BASE_URL}/run_{run_i}/force_mom_{run_i}.csv"
        geo_url = f"{BASE_URL}/run_{run_i}/geo_parameters_{run_i}.csv"

        stl_path = os.path.join(run_dir, f"drivaer_{run_i}.stl")
        force_path = os.path.join(run_dir, f"force_mom_{run_i}.csv")
        geo_path = os.path.join(run_dir, f"geo_parameters_{run_i}.csv")

        ok_stl = download_file(stl_url, stl_path)
        ok_force = download_file(force_url, force_path)
        ok_geo = download_file(geo_url, geo_path)

        if not (ok_stl and ok_force):
            print(f"  [skip] run_{run_i}: missing STL or force/moment file")
            continue

        cd = extract_cd(force_path)
        if cd is None:
            print(f"  [skip] run_{run_i}: could not parse Cd from {force_path}")
            continue

        rows.append({"design_id": f"run_{run_i}", "stl_path": stl_path,
                      "geo_params_path": geo_path if ok_geo else "", "Cd": cd})

    # write combined metadata CSV consumed by preprocess.py
    meta_path = os.path.join(args.out_dir, "aero_metadata.csv")
    with open(meta_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["design_id", "stl_path", "geo_params_path", "Cd"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nDone. {len(rows)}/{len(run_ids)} designs downloaded successfully.")
    print(f"Metadata written to {meta_path}")


def extract_cd(force_csv_path: str):
    """
    force_mom_<i>.csv columns vary slightly by dataset version; we look for a
    drag-coefficient-like column (cd / Cd / cd_total) robustly.
    """
    import pandas as pd
    try:
        df = pd.read_csv(force_csv_path)
    except Exception:
        return None
    candidates = [c for c in df.columns if c.strip().lower() in ("cd", "cd_total", "cd_avg", "drag_coefficient")]
    if not candidates:
        # fall back: any column containing 'cd'
        candidates = [c for c in df.columns if "cd" in c.strip().lower()]
    if not candidates:
        return None
    val = df[candidates[0]].iloc[-1] if len(df) > 1 else df[candidates[0]].iloc[0]
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


if __name__ == "__main__":
    main()
