# 3D Deep-Learning Aerodynamic Surrogate Model for Car Bodies

Point cloud in → predicted drag coefficient (Cd) out, in milliseconds instead
of hours of CFD. A portfolio reproduction of the DrivAerNet / RegDGCNN
benchmark workflow (the same workflow Neural Concept's platform runs in
production), built end-to-end: download → preprocess → train → evaluate →
design-space-exploration demo → interactive app.

Tuned specifically for this machine:

| | |
|---|---|
| CPU | Intel Core i9-13980HX |
| GPU | NVIDIA RTX 4070 Laptop, **8 GB VRAM** |
| RAM | 16 GB |
| OS | Windows (64-bit) |

All batch sizes, point-cloud resolution, and dataset size in `config.yaml`
are chosen to fit comfortably in 8 GB VRAM. If you hit an out-of-memory
error anyway, see **Troubleshooting** at the bottom.

---

## 1. Project layout

```
aero-surrogate/
├── config.yaml            # single source of truth for every script
├── requirements.txt
├── README.md               (this file)
├── src/
│   ├── download_data.py    # Phase 1 - fetch a subset of DrivAerML
│   ├── preprocess.py       # Phase 2 - mesh -> point cloud, splits
│   ├── model.py             # Phase 3 - RegDGCNN (pure PyTorch, no PyG needed)
│   ├── dataset.py           # PyTorch Dataset for the processed point clouds
│   ├── train.py             # Phase 3 - training loop
│   ├── evaluate.py          # Phase 4 - metrics, plots, inference-time benchmark
│   ├── design_sweep.py      # Phase 5 - design-space exploration plot
│   └── app_demo.py          # Phase 6 - Streamlit interactive demo
├── data/
│   ├── raw/                 # downloaded STL meshes + label CSVs land here
│   └── processed/           # preprocessed .npy point clouds land here
├── checkpoints/             # best_model.pt + training history land here
└── results/                 # all plots + metrics.json land here
```

You already have all the `src/*.py` files and `config.yaml` — this README
is the missing piece that ties them together and tells you exactly what to
download and which commands to run, in order.

---

## 2. Which dataset, and why

**Dataset used: DrivAerML** (Hugging Face: `neashton/drivaerml`)
https://huggingface.co/datasets/neashton/drivaerml

Not the full DrivAerNet++ (8,150 designs / ~39 TB, Globus-only distribution
from Harvard Dataverse) — that's not realistically downloadable on a laptop.
DrivAerML is the right substitute for this project because it is:

- Public, no login/gating, direct HTTPS per-file URLs
- 500 parametrically-morphed variants of the DrivAer notchback body, each
  with a real RANS CFD run behind it (drag/lift coefficients + 26-ish
  geometric morphing parameters per design)
- CC-BY-SA-4.0 licensed
- Small enough per-run (~135 MB for the STL + a couple of small CSVs — we
  skip the ~50 GB volume field and ~500 MB boundary VTU per run, which
  aren't needed for this project)

`src/download_data.py` already implements exactly this download (STL mesh +
`force_mom_*.csv` for Cd + `geo_parameters_*.csv` for the morphing
parameters), and automatically skips the small set of run IDs known to be
missing from the public release.

**Note:** dataset hosting/paths occasionally change. If `download_data.py`
reports 404s for most runs, check the dataset card at the link above for the
current file layout and adjust `BASE_URL` / the per-run filenames in
`src/download_data.py` accordingly.

### How much to download

`config.yaml` defaults to **300 designs** (~40 GB, well within your 528 GB
free disk). That's enough for a solid train/val/test split (255/~22/~22-ish
after the parameter-based generalization holdout) while keeping the
download and preprocessing time reasonable on one machine. You can go up to
500 (the dataset's hard limit) if you have time/disk to spare — just pass a
bigger `--num-designs` and bump `num_designs` in `config.yaml` to match (that
field is documentation only; the CLI flag is what actually controls it).

If you want a much faster first pass to make sure the whole pipeline works
before committing to a big download, start with `--num-designs 40`.

---

## 3. Setup

Open a terminal (PowerShell) in the project folder.

```powershell
# 1. Create and activate a virtual environment
python -m venv .venv
.venv\Scripts\activate

# 2. Install PyTorch FIRST, with CUDA support matching your RTX 4070
#    (CUDA 12.1 wheels work fine with recent NVIDIA drivers on this GPU)
pip install torch --index-url https://download.pytorch.org/whl/cu121

# 3. Confirm the GPU is visible to PyTorch
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
#    -> should print: True  NVIDIA GeForce RTX 4070 Laptop GPU

# 4. Install everything else
pip install -r requirements.txt
```

If step 3 prints `False`, PyTorch will still work on CPU (just much slower —
expect training to go from ~minutes/epoch to ~an hour/epoch). Set
`train.device: "cpu"` in `config.yaml` in that case; every script already
falls back to CPU automatically if CUDA isn't available.

---

## 4. Run the full pipeline

Run these from the project root, in order. Each phase writes to disk, so you
can stop and resume at any point.

### Phase 1 — Download data

```powershell
python src\download_data.py --num-designs 300 --out-dir data/raw
```

Resumable: re-running skips files already downloaded. Expect roughly
30–90 minutes depending on your connection for 300 runs (~40 GB).

### Phase 2 — Preprocess (mesh → point cloud + splits)

```powershell
python src\preprocess.py --config config.yaml
```

For each design: samples 4,096 points off the mesh surface (area-weighted +
farthest-point-sampling for even coverage), centers and scales to a unit
sphere, and saves `data/processed/<design_id>.npy`. Then builds
`data/raw/splits.csv` with a `train/val/test` split by design ID, plus an
`ood_test` split of the most extreme values of one geometric parameter — a
genuine generalization test, not just held-out noise. Takes roughly
15–40 minutes on your CPU for 300 meshes.

### Phase 3 — Train RegDGCNN

```powershell
python src\train.py --config config.yaml
```

Defaults (`config.yaml`): 4,096-point clouds, batch size 8, mixed precision
(AMP) on, up to 100 epochs with early stopping (patience 15). On the RTX
4070 8GB this should run at roughly a few minutes per epoch. Watch VRAM
usage the first couple of epochs — see **Troubleshooting** if you OOM.
Best checkpoint is saved continuously to `checkpoints/best_model.pt`.

### Phase 4 — Evaluate

```powershell
python src\evaluate.py --config config.yaml
```

Writes to `results/`:
- `pred_vs_true_test.png`, `pred_vs_true_ood_test.png`
- `training_curves.png`
- `metrics.json` — MAE / RMSE / R² per split, plus the inference-latency
  benchmark and the resulting speed-up factor vs. a typical ~4-hour RANS CFD
  run (the core value-proposition number for this whole project).

### Phase 5 — Design-space exploration demo

```powershell
python src\design_sweep.py --config config.yaml
```

Sorts held-out test designs by one geometric morphing parameter and plots
the surrogate's predicted Cd against that parameter, overlaid with the real
CFD ground truth — the same kind of "what happens to drag as I change
parameter X" plot a tool like this is built to answer. Writes
`results/design_sweep.png` and `results/design_sweep.csv`.

### Phase 6 — Interactive demo

```powershell
streamlit run src\app_demo.py
```

Opens a browser tab: pick any held-out test design from a dropdown, see its
3D point cloud, and get the live predicted Cd vs. CFD ground truth plus the
inference latency in milliseconds.

---

## 5. Troubleshooting

**CUDA out-of-memory during training**
Edit `config.yaml`, in order of preference:
1. Lower `train.batch_size` from 8 to 4.
2. Lower `data.num_points` from 4096 to 2048 (re-run `preprocess.py` after
   changing this — point clouds are cached at the old resolution).
3. Confirm `train.amp: true` (mixed precision roughly halves activation
   memory).

**`download_data.py` gets mostly 404s**
The dataset layout on Hugging Face may have moved. Check
https://huggingface.co/datasets/neashton/drivaerml directly and update
`BASE_URL` / filenames in `src/download_data.py` to match.

**`streamlit run` says no trained checkpoint found**
Run `python src\train.py --config config.yaml` first — it must complete at
least one epoch so `checkpoints/best_model.pt` exists.

**Training is very slow / GPU not detected**
Re-check `python -c "import torch; print(torch.cuda.is_available())"`. If
`False`, the CUDA build of PyTorch didn't install correctly — re-run the
`pip install torch --index-url ...` command from Setup step 2 inside the
activated venv.

---

## 6. What each phase gives you (deliverables)

1. **Code** — `src/` above, already documented.
2. **Results write-up** — after running Phases 3–5, `results/metrics.json`
   plus the four PNGs give you the dataset/model/metrics/design-sweep
   numbers to drop into a short markdown report.
3. **Interactive demo** — `app_demo.py` (Phase 6).
4. **Non-technical pitch** — once you have real numbers from
   `metrics.json`, a 3–5 sentence version looks like: *"Instead of running a
   full aerodynamic simulation that takes hours on a compute cluster for
   every new car shape, we trained a neural network on thousands of
   previous simulations to recognize the relationship between a car's 3D
   shape and its drag. Once trained, it estimates the drag coefficient for
   a brand-new shape in milliseconds, accurate to within [your MAE] of the
   real simulation. That means an engineer can explore hundreds of design
   variations interactively instead of waiting on a simulation queue, and
   only send the most promising few to full CFD for final confirmation."*
