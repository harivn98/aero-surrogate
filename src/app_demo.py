"""
Phase 6 (partial) - Minimal interactive demo.

Loads the trained surrogate and lets you pick any processed test design,
instantly showing predicted vs. true Cd and the inference latency -- the
"customer demo" moment: point cloud in, drag coefficient out, in milliseconds.

Run with:
    streamlit run src/app_demo.py
"""
import os
import time
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import torch
import yaml

from model import RegDGCNN
from utils import get_device

st.set_page_config(page_title="Aero Cd Surrogate Demo", layout="wide")


@st.cache_resource
def load_model(config_path="config.yaml"):
    with open(config_path) as f:
        cfg = yaml.safe_load(f)
    device = get_device(cfg["train"]["device"])
    ckpt = torch.load(cfg["eval"]["checkpoint"], map_location=device)
    model = RegDGCNN(k=cfg["model"]["k"], emb_dims=cfg["model"]["emb_dims"],
                      dropout=cfg["model"]["dropout"]).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, cfg, device


st.title("🚗 3D Deep-Learning Aerodynamic Surrogate — Live Demo")
st.caption("Point cloud in, predicted drag coefficient out, in milliseconds instead of hours of CFD.")

try:
    model, cfg, device = load_model()
except FileNotFoundError:
    st.error("No trained checkpoint found yet. Run `python src/train.py` first.")
    st.stop()

splits_csv = os.path.join(cfg["data"]["raw_dir"], "splits.csv")
splits = pd.read_csv(splits_csv)
test_designs = splits[splits["split"].isin(["test", "ood_test"])]["design_id"].tolist()

design_id = st.selectbox("Pick a held-out test design", test_designs)
row = splits[splits["design_id"] == design_id].iloc[0]

npy_path = os.path.join(cfg["data"]["processed_dir"], f"{design_id}.npy")
pts = np.load(npy_path)

col1, col2 = st.columns([2, 1])

with col1:
    fig = go.Figure(data=[go.Scatter3d(
        x=pts[:, 0], y=pts[:, 1], z=pts[:, 2],
        mode="markers", marker=dict(size=1.5, color=pts[:, 2], colorscale="Viridis"),
    )])
    fig.update_layout(scene=dict(aspectmode="data"), height=500, margin=dict(l=0, r=0, t=0, b=0))
    st.plotly_chart(fig, use_container_width=True)

with col2:
    pts_t = torch.from_numpy(pts.astype(np.float32)).unsqueeze(0).to(device)
    t0 = time.time()
    with torch.no_grad():
        pred = model(pts_t).cpu().item()
    latency_ms = (time.time() - t0) * 1000

    st.metric("Predicted Cd", f"{pred:.4f}")
    st.metric("CFD ground-truth Cd", f"{row['Cd']:.4f}")
    st.metric("Error", f"{abs(pred - row['Cd']):.4f}")
    st.metric("Inference time", f"{latency_ms:.1f} ms")
    st.metric("Split", row["split"])
    st.markdown("---")
    st.markdown(
        "A full RANS CFD run for one shape typically takes **hours** on an "
        "HPC cluster. This surrogate returns an estimate in **milliseconds** "
        "on a single laptop GPU, enabling real-time design-space exploration."
    )
