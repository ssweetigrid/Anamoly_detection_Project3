"""
Task 3 — concept steering: adjust per–anomaly-type sensitivity at runtime (no retraining).

Prerequisite: run `task3.ipynb` once to create `artifacts/concepts.npz`.

Run:  streamlit run project3/task3/streamlit_concept_app.py
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

TASK3 = Path(__file__).resolve().parent
REPO_ROOT = TASK3.parent.parent
PROJECT2 = REPO_ROOT / "project2"
ART = TASK3 / "artifacts"
for p in (str(PROJECT2),):
    if p not in sys.path:
        sys.path.insert(0, p)

import cv2
import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

from vae import load_thresholds, load_vae_checkpoint

FEATURE_STATS = (
    REPO_ROOT / "notebooks" / "task1" / "artifacts" / "feature_store" / "feature_stats_train_normal.npz"
)
DEFAULT_MODEL = PROJECT2 / "models" / "transformer_vae_w16_fps1.pth"
DEFAULT_THRESHOLDS = PROJECT2 / "models" / "thresholds.npy"
CONCEPTS_NPZ = ART / "concepts.npz"
FEATURE_CLIP = 5.0


def device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


@st.cache_resource
def resnet_encoder_and_transform():
    w = models.ResNet18_Weights.DEFAULT
    backbone = models.resnet18(weights=w)
    enc = nn.Sequential(*list(backbone.children())[:-1])
    enc.eval()
    return enc.to(device()), w.transforms()


def video_to_features(
    video_path: Path,
    target_fps: float,
    encoder: nn.Module,
    tfm,
    mean: np.ndarray,
    std: np.ndarray,
    dev: torch.device,
    window: int,
    batch_size: int = 32,
):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError("Could not open video.")
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    vfps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    step = max(1, int(round(vfps / max(target_fps, 0.1))))
    while True:
        idxs = list(range(0, n, step))
        if len(idxs) >= window or step <= 1:
            break
        step = max(1, step // 2)

    frames_rgb: list[np.ndarray] = []
    for i in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, bgr = cap.read()
        if ok and bgr is not None:
            frames_rgb.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    cap.release()
    note = ""
    if len(frames_rgb) == 0:
        raise ValueError("No frames read.")
    if len(frames_rgb) < window:
        need = window - len(frames_rgb)
        last = frames_rgb[-1]
        frames_rgb.extend([last.copy() for _ in range(need)])
        note = f"Padded {need}× to reach window={window}."

    feats_list: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(frames_rgb), batch_size):
            chunk = frames_rgb[start : start + batch_size]
            tensors = torch.stack([tfm(Image.fromarray(im)) for im in chunk]).to(dev)
            f = encoder(tensors).flatten(1).cpu().numpy().astype(np.float32)
            feats_list.append(f)
    feats = np.concatenate(feats_list, axis=0)
    feats = (feats - mean[None, :]) / std[None, :]
    feats = np.clip(feats, -FEATURE_CLIP, FEATURE_CLIP)
    return frames_rgb, feats, vfps, note


def recon_mu_np(model, mu_np: np.ndarray, dev: torch.device) -> np.ndarray:
    t = torch.from_numpy(mu_np).float().to(dev)
    with torch.no_grad():
        return model.decode(t).cpu().numpy().astype(np.float32)


def steered_window_scores(
    X: np.ndarray,
    model,
    dev: torch.device,
    mu_normal_mean: np.ndarray,
    concept_map: dict[str, np.ndarray],
    type_order: list[str],
    weights: dict[str, float],
    eps: float,
    bs: int = 64,
) -> tuple[np.ndarray, np.ndarray]:
    """Per-window baseline MSE and steered score. X: (N, T, 512)."""
    n = len(X)
    base = np.zeros(n, dtype=np.float32)
    steer = np.zeros(n, dtype=np.float32)
    keys = [t for t in type_order if t in concept_map]
    C_list = [concept_map[t] for t in keys]
    if not C_list or max(weights.get(t, 0.0) for t in keys) <= 0:
        with torch.no_grad():
            for i in range(0, n, bs):
                j = min(i + bs, n)
                xb = torch.from_numpy(X[i:j]).float().to(dev)
                m, _ = model.encode(xb)
                r0 = model.decode(m).cpu().numpy()
                m0 = np.mean((X[i:j] - r0) ** 2, axis=(1, 2))
                base[i:j] = m0
                steer[i:j] = m0
        return base, steer

    Cm = np.stack(C_list, axis=1)
    wvec = np.array([weights.get(t, 0.0) for t in keys], dtype=np.float32)

    for i in range(0, n, bs):
        j = min(i + bs, n)
        xb_np = X[i:j]
        mu_t = torch.from_numpy(batched_encode_mu(model, xb_np, dev)).float().to(dev)
        delta_np = mu_t.detach().cpu().numpy() - mu_normal_mean
        nd = np.linalg.norm(delta_np, axis=1, keepdims=True) + 1e-12
        u = delta_np / nd
        align = u @ Cm
        with torch.no_grad():
            r0 = model.decode(mu_t).cpu().numpy()
        m0 = np.mean((xb_np - r0) ** 2, axis=(1, 2))
        boost = np.zeros(j - i, dtype=np.float32)
        for ki, t in enumerate(keys):
            wk = float(wvec[ki])
            if wk == 0:
                continue
            c = concept_map[t]
            mu_p = mu_t + float(eps) * torch.from_numpy(c).float().to(dev)
            with torch.no_grad():
                rk = model.decode(mu_p).cpu().numpy()
            mk = np.mean((xb_np - rk) ** 2, axis=(1, 2))
            extra = np.maximum(mk - m0, 0.0)
            gate = np.maximum(align[:, ki], 0.0)
            boost += wk * extra * gate
        base[i:j] = m0
        steer[i:j] = m0 + boost
    return base, steer


def batched_encode_mu(model, windows: np.ndarray, dev: torch.device, bs: int = 128) -> np.ndarray:
    n = len(windows)
    out = np.zeros((n, model.latent_dim), dtype=np.float32)
    with torch.no_grad():
        for i in range(0, n, bs):
            j = min(i + bs, n)
            xb = torch.from_numpy(windows[i:j]).float().to(dev)
            m, _ = model.encode(xb)
            out[i:j] = m.cpu().numpy().astype(np.float32)
    return out


def load_concept_bundle(path: Path):
    z = np.load(path, allow_pickle=True)
    mu_n = z["mu_normal_mean"].astype(np.float32)
    raw_types = z["types"]
    types_list = [str(raw_types[i]) for i in range(len(raw_types))]
    cmap: dict[str, np.ndarray] = {}
    for t in types_list:
        k = f"{t}_concept"
        if k in z.files:
            cmap[t] = z[k].astype(np.float32)
    return mu_n, cmap, types_list


def frame_max_pool(win_scores: np.ndarray, n_frames: int, window: int) -> np.ndarray:
    fe = np.zeros(n_frames, dtype=np.float32)
    n_win = len(win_scores)
    for wi in range(n_win):
        t0, t1 = wi, wi + window
        fe[t0:t1] = np.maximum(fe[t0:t1], win_scores[wi])
    return fe


def main():
    st.set_page_config(page_title="Task 3 — Concept steering", layout="wide")
    st.title("Concept-vector steering (Transformer VAE)")
    st.caption("Runtime sliders scale post-hoc latent steering per anomaly type (train-derived PCA concepts).")

    if not CONCEPTS_NPZ.is_file():
        st.error(f"Run `task3.ipynb` first to create {CONCEPTS_NPZ}")
        return
    if not FEATURE_STATS.is_file():
        st.error(f"Missing {FEATURE_STATS}")
        return

    mu_normal_mean, concept_map, type_order = load_concept_bundle(CONCEPTS_NPZ)
    dev = device()
    encoder, tfm = resnet_encoder_and_transform()
    encoder = encoder.to(dev)

    st.sidebar.header("Model & steering")
    model_path = st.sidebar.text_input("VAE checkpoint", str(DEFAULT_MODEL))
    thr_path = st.sidebar.text_input("Thresholds", str(DEFAULT_THRESHOLDS))
    use_2sigma = st.sidebar.radio("Preset threshold", ("2σ", "3σ"), index=0).startswith("2")
    eps = st.sidebar.slider("Latent shift ε (per concept)", 0.1, 0.5, 0.3, 0.05)
    st.sidebar.markdown("**Per-type sensitivity** (0 = off)")
    weights: dict[str, float] = {}
    for t in type_order:
        if t in concept_map:
            weights[t] = float(
                st.sidebar.slider(f"  {t} (collision=accident)", 0.0, 2.0, 0.0, 0.05, key=f"w_{t}")
            )

    if not Path(model_path).is_file():
        st.error("Model not found.")
        return
    model, meta = load_vae_checkpoint(model_path, device=dev)
    window = int(meta["window"])
    target_fps = float(meta.get("fps", 1))
    thrs = load_thresholds(thr_path)
    thr = float(thrs["2sigma" if use_2sigma else "3sigma"])

    z = np.load(FEATURE_STATS)
    mean = z["mean"].astype(np.float32)
    std = np.maximum(z["std"].astype(np.float32), 1e-6)

    up = st.file_uploader("Upload video", type=["mp4", "avi", "mov", "mkv", "webm"])
    if not up:
        st.info("Upload a video. Sliders update sensitivity without retraining.")
        return

    with tempfile.NamedTemporaryFile(delete=False, suffix=Path(up.name).suffix) as tmp:
        tmp.write(up.getbuffer())
        vpath = Path(tmp.name)

    try:
        with st.spinner("Features…"):
            frames_rgb, feats, vfps, note = video_to_features(
                vpath, target_fps, encoder, tfm, mean, std, dev, window=window
            )
        if note:
            st.warning(note)

        n = feats.shape[0]
        if n < window:
            st.error("Not enough frames.")
            return
        wins = np.stack([feats[i : i + window] for i in range(0, n - window + 1)], axis=0)

        with st.spinner("Scoring…"):
            base_w, steer_w = steered_window_scores(
                wins, model, dev, mu_normal_mean, concept_map, type_order, weights, eps
            )

        fb = frame_max_pool(base_w, n, window)
        fs = frame_max_pool(steer_w, n, window)
        t_axis = np.arange(n, dtype=np.float32) / max(target_fps, 1e-6)

        c1, c2 = st.columns(2)
        with c1:
            st.subheader("Baseline MSE (max over windows)")
            st.line_chart(pd.DataFrame({"t_s": t_axis, "mse": fb}).set_index("t_s"))
        with c2:
            st.subheader("Steered score")
            st.line_chart(pd.DataFrame({"t_s": t_axis, "score": fs}).set_index("t_s"))

        st.metric("Frames baseline > threshold", f"{int((fb >= thr).sum())} / {n}")
        st.metric("Frames steered > threshold", f"{int((fs >= thr).sum())} / {n}")

        top = min(8, n)
        idx = np.argsort(-fs)[:top]
        st.subheader("Highest steered-score frames")
        cols = st.columns(4)
        for i, fi in enumerate(idx):
            with cols[i % 4]:
                st.image(frames_rgb[int(fi)], caption=f"#{i+1} base={fb[fi]:.3f} steer={fs[fi]:.3f}", use_container_width=True)

    finally:
        vpath.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
