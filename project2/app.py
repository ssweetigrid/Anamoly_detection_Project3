"""
Streamlit app: upload a video, run Transformer VAE reconstruction anomaly detection.

Model: project2/models/transformer_vae_w16_fps1.pth
Thresholds: project2/models/thresholds.npy (2σ = more flagged frames, 3σ = stricter)
Feature norm: task1 feature_stats_train_normal.npz (must match training)
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

PROJECT2 = Path(__file__).resolve().parent
if str(PROJECT2) not in sys.path:
    sys.path.insert(0, str(PROJECT2))

import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

from vae import load_thresholds, load_vae_checkpoint

REPO_ROOT = PROJECT2.parent
DEFAULT_MODEL = PROJECT2 / "models" / "transformer_vae_w16_fps1.pth"
DEFAULT_THRESHOLDS = PROJECT2 / "models" / "thresholds.npy"
FEATURE_STATS = (
    REPO_ROOT / "notebooks" / "task1" / "artifacts" / "feature_store" / "feature_stats_train_normal.npz"
)
FEATURE_CLIP = 5.0


@st.cache_resource
def device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


@st.cache_resource
def resnet_encoder():
    w = models.ResNet18_Weights.DEFAULT
    backbone = models.resnet18(weights=w)
    enc = nn.Sequential(*list(backbone.children())[:-1])
    enc.eval()
    return enc.to(device()), w.transforms()


@st.cache_resource
def norm_stats():
    if not FEATURE_STATS.is_file():
        raise FileNotFoundError(f"Missing {FEATURE_STATS} — run task1 feature extraction first.")
    z = np.load(FEATURE_STATS)
    mean = z["mean"].astype(np.float32)
    std = np.maximum(z["std"].astype(np.float32), 1e-6)
    return mean, std


@st.cache_resource
def load_model(model_path: str):
    return load_vae_checkpoint(model_path, device=device())


def frame_indices_with_step(n_frames: int, video_fps: float, step: int) -> list[int]:
    if n_frames <= 0:
        return []
    if video_fps <= 0:
        video_fps = 30.0
    step = max(1, step)
    return list(range(0, n_frames, step))


def video_to_features(
    video_path: Path,
    target_fps: float,
    encoder: torch.nn.Module,
    tfm,
    mean: np.ndarray,
    std: np.ndarray,
    dev: torch.device,
    batch_size: int = 32,
    min_frames: int = 16,
) -> tuple[list[np.ndarray], np.ndarray, float, dict]:
    """
    Feature sequence with at least ``min_frames`` rows (VAE window).

    Short clips: denser sampling up to every frame, then pad by repeating the last frame.
    """
    import cv2

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError("Could not open video.")
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    vfps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)

    step = max(1, int(round(vfps / max(target_fps, 0.1))))
    idxs: list[int] = []
    while True:
        idxs = frame_indices_with_step(n, vfps, step)
        if len(idxs) >= min_frames or step <= 1:
            break
        step = max(1, step // 2)

    frames_rgb: list[np.ndarray] = []
    for i in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, bgr = cap.read()
        if not ok or bgr is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        frames_rgb.append(rgb)
    cap.release()

    meta: dict = {
        "video_reported_frames": n,
        "video_fps": vfps,
        "sampling_step": step,
        "raw_sampled_count": len(frames_rgb),
        "padded_count": 0,
        "note": "",
    }

    if len(frames_rgb) == 0:
        raise ValueError("No frames could be read from this video.")

    if len(frames_rgb) < min_frames:
        need = min_frames - len(frames_rgb)
        last = frames_rgb[-1]
        frames_rgb.extend([last.copy() for _ in range(need)])
        meta["padded_count"] = need
        meta["note"] = (
            f"Only {meta['raw_sampled_count']} frame(s) after sampling; repeated the last frame {need}× "
            f"to reach {min_frames} (model window). Works on short clips; treat scores as approximate."
        )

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
    return frames_rgb, feats, vfps, meta


def window_reconstruction_errors(model, feats: np.ndarray, window: int, dev: torch.device, batch: int = 64):
    """Per-window mean MSE; also return per-frame max-pooled error across windows."""
    n = feats.shape[0]
    n_win = n - window + 1
    errs = np.zeros(n_win, dtype=np.float32)
    frame_err = np.zeros(n, dtype=np.float32)
    with torch.no_grad():
        for w0 in range(0, n_win, batch):
            w1 = min(w0 + batch, n_win)
            batch_x = np.stack([feats[i : i + window] for i in range(w0, w1)], axis=0)
            xb = torch.from_numpy(batch_x).to(dev)
            recon = model.reconstruct_deterministic(xb)
            mse = ((recon - xb) ** 2).mean(dim=(1, 2)).cpu().numpy()
            errs[w0:w1] = mse
            for j, wi in enumerate(range(w0, w1)):
                t0, t1 = wi, wi + window
                frame_err[t0:t1] = np.maximum(frame_err[t0:t1], mse[j])
    return errs, frame_err


def main():
    st.set_page_config(page_title="Traffic anomaly (VAE)", layout="wide")
    st.title("Video anomaly detection (Transformer VAE)")
    st.caption(
        "Reconstruction error · higher = more anomalous · uses train-normal feature stats from task1. "
        "Short clips: the app samples more densely and may repeat the last frame to fill the 16-frame model window."
    )

    with st.sidebar:
        model_path = st.text_input("Model path", str(DEFAULT_MODEL))
        thr_path = st.text_input("Thresholds path", str(DEFAULT_THRESHOLDS))
        thr_mode = st.radio(
            "Threshold preset",
            ("2σ — more detections (recommended for ‘highest error’ frames)", "3σ — fewer false alarms"),
            index=0,
        )
        use_2sigma = thr_mode.startswith("2")
        manual_thr = st.checkbox("Override threshold manually", value=False)
        thr_override = st.slider("Manual MSE threshold", 0.01, 2.0, 0.5, 0.01)

    if not Path(model_path).is_file():
        st.error(f"Model not found: {model_path}")
        return
    if not Path(thr_path).is_file():
        st.error(f"Thresholds not found: {thr_path}")
        return

    try:
        mean, std = norm_stats()
    except FileNotFoundError as e:
        st.error(str(e))
        return

    up = st.file_uploader("Upload video (mp4, mov, …)", type=["mp4", "avi", "mov", "mkv", "webm"])
    if not up:
        st.info("Upload a video to run detection.")
        return

    dev = device()
    encoder, tfm = resnet_encoder()
    model, meta = load_model(model_path)
    window = meta["window"]
    target_fps = float(meta["fps"])

    thrs = load_thresholds(thr_path)
    thr = float(thrs["2sigma"] if use_2sigma else thrs["3sigma"])
    if manual_thr:
        thr = float(thr_override)

    with tempfile.NamedTemporaryFile(delete=False, suffix=Path(up.name).suffix) as tmp:
        tmp.write(up.getbuffer())
        vpath = Path(tmp.name)

    try:
        with st.spinner("Extracting frames & features…"):
            frames_rgb, feats, vfps, vmeta = video_to_features(
                vpath,
                target_fps,
                encoder,
                tfm,
                mean,
                std,
                dev,
                min_frames=window,
            )
        if vmeta.get("note"):
            st.warning(vmeta["note"])
        with st.spinner("Scoring windows…"):
            win_errs, frame_err = window_reconstruction_errors(model, feats, window, dev)

        st.success(
            f"Sampled **{len(frames_rgb)}** frames @ ~**{target_fps}** fps (video ~{vfps:.1f} fps). "
            f"Window **{window}** · checkpoint AUC **{meta['auc']:.3f}** · threshold **{thr:.4f}**"
        )

        t_axis = np.arange(len(frame_err), dtype=np.float32) / max(target_fps, 1e-6)
        st.subheader("Per-frame error (max over overlapping windows)")
        st.line_chart(
            pd.DataFrame({"time_s": t_axis, "reconstruction_mse": frame_err}).set_index("time_s")
        )

        anom = frame_err >= thr
        n_anom = int(anom.sum())
        st.metric("Frames above threshold", f"{n_anom} / {len(frame_err)}")

        top_k = min(12, len(frame_err))
        top_idx = np.argsort(-frame_err)[:top_k]
        st.subheader(f"Top {top_k} highest-error frames")
        cols = st.columns(4)
        for i, fi in enumerate(top_idx):
            with cols[i % 4]:
                st.image(frames_rgb[int(fi)], caption=f"#{i+1} t≈{fi/target_fps:.2f}s err={frame_err[fi]:.4f}", use_container_width=True)

    except Exception as e:
        st.exception(e)
    finally:
        vpath.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
