"""
Task 2 — interactive demo: upload video, per-frame VAE scores, temporal importance + Grad-CAM.

Run from repo:  streamlit run project3/task2/streamlit_app.py
Or from this folder:  streamlit run streamlit_app.py
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

TASK2 = Path(__file__).resolve().parent
REPO_ROOT = TASK2.parent.parent
PROJECT2 = REPO_ROOT / "project2"
for p in (str(PROJECT2), str(REPO_ROOT)):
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
FEATURE_CLIP = 5.0


def device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


@st.cache_resource
def resnet_backbone_and_transform():
    w = models.ResNet18_Weights.DEFAULT
    backbone = models.resnet18(weights=w)
    enc = nn.Sequential(*list(backbone.children())[:-1])
    enc.eval()
    layer4 = list(enc.children())[7]
    return backbone, enc, layer4, w.transforms()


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
    encoder: nn.Module,
    tfm,
    mean: np.ndarray,
    std: np.ndarray,
    dev: torch.device,
    batch_size: int = 32,
    min_frames: int = 16,
) -> tuple[list[np.ndarray], np.ndarray, float, dict]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError("Could not open video.")
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    vfps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)

    step = max(1, int(round(vfps / max(target_fps, 0.1))))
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
        frames_rgb.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    cap.release()

    meta: dict = {"video_fps": vfps, "sampling_step": step, "padded_count": 0, "note": ""}
    if len(frames_rgb) == 0:
        raise ValueError("No frames could be read from this video.")
    if len(frames_rgb) < min_frames:
        need = min_frames - len(frames_rgb)
        last = frames_rgb[-1]
        frames_rgb.extend([last.copy() for _ in range(need)])
        meta["padded_count"] = need
        meta["note"] = f"Padded {need}× last frame to reach window size {min_frames}."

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


def encoder_norm_attention(model: torch.nn.Module, x: torch.Tensor) -> torch.Tensor:
    with torch.no_grad():
        enc = model.encoder(x)
        w = torch.norm(enc, dim=2)
        return torch.softmax(w, dim=1)


def gradient_temporal_importance(model: torch.nn.Module, win_feats: np.ndarray, dev: torch.device) -> np.ndarray:
    t = torch.as_tensor(win_feats, dtype=torch.float32, device=dev)
    x = t.reshape(1, t.shape[0], t.shape[1]).contiguous().clone().detach().requires_grad_(True)
    model.zero_grad(set_to_none=True)
    recon = model.reconstruct_deterministic(x)
    loss = ((recon - x) ** 2).mean()
    loss.backward()
    g = x.grad.detach().norm(dim=-1).squeeze(0).float().cpu().numpy()
    g = np.maximum(g, 0)
    s = g.sum()
    return g / (s + 1e-12)


def shannon_entropy(p: np.ndarray, eps: float = 1e-12) -> float:
    p = np.clip(p, eps, 1.0)
    p = p / p.sum()
    return float(-(p * np.log(p)).sum())


def grad_cam_window(
    encoder: nn.Module,
    layer4: nn.Module,
    images_bt: torch.Tensor,
    vae: torch.nn.Module,
    dev: torch.device,
) -> list[np.ndarray]:
    encoder.eval()
    vae.eval()
    acts: list[torch.Tensor] = []
    grads: list[torch.Tensor] = []

    def fwd(_m, _inp, out):
        acts.append(out)

    def bwd(_m, _gi, go):
        grads.append(go[0])

    h1 = layer4.register_forward_hook(fwd)
    h2 = layer4.register_full_backward_hook(bwd)
    try:
        images_bt = images_bt.clone().detach().requires_grad_(True)
        pooled = encoder(images_bt).flatten(1)
        x = pooled.unsqueeze(0)
        recon = vae.reconstruct_deterministic(x)
        loss = ((recon - x) ** 2).mean()
        loss.backward()
    finally:
        h1.remove()
        h2.remove()

    if not acts or not grads:
        return []
    A, G = acts[0], grads[0]
    cams: list[np.ndarray] = []
    for i in range(A.shape[0]):
        a = A[i]
        g = G[i]
        w = g.mean(dim=(1, 2), keepdim=True)
        cam = (w * a).sum(dim=0).relu().detach().cpu().numpy()
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)
        cams.append(cam)
    return cams


def overlay_cam_on_image(rgb: np.ndarray, cam: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    h, w = rgb.shape[:2]
    cam_r = cv2.resize(cam, (w, h), interpolation=cv2.INTER_LINEAR)
    heat = (plt_cm_jet(cam_r) * 255).astype(np.uint8)
    out = (alpha * heat + (1 - alpha) * rgb.astype(np.float32)).astype(np.uint8)
    return out


def plt_cm_jet(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0, 1)
    r = np.clip(1.5 - np.abs(4 * x - 3), 0, 1)
    g = np.clip(1.5 - np.abs(4 * x - 2), 0, 1)
    b = np.clip(1.5 - np.abs(4 * x - 1), 0, 1)
    return np.stack([r, g, b], axis=-1)


def main():
    st.set_page_config(page_title="Task 2 — Attention & Grad-CAM", layout="wide")
    st.title("Spatial & temporal attention (Transformer VAE)")
    st.caption(
        "Temporal weights: gradient of window MSE w.r.t. frame features (influences reconstruction anomaly score). "
        "Spatial: Grad-CAM on ResNet18 layer4 w.r.t. same loss."
    )

    if not FEATURE_STATS.is_file():
        st.error(f"Missing feature stats: {FEATURE_STATS}")
        return

    z = np.load(FEATURE_STATS)
    mean = z["mean"].astype(np.float32)
    std = np.maximum(z["std"].astype(np.float32), 1e-6)

    with st.sidebar:
        model_path = st.text_input("VAE checkpoint", str(DEFAULT_MODEL))
        thr_path = st.text_input("Thresholds", str(DEFAULT_THRESHOLDS))
        use_2sigma = st.radio("Threshold", ("2σ", "3σ"), index=0).startswith("2")

    if not Path(model_path).is_file():
        st.error("Model file not found.")
        return
    if not Path(thr_path).is_file():
        st.error("Thresholds file not found.")
        return

    dev = device()
    _backbone, encoder, layer4, tfm = resnet_backbone_and_transform()
    encoder = encoder.to(dev)
    layer4 = layer4.to(dev)
    model, meta = load_vae_checkpoint(model_path, device=dev)
    window = int(meta["window"])
    target_fps = float(meta.get("fps", 1))

    thrs = load_thresholds(thr_path)
    thr = float(thrs["2sigma" if use_2sigma else "3sigma"])

    up = st.file_uploader("Upload video", type=["mp4", "avi", "mov", "mkv", "webm"])
    if not up:
        st.info("Upload a video to run analysis.")
        return

    with tempfile.NamedTemporaryFile(delete=False, suffix=Path(up.name).suffix) as tmp:
        tmp.write(up.getbuffer())
        vpath = Path(tmp.name)

    try:
        with st.spinner("Encoding…"):
            frames_rgb, feats, vfps, vmeta = video_to_features(
                vpath, target_fps, encoder, tfm, mean, std, dev, min_frames=window
            )
        if vmeta.get("note"):
            st.warning(vmeta["note"])

        n = feats.shape[0]
        n_win = max(0, n - window + 1)

        with st.spinner("Scoring…"):
            win_errs, frame_err = window_reconstruction_errors(model, feats, window, dev)

        st.subheader("Per-frame reconstruction signal (max over windows)")
        t_axis = np.arange(len(frame_err), dtype=np.float32) / max(target_fps, 1e-6)
        st.line_chart(
            pd.DataFrame({"time_s": t_axis, "mse": frame_err}).set_index("time_s")
        )

        win_start = st.slider(
            "Window start (feature index)",
            0,
            max(0, n_win - 1),
            int(np.argmax(win_errs)) if n_win > 0 else 0,
            help="Sliding window of length model window; default = highest-MSE window.",
        )
        w0 = int(win_start)
        wfeats = feats[w0 : w0 + window]
        xb = torch.from_numpy(wfeats).float().unsqueeze(0).to(dev)
        with torch.no_grad():
            enc_attn = encoder_norm_attention(model, xb).squeeze(0).cpu().numpy()
        grad_attn = gradient_temporal_importance(model, wfeats, dev)
        st.metric("Window MSE", f"{float(((model.reconstruct_deterministic(xb) - xb) ** 2).mean()):.5f}")
        st.metric("Entropy (gradient temporal)", f"{shannon_entropy(grad_attn):.4f}")
        st.metric("Entropy (encoder-norm proxy)", f"{shannon_entropy(enc_attn):.4f}")

        st.subheader("Temporal attention — timeline (this window)")
        df_t = pd.DataFrame(
            {
                "frame_in_window": np.arange(window),
                "grad_importance": grad_attn,
                "encoder_norm_proxy": enc_attn,
            }
        )
        st.bar_chart(df_t.set_index("frame_in_window"))

        st.subheader("Spatial Grad-CAM (window-aggregated loss)")
        imgs = torch.stack([tfm(Image.fromarray(frames_rgb[w0 + t])) for t in range(window)]).to(dev)
        cams = grad_cam_window(encoder, layer4, imgs, model, dev)
        rank = np.argsort(-grad_attn)
        show_k = min(8, window)
        cols = st.columns(4)
        for i in range(show_k):
            t = int(rank[i])
            with cols[i % 4]:
                ov = overlay_cam_on_image(frames_rgb[w0 + t], cams[t])
                st.image(
                    ov,
                    caption=f"#{i+1} local rank t={t} grad_w={grad_attn[t]:.3f}",
                    use_container_width=True,
                )

    except Exception as e:
        st.exception(e)
    finally:
        vpath.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
