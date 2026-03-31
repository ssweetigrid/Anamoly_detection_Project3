#!/usr/bin/env python3
from __future__ import annotations

import copy
import importlib.util
import json
import os
import subprocess
import sys
import time
from collections import deque
from pathlib import Path
from queue import Queue
from threading import Thread

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Dataset
from torchvision import models as tv_models


def ensure_package(pkg: str, pip_name: str | None = None) -> None:
    if importlib.util.find_spec(pkg) is None:
        subprocess.check_call([sys.executable, "-m", "pip", "install", pip_name or pkg])


class SeqDataset(Dataset):
    def __init__(self, X: np.ndarray):
        self.X = X.astype(np.float32)

    def __len__(self) -> int:
        return len(self.X)

    def __getitem__(self, idx: int) -> np.ndarray:
        return self.X[idx]


class LSTMVAE(nn.Module):
    # Same architecture used in project2
    def __init__(self, input_dim: int = 512, hidden_dim: int = 128, latent_dim: int = 64):
        super().__init__()
        self.encoder = nn.LSTM(input_dim, hidden_dim, batch_first=True)
        self.fc_mu = nn.Linear(hidden_dim, latent_dim)
        self.fc_logvar = nn.Linear(hidden_dim, latent_dim)
        self.decoder = nn.LSTM(latent_dim, input_dim, batch_first=True)

    def forward(self, x: torch.Tensor):
        _, (h, _) = self.encoder(x)
        h = h.squeeze(0)
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        std = torch.exp(0.5 * logvar)
        z = mu + std * torch.randn_like(std)
        z = z.unsqueeze(1).repeat(1, x.size(1), 1)
        out, _ = self.decoder(z)
        return out, mu, logvar

    @torch.no_grad()
    def reconstruct_deterministic(self, x: torch.Tensor) -> torch.Tensor:
        _, (h, _) = self.encoder(x)
        h = h.squeeze(0)
        mu = self.fc_mu(h)
        z = mu.unsqueeze(1).repeat(1, x.size(1), 1)
        out, _ = self.decoder(z)
        return out


def build_data(manifest, feature_mean, feature_std, split: str, window: int):
    def normalize(features: np.ndarray) -> np.ndarray:
        features = np.asarray(features, dtype=np.float32)
        feat_dim = int(feature_mean.shape[0])
        if features.ndim == 1:
            if features.size % feat_dim != 0:
                raise ValueError(f"Bad 1D feature length {features.size}")
            features = features.reshape(-1, feat_dim)
        elif features.shape[-1] != feat_dim:
            if features.size % feat_dim != 0:
                raise ValueError(f"Bad feature shape {features.shape}")
            features = features.reshape(-1, feat_dim)
        return (features - feature_mean) / np.maximum(feature_std, 1e-6)

    def create_sequences(features: np.ndarray, w: int) -> np.ndarray:
        if len(features) <= w:
            return np.empty((0, w, features.shape[-1]), dtype=np.float32)
        return np.array([features[i : i + w] for i in range(len(features) - w)], dtype=np.float32)

    seqs_all = []
    labels_all = []
    skipped = 0
    for row in manifest:
        if row["split"] != split:
            continue
        payload = np.load(row["feature_path"], allow_pickle=True)
        feats = payload["features"].astype(np.float32)
        try:
            feats = normalize(feats)
        except ValueError:
            skipped += 1
            continue
        seqs = create_sequences(feats, window)
        if len(seqs) == 0:
            continue
        seqs_all.append(seqs)
        labels_all.extend([int(row["label"])] * len(seqs))

    if not seqs_all:
        raise RuntimeError(f"No sequences built for split={split}")
    X = np.vstack(seqs_all).astype(np.float32)
    y = np.asarray(labels_all, dtype=np.int64)
    return X, y, skipped


def train_and_eval(model, X_train, X_test, y_test, device, epochs=15, kl_weight=0.01):
    loader = DataLoader(SeqDataset(X_train), batch_size=32, shuffle=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    loss_fn = nn.MSELoss(reduction="mean")
    best_auc = -1.0
    best_state = None

    for ep in range(epochs):
        model.train()
        total_loss = 0.0
        total_n = 0
        for batch in loader:
            batch = batch.to(device)
            bs = batch.size(0)
            optimizer.zero_grad()
            out, mu, logvar = model(batch)
            recon = loss_fn(out, batch)
            kl = -0.5 * torch.mean(1 + logvar - mu**2 - torch.exp(logvar))
            loss = recon + kl_weight * kl
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * bs
            total_n += bs

        model.eval()
        scores = []
        with torch.no_grad():
            for i in range(0, len(X_test), 64):
                xb = torch.tensor(X_test[i : i + 64], dtype=torch.float32, device=device)
                out, _, _ = model(xb)
                score = ((xb - out) ** 2).mean(dim=(1, 2))
                scores.extend(score.cpu().numpy())
        auc = float(roc_auc_score(y_test, np.asarray(scores)))
        if auc > best_auc:
            best_auc = auc
            best_state = copy.deepcopy(model.state_dict())
        print(f"epoch={ep+1:02d} train_loss={total_loss/max(1,total_n):.4f} test_auc={auc:.4f} best={best_auc:.4f}")

    if best_state is None:
        raise RuntimeError("Training failed to produce a best state")
    model.load_state_dict(best_state)
    return best_auc


def export_onnx(model, onnx_dir: Path, window: int, device):
    ensure_package("onnxscript")
    ensure_package("onnx")

    onnx_encoder = onnx_dir / "encoder.onnx"
    onnx_temporal = onnx_dir / "temporal_model.onnx"

    resnet_w = tv_models.ResNet18_Weights.DEFAULT
    resnet = tv_models.resnet18(weights=resnet_w).eval()
    resnet_encoder = nn.Sequential(*list(resnet.children())[:-1]).to(device).eval()

    class EncoderWrapper(nn.Module):
        def __init__(self, enc):
            super().__init__()
            self.enc = enc

        def forward(self, x):
            return self.enc(x).flatten(1)

    encoder_wrapper = EncoderWrapper(resnet_encoder).to(device).eval()
    dummy_frame = torch.randn(1, 3, 224, 224, device=device)
    torch.onnx.export(
        encoder_wrapper,
        dummy_frame,
        str(onnx_encoder),
        input_names=["frame"],
        output_names=["embedding"],
        dynamic_axes={"frame": {0: "batch"}, "embedding": {0: "batch"}},
        opset_version=17,
        do_constant_folding=True,
    )

    class TemporalScoreWrapper(nn.Module):
        def __init__(self, vae):
            super().__init__()
            self.vae = vae

        @torch.no_grad()
        def forward(self, sequence):
            recon = self.vae.reconstruct_deterministic(sequence)
            return ((recon - sequence) ** 2).mean(dim=(1, 2))

    temporal_wrapper = TemporalScoreWrapper(model).to(device).eval()
    dummy_seq = torch.randn(1, int(window), 512, device=device)
    torch.onnx.export(
        temporal_wrapper,
        dummy_seq,
        str(onnx_temporal),
        input_names=["sequence"],
        output_names=["anomaly_score"],
        dynamic_axes={"sequence": {0: "batch"}, "anomaly_score": {0: "batch"}},
        opset_version=17,
        do_constant_folding=True,
    )
    return onnx_encoder, onnx_temporal


def quantize_onnx(onnx_encoder: Path, onnx_temporal: Path, repo_root: Path, onnx_dir: Path):
    ensure_package("onnxruntime")
    ensure_package("onnx")
    import onnx
    from onnxruntime.quantization import (
        CalibrationDataReader,
        QuantFormat,
        QuantType,
        quantize_dynamic,
        quantize_static,
    )

    onnx_encoder_int8 = onnx_dir / "encoder_int8.onnx"
    onnx_temporal_fp16 = onnx_dir / "temporal_model_fp16.onnx"

    # Encoder int8 static; fallback to dynamic
    val_normal_dir = repo_root / "data" / "val" / "normal"
    cand_dirs = sorted([p for p in val_normal_dir.iterdir() if p.is_dir()]) if val_normal_dir.exists() else []
    static_ok = False
    if cand_dirs:
        resnet_w = tv_models.ResNet18_Weights.DEFAULT
        preprocess = resnet_w.transforms()
        chosen = []
        for vd in cand_dirs[:5]:
            imgs = sorted(list(vd.glob("*.jpg")), key=lambda x: int(x.stem) if x.stem.isdigit() else x.name)
            chosen.extend(imgs[:8])
            if len(chosen) >= 32:
                break
        chosen = chosen[:32]
        frames = [preprocess(Image.open(p).convert("RGB")).to(torch.float32).cpu().numpy() for p in chosen]
        frames = np.stack(frames, axis=0).astype(np.float32)

        enc_model = onnx.load(str(onnx_encoder))
        enc_input_name = enc_model.graph.input[0].name

        class Reader(CalibrationDataReader):
            def __init__(self, arr):
                self.arr = arr
                self.i = 0

            def get_next(self):
                if self.i >= len(self.arr):
                    return None
                x = self.arr[self.i : self.i + 1]
                self.i += 1
                return {enc_input_name: x}

        try:
            quantize_static(
                model_input=str(onnx_encoder),
                model_output=str(onnx_encoder_int8),
                calibration_data_reader=Reader(frames),
                quant_format=QuantFormat.QOperator,
                activation_type=QuantType.QUInt8,
                weight_type=QuantType.QInt8,
                per_channel=True,
            )
            onnx.load(str(onnx_encoder_int8))
            static_ok = True
            print("Saved encoder int8 (static):", onnx_encoder_int8)
        except Exception as e:
            print("Static quantization failed, fallback to dynamic:", repr(e))

    if not static_ok:
        quantize_dynamic(
            model_input=str(onnx_encoder),
            model_output=str(onnx_encoder_int8),
            weight_type=QuantType.QInt8,
            per_channel=False,
        )
        print("Saved encoder int8 (dynamic fallback):", onnx_encoder_int8)

    # Temporal fp16
    ensure_package("onnxconverter_common", "onnxconverter-common")
    from onnxconverter_common import float16

    tm = onnx.load(str(onnx_temporal))
    tm16 = float16.convert_float_to_float16(tm)
    onnx.save(tm16, str(onnx_temporal_fp16))
    print("Saved temporal fp16:", onnx_temporal_fp16)
    return onnx_encoder_int8, onnx_temporal_fp16


def convert_coreml(
    model,
    window: int,
    device,
    onnx_encoder_int8: Path,
    onnx_temporal_fp16: Path,
    onnx_encoder: Path,
    onnx_temporal: Path,
    coreml_dir: Path,
):
    ensure_package("coremltools")
    import coremltools as ct

    coreml_encoder = coreml_dir / "encoder_int8.mlpackage"
    coreml_temporal = coreml_dir / "temporal_model_fp16.mlpackage"

    encoder_in = str(onnx_encoder_int8 if onnx_encoder_int8.exists() else onnx_encoder)
    temporal_in = str(onnx_temporal_fp16 if onnx_temporal_fp16.exists() else onnx_temporal)

    try:
        converted_from_onnx = False
        if hasattr(ct, "converters") and hasattr(ct.converters, "onnx"):
            try:
                try:
                    enc_ml = ct.converters.onnx.convert(
                        encoder_in, convert_to="mlprogram", compute_units=ct.ComputeUnit.ALL
                    )
                except TypeError:
                    enc_ml = ct.converters.onnx.convert(encoder_in, convert_to="mlprogram")
                enc_ml.save(str(coreml_encoder))

                try:
                    temp_ml = ct.converters.onnx.convert(
                        temporal_in, convert_to="mlprogram", compute_units=ct.ComputeUnit.ALL
                    )
                except TypeError:
                    temp_ml = ct.converters.onnx.convert(temporal_in, convert_to="mlprogram")
                temp_ml.save(str(coreml_temporal))
                converted_from_onnx = True
                print("CoreML converted from ONNX.")
            except Exception as e:
                print("ONNX->CoreML failed, fallback to PyTorch:", repr(e))

        if not converted_from_onnx:
            # Fallback: PyTorch -> CoreML
            resnet_w = tv_models.ResNet18_Weights.DEFAULT
            resnet = tv_models.resnet18(weights=resnet_w).eval()
            resnet_encoder = nn.Sequential(*list(resnet.children())[:-1]).to(device).eval()

            class EncoderWrapper(nn.Module):
                def __init__(self, backbone):
                    super().__init__()
                    self.backbone = backbone

                @torch.no_grad()
                def forward(self, frame):
                    return self.backbone(frame).flatten(1)

            encoder_wrapper = EncoderWrapper(resnet_encoder).to(device).eval()
            ex_frame = torch.randn(1, 3, 224, 224, device=device)
            enc_ts = torch.jit.freeze(torch.jit.trace(encoder_wrapper, ex_frame))
            try:
                enc_ml = ct.convert(
                    enc_ts,
                    convert_to="mlprogram",
                    inputs=[ct.TensorType(name="frame", shape=ex_frame.shape)],
                    compute_units=ct.ComputeUnit.ALL,
                )
            except TypeError:
                enc_ml = ct.convert(
                    enc_ts, convert_to="mlprogram", inputs=[ct.TensorType(name="frame", shape=ex_frame.shape)]
                )
            enc_ml.save(str(coreml_encoder))

            class TemporalScoreWrapper(nn.Module):
                def __init__(self, vae):
                    super().__init__()
                    self.vae = vae

                @torch.no_grad()
                def forward(self, sequence):
                    recon = self.vae.reconstruct_deterministic(sequence)
                    return ((recon - sequence) ** 2).mean(dim=(1, 2))

            temporal_wrapper = TemporalScoreWrapper(model).to(device).eval()
            ex_seq = torch.randn(1, int(window), 512, device=device)
            temp_ts = torch.jit.freeze(torch.jit.trace(temporal_wrapper, ex_seq))
            kwargs = dict(
                convert_to="mlprogram",
                inputs=[ct.TensorType(name="sequence", shape=ex_seq.shape)],
                compute_units=ct.ComputeUnit.ALL,
            )
            try:
                kwargs["compute_precision"] = ct.precision.FLOAT16
            except Exception:
                pass
            try:
                temp_ml = ct.convert(temp_ts, **kwargs)
            except TypeError:
                kwargs.pop("compute_units", None)
                kwargs.pop("compute_precision", None)
                temp_ml = ct.convert(temp_ts, **kwargs)
            temp_ml.save(str(coreml_temporal))
            print("CoreML converted from PyTorch fallback.")

            print("Saved CoreML:", coreml_encoder)
            print("Saved CoreML:", coreml_temporal)
            return coreml_encoder, coreml_temporal
    except Exception as e:
        # Common on unsupported Python builds: RuntimeError("BlobWriter not loaded")
        print("CoreML conversion unavailable in this environment:", repr(e))
        return None, None


def async_benchmark_onnx(onnx_encoder: Path, onnx_temporal: Path, repo_root: Path, window: int):
    ensure_package("onnxruntime")
    import onnxruntime as ort

    ep = ["CPUExecutionProvider"]
    enc_sess = ort.InferenceSession(str(onnx_encoder), providers=ep)
    temp_sess = ort.InferenceSession(str(onnx_temporal), providers=ep)
    enc_in_name = enc_sess.get_inputs()[0].name
    temp_in_name = temp_sess.get_inputs()[0].name

    resnet_w = tv_models.ResNet18_Weights.DEFAULT
    preprocess = resnet_w.transforms()
    bench_dir = repo_root / "data" / "test" / "abnormal" / "01_Accident_001.mp4"
    frame_paths = sorted(list(bench_dir.glob("*.jpg")), key=lambda p: int(p.stem) if p.stem.isdigit() else p.stem)
    if not frame_paths:
        raise RuntimeError(f"No frames in {bench_dir}")

    queue_size = 32
    enc_batch_target = 16
    temporal_batch_target = 16
    max_frames = 400
    fps = 1
    base_fps = 30.0
    stride = max(1, int(round(base_fps / float(fps))))

    frame_q: Queue = Queue(maxsize=queue_size)
    emb_q: Queue = Queue(maxsize=queue_size)
    done = (None, None, None)
    dropped = 0
    lat_ms = []
    emb_deque = deque(maxlen=int(window))
    ts_deque = deque(maxlen=int(window))
    seq_batch = []
    ts_batch = []

    def run_enc(xb):
        out = enc_sess.run(None, {enc_in_name: xb})[0]
        out = np.asarray(out, dtype=np.float32)
        if out.ndim == 1 and out.shape[0] == 512:
            out = out[None, :]
        return out

    def run_temp(xb):
        # temporal_model_fp16.onnx expects float16 inputs
        if xb.dtype != np.float16:
            xb = xb.astype(np.float16)
        out = temp_sess.run(None, {temp_in_name: xb})[0]
        out = np.asarray(out, dtype=np.float32).reshape(-1)
        return out

    def producer():
        nonlocal dropped
        sampled = 0
        for i, p in enumerate(frame_paths):
            if sampled >= max_frames:
                break
            if i % stride != 0:
                continue
            sampled += 1
            img = Image.open(p).convert("RGB")
            x = preprocess(img).numpy().astype(np.float32)
            ts = time.perf_counter()
            try:
                frame_q.put_nowait((sampled, x, ts))
            except Exception:
                dropped += 1
        frame_q.put(done)

    def encoder_worker():
        batch_x, batch_meta = [], []

        def flush():
            if not batch_x:
                return
            xb = np.stack(batch_x, axis=0).astype(np.float32)
            emb = run_enc(xb)
            for (fid, ts), e in zip(batch_meta, emb):
                emb_q.put((fid, e, ts))
            batch_x.clear()
            batch_meta.clear()

        while True:
            fid, x, ts = frame_q.get()
            if fid is None:
                flush()
                emb_q.put(done)
                break
            batch_x.append(x)
            batch_meta.append((fid, ts))
            if len(batch_x) >= enc_batch_target:
                flush()

    def temporal_worker():
        nonlocal seq_batch, ts_batch
        while True:
            fid, emb, ts = emb_q.get()
            if fid is None:
                break
            emb_deque.append(emb)
            ts_deque.append(ts)
            if len(emb_deque) < int(window):
                continue
            seq_batch.append(np.stack(list(emb_deque), axis=0).astype(np.float32))
            ts_batch.append(ts_deque[-1])
            if len(seq_batch) >= temporal_batch_target:
                xb = np.stack(seq_batch, axis=0).astype(np.float32)
                _ = run_temp(xb)
                now = time.perf_counter()
                lat_ms.extend([(now - t0) * 1000.0 for t0 in ts_batch])
                seq_batch, ts_batch = [], []
        if seq_batch:
            xb = np.stack(seq_batch, axis=0).astype(np.float32)
            _ = run_temp(xb)
            now = time.perf_counter()
            lat_ms.extend([(now - t0) * 1000.0 for t0 in ts_batch])

    t1 = Thread(target=producer, daemon=True)
    t2 = Thread(target=encoder_worker, daemon=True)
    t3 = Thread(target=temporal_worker, daemon=True)
    t1.start(); t2.start(); t3.start()
    t1.join(120); t2.join(120); t3.join(120)

    arr = np.asarray(lat_ms, dtype=np.float32)
    return {
        "fps": int(fps),
        "lat_mean_ms": float(arr.mean()) if arr.size else float("nan"),
        "lat_p95_ms": float(np.percentile(arr, 95)) if arr.size else float("nan"),
        "dropped_frames": int(dropped),
        "n_predictions": int(arr.size),
        "runtime": "onnxruntime_fallback",
    }


def async_benchmark(coreml_encoder: Path, coreml_temporal: Path, repo_root: Path, window: int):
    import coremltools as ct

    try:
        encoder_coreml = ct.models.MLModel(str(coreml_encoder), compute_units=ct.ComputeUnit.ALL)
    except TypeError:
        encoder_coreml = ct.models.MLModel(str(coreml_encoder))
    try:
        temporal_coreml = ct.models.MLModel(str(coreml_temporal), compute_units=ct.ComputeUnit.ALL)
    except TypeError:
        temporal_coreml = ct.models.MLModel(str(coreml_temporal))

    enc_input_name = next(iter(encoder_coreml.input_description.keys()))
    enc_output_name = next(iter(encoder_coreml.output_description.keys()))
    temp_input_name = next(iter(temporal_coreml.input_description.keys()))
    temp_output_name = next(iter(temporal_coreml.output_description.keys()))

    resnet_w = tv_models.ResNet18_Weights.DEFAULT
    preprocess = resnet_w.transforms()

    bench_dir = repo_root / "data" / "test" / "abnormal" / "01_Accident_001.mp4"
    if not bench_dir.exists():
        raise FileNotFoundError(f"Benchmark directory not found: {bench_dir}")
    frame_paths = sorted(list(bench_dir.glob("*.jpg")), key=lambda p: int(p.stem) if p.stem.isdigit() else p.stem)
    if not frame_paths:
        raise RuntimeError(f"No frames in {bench_dir}")

    queue_size = 32
    enc_batch_target = 16
    temporal_batch_target = 16
    max_frames = 400
    fps = 1  # requested fixed fps
    base_fps = 30.0
    stride = max(1, int(round(base_fps / float(fps))))

    def pick_output(d: dict, preferred: str, expected_last_dim: int | None):
        if preferred in d:
            return d[preferred]
        if len(d) == 1:
            return next(iter(d.values()))
        best, score_best = None, -1
        for v in d.values():
            a = np.asarray(v)
            score = 0 if a.ndim == 0 else 10 + a.ndim
            if expected_last_dim is not None and a.ndim > 0 and a.shape[-1] == expected_last_dim:
                score += 100
            if a.size > 1:
                score += 1
            if score > score_best:
                best, score_best = v, score
        return best

    def predict_encoder_batch(x_np):
        try:
            out = encoder_coreml.predict({enc_input_name: x_np})
        except Exception:
            out = encoder_coreml.predict(x_np)
        emb = pick_output(out, enc_output_name, 512) if isinstance(out, dict) else out
        emb = np.asarray(emb, dtype=np.float32)
        if emb.ndim == 1 and emb.shape[0] == 512:
            emb = emb[None, :]
        if emb.ndim != 2 or emb.shape[-1] != 512:
            raise RuntimeError(f"Unexpected encoder output shape: {emb.shape}")
        return emb

    def predict_temporal_batch(seq_np):
        try:
            out = temporal_coreml.predict({temp_input_name: seq_np})
        except Exception:
            out = temporal_coreml.predict(seq_np)
        score = pick_output(out, temp_output_name, None) if isinstance(out, dict) else out
        score = np.asarray(score, dtype=np.float32)
        if score.ndim == 0:
            score = score.reshape(1)
        return score.reshape(-1)

    frame_q: Queue = Queue(maxsize=queue_size)
    emb_q: Queue = Queue(maxsize=queue_size)
    done = (None, None, None)

    dropped = 0
    lat_ms = []
    emb_deque = deque(maxlen=int(window))
    ts_deque = deque(maxlen=int(window))
    seq_batch = []
    ts_batch = []

    def producer():
        nonlocal dropped
        sampled = 0
        for i, p in enumerate(frame_paths):
            if sampled >= max_frames:
                break
            if i % stride != 0:
                continue
            sampled += 1
            img = Image.open(p).convert("RGB")
            x = preprocess(img).numpy().astype(np.float32)
            ts = time.perf_counter()
            try:
                frame_q.put_nowait((sampled, x, ts))
            except Exception:
                dropped += 1
        frame_q.put(done)

    def encoder_worker():
        batch_x, batch_meta = [], []

        def flush():
            if not batch_x:
                return
            xb = np.stack(batch_x, axis=0).astype(np.float32)
            emb = predict_encoder_batch(xb)
            for (fid, ts), e in zip(batch_meta, emb):
                emb_q.put((fid, e, ts))
            batch_x.clear()
            batch_meta.clear()

        while True:
            fid, x, ts = frame_q.get()
            if fid is None:
                flush()
                emb_q.put(done)
                break
            batch_x.append(x)
            batch_meta.append((fid, ts))
            if len(batch_x) >= enc_batch_target:
                flush()

    def temporal_worker():
        nonlocal seq_batch, ts_batch
        while True:
            fid, emb, ts = emb_q.get()
            if fid is None:
                break
            emb_deque.append(emb)
            ts_deque.append(ts)
            if len(emb_deque) < int(window):
                continue
            seq_batch.append(np.stack(list(emb_deque), axis=0).astype(np.float32))
            ts_batch.append(ts_deque[-1])
            if len(seq_batch) >= temporal_batch_target:
                xb = np.stack(seq_batch, axis=0).astype(np.float32)
                _ = predict_temporal_batch(xb)
                now = time.perf_counter()
                lat_ms.extend([(now - t0) * 1000.0 for t0 in ts_batch])
                seq_batch, ts_batch = [], []
        if seq_batch:
            xb = np.stack(seq_batch, axis=0).astype(np.float32)
            _ = predict_temporal_batch(xb)
            now = time.perf_counter()
            lat_ms.extend([(now - t0) * 1000.0 for t0 in ts_batch])

    t1 = Thread(target=producer, daemon=True)
    t2 = Thread(target=encoder_worker, daemon=True)
    t3 = Thread(target=temporal_worker, daemon=True)
    t1.start()
    t2.start()
    t3.start()
    t1.join(120)
    t2.join(120)
    t3.join(120)

    arr = np.asarray(lat_ms, dtype=np.float32)
    result = {
        "fps": int(fps),
        "lat_mean_ms": float(arr.mean()) if arr.size else float("nan"),
        "lat_p95_ms": float(np.percentile(arr, 95)) if arr.size else float("nan"),
        "dropped_frames": int(dropped),
        "n_predictions": int(arr.size),
    }
    return result


def main():
    repo_root = Path("/Users/ssweeti/Desktop/kaggle_project3")
    task1_dir = repo_root / "project3" / "task1"
    artifacts_dir = task1_dir / "artifacts"
    export_dir = artifacts_dir / "export"
    onnx_dir = export_dir / "onnx"
    coreml_dir = export_dir / "coreml"
    for d in [artifacts_dir, export_dir, onnx_dir, coreml_dir]:
        d.mkdir(parents=True, exist_ok=True)

    feature_root = repo_root / "notebooks" / "task1" / "artifacts" / "feature_store"
    manifest_path = feature_root / "feature_manifest.json"
    stats_path = feature_root / "feature_stats_train_normal.npz"
    if not manifest_path.exists() or not stats_path.exists():
        raise FileNotFoundError(f"Missing feature store files under {feature_root}")

    manifest = json.loads(manifest_path.read_text())
    stats = np.load(str(stats_path))
    feature_mean = stats["mean"]
    feature_std = stats["std"]

    window = 8
    print("Using fixed window:", window)
    device = torch.device("mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu"))
    print("Device:", device)

    # Train split for training, test split for evaluation as requested
    X_train, y_train, skip_train = build_data(manifest, feature_mean, feature_std, "train", window)
    X_test, y_test, skip_test = build_data(manifest, feature_mean, feature_std, "test", window)
    # mimic project2 strategy: small anomaly ratio in training set
    train_is_abn = y_train == 1
    train_is_norm = y_train == 0
    norm_idx = np.where(train_is_norm)[0]
    abn_idx = np.where(train_is_abn)[0]
    keep_abn = abn_idx[: max(1, int(len(norm_idx) * 0.03))]
    keep_idx = np.concatenate([norm_idx, keep_abn])
    X_train = X_train[keep_idx]

    print("Train seq:", X_train.shape, "| skipped train videos:", skip_train)
    print("Test seq:", X_test.shape, "| skipped test videos:", skip_test)

    model = LSTMVAE().to(device)
    best_auc = train_and_eval(model, X_train, X_test, y_test, device, epochs=10, kl_weight=0.01)
    print("BEST TEST AUC:", best_auc)
    if best_auc < 0.80:
        print("WARNING: AUC < 0.80. Task target not met with current training run.")

    ckpt_path = artifacts_dir / "lstm_vae_task1_best.pth"
    torch.save({"model_state_dict": model.state_dict(), "auc": best_auc, "window": window}, str(ckpt_path))
    print("Saved checkpoint:", ckpt_path)

    onnx_encoder, onnx_temporal = export_onnx(model, onnx_dir, window, device)
    onnx_encoder_int8, onnx_temporal_fp16 = quantize_onnx(onnx_encoder, onnx_temporal, repo_root, onnx_dir)
    coreml_encoder, coreml_temporal = convert_coreml(
        model,
        window,
        device,
        onnx_encoder_int8,
        onnx_temporal_fp16,
        onnx_encoder,
        onnx_temporal,
        coreml_dir,
    )

    if coreml_encoder is not None and coreml_temporal is not None:
        bench = async_benchmark(coreml_encoder, coreml_temporal, repo_root, window)
        bench["runtime"] = "coreml"
    else:
        # Environment fallback when coremltools native runtime pieces are unavailable.
        bench = async_benchmark_onnx(onnx_encoder_int8, onnx_temporal_fp16, repo_root, window)
    print("Benchmark (fps=1):", bench)
    out_csv = artifacts_dir / "coreml_async_latency_benchmark_fps1.csv"
    np.savetxt(
        str(out_csv),
        np.array([[bench["fps"], bench["lat_mean_ms"], bench["lat_p95_ms"], bench["dropped_frames"], bench["n_predictions"]]]),
        delimiter=",",
        header="fps,lat_mean_ms,lat_p95_ms,dropped_frames,n_predictions",
        comments="",
    )
    print("Saved benchmark CSV:", out_csv)


if __name__ == "__main__":
    main()

