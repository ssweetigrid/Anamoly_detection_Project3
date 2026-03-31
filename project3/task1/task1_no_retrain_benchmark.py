#!/usr/bin/env python3
from __future__ import annotations

import time
import csv
from collections import deque
from pathlib import Path
from queue import Queue
from threading import Thread

import numpy as np
from PIL import Image
from torchvision import models as tv_models


def load_coreml_model(path: Path):
    import coremltools as ct

    try:
        return ct.models.MLModel(str(path), compute_units=ct.ComputeUnit.ALL)
    except TypeError:
        return ct.models.MLModel(str(path))


def get_coreml_io_names(model):
    """
    Return (input_names, output_names) for a loaded CoreML MLModel.
    `model.input_description` is not reliably dict-like across coremltools versions.
    """
    input_names: list[str] = []
    output_names: list[str] = []

    # Preferred extraction path: model._spec.description.{input,output}
    try:
        spec = getattr(model, "_spec", None)
        desc = getattr(spec, "description", None) if spec is not None else None
        ins = getattr(desc, "input", None)
        outs = getattr(desc, "output", None)
        if ins is not None:
            for f in ins:
                n = getattr(f, "name", None)
                if n:
                    input_names.append(str(n))
        if outs is not None:
            for f in outs:
                n = getattr(f, "name", None)
                if n:
                    output_names.append(str(n))
    except Exception:
        pass

    # Fallback heuristic (older dict-like behavior)
    if not input_names:
        try:
            d = getattr(model, "input_description", None)
            if d is not None and hasattr(d, "keys"):
                input_names = [str(k) for k in list(d.keys())]
        except Exception:
            pass

    if not output_names:
        try:
            d = getattr(model, "output_description", None)
            if d is not None and hasattr(d, "keys"):
                output_names = [str(k) for k in list(d.keys())]
        except Exception:
            pass

    return input_names, output_names


def main():
    repo_root = Path("/Users/ssweeti/Desktop/kaggle_project3")
    task1_dir = repo_root / "project3" / "task1"
    artifacts_dir = task1_dir / "artifacts"
    export_dir = artifacts_dir / "export"
    onnx_dir = export_dir / "onnx"
    coreml_dir = export_dir / "coreml"

    # Existing artifacts only (no training)
    coreml_encoder = coreml_dir / "encoder_int8.mlpackage"
    coreml_temporal = coreml_dir / "temporal_model_fp16.mlpackage"
    onnx_encoder = onnx_dir / "encoder_int8.onnx"
    onnx_temporal = onnx_dir / "temporal_model_fp16.onnx"

    if not onnx_encoder.exists():
        onnx_encoder = onnx_dir / "encoder.onnx"
    if not onnx_temporal.exists():
        onnx_temporal = onnx_dir / "temporal_model.onnx"

    if not onnx_encoder.exists() or not onnx_temporal.exists():
        raise FileNotFoundError("Required ONNX artifacts missing. Run task1.py first.")

    # Force ONNXRuntime-only path for reliability in this environment.
    # (CoreML mlpackage may load but fail at predict-time with execution-plan errors.)
    use_coreml_encoder = False
    use_coreml_temporal = False

    encoder_runtime = "onnxruntime"
    temporal_runtime = "onnxruntime"

    enc_session = None
    temp_session = None
    encoder_model = None
    temporal_model = None
    enc_in_name = None
    enc_out_name = None
    temp_in_name = None
    temp_out_name = None

    import onnxruntime as ort

    if use_coreml_encoder:
        try:
            encoder_model = load_coreml_model(coreml_encoder)
            input_names, output_names = get_coreml_io_names(encoder_model)
            if not input_names or not output_names:
                raise RuntimeError("Could not extract CoreML encoder IO names")
            enc_in_name = input_names[0]
            enc_out_name = output_names[0]
            # Validate CoreML model can actually execute in this environment.
            # Some mlpackages load, but predict() fails at runtime execution-plan build.
            dummy_frame = np.zeros((1, 3, 224, 224), dtype=np.float32)
            _ = encoder_model.predict({enc_in_name: dummy_frame})
            encoder_runtime = "coreml"
        except Exception as e:
            print("Encoder CoreML unavailable, fallback ONNXRuntime:", repr(e))
            use_coreml_encoder = False

    if use_coreml_temporal:
        try:
            temporal_model = load_coreml_model(coreml_temporal)
            input_names, output_names = get_coreml_io_names(temporal_model)
            if not input_names or not output_names:
                raise RuntimeError("Could not extract CoreML temporal IO names")
            temp_in_name = input_names[0]
            temp_out_name = output_names[0]
            # Validate CoreML temporal model can execute.
            # Temporal model is trained with fixed window=8.
            dummy_seq = np.zeros((1, 8, 512), dtype=np.float32)
            _ = temporal_model.predict({temp_in_name: dummy_seq})
            temporal_runtime = "coreml"
        except Exception as e:
            print("Temporal CoreML unavailable, fallback ONNXRuntime:", repr(e))
            use_coreml_temporal = False

    if not use_coreml_encoder:
        enc_session = ort.InferenceSession(str(onnx_encoder), providers=["CPUExecutionProvider"])
        enc_in_name = enc_session.get_inputs()[0].name

    if not use_coreml_temporal:
        temp_session = ort.InferenceSession(str(onnx_temporal), providers=["CPUExecutionProvider"])
        temp_in_name = temp_session.get_inputs()[0].name
        # dtype expected by ONNX model
        temp_expected_dtype = str(temp_session.get_inputs()[0].type).lower()
    else:
        temp_expected_dtype = None

    print("Encoder runtime:", encoder_runtime)
    print("Temporal runtime:", temporal_runtime)

    # Pipeline settings (fixed request)
    fps = 1
    window = 8
    queue_size = 32
    enc_batch_target = 16
    temporal_batch_target = 16
    max_frames = 400
    base_fps = 30.0
    stride = max(1, int(round(base_fps / float(fps))))

    resnet_w = tv_models.ResNet18_Weights.DEFAULT
    preprocess = resnet_w.transforms()

    bench_dir = repo_root / "data" / "test" / "abnormal" / "01_Accident_001.mp4"
    frame_paths = sorted(list(bench_dir.glob("*.jpg")), key=lambda p: int(p.stem) if p.stem.isdigit() else p.stem)
    if not frame_paths:
        raise RuntimeError(f"No frames found in {bench_dir}")

    def pick_output(d: dict, preferred: str | None, expected_last_dim: int | None):
        if preferred is not None and preferred in d:
            return d[preferred]
        if len(d) == 1:
            return next(iter(d.values()))
        best = None
        best_score = -1
        for v in d.values():
            a = np.asarray(v)
            score = 0 if a.ndim == 0 else 10 + a.ndim
            if expected_last_dim is not None and a.ndim > 0 and a.shape[-1] == expected_last_dim:
                score += 100
            if a.size > 1:
                score += 1
            if score > best_score:
                best_score = score
                best = v
        return best

    def run_encoder(xb: np.ndarray) -> np.ndarray:
        if use_coreml_encoder:
            try:
                out = encoder_model.predict({enc_in_name: xb})
            except Exception:
                out = encoder_model.predict(xb)
            emb = pick_output(out, enc_out_name, 512) if isinstance(out, dict) else out
            emb = np.asarray(emb, dtype=np.float32)
        else:
            emb = enc_session.run(None, {enc_in_name: xb})[0]
            emb = np.asarray(emb, dtype=np.float32)

        if emb.ndim == 1 and emb.shape[0] == 512:
            emb = emb[None, :]
        if emb.ndim != 2 or emb.shape[-1] != 512:
            raise RuntimeError(f"Unexpected encoder output shape: {emb.shape}")
        return emb

    def run_temporal(xb: np.ndarray) -> np.ndarray:
        if use_coreml_temporal:
            try:
                out = temporal_model.predict({temp_in_name: xb})
            except Exception:
                out = temporal_model.predict(xb)
            score = pick_output(out, temp_out_name, None) if isinstance(out, dict) else out
            score = np.asarray(score, dtype=np.float32)
            if score.ndim == 0:
                score = score.reshape(1)
            return score.reshape(-1)
        else:
            # ONNX temporal fp16 expects float16 input
            if temp_expected_dtype is not None and "float16" in temp_expected_dtype and xb.dtype != np.float16:
                xb = xb.astype(np.float16)
            out = temp_session.run(None, {temp_in_name: xb})[0]
            out = np.asarray(out, dtype=np.float32)
            if out.ndim == 0:
                out = out.reshape(1)
            return out.reshape(-1)

    frame_q: Queue = Queue(maxsize=queue_size)
    emb_q: Queue = Queue(maxsize=queue_size)
    done = (None, None, None)

    dropped = 0
    lat_ms = []
    emb_deque = deque(maxlen=window)
    ts_deque = deque(maxlen=window)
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
        batch_x = []
        batch_meta = []

        def flush():
            if not batch_x:
                return
            xb = np.stack(batch_x, axis=0).astype(np.float32)
            emb = run_encoder(xb)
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
            if len(emb_deque) < window:
                continue
            seq_batch.append(np.stack(list(emb_deque), axis=0).astype(np.float32))
            ts_batch.append(ts_deque[-1])
            if len(seq_batch) >= temporal_batch_target:
                xb = np.stack(seq_batch, axis=0).astype(np.float32)
                _ = run_temporal(xb)
                now = time.perf_counter()
                lat_ms.extend([(now - t0) * 1000.0 for t0 in ts_batch])
                seq_batch, ts_batch = [], []
        if seq_batch:
            xb = np.stack(seq_batch, axis=0).astype(np.float32)
            _ = run_temporal(xb)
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
        "encoder_runtime": encoder_runtime,
        "temporal_runtime": temporal_runtime,
    }
    print("Benchmark result:", result)

    out_csv = artifacts_dir / "coreml_async_latency_benchmark_fps1_no_retrain.csv"
    with out_csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(result.keys()))
        writer.writeheader()
        writer.writerow(result)
    print("Saved:", out_csv)


if __name__ == "__main__":
    main()

