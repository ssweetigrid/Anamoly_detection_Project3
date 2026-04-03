# Anomaly Detection — Project 3

Repository for overhead-traffic anomaly detection experiments. **Project 2** holds exploratory work and shared model utilities; **Project 3** is the main deliverable split into **four tasks**.

---

## Repository layout

```
.
├── .gitignore
├── project2/           # Experiments, baseline models, shared code
│   ├── app.py          # demo app 
│   ├── project2.ipynb
│   └── vae.py          # VAE checkpoint loading & helpers
└── project3/
    ├── task1/           # Deployment-oriented pipeline (ONNX, benchmark)
    ├── task2/           # Attention & localization (Grad-CAM, Streamlit)
    ├── task3/           # Latent concept steering & evaluation
    └── task4/           # Ablation: frame rate × window × threshold
```

---

## Experiments

The `project2/` folder contains **various experiments** and supporting code used across the project:

| Item              | Role                                                      |
|-------------------|-----------------------------------------------------------|
| `project2.ipynb`  | Training / evaluation notebook(s) and experiment history |
| `vae.py`          | VAE definitions, checkpoint loading, thresholds          |
| `app.py`          | Optional interactive demo around the trained detector    |

Checkpoints and paths referenced in Project 3 often point here (e.g. Transformer-VAE weights are uploaded on drive).

---

## Project 3 — Task-wise overview

### Task 1 — ONNX export, quantization & async benchmark

**Goal:** Train or use a temporal anomaly model, export **encoder** and **temporal** graphs to ONNX, quantize (e.g. int8 encoder / fp16 temporal where applicable), and benchmark an **async, queued** frame pipeline.

**Typical contents:**

- `task1.py` — end-to-end script: data → train → export → quantize → benchmark
- `task1_no_retrain_benchmark.py` — benchmark only from existing ONNX weights (no retraining)

---

### Task 2 — Spatial & temporal attention for anomaly localization

**Goal:** Explain **where** and **when** the model flags anomalies: temporal importance + **Grad-CAM** on the ResNet18 frame encoder.

**Contents:**

- `task2.ipynb` — analysis on precomputed features, FP/TP patterns, visualizations
- `streamlit_app.py` — upload a video, view per-frame scores, temporal bars, Grad-CAM overlays

**Run Streamlit (from repo root):**

---

### Task 3 — Latent concept steering

**Goal:** Steer the Transformer-VAE latent representation with **learned concept directions** (e.g. accident vs normal) and evaluate impact on ROC-AUC, per-anomaly-type AUC, and calibration on normal windows.

**Contents:**

- `task3.ipynb` — steering experiments, epsilon sweep, metrics
- `streamlit_concept_app.py` — interactive demo for concept-steered scoring on uploaded video
**Run Streamlit:**

**Takeaway:** Steering gives **interpretability and light control**; AUC gains are typically **small** versus the unchanged baseline.

---

### Task 4 — Ablation: frame rate × temporal window × reconstruction threshold

**Goal:** Without retraining, sweep **frame rate**, **temporal window**, and **reconstruction threshold (σ-based)** to report AUC-ROC, precision/recall at threshold, detection latency, and peak memory.

**Contents:**

- `task4.ipynb` — ablation tables, surfaces, Pareto-style summaries

**Takeaway:** LSTM-based settings often win on **gated AUC vs cost** in this study; Transformer behavior depends on evaluation mode (raw vs gated). Use the saved CSVs for exact numbers.

---

## How to run (quick reference)

| What                 | Command / location |
|----------------------|--------------------|
| All Experiments notebook   | Open `project2/project2.ipynb` |
| Task 1 full pipeline | `python project3/task1/task1.py` (from repo root) |
| Task 1 benchmark only | `python project3/task1/task1_no_retrain_benchmark.py` |
| Task 2 Streamlit     | `python -m streamlit run project3/task2/streamlit_app.py` |
| Task 3 Streamlit     | `python -m streamlit run project3/task3/streamlit_concept_app.py` |
| Task 4               | Open `project3/task4/task4.ipynb` |

---

## Data & large files

**Datasets, checkpoints, and ONNX/CoreML exports** are often **too large for GitHub**. They are not in the repo, download the assets below and place files according to the paths expected in each notebook/script.

### Dataset

- **Overhead-traffic / project data (Google Drive):** [Download data](https://drive.google.com/file/d/17JsRUlvpzbrB6g0cyy--OMHJ279yh_0A/view?usp=drive_link)

### Task reports (PDFs)

- **Final reports folder (Task 1–4):** [Final_reports_project3 on Google Drive](https://drive.google.com/drive/folders/1LHRqD0Sog6O9iUGsVUWzqHFH2dw_8mZ7?usp=drive_link)

---

## Author

Sweeti Swami
