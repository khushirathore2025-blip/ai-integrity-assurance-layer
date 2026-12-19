# PHASE 2D REPORT: Advanced AI Drift Detection & Behavior Monitoring

**Project:** AI Integrity Assurance Layer (SIH26228)  
**Location:** `D:\AI-Integrity-Assurance`  
**Date:** 2026-12-16  
**Status:** Completed & Verified (`54 passed` in `pytest`, `APPTEST_OK`, live HTTP `/_stcore/health` `200 ok`)

---

## 1. Objectives Achieved
Upgraded `modules/drift_detection.py` and its supporting dashboard, sample generator, and test suite to monitor data distribution drift (numerical, categorical, missingness, range, outliers), precomputed embedding drift, model prediction/behavior drift, historical drift & recovery trends, and Phase 2C provenance correlation—completely offline and without altering SQLite schemas or breaking Phase 1, 2A, 2B, or 2C functionality.

---

## 2. Implemented Techniques & Statistical Methods

### A. Data Distribution Drift (`detect_distribution_shift`, `detect_tabular_drift`)
- **Image Batch Drift (Phase 1 Preserved + Provenance Linked):** Extracts 8 visual statistics (`mean_luminance`, `contrast_std`, `red_mean`, `green_mean`, `blue_mean`, `edge_density`, `blur_laplacian_var`, `aspect_ratio`), 32-bin grayscale histogram, and YOLO class priors using KS (`ks_2samp`), quantile-binned PSI (`_compute_psi`), and safe Jensen-Shannon distance (`_safe_js_distance`).
- **Tabular / Structured Feature Drift (`_analyze_tabular_features`):**
  - *Numerical features:* Two-sample KS test, PSI, reference min/max range expansion, and `1.5 * IQR` outlier-rate delta.
  - *Categorical features:* Jensen-Shannon distance, `scipy.stats.chi2_contingency`, and unseen category detection.
  - *Missingness:* Per-feature null/NaN/empty rate delta (`missing_value_drift`).

### B. Embedding-Based Drift (`detect_embedding_drift`)
- Evaluates precomputed 2D `.npy` or `.json` embedding matrices offline without downloading external models; probes optional `torch`/`onnxruntime` gracefully via `detect_runtime_capabilities()`.
- Computes L2-normalized centroid cosine similarity/distance, similarity-to-reference-centroid KS test, RBF-kernel Maximum Mean Discrepancy (`_compute_rbf_mmd2` with median heuristic), and per-sample robust MAD anomaly identification (`<= -3.0` MAD).

### C. Model Behavior Drift (`detect_model_behavior_drift`)
- Monitors predicted class frequency shift (Jensen-Shannon distance), unexpected class dominance (`share >= 0.65` and `delta >= 0.25`), Shannon entropy delta (`_shannon_entropy`), confidence score shift (KS & PSI), and low-confidence instability (`confidence < 0.50` rate jump).
- Explicitly distinguishes input-population-driven prediction shifts from isolated model behavior drift using `input_drift_detected`.

### D. Historical Drift Trends & Provenance Correlation
- **`analyze_historical_drift_trends`**: Queries existing `AuditLogger` SQLite `audit_events` (`module="drift_detection"`) to classify `INCREASING_DRIFT`, `RECOVERING`, `STABLE`, or `INSUFFICIENT_HISTORY` without modifying the database schema.
- **`resolve_provenance_context`**: Correlates drift findings with Phase 2C workflow manifests (`workflow_id`, `model_id`, `model_version`, `model_fingerprint`, `dataset_batch`) without fabricating missing fields.

### E. Streamlit Dashboard (`app.py`) & Samples (`utils/sample_generator.py`)
- Expanded `page_distribution_shift` into 4 tabs: **Image Batch Drift**, **Tabular / Feature Drift**, **Embedding & Behavior Drift**, and **Historical Drift Trends** (with Plotly trajectory chart).
- Added `data/sample_datasets/drift_scenarios/` containing synthetic tabular, embedding (`.npy`), and prediction drift datasets.

---

## 3. Files Modified & Created
- **Modified:** [modules/drift_detection.py](file:///D:/AI-Integrity-Assurance/modules/drift_detection.py)
- **Modified:** [utils/sample_generator.py](file:///D:/AI-Integrity-Assurance/utils/sample_generator.py)
- **Modified:** [app.py](file:///D:/AI-Integrity-Assurance/app.py) (`page_distribution_shift`)
- **Modified:** [PROJECT_MASTER_CONTEXT.md](file:///D:/AI-Integrity-Assurance/PROJECT_MASTER_CONTEXT.md)
- **Created:** [tests/test_drift_detection_phase2d.py](file:///D:/AI-Integrity-Assurance/tests/test_drift_detection_phase2d.py) (7 new Phase 2D tests)
- **Created:** [PHASE_2D_REPORT.md](file:///D:/AI-Integrity-Assurance/PHASE_2D_REPORT.md)

---

## 4. Verification & Test Results
- **`python -m pytest -v`**: **54 passed, 0 failed in 92.88s** (47 existing Phase 1/2A/2B/2C tests + 7 new Phase 2D tests).
- **`streamlit.testing.v1.AppTest` (`app.py`)**: **Passed (`APPTEST_OK`)**.
- **Live Streamlit Headless Probe (`/_stcore/health`)**: **`HEALTH_STATUS=200 BODY=ok`**.

---

## 5. Known Limitations & Remaining Tasks
- **Limitations:** Precomputed embeddings are required for embedding drift while optional `torch`/`onnxruntime` packages remain absent from `venv`; statistical tests require `>= 3` valid samples per side.
- **Remaining Tasks:** Expose Phase 2A `dataset_integrity` threat inputs in `app.py` (`page_dataset_integrity`), initialize Git (`git init`), and address Phase 3 production hardening (operator RBAC/auth if deployed as a shared service).
