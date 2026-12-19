# AI Integrity Assurance Layer

An offline-first Computer Vision security and integrity assurance platform built for **SIH26228: Trustworthy Computer Vision Integrity Assurance for Data, Models and Inference Outputs in Multi-Contributor Pipelines**.

The application helps teams and reviewers verify that training datasets, saved AI models, multi-step inference histories, and incoming data distributions have not been corrupted, tampered with, or silently degraded.

---

## 1. Problem Statement

Multi-contributor Computer Vision (CV) pipelines face integrity risks at every stage:

- Corrupted, duplicated, or mislabeled training images submitted by contributors
- Unauthorized modifications, unsafe pickle payloads, or weight tampering in model artifacts
- Missing or altered provenance between inputs, preprocessing steps, models, and final predictions
- Silent data distribution shifts and model behaviour changes in production

**AI Integrity Assurance Layer** addresses these challenges completely offline without relying on cloud APIs or external telemetry services.

---

## 2. Project Objectives

- Verify cryptographic file integrity and structural quality of YOLO, COCO, and image datasets.
- Screen training data for label flipping, systematic mislabeling, repeated patch patterns, duplicate flooding, and statistical outliers.
- Detect model file tampering, unsafe pickle opcodes, architecture/configuration mismatches, and tensor weight modifications.
- Reconstruct and cryptographically verify multi-hop inference lineage as a Directed Acyclic Graph (DAG).
- Measure numerical, categorical, image, embedding, and model-behaviour drift.
- Aggregate findings into a cross-module risk score and tamper-evident SQLite audit trail.

---

## 3. Key Features (Currently Implemented: Phase 1 – Phase 5A)

### Dataset Integrity (`modules/dataset_integrity.py`)
- SHA-256 directory manifest verification and dataset tree hashing
- Image decode health checks (corrupted/unreadable/blank image detection)
- Exact (SHA-256) and perceptual near-duplicate (pHash) clustering and contributor flooding analysis
- YOLO and COCO annotation validation
- Label-flipping analysis, contributor/class-wise systematic mislabeling statistics, localized spatial patch-pattern screening (screening, not proof of backdoors), and statistical visual-feature OOD screening
- Deduplicated contributor and batch risk attribution

### Model Integrity (`modules/model_integrity.py`)
- SHA-256 model artifact verification and Ed25519 attestation checks
- Static pickle opcode inspection (detects unsafe deserialization payloads without executing them)
- Architecture, configuration, version, and per-tensor weight fingerprinting for `.safetensors`, `.pt`/`.pth`, `.onnx`, and TorchScript (when optional ML runtimes are installed)

### Inference Provenance (`modules/inference_provenance.py`)
- Single/batch inference envelope verification (Ed25519 / HMAC signatures, input SHA-256 binding, bounding-box/timestamp validation)
- Multi-hop Directed Acyclic Graph (DAG) workflow reconstruction, cycle detection, missing-parent/broken-linkage detection, and model-dependency verification

### Drift Detection (`modules/drift_detection.py`)
- Image distribution shift (luminance, contrast, color, sharpness via PSI, KS test, Jensen-Shannon distance)
- Tabular numerical, categorical, missing-value, range, and outlier drift (PSI, KS, Chi-square, JS)
- Precomputed embedding drift (centroid cosine shift, similarity KS test, RBF MMD²)
- Model behaviour & prediction drift (class frequency, confidence, entropy, class dominance)
- Historical drift trend tracking backed by SQLite

### Risk Assessment & Tamper-Evident Audit Logging (`modules/risk_engine.py`, `modules/audit_logger.py`)
- Cross-module weighted risk scoring (`0–100`) and severity classification (`LOW`, `MEDIUM`, `HIGH`, `CRITICAL`)
- JSON and Markdown compliance report export to `reports/`
- Local SQLite audit database in **WAL mode** (`PRAGMA journal_mode=WAL`, `busy_timeout=10000`) with SHA-256 hash chaining (`GENESIS -> prev_hash -> entry_hash`) and automatic secret redaction

### Authentication & Role-Based Access Control (`utils/auth.py`)
- Optional operator sign-in using `scrypt` password hashing and idle/absolute session timeouts
- Role-based page and action permissions (`admin`, `auditor`, `viewer`)
- Configurable allowed-directory containment and safe upload staging (`utils/file_utils.py`)

### Signed Dataset Manifests & Trusted Registry (`modules/dataset_integrity.py`, `modules/registry.py`)
- Ed25519 signed dataset manifest creation (`build_signed_dataset_manifest`) and public-key-only verification (`verify_signed_dataset_manifest`)
- Local `TrustedRegistry` (`data/registry/`) for active/revoked Ed25519 public keys (refuses private keys), signed dataset manifests, and model manifests
- Full backward compatibility with existing unsigned `manifest.json` workflows

---

## 4. System Architecture

```mermaid
flowchart TB
    UI["Streamlit Dashboard (app.py)"]
    UI --> DS["Dataset Integrity"]
    UI --> MD["Model Integrity"]
    UI --> PR["Inference Provenance DAG"]
    UI --> DR["Drift Detection"]

    DS --> RE["Risk Engine (modules/risk_engine.py)"]
    MD --> RE
    PR --> RE
    DR --> RE

    DS --> REG["Trusted Registry (modules/registry.py)"]
    MD --> REG

    RE --> AL["SQLite WAL Audit Logger (modules/audit_logger.py)"]
    AL --> DB["data/audit_logs.db"]
```

---

## 5. Technology Stack

- **Language:** Python 3.11
- **Dashboard & Visualization:** Streamlit (`>=1.38.0`), Plotly (`>=5.22.0`), Pandas (`>=2.2.0`)
- **Image & Statistical Analysis:** OpenCV (`opencv-python`), Pillow, `ImageHash`, NumPy, SciPy, scikit-learn
- **Cryptography & Validation:** `cryptography` (Ed25519, HMAC-SHA256, `scrypt`), `jsonschema`
- **Storage:** Local SQLite (WAL mode) + canonical JSON files
- **Testing & Packaging:** `pytest`, Streamlit `AppTest`, Docker & Docker Compose

---

## 6. Project Folder Structure

```text
ai-integrity-assurance-layer/
├── app.py                        # Beginner-friendly Streamlit dashboard
├── modules/
│   ├── audit_logger.py           # SQLite WAL hash-chained audit & alert store
│   ├── dataset_integrity.py      # Dataset validation, Phase 2A threats & signed manifests
│   ├── drift_detection.py        # Image, tabular, embedding & prediction drift
│   ├── inference_provenance.py   # Signed inference records & multi-hop DAG verification
│   ├── model_integrity.py        # Model hashing, static pickle scan & weight checks
│   ├── registry.py               # Offline TrustedRegistry for keys, datasets & models
│   ├── risk_engine.py            # Cross-module risk scoring & JSON/Markdown export
│   └── schemas.py                # Shared dataclasses, enums & exceptions
├── utils/
│   ├── auth.py                   # Operator scrypt authentication & RBAC
│   ├── config.py                 # Offline configuration profiles & capability probing
│   ├── file_utils.py             # Safe path resolution, upload guards & secret redaction
│   ├── hash_utils.py             # SHA-256, canonical JSON, HMAC & Ed25519 helpers
│   ├── key_manager.py            # Public key loading & offline keypair rotation
│   ├── logging_utils.py          # Rotating file logs & system health diagnostics
│   ├── sample_generator.py       # Offline synthetic dataset & model generator
│   └── ui_components.py          # Reusable light-theme Streamlit UI helpers
├── tests/                        # Unit, integration, security & E2E pytest suites
├── .streamlit/config.toml        # Light SaaS theme defaults
├── .env.example                  # Safe environment variable template (no secrets)
├── Dockerfile                    # Non-root offline container definition
├── docker-compose.yml            # Local production container configuration
└── requirements.txt              # Python dependencies
```

---

## 7. Installation Instructions (Windows PowerShell)

1. **Clone the repository** and enter the project folder:
   ```powershell
   git clone <your-repo-url>
   cd ai-integrity-assurance-layer
   ```
2. **Create and activate a Python 3.11 virtual environment:**
   ```powershell
   python -m venv venv
   .\venv\Scripts\Activate.ps1
   ```
3. **Install dependencies:**
   ```powershell
   pip install -r requirements.txt
   ```
4. **Generate offline synthetic sample datasets and test models** (excluded from Git to keep the repository lightweight):
   ```powershell
   python -m utils.sample_generator
   ```

---

## 8. Environment Configuration

Copy `.env.example` to `.env` if you want to customize runtime behavior:

```powershell
Copy-Item .env.example .env
```

Key variables in `.env.example`:
- `AI_ASSURANCE_ENV`: `development` | `testing` | `production`
- `AI_ASSURANCE_AUTH_ENABLED`: `true` to enforce operator sign-in & RBAC (defaults to `true` in `production`)
- `AI_ASSURANCE_ENFORCE_ALLOWED_DIRS`: `true` to restrict file access to `AI_ASSURANCE_ALLOWED_DIRS`
- `AI_ASSURANCE_LOG_LEVEL`: `INFO` | `DEBUG` | `WARNING` | `ERROR`
- `AI_ASSURANCE_ED25519_PUBLIC_KEY_PATH`: optional path to a trusted Ed25519 public key PEM (never commit private keys)

---

## 9. Running the Streamlit Application

```powershell
.\venv\Scripts\streamlit.exe run app.py
```

Then open `http://localhost:8501` in your browser.

---

## 10. Running Tests

Run the complete `pytest` suite:

```powershell
.\venv\Scripts\python.exe -m pytest -v
```

Current verified test baseline: **70/70 tests passing**.

---

## 11. Docker Setup

Build and start the containerized application on localhost (`127.0.0.1:8501`) with persistent `data/`, `reports/`, and `logs/` volumes:

```powershell
docker compose up --build
```

In `docker-compose.yml`, production security defaults are enabled (`AI_ASSURANCE_ENV=production`, `AI_ASSURANCE_AUTH_ENABLED=true`, `AI_ASSURANCE_ENFORCE_ALLOWED_DIRS=true`). On first launch, the dashboard prompts you to bootstrap an initial `admin` operator account stored as a `scrypt` hash in `data/users.json`.

---

## 12. Security Considerations & Current Limitations

- **Offline Single-Node Design:** Designed for local/offline single-operator or controlled internal deployment—not multi-tenant cloud SaaS.
- **Private Keys:** Private Ed25519 signing keys are never stored in the repository or loaded by the dashboard/verification API. Keep signing keys outside the project directory and restrict filesystem permissions.
- **Detection Scope:** Patch-trigger screening and statistical OOD screening are heuristic indicators, not formal guarantees against arbitrary invisible backdoors or semantic OOD inputs.
- **Untrusted Pickles:** `.pkl` files are inspected statically for unsafe opcodes and are never unpickled during verification.

---

## 13. Future Scope (Planned, Not Yet Implemented)

The following Pipeline Integration Mode features are planned for upcoming phases and are **not** yet implemented:

- **Phase 5B – Reusable Python SDK (`sdk/`):** `PipelineAssuranceClient`, automatic sliding-window `DriftMonitor`, `InferenceTracker`, and configurable `fail_closed` / `fail_open` policies.
- **Phase 5C – Local Monitoring API (`api/`):** Localhost-bound HTTP ingestion API with HMAC/Bearer auth and replay protection.
- **Phase 5D – Dashboard Pipeline Monitor & Demo:** Live display of SDK-submitted pipeline runs and security alerts in the Streamlit UI, plus an end-to-end OpenCV/PyTorch integration demo.

---

## 14. License

No open-source license has been selected yet. Please choose a license (for example, MIT or Apache-2.0) and add a `LICENSE` file before publishing publicly.
