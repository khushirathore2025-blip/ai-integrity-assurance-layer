# PROJECT_MASTER_CONTEXT.md
**AI Integrity Assurance Layer (SIH26228)** — Complete Technical Analysis & Handover Document  
*Generated from read-only source inspection of `D:\AI-Integrity-Assurance` (2026-12-15)*

---

## 1. Project Overview
- **Project Name:** AI Integrity Assurance Layer (`SIH26228`)
- **Problem Statement:** SIH26228 — *Trustworthy Computer Vision Integrity Assurance for Data, Models and Inference Outputs in Multi-Contributor Pipelines*.
- **Purpose & Problem Solved:** Multi-contributor computer vision (CV) pipelines face integrity and supply-chain threats across every lifecycle stage: corrupted or flooded training datasets, flipped/systematically mislabeled annotations, localized trigger patches, out-of-distribution (OOD) shifts, tampered or maliciously pickled model checkpoints (`pickle` code execution), unauthenticated or altered inference outputs, and mutable audit trails. This project provides a **100% offline** assurance layer that verifies data, models, inference provenance, and distribution shifts, aggregates contributor-level risk without double-counting, and logs every check into a tamper-evident SHA-256 hash-chained SQLite database.
- **Target Users:** ML/CV security engineers, MLOps pipeline maintainers, dataset curators reviewing multi-contributor submissions, and compliance/audit reviewers operating in air-gapped or offline environments.
- **Main Objectives:**
  1. Cryptographic and structural validation of CV datasets (`ImageDir`, `YOLO`, `COCO`) plus training-data threat screening.
  2. Safe static inspection and cryptographic verification of serialized CV model artifacts (`.onnx`, `.pt`, `.pth`, `.ts`, `.safetensors`, `.pkl`, `.bin`) without unsafe deserialization.
  3. Offline cryptographic provenance verification (Ed25519 & HMAC-SHA256) and sanity checking of CV inference outputs.
  4. Statistical distribution shift detection between baseline and incoming image batches.
  5. Cross-pillar risk scoring, contributor attribution, compliance reporting, and tamper-evident local auditing.
- **Real-World Use Cases:** Pre-ingestion vetting of crowd-sourced/multi-vendor YOLO & COCO datasets; pre-load security scanning of contributor model checkpoints; edge-to-cloud/edge-to-verifier signed inference verification; camera-stream visual drift monitoring.
- **Current Development Stage:** **Phase 1 + Phase 2A–2D + Phase 3 + Phase 4 (App Security, Auth/RBAC, Key Management, Config Profiles, Logging, Docker & Optimization) Complete** (see `PHASE_4_REPORT.md`, `DEPLOYMENT_GUIDE.md`, `SECURITY_CONFIGURATION.md`). Verified with `64 passed` in `pytest`, `pip check` clean, `AppTest` (both dev & auth-gate modes), live `/_stcore/health` `200 ok`, and `8.82 MB` peak memory on `500x32` embedding drift.

---

## 2. Technology Stack (Verified Installed Versions)
All packages below were verified in `D:\AI-Integrity-Assurance\venv` (`Python 3.11.9`):

| Layer | Technology / Library | Verified Version | Usage in Project |
| :--- | :--- | :--- | :--- |
| **Runtime** | Python | `3.11.9` | Core language (`venv` interpreter) |
| **Frontend / UI** | `streamlit` | `1.68.0` | Multi-page local web dashboard (`app.py`) |
| **Visualization** | `plotly` | `7.2.0` | Interactive dark-themed bar/line charts |
| **Tabular Data** | `pandas`, `pyarrow` | `3.1.2`, `26.0.1` | DataFrames in Streamlit tables |
| **Computer Vision** | `opencv-python` (`cv2`), `pillow` (`PIL`), `ImageHash` | `5.1.0.95`, `13.0.0`, `5.0.3` | Image decoding, Canny edges, Laplacian blur, resizing, perceptual pHash |
| **Scientific / Stats** | `numpy`, `scipy`, `scikit-learn` | `2.4.6`, `1.17.1`, `1.9.1` | `ks_2samp`, `chisquare`, `hypergeom`, `mannwhitneyu`, `jensenshannon`, PSI, z-scores |
| **Security / Crypto** | `cryptography`, Python stdlib (`hashlib`, `hmac`, `pickletools`) | `51.0.1` | Streaming SHA-256, HMAC-SHA256, Ed25519 keygen/sign/verify, static pickle opcode scanning |
| **Database** | SQLite (`sqlite3` stdlib) | Python 3.11 built-in | Local hash-chained audit database (`data/audit_logs.db`) |
| **Validation** | `jsonschema`, Python `dataclasses` | `4.26.0` | Structured schemas (`modules/schemas.py`) |
| **Testing** | `pytest` | `9.2.0` | Automated unit & integration test suite (64 tests) |
| **Optional Runtimes (NOT Installed)** | `torch`, `onnx`, `onnxruntime` | Not installed | Probed dynamically via `importlib`; gracefully skipped with `runtime_notes` when absent |

- **No Cloud / External APIs:** `AssuranceSettings.offline_only_enforced` is hardcoded `True`. Zero external HTTP calls are made by application logic.

---

## 3. Complete Project Architecture
- **Architectural Style:** Modular monolithic local Python application with strict separation between **UI (`app.py`)**, **domain verification engines (`modules/`)**, **shared cryptography/file/config utilities (`utils/`)**, and **local persistence (`data/`, `reports/`)**.
- **Frontend Architecture:** Single-entry Streamlit script (`app.py`) with sidebar `st.radio` navigation across 8 pages. Uses `st.session_state["reports"]` to accumulate `VerificationReport` objects during an interactive session and writes every executed report to `AuditLogger`.
- **Backend Architecture:** Pure Python module functions returning standardized `VerificationReport` or `RiskAssessmentResult` dataclasses containing `Finding` lists, `ModuleStatus`, `Severity`, `metrics`, `runtime_notes`, and `errors`.
- **Database Architecture:** Single SQLite file (`data/audit_logs.db`) containing an append-only, SHA-256 hash-chained `audit_events` table.
- **Client-Server / Communication:** No custom REST API, GraphQL, or custom WebSocket server exists; Streamlit serves the UI locally over HTTP/WebSocket via its internal server (`uvicorn`/`tornado`).

```mermaid
flowchart TB
    UI["app.py (Streamlit 8-Page Dashboard)"]
    SS["st.session_state['reports']"]
    CFG["utils/config.py (AssuranceSettings & Runtime Probing)"]

    subgraph Modules ["Core Verification & Risk Modules (modules/)"]
        DS["dataset_integrity.py"]
        MD["model_integrity.py"]
        INF["inference_provenance.py"]
        DRF["drift_detection.py"]
        RSK["risk_engine.py"]
        AUD["audit_logger.py"]
        SCH["schemas.py (Finding, VerificationReport, RiskAssessmentResult)"]
    end

    subgraph Utils ["Shared Utilities (utils/)"]
        FU["file_utils.py (Path Guards, JSON I/O, Secret Redaction)"]
        HU["hash_utils.py (SHA-256, Manifests, HMAC, Ed25519)"]
        SG["sample_generator.py (Offline Synthetic & Attack Data)"]
    end

    subgraph Storage ["Local Offline Persistence"]
        DB[("data/audit_logs.db (SQLite Hash Chain)")]
        SET["data/settings.json (Optional)"]
        SMP["data/sample_datasets/ & data/reference_models/"]
        RPT["reports/ (JSON & Markdown Exports)"]
    end

    UI --> CFG
    UI <--> SS
    UI --> DS & MD & INF & DRF & RSK & AUD & SG
    DS & MD & INF & DRF & RSK --> SCH
    DS & MD & INF & DRF & AUD --> FU & HU
    AUD --> DB
    CFG --> SET
    RSK --> RPT
    SG --> SMP
```

---

## 4. Complete Folder & File Structure
Project root: `D:\AI-Integrity-Assurance` (Note: `C:\Users\THIN_15\OneDrive\Desktop\Minor\AI-Integrity-Assurance` also exists in the workspace directory listing, while active development and venv are at `D:\AI-Integrity-Assurance`).

| Path | Lines / Size | Responsibility & Key Symbols | Connections |
| :--- | :--- | :--- | :--- |
| `app.py` | 671 lines (29,763 B) | Streamlit UI, dark cyber CSS, 8 pages (`page_overview`, `page_dataset_integrity`, `page_model_integrity`, `page_inference_verification`, `page_distribution_shift`, `page_risk_assessment`, `page_audit_logs`, `page_settings`), `_render_report_panel`, `_record_report`. | Calls all 6 `modules/*`, `utils/config.py`, `utils/sample_generator.py`. |
| `requirements.txt` | 12 lines (202 B) | Offline compatible package pins (`streamlit`, `numpy`, `pandas`, `Pillow`, `opencv-python`, `scikit-learn`, `scipy`, `ImageHash`, `plotly`, `cryptography`, `jsonschema`, `pytest`). | Used for `venv` setup. |
| `README.md` | 38 lines (2,400 B) | Project summary and PowerShell launch commands. | Documentation only. |
| `modules/__init__.py` | 19 lines (337 B) | Re-exports `Finding`, `ModuleStatus`, `RiskLevel`, `RuntimeCapabilities`, `Severity`, `VerificationReport`. | Imports from `modules/schemas.py`. |
| `modules/schemas.py` | 221 lines (6,934 B) | Shared dataclasses (`Finding`, `VerificationReport`, `RuntimeCapabilities`, `RiskAssessmentResult`), enums (`Severity`, `ModuleStatus`, `RiskLevel`), exceptions (`IntegrityAssuranceError`, `ValidationError`, `PathSecurityError`, `CryptographicError`, `AuditStorageError`), `utc_now_iso`, `new_uuid`. | Imported by all `modules/` and `app.py`. |
| `modules/dataset_integrity.py` | 2,003 lines (89,233 B) | `verify_dataset_integrity` + helpers (`_inspect_single_image`, `_validate_yolo_annotations`, `_validate_coco_annotations`, `_analyze_near_duplicate_flooding`, `_analyze_label_flipping`, `_analyze_systematic_mislabeling`, `_analyze_backdoor_patch_screening`, `_analyze_ood_samples`, `_aggregate_contributor_and_batch_risk`). | Uses `utils/file_utils.py`, `utils/hash_utils.py`, `modules/schemas.py`. |
| `modules/model_integrity.py` | 571 lines (24,336 B) | `verify_model_integrity`, `build_model_attestation_payload`, `_scan_pickle_bytes_statically` (`pickletools.genops` without executing), `_inspect_safetensors`, `_inspect_onnx`. | Uses `utils/config.py`, `utils/file_utils.py`, `utils/hash_utils.py`. |
| `modules/inference_provenance.py` | 483 lines (21,210 B) | `create_signed_inference_record`, `verify_inference_provenance`, `_validate_predictions`, `_canonical_signable_body`. | Uses `utils/file_utils.py`, `utils/hash_utils.py`. |
| `modules/drift_detection.py` | 321 lines (12,719 B) | `detect_distribution_shift`, `_extract_image_features`, `_compute_psi`, `_extract_yolo_class_counts`. | Uses `utils/file_utils.py`, `utils/hash_utils.py`. |
| `modules/risk_engine.py` | 210 lines (7,810 B) | `assess_pipeline_risk`, `export_risk_assessment`, `_score_report`, `_classify_risk`, `MODULE_WEIGHTS`. | Uses `utils/config.py`, `utils/file_utils.py`. |
| `modules/audit_logger.py` | 273 lines (10,801 B) | `AuditLogger` (`log_event`, `log_report`, `query_events`, `verify_chain_integrity`), `GENESIS_HASH`. | Uses `utils/config.py`, `utils/file_utils.py`, `utils/hash_utils.py`. |
| `utils/__init__.py` | 1 line (62 B) | Package marker. | — |
| `utils/config.py` | 101 lines (3,598 B) | `AssuranceSettings`, `load_settings`, `save_settings`, `detect_runtime_capabilities`, `_probe_package`. | Used by `app.py`, `audit_logger.py`, `risk_engine.py`, `model_integrity.py`. |
| `utils/file_utils.py` | 137 lines (5,452 B) | `resolve_safe_path`, `list_files_by_extension`, `list_image_files`, `safe_read_json`, `safe_write_json`, `redact_secrets`, `format_bytes`, `get_project_root`. | Used across all modules. |
| `utils/hash_utils.py` | 180 lines (6,622 B) | `sha256_bytes`, `sha256_file`, `canonical_json_bytes`, `sha256_json`, `constant_time_compare`, `build_directory_manifest`, `verify_directory_manifest`, `hmac_sign_payload`, `hmac_verify_payload`, `generate_ed25519_keypair_pem`, `ed25519_sign_payload`, `ed25519_verify_payload`. | Used by dataset, model, inference, drift, audit modules. |
| `utils/sample_generator.py` | 398 lines (17,659 B) | `generate_all_samples` creating clean, tampered, drift, model, inference, and 5 separated `attacks/` datasets. | Imports `create_signed_inference_record`, `utils/file_utils.py`, `utils/hash_utils.py`. |
| `tests/` | 8 files | `conftest.py`, `test_dataset_integrity.py`, `test_dataset_threats.py`, `test_drift_detection.py`, `test_hash_and_file_utils.py`, `test_inference_provenance.py`, `test_model_integrity.py`, `test_risk_and_audit.py`. | 27 total pytest test cases. |
| `data/` | Runtime data dir | `audit_logs.db` (SQLite), `sample_datasets/` (`yolo_clean`, `yolo_tampered`, `coco_clean`, `drift_baseline`, `drift_shifted`, `attacks/*`), `reference_models/` (`safe_weights.safetensors`, `safe_checkpoint.pt`, `unsafe_payload.pkl`, `model_manifest.json`, `sample_inference_*.json`, `demo_keys/`). | Generated by `utils/sample_generator.py` & `AuditLogger`. |
| `reports/` | Output dir | Destination for exported `<assessment_id>.json` and `<assessment_id>.md` reports (currently empty). | Written by `export_risk_assessment`. |

---

## 5. All Features & Functionalities

### A. Fully Implemented Features
1. **Dataset Integrity & Training-Data Threat Screening (`modules/dataset_integrity.py`):**
   - SHA-256 directory manifest creation & verification (`build_directory_manifest`, `verify_directory_manifest`).
   - Full image decode verification (`Image.verify()` + `img.load()` + EXIF transpose) catching 0-byte/corrupt files and near-blank frames (`std_luminance < 1.0`).
   - Format auto-detection & validation for `image_dir`, `yolo` (missing/orphan `.txt`, numeric/NaN/Inf, class range, normalized `[0,1]` box & polygon validation), and `coco` (top-level keys, unique image IDs, disk existence, foreign-key references, pixel-bounds box checks).
   - Connected-component duplicate clustering (exact SHA-256 + pairwise `pHash <= hamming_threshold`, capped at `n <= 1500` images) and contributor/batch flooding quantification (`near_duplicate_flooding`).
   - Label-flipping analysis distinguishing `CONFIRMED_ERROR` (vs `reference_labels.json`) from `SUSPICIOUS_PATTERN` (duplicate/near-duplicate label conflict + 3-nearest-neighbor `8x8` thumbnail centroid ratio `< 0.65`).
   - Systematic mislabeling detection via leave-one-out/reference `chisquare` (`p < 0.01`) + Jensen-Shannon (`>= 0.15`), directed substitution tracking (`>= 3` & `>= 60%`), and per-class `mannwhitneyu` box area anomaly.
   - Localized backdoor/trigger screening across 4 `16x16` corners and `4x4` grid cells (`MAD <= 12.0`, `patch_std >= 12.0`, `min_pairwise_phash >= 8`, `purity >= 0.80`, `hypergeom` enrichment `p < 0.05` or high surround contrast), explicitly disclaimed as screening only.
   - Reference-based (or `n >= 8` self-baseline) 8-feature median/MAD OOD screening with per-sample `anomalous_features` evidence.
   - Deduplicated contributor & batch risk aggregation (`1.0x` top finding + `0.25x` secondary findings per `correlation_group`).
2. **Model Integrity & Deep Tampering Detection (`modules/model_integrity.py` — Phase 2B Upgraded):**
   - Streaming SHA-256 verification against direct hash, reference manifest JSON, or reference fingerprint JSON.
   - Offline Ed25519 signature verification (`build_model_attestation_payload`).
   - Deterministic multi-layer fingerprinting (`generate_model_fingerprint`, `save_model_fingerprint`, `register_model_fingerprint`) capturing `sha256`, `architecture_sha256`, `weights_sha256`, `model_version`, `config`, and composite `fingerprint_sha256`.
   - Missing, in-place modified, and replaced model artifact detection (`_compare_fingerprints`) with `expected_value`/`actual_value` evidence.
   - Static pickle opcode scanning via `pickletools.genops` on raw `.pkl` and `.pt`/`.pth`/`.ts`/`.torchscript` ZIP `*.pkl` entries, flagging dangerous imports (`os`, `posix`, `nt`, `subprocess`, `builtins.eval/exec/__import__`, `marshal`, `types.CodeType`, etc.) as `CRITICAL`, plus malformed/truncated `.pt` container detection.
   - SafeTensors 8-byte header, disjoint byte-range validation, shape*dtype consistency, and per-tensor streaming SHA-256 weight hashing; PyTorch ZIP storage-entry hashing & TorchScript `code/` hashing.
   - Configuration/metadata diffing, version consistency checks, and runtime identity verification (`_verify_runtime_identity`) with explicit `runtime_checks` status (`EXECUTED` vs `UNAVAILABLE_MISSING_FRAMEWORK`).
   - Standardized audit logging integration (`log_model_audit_events`: `MODEL_FINGERPRINT_CREATED`, `MODEL_VERIFICATION`, `MODEL_INTEGRITY_MISMATCH`, `MODEL_ARTIFACT_REPLACED`, `MODEL_CRITICAL_SECURITY_FINDING`).
3. **Inference Provenance & Multi-Hop Lineage DAG (`modules/inference_provenance.py` — Phase 2C Upgraded):**
   - Single/batch inference envelope creation (`create_signed_inference_record`) and verification (`verify_inference_provenance`) with Ed25519 / HMAC-SHA256, input/model SHA-256 bindings, nonce replay guard, timestamp freshness, and CV prediction sanity.
   - Structured multi-hop `ProvenanceEvent` creation (`create_provenance_event`, `compute_event_fingerprint`, `create_workflow_manifest`, `save_workflow_manifest`) hashing raw inputs/outputs into SHA-256 digests (`input_fingerprint`, `output_fingerprint`) without storing raw sensitive payloads.
   - DAG validation (`_analyze_dag_structure`) supporting linear, branching, and merging workflows with Kahn's topological ordering, cycle detection, duplicate ID detection, missing/invalid parent detection, and disconnected subgraph detection.
   - Cryptographic verification (`verify_workflow_lineage`) checking event SHA-256 fingerprints, optional event signatures, parent-child `parent_event_fingerprints` linkage, single-parent `output_fingerprint -> input_fingerprint` continuity, timestamp monotonicity, and Phase 2B `model_fingerprint` registry verification.
   - Workflow reconstruction (`reconstruct_workflow_lineage`) returning topological stage order, `model_execution_history`, `model_dependency_chains`, `input_to_output_lineage` (`final_prediction_origins`), and `incomplete_or_unavailable` gaps.
   - Standardized `AuditLogger` events (`WORKFLOW_CREATED`, `PROVENANCE_EVENT_CREATED`, `LINEAGE_VERIFIED`, `DAG_INTEGRITY_FAILED`, `PROVENANCE_TAMPERING_DETECTED`).
4. **Distribution Shift & AI Behavior Monitoring (`modules/drift_detection.py` — Phase 2D Upgraded):**
   - Image batch drift (`detect_distribution_shift`): 8 visual features (`mean_luminance`, `contrast_std`, RGB means, `edge_density`, `blur_laplacian_var`, `aspect_ratio`) + 32-bin histogram + YOLO class priors via KS, PSI, and Jensen-Shannon distance.
   - Structured tabular/feature drift (`detect_tabular_drift`): numerical KS & PSI, IQR outlier/range expansion, categorical Jensen-Shannon & Chi-square (`chi2_contingency`), and missing-value rate deltas.
   - Precomputed embedding drift (`detect_embedding_drift`): centroid cosine similarity/distance, similarity-to-centroid KS test, RBF-kernel `MMD^2`, and >3-MAD embedding anomaly identification (with graceful handling when optional `torch`/`onnxruntime` are absent).
   - Model behavior drift (`detect_model_behavior_drift`): class-frequency JS distance, unexpected class dominance, Shannon entropy delta, confidence KS & PSI, and low-confidence instability, distinguishing input-driven shifts from isolated model behavior drift.
   - Historical drift & recovery monitoring (`analyze_historical_drift_trends`) reusing `AuditLogger` SQLite records without schema changes, plus Phase 2C provenance correlation (`resolve_provenance_context`).
5. **Cross-Pillar Risk Engine (`modules/risk_engine.py`):**
   - Weighted risk aggregation across the 4 modules (`dataset_integrity: 0.30`, `model_integrity: 0.35`, `inference_provenance: 0.20`, `drift_detection: 0.15`), bounded `max(base_weighted, max_mod_score * 0.75)` scoring, contributor attribution, prioritized actions, and JSON/Markdown export to `reports/`.
6. **Tamper-Evident Audit Logging (`modules/audit_logger.py`):**
   - Append-only SQLite `audit_events` table with `prev_hash` -> `entry_hash` SHA-256 chaining, automatic secret/PEM redaction (`redact_secrets`), filtered querying, and `verify_chain_integrity()`.
7. **Offline Streamlit Dashboard (`app.py`) & Sample Generator (`utils/sample_generator.py`):**
   - 8 interactive sidebar views connected directly to module APIs; deterministic generation of clean, tampered, drift, model, inference, and 5 synthetic attack datasets.

### B. Partially Implemented / Foundation-Only Features
- **Model Integrity Deep Runtime Checks:** Structural/cryptographic, SafeTensors per-tensor, and PyTorch ZIP storage checks work completely offline without `torch`/`onnx`. Live ONNX graph/initializer checks and ONNX Runtime session load checks require optional `onnx` / `onnxruntime` (absent in base `venv`). Neural Trojan weight-backdoor detection is not implemented.
- **Inference Provenance:** Single/batch envelopes and multi-hop workflow DAG manifests are verified offline; real-time streaming worker instrumentation (auto-emitting events from live serving endpoints) is not included since there is no serving daemon.
- **Drift Detection:** Precomputed embeddings, structured tabular features, visual image batches, model behavior predictions, and SQLite historical trends are supported offline. Live on-the-fly deep embedding extraction from raw images is unavailable while `torch`/`onnxruntime` remain absent from `venv`.

### C. Under Development / UI Gaps (Not Yet Exposed in `app.py`)
- `page_dataset_integrity` in `app.py` does **not yet expose UI inputs** for the newly added `verify_dataset_integrity` parameters: `batch_id`, `metadata_path`, `reference_labels_path`, `reference_dataset_dir`, `enable_advanced_screening`, `ood_distance_threshold`, `flooding_min_cluster_size`, `trigger_min_group_size`, nor presets for `data/sample_datasets/attacks/*`, nor dedicated tables rendering `metrics["contributor_risk_summary"]` / `metrics["batch_risk_summary"]`.

### D. Missing / Intentionally Unsupported Features
- User authentication, login, and role-based access control (RBAC) in Streamlit.
- REST/FastAPI service layer (currently pure Python modules + Streamlit monolith).
- Semantic backdoor/invisible-trigger detection, semantic OOD detection (with deep embeddings), adversarial perturbation defense, and automated dataset quarantine/remediation execution.

### E. Known Limitations & Edge Cases
- Pairwise near-duplicate pHash skips comparison when `valid_records > 1500` (`O(N^2)` guard).
- Backdoor patch screening evaluates only `4 <= labeled_images <= 600` and detects visible localized patches only.
- Self-baseline OOD screening requires `>= 8` images when no `reference_dataset_dir` is provided.
- `app.py` stores session reports only in `st.session_state["reports"]` (non-persistent across browser reloads, though audit summaries persist in SQLite).

---

## 6. User Roles & Permissions
**Verified Reality:** There is **no authentication, login, or RBAC enforcement** anywhere in `app.py` or `modules/`. Any local user launching Streamlit has full access to all 8 pages, settings, sample regeneration, and report exports.

Logical identity fields tracked as attribution metadata (non-authenticated strings):
- `contributor_id` (e.g., `"contrib_alice"`, `"contrib_mallory"`, `"edge-node-01"`): Identifies the data/model/inference producer in `VerificationReport`, `Finding`, `contributor_risk_summary`, and `risk_engine`.
- `batch_id` (e.g., `"batch_normal"`, `"batch_label_flip"`): Identifies a submission batch within `dataset_integrity` findings and `batch_risk_summary`.
- `actor` (in `AuditLogger`): Records who triggered an event (e.g., contributor ID or `"dashboard_user"`).

---

## 7. Database Documentation
- **Engine & Path:** Local SQLite (`data/audit_logs.db` by default, configurable via `AssuranceSettings.audit_db_path`).
- **Connection Behavior:** `AuditLogger._connect()` opens a per-operation connection with `timeout=10.0` and `sqlite3.Row` factory. Writes run inside `BEGIN IMMEDIATE` transactions.
- **Current Live State (Verified):** Table `audit_events` exists with `0` rows (tests use isolated `tmp_path` SQLite DBs).

### Table: `audit_events`
| Column | SQLite Type | Constraints | Default / Generation | Description |
| :--- | :--- | :--- | :--- | :--- |
| `id` | `INTEGER` | `PRIMARY KEY AUTOINCREMENT` | Auto-increment | Sequential chain index |
| `timestamp_utc` | `TEXT` | `NOT NULL` | `utc_now_iso()` | UTC ISO-8601 timestamp |
| `event_type` | `TEXT` | `NOT NULL` | Caller-supplied (e.g. `VERIFICATION_RUN`, `RISK_REPORT_EXPORTED`) | Audit event category |
| `module` | `TEXT` | `NOT NULL` | Caller-supplied | Source module name |
| `actor` | `TEXT` | `NOT NULL` | `"system"` fallback | Logical actor / contributor |
| `target_artifact` | `TEXT` | `NOT NULL` | Caller-supplied | File/directory/artifact path |
| `artifact_sha256` | `TEXT` | Nullable | `None` | SHA-256 digest of audited target |
| `status` | `TEXT` | `NOT NULL` | Caller-supplied | `PASS` / `WARN` / `FAIL` / `ERROR` |
| `severity` | `TEXT` | `NOT NULL` | `Severity.value` | `INFO` / `LOW` / `MEDIUM` / `HIGH` / `CRITICAL` |
| `summary` | `TEXT` | `NOT NULL` | Redacted string | Human-readable event summary |
| `details_json` | `TEXT` | `NOT NULL` | Redacted canonical JSON (`sort_keys=True`) | Structured event metadata |
| `prev_hash` | `TEXT` | `NOT NULL` | `"GENESIS"` for row 1, else previous row's `entry_hash` | Cryptographic chain link |
| `entry_hash` | `TEXT` | `NOT NULL` | `sha256_json(canonical_fields)` | Tamper-detection digest |

- **Indexes:**
  - `idx_audit_module` on `audit_events(module)`
  - `idx_audit_severity` on `audit_events(severity)`
- **CRUD & Integrity Behavior:**
  - **Create:** `AuditLogger.log_event(...)` and `AuditLogger.log_report(...)`. Both pass `details` and `summary` through `utils.file_utils.redact_secrets()` (masks keys matching `secret|private_key|api_key|password|passwd|token|signing_key|hmac_key|pem` and strips `-----BEGIN ... PRIVATE KEY-----` PEM blocks).
  - **Read:** `AuditLogger.query_events(module, severity, status, actor, limit=200)` returns newest-first parsed rows.
  - **Verify:** `AuditLogger.verify_chain_integrity()` iterates `ORDER BY id ASC`, verifying `prev_hash` linkage and recomputing `entry_hash` on every row.
  - **Update / Delete:** Intentionally **not implemented** (append-only audit trail; direct SQLite modifications break `verify_chain_integrity()`).

---

## 8. API Documentation (Python Module Interfaces)
There are **no HTTP REST API endpoints or controllers** in this application (aside from Streamlit's internal `/_stcore/health` returning `200 ok`). All business logic is exposed via Python module interfaces:

| Function / Class Method | Module | Parameters (Core) | Return Type | Validation & Security |
| :--- | :--- | :--- | :--- | :--- |
| `verify_dataset_integrity(...)` | `modules.dataset_integrity` | `dataset_dir`, `contributor_id`, `format_hint`, `coco_json_path`, `manifest_path`, `hamming_threshold`, `num_classes`, `batch_id`, `metadata_path`, `reference_labels_path`, `reference_dataset_dir`, `enable_advanced_screening`, `ood_distance_threshold`, `flooding_min_cluster_size`, `flooding_contributor_ratio_threshold`, `trigger_min_group_size`, `trigger_label_purity_threshold` | `VerificationReport` | `resolve_safe_path(..., must_exist=True)`, `Image.verify()`, handles invalid JSON/missing files via `errors` or `ModuleStatus.ERROR`. |
| `verify_model_integrity(...)` | `modules.model_integrity` | `model_path`, `contributor_id`, `expected_sha256`, `reference_manifest_path`, `signature_hex`, `public_key_pem_path`, `expected_fingerprint`, `reference_fingerprint_path`, `expected_config`, `reference_config_path`, `expected_version`, `runtime_metadata`, `audit_logger` | `VerificationReport` | `resolve_safe_path`, constant-time hash comparison, static `pickletools.genops`, malformed `.pt`/`.pkl`/SafeTensors checks, SafeTensors per-tensor SHA-256, fingerprint/config/runtime diffs. |
| `generate_model_fingerprint(...)` / `register_model_fingerprint(...)` | `modules.model_integrity` | `model_path`, `output_path`, `contributor_id`, `model_version`, `config_metadata`, `audit_logger` | `Dict[str, Any]` | Safe structural fingerprinting (never executes `pickle.load`); optional JSON save and `MODEL_FINGERPRINT_CREATED` audit log. |
| `build_model_attestation_payload(...)` | `modules.model_integrity` | `model_path`, `contributor_id`, `model_format` | `Dict[str, Any]` | Computes streaming SHA-256 and file size. |
| `verify_workflow_lineage(...)` / `reconstruct_workflow_lineage(...)` | `modules.inference_provenance` | `workflow_or_path`, `contributor_id`, `reference_models`, `require_terminal_prediction`, `hmac_secret`, `public_key_pem_path`, `audit_logger` | `VerificationReport` / `Dict[str, Any]` | Kahn's topological sort, cycle/missing-parent/disconnected checks, SHA-256 event & parent-child linkage verification, Phase 2B model fingerprint checks. |
| `create_provenance_event(...)` / `create_workflow_manifest(...)` | `modules.inference_provenance` | `workflow_id`, `event_type`, `parent_events`, `model_id`, `model_version`, `model_fingerprint`, `input_data`/`output_data`, `operation_metadata`, `audit_logger` | `Dict[str, Any]` | Hashes raw data into SHA-256 fingerprints (`redact_secrets` on metadata); optional Ed25519/HMAC signing and `AuditLogger` persistence. |
| `create_signed_inference_record(...)` | `modules.inference_provenance` | `model_sha256`, `input_sha256`, `predictions`, `contributor_id`, `pipeline_stage`, `hmac_secret`, `ed25519_private_pem`, `image_dimensions` | `Dict[str, Any]` | Signs canonical body excluding `signature` and `signature_algorithm`. |
| `detect_distribution_shift(...)` / `detect_tabular_drift(...)` | `modules.drift_detection` | `baseline_dir`/`reference_data`, `target_dir`/`current_data`, `ks_alpha`, `psi_warn`, `psi_high`, `js_warn`, `provenance_source`, `dataset_batch`, `audit_logger` | `VerificationReport` | Requires `>= 3` valid samples; KS, PSI, JS, Chi-square, IQR outlier, missing-value, and Phase 2C provenance correlation. |
| `detect_embedding_drift(...)` / `detect_model_behavior_drift(...)` / `analyze_historical_drift_trends(...)` | `modules.drift_detection` | `reference_embeddings`/`reference_predictions`, `current_embeddings`/`current_predictions`, `input_drift_detected`, `provenance_source`, `audit_logger` | `VerificationReport` / `Dict[str, Any]` | Cosine centroid distance, RBF `MMD^2`, class/confidence/entropy drift, and SQLite historical trend/recovery analysis. |
| `assess_pipeline_risk(reports)` | `modules.risk_engine` | `reports: List[VerificationReport]` | `RiskAssessmentResult` | Bounds module/overall risk scores to `[0, 100]`. |
| `export_risk_assessment(...)` | `modules.risk_engine` | `assessment`, `reports`, `output_dir` | `Dict[str, Path]` | Atomic JSON write (`safe_write_json`) + Markdown write to `reports/`. |
| `AuditLogger` | `modules.audit_logger` | `db_path` | Class instance | SQLite parameterized queries, `BEGIN IMMEDIATE`, `redact_secrets`. |

---

## 9. Frontend Documentation (`app.py`)
- **Routing:** `st.sidebar.radio("Navigation", [...])` switches between 8 pages:
  1. **Overview (`page_overview`)**: Displays session risk score/level, SQLite event count & hash-chain validity, 4-pillar status table, offline runtime capability card, Plotly severity bar chart, and "Regenerate Offline Synthetic Samples" button.
  2. **Dataset Integrity (`page_dataset_integrity`)**: Preset selector (`yolo_clean`, `yolo_tampered`, `coco_clean`, and `attacks/*`) + form for directory, contributor ID, format, pHash threshold, class count, COCO JSON, SHA-256 manifest, collapsible Phase 2A controls (`batch_id`, `metadata_path`, `reference_labels_path`, `reference_dataset_dir`, `enable_advanced_screening`, `ood_distance_threshold`), plus deduplicated Contributor & Batch Risk Breakdown tables.
  3. **Model Integrity (`page_model_integrity`)**: Preset selector (`safe_weights.safetensors`, `safe_checkpoint.pt`, `unsafe_payload.pkl`) + form for model path, contributor, expected SHA-256, manifest, Ed25519 signature hex, public key PEM, and collapsible Phase 2B controls (reference fingerprint JSON, expected version, expected config JSON, runtime identity JSON, and fingerprint baseline registration checkbox) + fingerprint/weight/runtime metrics display and expected-vs-actual finding diffs.
  4. **Inference Verification (`page_inference_verification`)**: Two tabs: (a) **Single/Batch Envelope Verification** (`sample_inference_valid.json`, `sample_inference_tampered.json`, Ed25519/HMAC, input/model SHA-256 binding), and (b) **Multi-Hop Lineage DAG Verification** (`workflow_multihop_valid.json`, `workflow_branch_merge_valid.json`, `workflow_tampered_lineage.json`, interactive Plotly DAG visualization, model dependency chains, final prediction origin, reconstructed event history table, and risk findings).
  5. **Distribution Shift (`page_distribution_shift`)**: Four tabs: (a) **Image Batch Drift** (with luminance histogram chart & optional workflow correlation), (b) **Tabular / Feature Drift**, (c) **Embedding & Behavior Drift** (precomputed `.npy`/`.json` embeddings + model prediction/confidence drift with input-drift attribution), and (d) **Historical Drift Trends** (SQLite trend classification & Plotly trajectory).
  6. **Risk Assessment (`page_risk_assessment`)**: Evaluates `st.session_state["reports"]`; renders overall score/level metrics, module risk bar chart, finding severity bar chart, contributor attribution table, prioritized remediation table, and export button (`reports/`).
  7. **Audit Logs (`page_audit_logs`)**: Verifies SQLite hash chain live, provides Module/Severity/Status/Limit filters, renders event table, and offers JSON download (`st.download_button`).
  8. **Settings (`page_settings`)**: Displays `detect_runtime_capabilities()` JSON and saves `AssuranceSettings` to `data/settings.json`.
- **State Management & Error Handling:** `st.session_state["reports"]` holds current-session reports (with sidebar "Clear Session Reports" button). Module exceptions are caught inside modules into `VerificationReport.errors` and displayed via `st.error` / `st.warning` in `_render_report_panel`.
- **UI Gap:** `page_dataset_integrity` has not yet been updated to expose the new Phase 2A parameters (`metadata_path`, `reference_labels_path`, `reference_dataset_dir`, `attacks/` presets) or `contributor_risk_summary` / `batch_risk_summary` UI tables.

---

## 10. Authentication & Security
- **Cryptographic Mechanisms (`utils/hash_utils.py`):**
  - Streaming `SHA-256` (`1 MiB` buffer) for files and canonical JSON (`sort_keys=True, separators=(",", ":")`).
  - Constant-time digest comparison via `hmac.compare_digest`.
  - Offline `HMAC-SHA256` and `Ed25519` (`cryptography`) signing & verification.
- **Input & Path Security (`utils/file_utils.py`):**
  - `resolve_safe_path(path_input, base_dir=..., must_exist=...)` normalizes paths and raises `PathSecurityError` on boundary escape (note: `app.py` and module entrypoints call `resolve_safe_path(..., base_dir=None)`, allowing arbitrary local paths on the host rather than restricting to a sandboxed upload root).
- **Deserialization Safety (`modules/model_integrity.py`):**
  - Uses `pickletools.genops` static bytecode disassembly instead of `pickle.load()` or `torch.load()`, mitigating arbitrary code execution during inspection.
- **Secret Hygiene:**
  - `redact_secrets()` strips sensitive keys and PEM private key blocks before writing to `audit_logs.db`.
  - **Important Caveat:** `utils/sample_generator.py` generates a demo private key at `data/reference_models/demo_keys/contributor_ed25519_priv.pem` on disk solely for offline sample generation; it must be replaced or excluded in production.
- **Auth Gaps:** No user login, JWT, session authentication, or RBAC exists in `app.py` (intended for single-operator local use today).

---

## 11. Real-Time Features & Integrations
- **Real-Time Communication:** None (no Socket.io, no custom WebSockets, no chat/notifications). Streamlit manages browser-to-local-server UI updates internally.
- **Third-Party Integrations:** None. Strictly offline by design (`offline_only_enforced: bool = True`).
- **Optional Local Integrations:** Probed via `importlib.util.find_spec` in `utils/config.py`: `torch`, `onnx`, `onnxruntime` (all currently absent from `venv` and gracefully bypassed).

---

## 12. Deployment & Environment Setup
- **Local Setup & Run Commands (Windows PowerShell):**
  ```powershell
  cd D:\AI-Integrity-Assurance
  .\venv\Scripts\Activate.ps1
  python -m pip check
  python -m utils.sample_generator
  python -m pytest -v
  streamlit run app.py
  ```
- **Environment Variables:** None required or read by the codebase (`os.environ` is not used for secrets or configuration). Configuration is stored in local JSON at `data/settings.json` (when saved via UI; currently absent, so defaults in `AssuranceSettings` apply).
- **Database Initialization:** Automatic on first instantiation of `AuditLogger` (`CREATE TABLE IF NOT EXISTS audit_events ...`).
- **Deployment Status:** Local development / offline workstation only. No `Dockerfile`, `docker-compose.yml`, CI/CD workflows, or cloud deployment configs exist.

---

## 13. Testing & Code Quality
- **Executed Test Results (Verified):**
  - `python -m pytest -v` -> **64 passed, 0 failed** (`187.70s`), including 5 Phase 4 security/auth/deployment tests in `tests/test_phase4_security_and_deployment.py`.
  - `streamlit.testing.v1.AppTest` -> **Passed** in both dev mode (`APPTEST_DEV_OK`) and auth-gate mode (`APPTEST_AUTH_GATE_OK`).
  - Live `streamlit run app.py` headless probe -> `HEALTH_STATUS=200 BODY=ok`.
- **Code Quality & Performance:**
  - Consistent type hints, docstrings, custom exception hierarchy, and clean UI/business separation.
  - Scale guards: pairwise pHash capped at `<= 1500` images; patch screening capped at `<= 600` labeled images; OOD reference loading capped at `500` images.
  - Maintainability note: `modules/dataset_integrity.py` is 2,003 lines long and could optionally be refactored into sub-files inside a subpackage in future phases if it grows further, though current structure is modular by function.

---

## 14. Current Development Status
- **Completed & Working:**
  - Phases 1–4 complete: 4 verification pillars, Risk Engine, SQLite SHA-256 Audit Logger, 8-page Streamlit UI, `scrypt` Auth & RBAC (`utils/auth.py`), filesystem containment & safe uploads (`utils/file_utils.py`), key management (`utils/key_manager.py`, private demo key removed from disk), `development`/`testing`/`production` config profiles (`utils/config.py`, `.env.example`), rotating redacted logging & health diagnostics (`utils/logging_utils.py`), optimized `MMD^2` (`8.82 MB` peak), and Docker artifacts (`Dockerfile`, `.dockerignore`, `docker-compose.yml`).
  - All 64 pytest tests, `pip check`, Streamlit `AppTest` (dev & auth modes), and live HTTP health probe pass cleanly.
- **Git Status:** Local `.git` repository initialized (`D:\AI-Integrity-Assurance\.git`) with `.gitignore`; no commits or remote pushes made.
- **Incomplete / Pending:**
  - `pip-audit` CVE scan and live `docker compose up` build test require an environment with Docker daemon / offline advisory DB.
  - Optional `torch`/`onnx`/`onnxruntime` packages remain absent from base `venv`.
  - `reports/` directory and `data/audit_logs.db` currently contain 0 persisted user artifacts/rows (only test runs on `tmp_path` have executed).
- **Known Limitations (Verified):**
  - `dataset_integrity.py` backdoor screening only flags repeated localized visible patches; no invisible/frequency/dynamic trigger detection.
  - `dataset_integrity.py` OOD screening uses low-level photometric/edge/blur/aspect features only; no semantic deep-embedding OOD detection.
  - Optional runtimes (`torch`, `onnx`, `onnxruntime`) are not installed in `venv`.

---

## 15. Future Development Roadmap
1. **High-Priority (Immediate Next Steps):**
   - Initialize a Git repository (`git init`) and commit the clean 54-test baseline.
   - Update `app.py` (`page_dataset_integrity`) to expose `metadata_path`, `reference_labels_path`, `reference_dataset_dir`, `attacks/` presets, and render `contributor_risk_summary` / `batch_risk_summary` tables cleanly without breaking existing presets.
2. **Medium-Priority (Phase 3 / Production Hardening):**
   - Optional local operator authentication / RBAC and `base_dir` path sandboxing if deployed as a multi-user intranet service.
   - Optional live ONNX/PyTorch runtime hooks when `torch`/`onnxruntime` are installed in air-gapped production environments.
3. **Optional Enhancements:**
   - Optional local operator authentication / RBAC if deployed as a shared multi-user intranet service (`base_dir` path sandboxing for uploaded files).
   - Exportable per-contributor quarantine manifests for automated MLOps pipeline gating.

---

## 16. Important Development Rules
- Preserve all existing working features and backward-compatible signatures (all 64 pytest tests must continue passing).
- Keep the system **100% offline** — never introduce cloud APIs, telemetry, or network dependencies at runtime.
- Keep business logic strictly separated from `app.py` (Streamlit UI must only orchestrate inputs/outputs and render verified results).
- Never call `pickle.load()` or unsafe `torch.load()` on untrusted model artifacts.
- Never fabricate detection results or claim detection of unsupported attacks (e.g., invisible triggers or semantic OOD without embeddings).
- Never persist private keys, HMAC secrets, or tokens in `audit_logs.db` or exported reports.
- Explain target files before editing and run the full `python -m pytest -v` suite after every change.

---

## 17. Exact Instructions for Next AI Assistant

### INSTRUCTIONS FOR THE NEXT CHATGPT

"You are now the technical assistant for this existing project. Read and understand this complete project documentation before suggesting or implementing any changes.

Treat this document as the initial project context, not as proof that the current code has not changed. If the actual codebase is available, verify the relevant implementation before making changes.

Continue development from the documented current state. Never unnecessarily rebuild, restructure, or remove existing functionality. Always understand the existing architecture before modifying code."
