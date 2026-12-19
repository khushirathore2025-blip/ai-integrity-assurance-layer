# Security Configuration Guide — AI Integrity Assurance Layer

## 1. Environment Profiles (`AI_ASSURANCE_ENV`)
| Profile | `auth_enabled` Default | `enforce_allowed_dirs` Default | Intended Use |
| :--- | :--- | :--- | :--- |
| `development` | `false` | `false` | Local single-developer testing |
| `testing` | `false` | `false` | Automated `pytest` & `AppTest` |
| `production` | `true` | `true` | Controlled operator deployment |

## 2. Operator Authentication & RBAC (`utils/auth.py`)
- **Password Hashing:** Python stdlib `hashlib.scrypt` (`N=16384, r=8, p=1`, 16-byte random salt, 32-byte key) verified in constant time via `hmac.compare_digest`.
- **Roles:**
  - `admin`: All 8 pages, settings, sample regeneration, report export.
  - `auditor`: Overview, Dataset/Model/Inference/Drift scans, Risk Assessment, Report Export, Audit Logs (no `Settings` or sample regeneration).
  - `viewer`: Read-only access to Overview, Risk Assessment, and Audit Logs.
- **Session Expiration:** Enforces both absolute (`expires_at`) and idle (`session_timeout_seconds`, default `1800`s) expiration; expired sessions and logins/logouts are logged to `AuditLogger`.

## 3. Filesystem Containment & Upload Security (`utils/file_utils.py`)
- **`validate_path_in_allowed_dirs`**: When `enforce_allowed_dirs=true`, rejects any UI path outside `AI_ASSURANCE_ALLOWED_DIRS` (`PathSecurityError`).
- **`save_uploaded_bytes_safely`**: Strips directory traversal components (`Path(filename).name`), sanitizes filenames, enforces `MODEL_EXTENSIONS` and `max_upload_size_mb` (default `100 MB`), and writes atomically into `data/uploads/`.

## 4. Cryptographic Key Management (`utils/key_manager.py`)
- **Demo Keys:** `utils/sample_generator.py` no longer writes `contributor_ed25519_priv.pem` to disk by default (`include_private_demo_key=False`), and removes any stale private demo key in `data/reference_models/demo_keys/`.
- **Production Keys:** Supply HMAC secrets via `AI_ASSURANCE_HMAC_SECRET` and public keys via `AI_ASSURANCE_ED25519_PUBLIC_KEY_PATH` (never hardcode in code or `.env.example`).
- **Key Rotation:** Use `rotate_ed25519_keypair(pub_out, priv_out)` on an offline signing workstation, distribute only the `.pem` public key to the verifier container, and update `reference_fingerprints.json` if needed.

## 5. Logging & Audit Trail (`utils/logging_utils.py`, `modules/audit_logger.py`)
- `SecretRedactingFilter` strips PEM private key blocks and secret/token/password patterns from `logs/app.log`.
- `AuditLogger` applies `redact_secrets()` before inserting into `audit_events` and protects every row with `prev_hash` / `entry_hash` SHA-256 chaining.
