# Deployment Guide — AI Integrity Assurance Layer (SIH26228)

## 1. Local Deployment (Windows PowerShell)

### Development Mode
```powershell
cd D:\AI-Integrity-Assurance
.\venv\Scripts\Activate.ps1
python -m pip check
python -m utils.sample_generator
python -m pytest -v
streamlit run app.py
```

### Local Production Mode (Auth + Filesystem Containment Enabled)
1. Copy `.env.example` to `.env` and set:
   - `AI_ASSURANCE_ENV=production`
   - `AI_ASSURANCE_AUTH_ENABLED=true`
   - `AI_ASSURANCE_ENFORCE_ALLOWED_DIRS=true`
   - `AI_ASSURANCE_ALLOWED_DIRS=D:\AI-Integrity-Assurance\data,D:\AI-Integrity-Assurance\reports`
2. Launch Streamlit:
   ```powershell
   streamlit run app.py --server.address=127.0.0.1 --server.port=8501 --server.headless=true
   ```
3. On first visit, bootstrap the initial `admin` operator account in the UI (stored as a salted `scrypt` hash in `data/users.json`).

---

## 2. Docker Deployment (Offline Container)

### Build & Run with Docker Compose
```powershell
docker compose build
docker compose up -d
```
- Bound to `127.0.0.1:8501` only (not exposed externally by default).
- Persistent volumes:
  - `./data -> /app/data` (SQLite `audit_logs.db`, `users.json`, `settings.json`, `uploads/`)
  - `./reports -> /app/reports` (JSON & Markdown compliance exports)
  - `./logs -> /app/logs` (Rotating redacted `app.log`)
- Non-root execution: runs as `appuser` inside the container.
- Healthcheck: `curl --fail http://127.0.0.1:8501/_stcore/health`.

---

## 3. Backup & Recovery
- **SQLite Audit Log (`data/audit_logs.db`):** Back up regularly while idle or via SQLite `.backup`. After restoring, run `AuditLogger.verify_chain_integrity()` (or visit **Audit Logs** in the UI) to verify the SHA-256 hash chain is intact.
- **Configuration & Users (`data/settings.json`, `data/users.json`):** Back up to encrypted offline storage; never commit `users.json` or `.env` to Git.
- **Verification Keys (`AI_ASSURANCE_ED25519_PUBLIC_KEY_PATH`):** Store public keys in a read-only registry directory and keep private signing keys on isolated signing hosts.
