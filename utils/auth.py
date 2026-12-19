"""Offline operator authentication, scrypt password hashing, RBAC, and session expiration."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import hmac
import json
import os
from pathlib import Path
import secrets
import time
from typing import Any, Dict, List, Optional, Set

from modules.schemas import Severity
from utils.file_utils import get_project_root, safe_read_json, safe_write_json

VALID_ROLES = ("admin", "auditor", "viewer")

ROLE_PERMISSIONS: Dict[str, Set[str]] = {
    "admin": {
        "view_overview",
        "run_dataset_scan",
        "run_model_scan",
        "run_inference_scan",
        "run_drift_scan",
        "view_risk",
        "export_reports",
        "view_audit_logs",
        "manage_settings",
        "regenerate_samples",
    },
    "auditor": {
        "view_overview",
        "run_dataset_scan",
        "run_model_scan",
        "run_inference_scan",
        "run_drift_scan",
        "view_risk",
        "export_reports",
        "view_audit_logs",
    },
    "viewer": {
        "view_overview",
        "view_risk",
        "view_audit_logs",
    },
}

PAGE_REQUIRED_PERMISSION: Dict[str, str] = {
    "Overview": "view_overview",
    "Dataset Integrity": "run_dataset_scan",
    "Model Integrity": "run_model_scan",
    "Inference Verification": "run_inference_scan",
    "Distribution Shift": "run_drift_scan",
    "Risk Assessment": "view_risk",
    "Audit Logs": "view_audit_logs",
    "Settings": "manage_settings",
}


def hash_password_scrypt(password: str, salt: Optional[bytes] = None) -> str:
    """Hash a password using Python stdlib scrypt with a random 16-byte salt."""
    if not password or len(password) < 8:
        raise ValueError("Password must be at least 8 characters long.")
    salt_bytes = salt or secrets.token_bytes(16)
    derived = hashlib.scrypt(
        password.encode("utf-8"),
        salt=salt_bytes,
        n=16384,
        r=8,
        p=1,
        dklen=32,
    )
    return f"scrypt$16384$8$1${salt_bytes.hex()}${derived.hex()}"


def verify_password_scrypt(password: str, encoded_hash: str) -> bool:
    """Verify a plaintext password against a stored scrypt hash in constant time."""
    if not password or not encoded_hash:
        return False
    try:
        parts = encoded_hash.split("$")
        if len(parts) != 6 or parts[0] != "scrypt":
            return False
        n, r, p = int(parts[1]), int(parts[2]), int(parts[3])
        salt_bytes = bytes.fromhex(parts[4])
        expected = bytes.fromhex(parts[5])
        derived = hashlib.scrypt(
            password.encode("utf-8"),
            salt=salt_bytes,
            n=n,
            r=r,
            p=p,
            dklen=len(expected),
        )
        return hmac.compare_digest(derived, expected)
    except Exception:
        return False


@dataclass
class AuthSession:
    """Authenticated operator session with idle and absolute expiration."""

    username: str
    role: str
    authenticated_at: float
    last_active_at: float
    expires_at: float

    def is_expired(self, now: Optional[float] = None, idle_timeout_sec: int = 1800) -> bool:
        t = now if now is not None else time.time()
        return t > self.expires_at or (t - self.last_active_at) > idle_timeout_sec

    def touch(self, now: Optional[float] = None) -> None:
        self.last_active_at = now if now is not None else time.time()

    def has_permission(self, permission: str) -> bool:
        return permission in ROLE_PERMISSIONS.get(self.role, set())

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def get_default_users_path() -> Path:
    return get_project_root() / "data" / "users.json"


def load_users_store(users_path: Optional[str | Path] = None) -> Dict[str, Dict[str, str]]:
    """Load operator accounts from AI_ASSURANCE_USERS_JSON or local users.json."""
    env_json = os.getenv("AI_ASSURANCE_USERS_JSON", "").strip()
    if env_json:
        raw = json.loads(env_json)
        if isinstance(raw, dict):
            return raw
    path = Path(users_path) if users_path else get_default_users_path()
    if path.exists():
        raw = safe_read_json(path)
        if isinstance(raw, dict):
            return raw
    return {}


def save_user_account(
    username: str,
    password: str,
    role: str = "auditor",
    users_path: Optional[str | Path] = None,
) -> Path:
    """Create or update a local operator account with a scrypt password hash."""
    if role not in VALID_ROLES:
        raise ValueError(f"Invalid role '{role}'. Must be one of {VALID_ROLES}.")
    clean_user = username.strip()
    if not clean_user:
        raise ValueError("Username cannot be empty.")
    path = Path(users_path) if users_path else get_default_users_path()
    store = load_users_store(path) if path.exists() else {}
    store[clean_user] = {
        "password_hash": hash_password_scrypt(password),
        "role": role,
    }
    return safe_write_json(path, store)


def authenticate_operator(
    username: str,
    password: str,
    users_store: Optional[Dict[str, Dict[str, str]]] = None,
    session_timeout_seconds: int = 1800,
    audit_logger: Optional[Any] = None,
) -> Optional[AuthSession]:
    """Authenticate an operator and return an AuthSession, or None on failure."""
    store = users_store if users_store is not None else load_users_store()
    clean_user = username.strip()
    record = store.get(clean_user)

    if not record or not verify_password_scrypt(password, str(record.get("password_hash", ""))):
        if audit_logger is not None:
            audit_logger.log_event(
                event_type="AUTH_LOGIN_FAILED",
                module="auth",
                actor=clean_user or "anonymous",
                target_artifact="streamlit_dashboard",
                status="FAIL",
                severity=Severity.MEDIUM,
                summary=f"Failed login attempt for operator '{clean_user or 'anonymous'}'.",
            )
        return None

    role = str(record.get("role", "viewer"))
    if role not in VALID_ROLES:
        role = "viewer"

    now = time.time()
    session = AuthSession(
        username=clean_user,
        role=role,
        authenticated_at=now,
        last_active_at=now,
        expires_at=now + max(60, int(session_timeout_seconds)),
    )
    if audit_logger is not None:
        audit_logger.log_event(
            event_type="AUTH_LOGIN_SUCCESS",
            module="auth",
            actor=clean_user,
            target_artifact="streamlit_dashboard",
            status="PASS",
            severity=Severity.INFO,
            summary=f"Operator '{clean_user}' authenticated with role '{role}'.",
            details={"role": role},
        )
    return session


def allowed_pages_for_role(role: str) -> List[str]:
    """Return ordered list of dashboard pages accessible to the given role."""
    perms = ROLE_PERMISSIONS.get(role, set())
    return [page for page, req in PAGE_REQUIRED_PERMISSION.items() if req in perms]
