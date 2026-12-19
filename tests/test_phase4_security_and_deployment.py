"""Phase 4 pytest suite: auth, RBAC, filesystem security, key management, config profiles, logging, and Docker."""

from __future__ import annotations

import logging
from pathlib import Path
import time
import pytest

from modules.audit_logger import AuditLogger
from modules.schemas import PathSecurityError, ValidationError
from utils.auth import (
    allowed_pages_for_role,
    authenticate_operator,
    hash_password_scrypt,
    save_user_account,
    verify_password_scrypt,
)
from utils.config import load_settings
from utils.file_utils import (
    MODEL_EXTENSIONS,
    save_uploaded_bytes_safely,
    validate_file_extension,
    validate_file_size,
    validate_path_in_allowed_dirs,
)
from utils.key_manager import get_hmac_secret, load_ed25519_public_key_pem, rotate_ed25519_keypair
from utils.logging_utils import SecretRedactingFilter, configure_app_logger, get_system_health_status
from utils.sample_generator import generate_all_samples


def test_scrypt_password_hashing_and_rbac_authentication(tmp_path: Path) -> None:
    users_file = tmp_path / "users.json"
    save_user_account("alice_admin", "StrongPass!23", role="admin", users_path=users_file)
    save_user_account("bob_viewer", "ViewerPass!23", role="viewer", users_path=users_file)

    h = hash_password_scrypt("StrongPass!23")
    assert verify_password_scrypt("StrongPass!23", h) is True
    assert verify_password_scrypt("WrongPass!23", h) is False

    logger = AuditLogger(db_path=tmp_path / "auth_audit.db")
    from utils.auth import load_users_store

    store = load_users_store(users_file)
    bad_sess = authenticate_operator("alice_admin", "WrongPass", users_store=store, audit_logger=logger)
    assert bad_sess is None

    admin_sess = authenticate_operator("alice_admin", "StrongPass!23", users_store=store, session_timeout_seconds=120, audit_logger=logger)
    assert admin_sess is not None
    assert "Settings" in allowed_pages_for_role(admin_sess.role)
    assert admin_sess.is_expired(now=time.time() + 10) is False
    assert admin_sess.is_expired(now=time.time() + 200) is True

    viewer_sess = authenticate_operator("bob_viewer", "ViewerPass!23", users_store=store, audit_logger=logger)
    assert viewer_sess is not None
    viewer_pages = allowed_pages_for_role(viewer_sess.role)
    assert "Settings" not in viewer_pages
    assert "Dataset Integrity" not in viewer_pages
    assert "Overview" in viewer_pages
    assert "Audit Logs" in viewer_pages

    auth_events = logger.query_events(module="auth")
    assert {e["event_type"] for e in auth_events} >= {"AUTH_LOGIN_FAILED", "AUTH_LOGIN_SUCCESS"}


def test_filesystem_security_and_upload_restrictions(tmp_path: Path) -> None:
    allowed = tmp_path / "allowed"
    allowed.mkdir()
    inside = allowed / "model.safetensors"
    inside.write_bytes(b"12345")

    assert validate_path_in_allowed_dirs(inside, [allowed], must_exist=True) == inside.resolve()

    outside = tmp_path / "outside.txt"
    outside.write_text("secret", encoding="utf-8")
    with pytest.raises(PathSecurityError):
        validate_path_in_allowed_dirs(outside, [allowed], must_exist=True)

    with pytest.raises(ValidationError):
        validate_file_extension("payload.exe", MODEL_EXTENSIONS)

    with pytest.raises(ValidationError):
        validate_file_size(inside, max_bytes=2)

    # Safe upload: sanitizes traversal filename, enforces extension & size
    saved = save_uploaded_bytes_safely(
        filename="../../evil/../../weights.safetensors",
        data_bytes=b"safe_bytes",
        target_dir=allowed / "uploads",
        allowed_extensions=MODEL_EXTENSIONS,
        max_bytes=1024,
    )
    assert saved.parent == (allowed / "uploads").resolve()
    assert saved.name == "weights.safetensors"

    with pytest.raises(ValidationError):
        save_uploaded_bytes_safely("huge.safetensors", b"x" * 2048, allowed / "uploads", MODEL_EXTENSIONS, max_bytes=512)


def test_key_management_and_no_private_demo_key_by_default(tmp_path: Path, monkeypatch) -> None:
    created = generate_all_samples(base_dir=tmp_path)
    priv_demo = Path(created["pub_key_pem"]).parent / "contributor_ed25519_priv.pem"
    assert not priv_demo.exists(), "Private demo key must not be persisted by default"
    assert Path(created["pub_key_pem"]).is_file()

    pub_out, priv_out, fp = rotate_ed25519_keypair(tmp_path / "keys" / "pub.pem", tmp_path / "keys" / "priv.pem")
    assert pub_out.is_file() and priv_out.is_file()
    assert len(fp) == 64

    monkeypatch.setenv("AI_ASSURANCE_HMAC_SECRET", "env-hmac-secret")
    monkeypatch.setenv("AI_ASSURANCE_ED25519_PUBLIC_KEY_PATH", str(pub_out))
    assert get_hmac_secret() == "env-hmac-secret"
    assert load_ed25519_public_key_pem() is not None


def test_config_profiles_logging_redaction_and_health(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("AI_ASSURANCE_ENV", "production")
    monkeypatch.delenv("AI_ASSURANCE_AUTH_ENABLED", raising=False)
    monkeypatch.delenv("AI_ASSURANCE_ENFORCE_ALLOWED_DIRS", raising=False)
    prod_settings = load_settings(tmp_path / "nonexistent_settings.json")
    assert prod_settings.app_env == "production"
    assert prod_settings.auth_enabled is True
    assert prod_settings.enforce_allowed_dirs is True

    # Logging secret redaction
    filt = SecretRedactingFilter()
    rec = logging.LogRecord("test", logging.INFO, "", 0, "-----BEGIN PRIVATE KEY-----\nSECRET\n-----END PRIVATE KEY-----", (), None)
    filt.filter(rec)
    assert "SECRET" not in rec.msg
    assert "[REDACTED_PRIVATE_KEY]" in rec.msg

    log_file = tmp_path / "logs" / "app.log"
    app_logger = configure_app_logger("INFO", log_file)
    assert app_logger is not None

    audit = AuditLogger(db_path=tmp_path / "health.db")
    health = get_system_health_status(prod_settings, audit)
    assert health["status"] == "HEALTHY"
    assert health["audit_chain_valid"] is True
    assert health["offline_only_enforced"] is True


def test_docker_and_env_artifacts_present() -> None:
    root = Path(__file__).resolve().parent.parent
    assert (root / "Dockerfile").is_file()
    assert (root / ".dockerignore").is_file()
    assert (root / "docker-compose.yml").is_file()
    assert (root / ".env.example").is_file()
    dockerfile_text = (root / "Dockerfile").read_text(encoding="utf-8")
    assert "USER appuser" in dockerfile_text
    assert "HEALTHCHECK" in dockerfile_text
    assert "_stcore/health" in dockerfile_text
