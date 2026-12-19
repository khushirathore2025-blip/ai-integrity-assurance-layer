"""Tests for cryptographic hashing, signing, path security, and secret redaction."""

from __future__ import annotations

from pathlib import Path
import pytest

from modules.schemas import PathSecurityError
from utils.file_utils import redact_secrets, resolve_safe_path
from utils.hash_utils import (
    build_directory_manifest,
    ed25519_sign_payload,
    ed25519_verify_payload,
    generate_ed25519_keypair_pem,
    hmac_sign_payload,
    hmac_verify_payload,
    sha256_file,
    verify_directory_manifest,
)


def test_sha256_and_manifest_roundtrip(tmp_path: Path) -> None:
    f1 = tmp_path / "a.txt"
    f1.write_text("alpha", encoding="utf-8")
    digest = sha256_file(f1)
    assert len(digest) == 64

    manifest = build_directory_manifest(tmp_path)
    diff_ok = verify_directory_manifest(tmp_path, manifest)
    assert diff_ok["matched"] == ["a.txt"]
    assert not diff_ok["modified"]

    f1.write_text("tampered", encoding="utf-8")
    diff_bad = verify_directory_manifest(tmp_path, manifest)
    assert diff_bad["modified"] == ["a.txt"]


def test_hmac_and_ed25519_signing() -> None:
    payload = {"model": "det_v1", "score": 0.91}
    sig_hmac = hmac_sign_payload(payload, "offline-secret")
    assert hmac_verify_payload(payload, sig_hmac, "offline-secret")
    assert not hmac_verify_payload({"model": "det_v1", "score": 0.11}, sig_hmac, "offline-secret")

    priv, pub = generate_ed25519_keypair_pem()
    sig_ed = ed25519_sign_payload(payload, priv)
    assert ed25519_verify_payload(payload, sig_ed, pub)
    assert not ed25519_verify_payload({"model": "tampered"}, sig_ed, pub)


def test_path_traversal_guard_and_secret_redaction(tmp_path: Path) -> None:
    outside = tmp_path.parent / "outside.txt"
    with pytest.raises(PathSecurityError):
        resolve_safe_path(outside, base_dir=tmp_path)

    raw = {
        "contributor": "node-1",
        "private_key": "super-secret",
        "nested": {"hmac_key": "abc", "pem": "-----BEGIN PRIVATE KEY-----\nXYZ\n-----END PRIVATE KEY-----"},
    }
    clean = redact_secrets(raw)
    assert clean["private_key"] == "[REDACTED]"
    assert clean["nested"]["hmac_key"] == "[REDACTED]"
    assert clean["nested"]["pem"] == "[REDACTED]"
    assert clean["contributor"] == "node-1"
