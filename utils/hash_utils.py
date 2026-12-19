"""Cryptographic hashing, manifest verification, and offline signing utilities."""

from __future__ import annotations

import hashlib
import hmac
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)

from modules.schemas import CryptographicError, ValidationError
from utils.file_utils import resolve_safe_path

CHUNK_SIZE = 1024 * 1024  # 1 MiB streaming buffer


def sha256_bytes(data: bytes) -> str:
    """Compute lowercase hexadecimal SHA-256 digest of raw bytes."""
    return hashlib.sha256(data).hexdigest()


def sha256_file(file_path: str | Path) -> str:
    """Compute lowercase hexadecimal SHA-256 digest of a file using streaming reads."""
    path = resolve_safe_path(file_path, must_exist=True)
    if not path.is_file():
        raise ValidationError(f"Cannot hash non-file path: {path}")

    digest = hashlib.sha256()
    try:
        with path.open("rb") as handle:
            while True:
                chunk = handle.read(CHUNK_SIZE)
                if not chunk:
                    break
                digest.update(chunk)
    except OSError as exc:
        raise CryptographicError(f"Failed to read file '{path}' for hashing: {exc}") from exc
    return digest.hexdigest()


def canonical_json_bytes(payload: Any) -> bytes:
    """Serialize any JSON-compatible object deterministically for hashing and signing."""
    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")


def sha256_json(payload: Any) -> str:
    """Compute SHA-256 digest over canonical JSON representation of payload."""
    return sha256_bytes(canonical_json_bytes(payload))


def constant_time_compare(digest_a: str, digest_b: str) -> bool:
    """Compare two hexadecimal or string digests in constant time."""
    return hmac.compare_digest(digest_a.strip().lower(), digest_b.strip().lower())


def build_directory_manifest(
    root_dir: str | Path,
    exclude_names: Optional[Tuple[str, ...]] = ("manifest.json", ".DS_Store"),
) -> Dict[str, Dict[str, Any]]:
    """Build a deterministic SHA-256 manifest mapping relative paths to file metadata."""
    root = resolve_safe_path(root_dir, must_exist=True)
    if not root.is_dir():
        raise ValidationError(f"Manifest target must be a directory: {root}")

    excluded = set(exclude_names or ())
    entries: Dict[str, Dict[str, Any]] = {}
    for file_path in sorted(root.rglob("*"), key=lambda p: str(p).lower()):
        if not file_path.is_file() or file_path.name in excluded:
            continue
        rel = file_path.relative_to(root).as_posix()
        entries[rel] = {
            "sha256": sha256_file(file_path),
            "size_bytes": file_path.stat().st_size,
        }
    return entries


def verify_directory_manifest(
    root_dir: str | Path,
    expected_manifest: Dict[str, Dict[str, Any]],
) -> Dict[str, List[str]]:
    """Verify files in root_dir against an expected SHA-256 manifest.

    Returns:
        Dictionary with keys 'matched', 'modified', 'missing', 'unexpected'.
    """
    current = build_directory_manifest(root_dir)
    expected_keys = set(expected_manifest.keys())
    current_keys = set(current.keys())

    matched: List[str] = []
    modified: List[str] = []
    missing = sorted(expected_keys - current_keys)
    unexpected = sorted(current_keys - expected_keys)

    for rel in sorted(expected_keys & current_keys):
        exp_hash = str(expected_manifest[rel].get("sha256", "")).strip().lower()
        cur_hash = current[rel]["sha256"]
        if exp_hash and constant_time_compare(exp_hash, cur_hash):
            matched.append(rel)
        else:
            modified.append(rel)

    return {
        "matched": matched,
        "modified": modified,
        "missing": missing,
        "unexpected": unexpected,
    }


def hmac_sign_payload(payload: Any, secret_key: str) -> str:
    """Compute HMAC-SHA256 hex signature over canonical JSON representation of payload."""
    if not secret_key:
        raise CryptographicError("HMAC secret key must not be empty.")
    msg = canonical_json_bytes(payload)
    return hmac.new(secret_key.encode("utf-8"), msg, hashlib.sha256).hexdigest()


def hmac_verify_payload(payload: Any, signature_hex: str, secret_key: str) -> bool:
    """Verify HMAC-SHA256 hex signature in constant time."""
    if not secret_key or not signature_hex:
        return False
    expected = hmac_sign_payload(payload, secret_key)
    return constant_time_compare(expected, signature_hex)


def generate_ed25519_keypair_pem() -> Tuple[bytes, bytes]:
    """Generate an offline Ed25519 private/public keypair in PEM format."""
    private_key = Ed25519PrivateKey.generate()
    private_pem = private_key.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    )
    public_pem = private_key.public_key().public_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PublicFormat.SubjectPublicKeyInfo,
    )
    return private_pem, public_pem


def ed25519_sign_payload(payload: Any, private_pem: bytes) -> str:
    """Sign canonical JSON payload using an Ed25519 private key PEM, returning hex signature."""
    try:
        key = serialization.load_pem_private_key(private_pem, password=None)
    except Exception as exc:
        raise CryptographicError(f"Invalid Ed25519 private key PEM: {exc}") from exc
    if not isinstance(key, Ed25519PrivateKey):
        raise CryptographicError("Loaded key is not an Ed25519 private key.")
    signature = key.sign(canonical_json_bytes(payload))
    return signature.hex()


def ed25519_verify_payload(payload: Any, signature_hex: str, public_pem: bytes) -> bool:
    """Verify an Ed25519 hex signature over canonical JSON payload."""
    try:
        key = serialization.load_pem_public_key(public_pem)
    except Exception as exc:
        raise CryptographicError(f"Invalid Ed25519 public key PEM: {exc}") from exc
    if not isinstance(key, Ed25519PublicKey):
        raise CryptographicError("Loaded key is not an Ed25519 public key.")
    try:
        sig_bytes = bytes.fromhex(signature_hex.strip())
        key.verify(sig_bytes, canonical_json_bytes(payload))
        return True
    except (ValueError, InvalidSignature):
        return False
