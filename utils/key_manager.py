"""Offline cryptographic key management and environment-backed key resolution."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional, Tuple

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

from modules.schemas import CryptographicError
from utils.file_utils import resolve_safe_path
from utils.hash_utils import generate_ed25519_keypair_pem, sha256_bytes


def get_hmac_secret(explicit_secret: Optional[str] = None) -> Optional[str]:
    """Resolve HMAC secret from explicit caller argument or AI_ASSURANCE_HMAC_SECRET env var."""
    if explicit_secret and explicit_secret.strip():
        return explicit_secret.strip()
    env_val = os.getenv("AI_ASSURANCE_HMAC_SECRET", "").strip()
    return env_val or None


def load_ed25519_public_key_pem(
    explicit_path: Optional[str | Path] = None,
) -> Optional[bytes]:
    """Load Ed25519 public key PEM from explicit path or AI_ASSURANCE_ED25519_PUBLIC_KEY_PATH."""
    target = explicit_path or os.getenv("AI_ASSURANCE_ED25519_PUBLIC_KEY_PATH", "").strip()
    if not target:
        return None
    path = resolve_safe_path(target, must_exist=True)
    pem_bytes = path.read_bytes()
    try:
        key = serialization.load_pem_public_key(pem_bytes)
    except Exception as exc:
        raise CryptographicError(f"Invalid public key PEM at '{path}': {exc}") from exc
    if not isinstance(key, Ed25519PublicKey):
        raise CryptographicError(f"Key at '{path}' is not an Ed25519 public key.")
    return pem_bytes


def get_public_key_fingerprint(public_pem: bytes) -> str:
    """Return SHA-256 fingerprint of an Ed25519 public key PEM."""
    return sha256_bytes(public_pem)


def rotate_ed25519_keypair(
    public_key_out: str | Path,
    private_key_out: str | Path,
) -> Tuple[Path, Path, str]:
    """Generate and persist a rotated Ed25519 keypair outside source control, returning pubkey fingerprint."""
    priv_pem, pub_pem = generate_ed25519_keypair_pem()
    pub_path = resolve_safe_path(public_key_out, must_exist=False)
    priv_path = resolve_safe_path(private_key_out, must_exist=False)
    pub_path.parent.mkdir(parents=True, exist_ok=True)
    priv_path.parent.mkdir(parents=True, exist_ok=True)
    pub_path.write_bytes(pub_pem)
    priv_path.write_bytes(priv_pem)
    try:
        os.chmod(priv_path, 0o600)
    except OSError:
        pass
    return pub_path, priv_path, get_public_key_fingerprint(pub_pem)
