"""Offline trusted registry for Ed25519 public keys, signed dataset manifests, and model manifests."""

from __future__ import annotations

from pathlib import Path
import re
from typing import Any, Dict, List, Optional

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

from modules.dataset_integrity import (
    SIGNED_DATASET_MANIFEST_SCHEMA,
    verify_signed_dataset_manifest,
)
from modules.schemas import CryptographicError, Severity, ValidationError, utc_now_iso
from utils.config import load_settings
from utils.file_utils import resolve_safe_path, safe_read_json, safe_write_json
from utils.hash_utils import ed25519_verify_payload
from utils.key_manager import get_public_key_fingerprint

_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9._-]+$")


def _sanitize_asset_token(value: str, field_name: str) -> str:
    clean = str(value or "").strip()
    if not clean or not _SAFE_ID_RE.match(clean) or ".." in clean:
        raise ValidationError(f"Invalid {field_name} '{value}': only alphanumeric, '.', '_', '-' allowed.")
    return clean


class TrustedRegistry:
    """File-backed offline trust registry for public keys, dataset manifests, and model manifests."""

    def __init__(
        self,
        registry_dir: Optional[str | Path] = None,
        audit_logger: Optional[Any] = None,
    ) -> None:
        default_dir = load_settings().registry_dir
        self.root = resolve_safe_path(registry_dir or default_dir, must_exist=False)
        self.keys_file = self.root / "trusted_keys.json"
        self.datasets_dir = self.root / "datasets"
        self.models_dir = self.root / "models"
        self.audit_logger = audit_logger
        self.root.mkdir(parents=True, exist_ok=True)
        self.datasets_dir.mkdir(parents=True, exist_ok=True)
        self.models_dir.mkdir(parents=True, exist_ok=True)

    def _load_keys(self) -> Dict[str, Dict[str, Any]]:
        if not self.keys_file.exists():
            return {}
        data = safe_read_json(self.keys_file)
        return data if isinstance(data, dict) else {}

    def _save_keys(self, keys: Dict[str, Dict[str, Any]]) -> None:
        safe_write_json(self.keys_file, keys)

    def register_trusted_public_key(
        self,
        key_id: str,
        public_key_pem: bytes | str,
        actor: str = "registry-admin",
    ) -> Dict[str, Any]:
        """Register an Ed25519 public key (never accepts private keys)."""
        clean_id = _sanitize_asset_token(key_id, "key_id")
        pem_bytes = public_key_pem.encode("utf-8") if isinstance(public_key_pem, str) else bytes(public_key_pem)
        if b"PRIVATE KEY" in pem_bytes:
            raise CryptographicError("Refusing to store a private key in TrustedRegistry.")
        try:
            key = serialization.load_pem_public_key(pem_bytes)
        except Exception as exc:
            raise CryptographicError(f"Invalid Ed25519 public key PEM: {exc}") from exc
        if not isinstance(key, Ed25519PublicKey):
            raise CryptographicError("Key is not an Ed25519 public key.")

        fp = get_public_key_fingerprint(pem_bytes)
        keys = self._load_keys()
        entry = {
            "key_id": clean_id,
            "public_key_fingerprint": fp,
            "public_key_pem": pem_bytes.decode("utf-8"),
            "status": "active",
            "added_at_utc": utc_now_iso(),
            "revoked_at_utc": None,
        }
        keys[fp] = entry
        self._save_keys(keys)
        if self.audit_logger is not None:
            self.audit_logger.log_event(
                event_type="TRUSTED_KEY_REGISTERED",
                module="registry",
                actor=actor,
                target_artifact=clean_id,
                artifact_sha256=fp,
                status="PASS",
                severity=Severity.INFO,
                summary=f"Registered trusted Ed25519 public key '{clean_id}'.",
                details={"key_id": clean_id, "public_key_fingerprint": fp},
            )
        return entry

    def revoke_public_key(self, public_key_fingerprint: str, actor: str = "registry-admin") -> bool:
        """Revoke a previously trusted public key during key rotation or compromise."""
        fp = str(public_key_fingerprint or "").strip().lower()
        keys = self._load_keys()
        if fp not in keys:
            return False
        keys[fp]["status"] = "revoked"
        keys[fp]["revoked_at_utc"] = utc_now_iso()
        self._save_keys(keys)
        if self.audit_logger is not None:
            self.audit_logger.log_event(
                event_type="TRUSTED_KEY_REVOKED",
                module="registry",
                actor=actor,
                target_artifact=keys[fp].get("key_id", fp[:16]),
                artifact_sha256=fp,
                status="WARN",
                severity=Severity.MEDIUM,
                summary=f"Revoked Ed25519 public key '{keys[fp].get('key_id', fp[:16])}'.",
                details={"public_key_fingerprint": fp},
            )
        return True

    def get_trusted_key_entry(self, public_key_fingerprint: str) -> Optional[Dict[str, Any]]:
        """Return active trusted key record for a fingerprint, or None if missing/revoked."""
        fp = str(public_key_fingerprint or "").strip().lower()
        entry = self._load_keys().get(fp)
        if entry and entry.get("status") == "active":
            return entry
        return None

    def get_trusted_key_fingerprints(self) -> List[str]:
        """Return all active trusted Ed25519 public key fingerprints."""
        return [
            fp for fp, entry in self._load_keys().items()
            if entry.get("status") == "active"
        ]

    def register_dataset_manifest(
        self,
        signed_manifest: Dict[str, Any],
        public_key_pem: Optional[bytes] = None,
        actor: str = "registry-operator",
    ) -> Path:
        """Verify and register an Ed25519-signed dataset manifest in the registry."""
        if not isinstance(signed_manifest, dict) or signed_manifest.get("manifest_schema") != SIGNED_DATASET_MANIFEST_SCHEMA:
            raise ValidationError("Dataset manifest must follow signed dataset manifest v1 schema.")

        dataset_id = _sanitize_asset_token(str(signed_manifest.get("dataset_id", "")), "dataset_id")
        version = _sanitize_asset_token(str(signed_manifest.get("version", "")), "version")
        claimed_fp = str(signed_manifest.get("public_key_fingerprint") or "").strip().lower()
        if not claimed_fp:
            raise CryptographicError("Signed dataset manifest is missing public_key_fingerprint.")

        trusted_entry = self.get_trusted_key_entry(claimed_fp)
        if trusted_entry is None:
            raise CryptographicError(
                f"Signing key fingerprint '{claimed_fp[:16]}...' is not active in the trusted registry."
            )
        pub_bytes = public_key_pem or trusted_entry["public_key_pem"].encode("utf-8")

        sig_hex = str(signed_manifest.get("signature_hex") or "").strip()
        payload = {
            "manifest_schema": signed_manifest.get("manifest_schema"),
            "dataset_id": signed_manifest.get("dataset_id"),
            "version": signed_manifest.get("version"),
            "contributor_id": signed_manifest.get("contributor_id"),
            "contributor_metadata": signed_manifest.get("contributor_metadata") or {},
            "created_at_utc": signed_manifest.get("created_at_utc"),
            "dataset_tree_sha256": signed_manifest.get("dataset_tree_sha256"),
            "file_count": signed_manifest.get("file_count"),
            "files": signed_manifest.get("files") or {},
        }
        if not sig_hex or not ed25519_verify_payload(payload, sig_hex, pub_bytes):
            raise CryptographicError("Refusing to register dataset manifest: invalid Ed25519 signature.")

        ds_dir = self.datasets_dir / dataset_id
        ds_dir.mkdir(parents=True, exist_ok=True)
        ver_path = ds_dir / f"{version}.json"
        latest_path = ds_dir / "latest.json"
        safe_write_json(ver_path, signed_manifest)
        safe_write_json(latest_path, signed_manifest)

        if self.audit_logger is not None:
            self.audit_logger.log_event(
                event_type="DATASET_MANIFEST_REGISTERED",
                module="registry",
                actor=actor,
                target_artifact=f"{dataset_id}:{version}",
                artifact_sha256=str(signed_manifest.get("dataset_tree_sha256") or ""),
                status="PASS",
                severity=Severity.INFO,
                summary=f"Registered signed manifest for dataset '{dataset_id}' v{version}.",
                details={"dataset_id": dataset_id, "version": version, "public_key_fingerprint": claimed_fp},
            )
        return ver_path

    def get_dataset_manifest(self, dataset_id: str, version: Optional[str] = None) -> Dict[str, Any]:
        """Load a registered signed dataset manifest by ID and optional version (default latest)."""
        clean_id = _sanitize_asset_token(dataset_id, "dataset_id")
        target = (
            self.datasets_dir / clean_id / f"{_sanitize_asset_token(version, 'version')}.json"
            if version
            else self.datasets_dir / clean_id / "latest.json"
        )
        if not target.exists():
            raise ValidationError(f"Dataset manifest not found in registry: {clean_id} ({version or 'latest'})")
        data = safe_read_json(target)
        if not isinstance(data, dict):
            raise ValidationError("Corrupted dataset manifest record in registry.")
        return data

    def verify_dataset_against_registry(
        self,
        dataset_dir: str | Path,
        dataset_id: str,
        version: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Verify a local dataset directory against a registered signed manifest and active trusted keys."""
        manifest = self.get_dataset_manifest(dataset_id, version=version)
        claimed_fp = str(manifest.get("public_key_fingerprint") or "").strip().lower()
        trusted_entry = self.get_trusted_key_entry(claimed_fp)
        if trusted_entry is None:
            raise CryptographicError(
                f"Manifest signing key '{claimed_fp[:16]}...' is no longer trusted or has been revoked."
            )
        pub_bytes = trusted_entry["public_key_pem"].encode("utf-8")
        return verify_signed_dataset_manifest(
            dataset_dir=dataset_dir,
            signed_manifest_or_path=manifest,
            public_key_pem=pub_bytes,
            trusted_key_fingerprints=self.get_trusted_key_fingerprints(),
        )

    def register_model_manifest(
        self,
        model_id: str,
        version: str,
        model_fingerprint: Dict[str, Any],
        actor: str = "registry-operator",
    ) -> Path:
        """Register a trusted model fingerprint/manifest in the registry."""
        clean_id = _sanitize_asset_token(model_id, "model_id")
        clean_ver = _sanitize_asset_token(version, "version")
        if not isinstance(model_fingerprint, dict) or not model_fingerprint.get("fingerprint_sha256"):
            raise ValidationError("Model manifest must include 'fingerprint_sha256'.")

        record = {
            "model_id": clean_id,
            "version": clean_ver,
            "registered_at_utc": utc_now_iso(),
            **model_fingerprint,
        }
        m_dir = self.models_dir / clean_id
        m_dir.mkdir(parents=True, exist_ok=True)
        ver_path = m_dir / f"{clean_ver}.json"
        latest_path = m_dir / "latest.json"
        safe_write_json(ver_path, record)
        safe_write_json(latest_path, record)

        if self.audit_logger is not None:
            self.audit_logger.log_event(
                event_type="MODEL_MANIFEST_REGISTERED",
                module="registry",
                actor=actor,
                target_artifact=f"{clean_id}:{clean_ver}",
                artifact_sha256=str(model_fingerprint.get("fingerprint_sha256")),
                status="PASS",
                severity=Severity.INFO,
                summary=f"Registered model manifest '{clean_id}' v{clean_ver}.",
                details={"model_id": clean_id, "version": clean_ver},
            )
        return ver_path

    def get_model_manifest(self, model_id: str, version: Optional[str] = None) -> Dict[str, Any]:
        """Load a registered model fingerprint/manifest."""
        clean_id = _sanitize_asset_token(model_id, "model_id")
        target = (
            self.models_dir / clean_id / f"{_sanitize_asset_token(version, 'version')}.json"
            if version
            else self.models_dir / clean_id / "latest.json"
        )
        if not target.exists():
            raise ValidationError(f"Model manifest not found in registry: {clean_id} ({version or 'latest'})")
        data = safe_read_json(target)
        if not isinstance(data, dict):
            raise ValidationError("Corrupted model manifest record in registry.")
        return data

    def list_registered_assets(self) -> Dict[str, List[str]]:
        """List registered dataset IDs and model IDs in the local trust registry."""
        datasets = sorted(p.name for p in self.datasets_dir.iterdir() if p.is_dir()) if self.datasets_dir.exists() else []
        models = sorted(p.name for p in self.models_dir.iterdir() if p.is_dir()) if self.models_dir.exists() else []
        return {"datasets": datasets, "models": models}
