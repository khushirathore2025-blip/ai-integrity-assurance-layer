"""Tests for model_integrity verification, static pickle inspection, and SafeTensors."""

from __future__ import annotations

from pathlib import Path

from modules.model_integrity import build_model_attestation_payload, verify_model_integrity
from modules.schemas import ModuleStatus, Severity
from utils.hash_utils import ed25519_sign_payload, generate_ed25519_keypair_pem


def test_safetensors_and_signed_attestation_pass(tmp_path: Path, sample_workspace: dict[str, str]) -> None:
    st_path = Path(sample_workspace["safe_safetensors"])
    manifest_path = Path(sample_workspace["model_manifest"])

    priv, pub = generate_ed25519_keypair_pem()
    pub_path = tmp_path / "model_pub.pem"
    pub_path.write_bytes(pub)
    attestation = build_model_attestation_payload(st_path, contributor_id="trainer-a")
    sig_hex = ed25519_sign_payload(attestation, priv)

    report = verify_model_integrity(
        model_path=st_path,
        contributor_id="trainer-a",
        reference_manifest_path=manifest_path,
        signature_hex=sig_hex,
        public_key_pem_path=pub_path,
    )
    assert report.status == ModuleStatus.PASS
    assert report.metrics["hash_verified"] is True
    assert report.metrics["signature_verified"] is True
    assert report.metrics["safetensors_valid"] is True


def test_safe_pytorch_zip_passes_static_pickle_scan(sample_workspace: dict[str, str]) -> None:
    report = verify_model_integrity(
        model_path=sample_workspace["safe_pt"],
        contributor_id="trainer-pt",
        reference_manifest_path=sample_workspace["model_manifest"],
    )
    assert report.status == ModuleStatus.PASS
    assert report.metrics["hash_verified"] is True
    assert report.metrics["container_type"] == "zip_archive"


def test_unsafe_pickle_detected_statically_as_critical(sample_workspace: dict[str, str]) -> None:
    report = verify_model_integrity(
        model_path=sample_workspace["unsafe_pkl"],
        contributor_id="untrusted-source",
    )
    assert report.status == ModuleStatus.FAIL
    crit = [f for f in report.findings if f.severity == Severity.CRITICAL]
    assert len(crit) >= 1
    assert any("Unsafe pickle" in f.title for f in crit)


def test_hash_mismatch_fails(sample_workspace: dict[str, str]) -> None:
    report = verify_model_integrity(
        model_path=sample_workspace["safe_safetensors"],
        expected_sha256="0" * 64,
    )
    assert report.status == ModuleStatus.FAIL
    assert report.metrics["hash_verified"] is False
