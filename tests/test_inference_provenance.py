"""Tests for inference_provenance verification and tamper detection."""

from __future__ import annotations

from pathlib import Path

from modules.inference_provenance import create_signed_inference_record, verify_inference_provenance
from modules.schemas import ModuleStatus, Severity
from utils.hash_utils import sha256_file


def test_valid_ed25519_inference_record_passes(sample_workspace: dict[str, str]) -> None:
    frame = Path(sample_workspace["yolo_clean"]) / "images" / "frame_000.png"
    model_sha = sha256_file(sample_workspace["safe_safetensors"])
    report = verify_inference_provenance(
        record_or_path=sample_workspace["sample_inference_valid"],
        expected_model_sha256=model_sha,
        input_file_path=frame,
        public_key_pem_path=sample_workspace["pub_key_pem"],
    )
    assert report.status == ModuleStatus.PASS
    assert report.metrics["verified_signatures"] == 1


def test_tampered_inference_record_fails_signature(sample_workspace: dict[str, str]) -> None:
    report = verify_inference_provenance(
        record_or_path=sample_workspace["sample_inference_tampered"],
        public_key_pem_path=sample_workspace["pub_key_pem"],
    )
    assert report.status == ModuleStatus.FAIL
    assert any(f.severity == Severity.CRITICAL for f in report.findings)


def test_hmac_inference_and_invalid_bbox_detection() -> None:
    rec = create_signed_inference_record(
        model_sha256="a" * 64,
        input_sha256="b" * 64,
        predictions=[{"label": "car", "confidence": 1.45, "bbox": [100, 100, 50, 120]}],
        contributor_id="edge-node-02",
        hmac_secret="shared-offline-secret",
        image_dimensions=[256, 256],
    )
    report = verify_inference_provenance(
        record_or_path=rec,
        hmac_secret="shared-offline-secret",
    )
    assert report.status == ModuleStatus.FAIL
    assert report.metrics["verified_signatures"] == 1
    assert any(f.category == "prediction_sanity" for f in report.findings)
