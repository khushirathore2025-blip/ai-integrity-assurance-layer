"""Phase 5A tests: Ed25519 signed dataset manifests, trusted registry, key rotation, and SQLite WAL."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil

import pytest

from modules.audit_logger import AuditLogger
from modules.dataset_integrity import (
    build_signed_dataset_manifest,
    verify_dataset_integrity,
    verify_signed_dataset_manifest,
)
from modules.registry import TrustedRegistry
from modules.schemas import CryptographicError, ModuleStatus, Severity
from utils.hash_utils import build_directory_manifest, generate_ed25519_keypair_pem
from utils.key_manager import get_public_key_fingerprint, rotate_ed25519_keypair


def _copy_clean_yolo(tmp_path: Path, name: str = "ds") -> Path:
    src = Path(__file__).resolve().parent.parent / "data" / "sample_datasets" / "yolo_clean"
    dst = tmp_path / name
    shutil.copytree(src, dst)
    return dst


def test_signed_dataset_manifest_sign_and_verify_pass(tmp_path: Path) -> None:
    ds_dir = _copy_clean_yolo(tmp_path)
    priv_pem, pub_pem = generate_ed25519_keypair_pem()
    pub_path = tmp_path / "keys" / "trusted_pub.pem"
    pub_path.parent.mkdir(parents=True, exist_ok=True)
    pub_path.write_bytes(pub_pem)

    manifest_path = tmp_path / "signed_manifest.json"
    signed = build_signed_dataset_manifest(
        dataset_dir=ds_dir,
        dataset_id="traffic-signs",
        version="1.0.0",
        contributor_id="dataset-owner-01",
        contributor_metadata={"source": "internal-camera", "license": "internal"},
        private_key_pem=priv_pem,
        output_path=manifest_path,
    )
    assert signed["dataset_id"] == "traffic-signs"
    assert signed["version"] == "1.0.0"
    assert signed["signature_algorithm"] == "Ed25519"
    assert signed["dataset_tree_sha256"]
    assert "PRIVATE KEY" not in manifest_path.read_text(encoding="utf-8")

    # Verify standalone using public key only
    res = verify_signed_dataset_manifest(
        dataset_dir=ds_dir,
        signed_manifest_or_path=manifest_path,
        public_key_pem_path=pub_path,
    )
    assert res["valid"] is True
    assert res["signature_valid"] is True
    assert res["key_trusted"] is True
    assert res["files_intact"] is True

    # Verify via verify_dataset_integrity
    report = verify_dataset_integrity(
        dataset_dir=ds_dir,
        signed_manifest_path=manifest_path,
        public_key_pem_path=pub_path,
    )
    assert report.status == ModuleStatus.PASS
    assert report.findings == []


def test_signed_manifest_detects_tampered_missing_and_unexpected_files(tmp_path: Path) -> None:
    ds_dir = _copy_clean_yolo(tmp_path)
    priv_pem, pub_pem = generate_ed25519_keypair_pem()
    pub_path = tmp_path / "trusted_pub.pem"
    pub_path.write_bytes(pub_pem)
    manifest_path = tmp_path / "signed_manifest.json"

    build_signed_dataset_manifest(
        dataset_dir=ds_dir,
        dataset_id="traffic-signs",
        version="1.0.0",
        private_key_pem=priv_pem,
        output_path=manifest_path,
    )

    # Tamper with an image file, add an unexpected file
    img = sorted((ds_dir / "images").glob("*.png"))[0]
    img.write_bytes(img.read_bytes() + b"\x00TAMPERED")
    (ds_dir / "images" / "injected.png").write_bytes(b"fake")

    res = verify_signed_dataset_manifest(
        dataset_dir=ds_dir,
        signed_manifest_or_path=manifest_path,
        public_key_pem=pub_pem,
    )
    assert res["valid"] is False
    assert res["signature_valid"] is True
    assert res["files_intact"] is False
    assert img.relative_to(ds_dir).as_posix() in res["manifest_diff"]["modified"]
    assert "images/injected.png" in res["manifest_diff"]["unexpected"]

    report = verify_dataset_integrity(
        dataset_dir=ds_dir,
        signed_manifest_path=manifest_path,
        public_key_pem_path=pub_path,
    )
    assert report.status == ModuleStatus.FAIL
    assert any(f.category == "cryptographic_manifest" and f.severity == Severity.CRITICAL for f in report.findings)


def test_signed_manifest_rejects_invalid_signature_and_wrong_key(tmp_path: Path) -> None:
    ds_dir = _copy_clean_yolo(tmp_path)
    priv_a, pub_a = generate_ed25519_keypair_pem()
    _, pub_b = generate_ed25519_keypair_pem()

    signed = build_signed_dataset_manifest(
        dataset_dir=ds_dir,
        dataset_id="traffic-signs",
        version="1.0.0",
        private_key_pem=priv_a,
    )

    # Wrong public key
    wrong_key_res = verify_signed_dataset_manifest(
        dataset_dir=ds_dir,
        signed_manifest_or_path=signed,
        public_key_pem=pub_b,
    )
    assert wrong_key_res["valid"] is False
    assert wrong_key_res["key_trusted"] is False
    assert wrong_key_res["signature_valid"] is False

    # Tampered signature hex
    tampered = dict(signed)
    tampered["signature_hex"] = "00" * 64
    bad_sig_res = verify_signed_dataset_manifest(
        dataset_dir=ds_dir,
        signed_manifest_or_path=tampered,
        public_key_pem=pub_a,
    )
    assert bad_sig_res["valid"] is False
    assert bad_sig_res["signature_valid"] is False

    # Tampered metadata
    tampered_meta = dict(signed)
    tampered_meta["version"] = "9.9.9"
    bad_meta_res = verify_signed_dataset_manifest(
        dataset_dir=ds_dir,
        signed_manifest_or_path=tampered_meta,
        public_key_pem=pub_a,
    )
    assert bad_meta_res["valid"] is False
    assert bad_meta_res["signature_valid"] is False


def test_trusted_registry_and_key_rotation(tmp_path: Path) -> None:
    ds_dir = _copy_clean_yolo(tmp_path)
    logger = AuditLogger(db_path=tmp_path / "audit.db")
    reg = TrustedRegistry(registry_dir=tmp_path / "registry", audit_logger=logger)

    pub_1_path, priv_1_path, fp_1 = rotate_ed25519_keypair(
        tmp_path / "keys" / "k1_pub.pem",
        tmp_path / "keys" / "k1_priv.pem",
    )
    # Registry refuses private keys
    with pytest.raises(CryptographicError):
        reg.register_trusted_public_key("bad", priv_1_path.read_bytes())

    reg.register_trusted_public_key("key-v1", pub_1_path.read_bytes())

    signed_v1 = build_signed_dataset_manifest(
        dataset_dir=ds_dir,
        dataset_id="road-scenes",
        version="1.0.0",
        private_key_pem_path=priv_1_path,
    )
    reg.register_dataset_manifest(signed_v1)

    ok_res = reg.verify_dataset_against_registry(ds_dir, "road-scenes", version="1.0.0")
    assert ok_res["valid"] is True

    # Rotate to key-v2 and revoke key-v1
    pub_2_path, priv_2_path, fp_2 = rotate_ed25519_keypair(
        tmp_path / "keys" / "k2_pub.pem",
        tmp_path / "keys" / "k2_priv.pem",
    )
    assert fp_1 != fp_2
    reg.register_trusted_public_key("key-v2", pub_2_path.read_bytes())
    assert reg.revoke_public_key(fp_1) is True

    # Old manifest signed by revoked key is now rejected
    with pytest.raises(CryptographicError):
        reg.verify_dataset_against_registry(ds_dir, "road-scenes", version="1.0.0")

    # New manifest signed by key-v2 succeeds
    signed_v2 = build_signed_dataset_manifest(
        dataset_dir=ds_dir,
        dataset_id="road-scenes",
        version="2.0.0",
        private_key_pem_path=priv_2_path,
    )
    reg.register_dataset_manifest(signed_v2)
    assert reg.verify_dataset_against_registry(ds_dir, "road-scenes")["valid"] is True

    # Register model manifest too
    reg.register_model_manifest("detector", "1.0.0", {"fingerprint_sha256": "abc123" * 10 + "abcd"})
    assert "road-scenes" in reg.list_registered_assets()["datasets"]
    assert "detector" in reg.list_registered_assets()["models"]


def test_backward_compatibility_with_unsigned_manifest(tmp_path: Path) -> None:
    ds_dir = _copy_clean_yolo(tmp_path)
    unsigned_manifest = ds_dir / "manifest.json"
    assert unsigned_manifest.exists()
    # Ensure existing unsigned manifest workflow still passes
    report = verify_dataset_integrity(dataset_dir=ds_dir, manifest_path=unsigned_manifest)
    assert report.status == ModuleStatus.PASS


def test_sqlite_wal_concurrent_access_and_chain_integrity(tmp_path: Path) -> None:
    db_path = tmp_path / "concurrent_audit.db"
    logger = AuditLogger(db_path=db_path)

    with logger._connect() as conn:
        mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
    assert str(mode).lower() == "wal"

    def worker(idx: int) -> None:
        w_logger = AuditLogger(db_path=db_path)
        w_logger.log_event(
            event_type="CONCURRENT_TEST",
            module="registry",
            actor=f"worker-{idx}",
            target_artifact=f"artifact-{idx}",
            status="PASS",
            severity=Severity.INFO,
            summary=f"Concurrent event {idx}",
        )
        w_logger.record_pipeline_run(
            run_id=f"RUN-{idx}",
            pipeline_name="cv-train",
            stage="dataset_checkpoint",
            target_artifact=f"ds-{idx}",
            status="PASS",
            severity=Severity.INFO,
            summary=f"Run {idx}",
        )
        if idx % 3 == 0:
            w_logger.record_security_alert(
                alert_id=f"ALT-{idx}",
                source_module="dataset_integrity",
                category="test",
                severity=Severity.LOW,
                title=f"Alert {idx}",
                description="Test alert",
                target_artifact=f"ds-{idx}",
            )

    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(worker, range(18)))

    chain = logger.verify_chain_integrity()
    assert chain["valid"] is True
    assert chain["total_events"] == 18
    assert len(logger.query_pipeline_runs(limit=50)) == 18
    assert len(logger.query_security_alerts(limit=50)) == 6
