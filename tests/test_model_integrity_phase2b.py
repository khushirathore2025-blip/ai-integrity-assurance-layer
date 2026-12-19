"""Phase 2B pytest suite: deep model fingerprinting, tampering, runtime, audit, and risk integration."""

from __future__ import annotations

import json
from pathlib import Path
import pickle
import struct
import zipfile

import numpy as np

from modules.audit_logger import AuditLogger
from modules.model_integrity import (
    generate_model_fingerprint,
    register_model_fingerprint,
    verify_model_integrity,
)
from modules.risk_engine import assess_pipeline_risk
from modules.schemas import ModuleStatus, RiskLevel, RuntimeCapabilities, Severity


def _build_safetensors(
    path: Path,
    tensors: dict[str, tuple[np.ndarray, str]],
    metadata: dict[str, str] | None = None,
) -> Path:
    header: dict[str, object] = {}
    if metadata is not None:
        header["__metadata__"] = metadata
    chunks: list[bytes] = []
    offset = 0
    for name, (arr, dtype_label) in tensors.items():
        raw = arr.tobytes()
        header[name] = {
            "dtype": dtype_label,
            "shape": list(arr.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        chunks.append(raw)
        offset += len(raw)
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        handle.write(struct.pack("<Q", len(header_bytes)))
        handle.write(header_bytes)
        for c in chunks:
            handle.write(c)
    return path


def test_valid_model_fingerprint_and_runtime_match(tmp_path: Path, sample_workspace: dict[str, str]) -> None:
    st_path = Path(sample_workspace["safe_safetensors"])
    fp_manifest = Path(sample_workspace["reference_fingerprints"])
    fp = generate_model_fingerprint(st_path, contributor_id="trainer-ok")

    report = verify_model_integrity(
        model_path=st_path,
        contributor_id="trainer-ok",
        reference_fingerprint_path=fp_manifest,
        runtime_metadata={"loaded_sha256": fp["sha256"], "fingerprint_sha256": fp["fingerprint_sha256"]},
    )
    assert report.status == ModuleStatus.PASS
    assert report.metrics["fingerprint_comparison"]["fingerprint_matched"] is True
    assert report.metrics["fingerprint_comparison"]["weights_matched"] is True
    assert report.metrics["runtime_identity_matched"] is True
    assert report.metrics["total_parameter_count"] == 16


def test_modified_weights_in_place_detected_per_tensor(tmp_path: Path) -> None:
    orig_arr = np.ones((4, 4), dtype=np.float32)
    mod_arr = orig_arr.copy()
    mod_arr[0, 0] = 9.5

    orig_path = _build_safetensors(tmp_path / "orig.safetensors", {"w": (orig_arr, "F32")}, {"version": "1.0"})
    ref_fp = generate_model_fingerprint(orig_path)

    mod_path = _build_safetensors(tmp_path / "orig.safetensors", {"w": (mod_arr, "F32")}, {"version": "1.0"})
    report = verify_model_integrity(mod_path, expected_fingerprint=ref_fp)

    assert report.status == ModuleStatus.FAIL
    cats = {f.category for f in report.findings}
    assert "weight_integrity" in cats
    assert "model_fingerprint" in cats
    assert report.metrics["fingerprint_comparison"]["architecture_matched"] is True
    assert report.metrics["fingerprint_comparison"]["weights_matched"] is False


def test_missing_model_detected(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist.safetensors"
    report = verify_model_integrity(missing, contributor_id="deployer")
    assert report.status == ModuleStatus.FAIL
    assert len(report.findings) == 1
    f = report.findings[0]
    assert f.category == "artifact_availability"
    assert f.severity == Severity.CRITICAL
    assert f.evidence["actual_value"] == "MISSING"


def test_replaced_model_artifact_detected(tmp_path: Path) -> None:
    orig = _build_safetensors(
        tmp_path / "detector.safetensors",
        {"backbone.w": (np.zeros((4, 4), dtype=np.float32), "F32")},
        {"architecture": "yolo_v8", "version": "1.0"},
    )
    ref_fp = generate_model_fingerprint(orig)

    # Completely different model written to same filename
    replaced = _build_safetensors(
        tmp_path / "detector.safetensors",
        {"evil.head": (np.ones((8, 8), dtype=np.float32), "F32")},
        {"architecture": "rogue_net", "version": "2.0"},
    )
    report = verify_model_integrity(replaced, expected_fingerprint=ref_fp)
    assert report.status == ModuleStatus.FAIL
    assert report.metrics["fingerprint_comparison"]["replacement_detected"] is True
    assert any(f.category == "artifact_replacement" for f in report.findings)


def test_configuration_and_version_mismatch(tmp_path: Path) -> None:
    model = _build_safetensors(
        tmp_path / "cfg_model.safetensors",
        {"layer.w": (np.zeros((2, 2), dtype=np.float32), "F32")},
        {"architecture": "resnet18", "num_classes": "5", "version": "1.2"},
    )
    report = verify_model_integrity(
        model,
        expected_config={"architecture": "resnet18", "num_classes": "10"},
        expected_version="2.0",
    )
    assert report.status == ModuleStatus.FAIL
    cats = {f.category for f in report.findings}
    assert "configuration_integrity" in cats
    assert "version_consistency" in cats
    assert report.metrics["config_verified"] is False
    assert report.metrics["version_verified"] is False


def test_weight_metadata_mismatch_missing_extra_shape_and_pt_storage(tmp_path: Path) -> None:
    m1 = _build_safetensors(
        tmp_path / "w1.safetensors",
        {
            "a": (np.zeros((2, 2), dtype=np.float32), "F32"),
            "b": (np.ones((2, 2), dtype=np.float32), "F32"),
        },
    )
    ref_fp = generate_model_fingerprint(m1)

    # Missing 'b', added 'c', changed shape of 'a'
    m2 = _build_safetensors(
        tmp_path / "w1.safetensors",
        {
            "a": (np.zeros((3, 2), dtype=np.float32), "F32"),
            "c": (np.ones((2, 2), dtype=np.float32), "F32"),
        },
    )
    report = verify_model_integrity(m2, expected_fingerprint=ref_fp)
    assert report.status == ModuleStatus.FAIL
    titles = " | ".join(f.title for f in report.findings)
    assert "Missing model parameters" in titles
    assert "Unexpected model parameters" in titles
    assert "Tensor shape or dtype mismatch" in titles
    assert "Total parameter count mismatch" in titles

    # PyTorch ZIP storage modification
    pt_path = tmp_path / "ckpt.pt"
    with zipfile.ZipFile(pt_path, "w") as zf:
        zf.writestr("archive/data.pkl", pickle.dumps({"epoch": 1}, protocol=4))
        zf.writestr("archive/data/0", b"\x00" * 16)
    pt_ref = generate_model_fingerprint(pt_path)
    with zipfile.ZipFile(pt_path, "w") as zf:
        zf.writestr("archive/data.pkl", pickle.dumps({"epoch": 1}, protocol=4))
        zf.writestr("archive/data/0", b"\xff" * 16)
    pt_rep = verify_model_integrity(pt_path, expected_fingerprint=pt_ref)
    assert pt_rep.status == ModuleStatus.FAIL
    assert any("PyTorch storage entry checksum mismatch" in f.title for f in pt_rep.findings)


def test_unsupported_format_and_malformed_artifacts(tmp_path: Path) -> None:
    unknown = tmp_path / "weights.xyz"
    unknown.write_bytes(b"custom_format_bytes")
    rep_unk = verify_model_integrity(unknown)
    assert rep_unk.status == ModuleStatus.WARN
    assert any(f.title == "Unsupported model file extension" for f in rep_unk.findings)

    # Truncated SafeTensors
    trunc = tmp_path / "broken.safetensors"
    trunc.write_bytes(b"\x10\x00\x00")
    rep_trunc = verify_model_integrity(trunc)
    assert rep_trunc.status == ModuleStatus.FAIL
    assert any(f.category == "model_container" for f in rep_trunc.findings)

    # Overlapping SafeTensors tensor ranges
    overlap_header = json.dumps(
        {
            "t1": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]},
            "t2": {"dtype": "F32", "shape": [2], "data_offsets": [4, 12]},
        },
        separators=(",", ":"),
    ).encode("utf-8")
    overlap = tmp_path / "overlap.safetensors"
    overlap.write_bytes(struct.pack("<Q", len(overlap_header)) + overlap_header + b"\x00" * 16)
    rep_ov = verify_model_integrity(overlap)
    assert rep_ov.status == ModuleStatus.FAIL
    assert any("Overlapping SafeTensors" in f.title for f in rep_ov.findings)

    # Corrupted PyTorch zip
    bad_pt = tmp_path / "corrupt.pt"
    bad_pt.write_bytes(b"PK\x03\x04CORRUPT_ZIP_DATA")
    rep_pt = verify_model_integrity(bad_pt)
    assert rep_pt.status == ModuleStatus.FAIL


def test_optional_runtime_unavailable_graceful_handling(tmp_path: Path, monkeypatch) -> None:
    fake_caps = RuntimeCapabilities(
        python_version="3.11.9",
        torch_available=False,
        onnx_available=False,
        onnxruntime_available=False,
    )
    monkeypatch.setattr("modules.model_integrity.detect_runtime_capabilities", lambda: fake_caps)

    onnx_dummy = tmp_path / "model.onnx"
    onnx_dummy.write_bytes(b"\x08\x07\x12\x04test")
    report = verify_model_integrity(onnx_dummy)
    assert report.metrics["runtime_checks"]["onnx_graph_validation"] == "UNAVAILABLE_MISSING_FRAMEWORK"
    assert report.metrics["runtime_checks"]["onnxruntime_session_load"] == "UNAVAILABLE_MISSING_FRAMEWORK"
    assert any("not installed" in n for n in report.runtime_notes)


def test_runtime_identity_mismatch_detected(tmp_path: Path) -> None:
    model = _build_safetensors(tmp_path / "rt.safetensors", {"w": (np.zeros((2, 2), dtype=np.float32), "F32")}, {"version": "1.0"})
    fp = generate_model_fingerprint(model)
    report = verify_model_integrity(
        model,
        expected_fingerprint=fp,
        runtime_metadata={
            "loaded_sha256": "f" * 64,
            "model_version": "0.9",
            "config": {"version": "0.9"},
        },
    )
    assert report.status == ModuleStatus.FAIL
    assert report.metrics["runtime_identity_matched"] is False
    assert any(f.category == "runtime_integrity" for f in report.findings)


def test_audit_logging_and_risk_engine_integration(tmp_path: Path, sample_workspace: dict[str, str]) -> None:
    db_path = tmp_path / "phase2b_audit.db"
    logger = AuditLogger(db_path=db_path)

    st_path = Path(sample_workspace["safe_safetensors"])
    fp_out = tmp_path / "baseline.fp.json"
    fp = register_model_fingerprint(
        st_path,
        output_path=fp_out,
        contributor_id="release-bot",
        audit_logger=logger,
    )
    assert fp_out.is_file()

    # Clean verification
    clean_rep = verify_model_integrity(st_path, expected_fingerprint=fp, audit_logger=logger)
    assert clean_rep.status == ModuleStatus.PASS
    assert assess_pipeline_risk([clean_rep]).risk_level == RiskLevel.LOW

    # Critical unsafe pickle verification
    unsafe_rep = verify_model_integrity(sample_workspace["unsafe_pkl"], audit_logger=logger)
    assert unsafe_rep.status == ModuleStatus.FAIL
    risk = assess_pipeline_risk([unsafe_rep])
    assert risk.risk_level in (RiskLevel.HIGH, RiskLevel.CRITICAL)
    assert len(risk.prioritized_actions) >= 1

    events = logger.query_events(module="model_integrity", limit=20)
    event_types = {e["event_type"] for e in events}
    assert "MODEL_FINGERPRINT_CREATED" in event_types
    assert "MODEL_VERIFICATION" in event_types
    assert "MODEL_CRITICAL_SECURITY_FINDING" in event_types
    assert logger.verify_chain_integrity()["valid"] is True
