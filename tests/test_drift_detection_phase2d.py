"""Phase 2D pytest suite: tabular, embedding, model behavior, historical trend, provenance, audit, and risk."""

from __future__ import annotations

from pathlib import Path
import numpy as np

from modules.audit_logger import AuditLogger
from modules.drift_detection import (
    _compute_psi,
    _safe_js_distance,
    analyze_historical_drift_trends,
    detect_distribution_shift,
    detect_embedding_drift,
    detect_model_behavior_drift,
    detect_tabular_drift,
)
from modules.risk_engine import assess_pipeline_risk
from modules.schemas import ModuleStatus, RiskLevel, RuntimeCapabilities, Severity


def test_no_drift_scenarios_pass(sample_workspace: dict[str, str]) -> None:
    rep_tab = detect_tabular_drift(
        sample_workspace["drift_tabular_ref"],
        sample_workspace["drift_tabular_ref"],
    )
    assert rep_tab.status == ModuleStatus.PASS
    assert rep_tab.metrics["shifted_features_count"] == 0

    rep_emb = detect_embedding_drift(
        sample_workspace["drift_embeddings_ref"],
        sample_workspace["drift_embeddings_ref"],
    )
    assert rep_emb.status == ModuleStatus.PASS
    assert rep_emb.metrics["centroid_cosine_distance"] == 0.0

    rep_bhv = detect_model_behavior_drift(
        sample_workspace["drift_predictions_ref"],
        sample_workspace["drift_predictions_ref"],
    )
    assert rep_bhv.status == ModuleStatus.PASS
    assert rep_bhv.metrics["prediction_js_distance"] == 0.0


def test_tabular_numerical_categorical_missing_and_outlier_drift(sample_workspace: dict[str, str]) -> None:
    rep = detect_tabular_drift(
        sample_workspace["drift_tabular_ref"],
        sample_workspace["drift_tabular_cur"],
    )
    assert rep.status == ModuleStatus.FAIL
    cats = {f.category for f in rep.findings}
    assert "numerical_feature_drift" in cats
    assert "categorical_feature_drift" in cats
    assert "missing_value_drift" in cats
    assert "outlier_and_range_drift" in cats
    assert "brightness" in rep.metrics["shifted_features"]
    assert "weather" in rep.metrics["shifted_features"]


def test_psi_ks_and_js_calculations() -> None:
    rng = np.random.default_rng(42)
    base = rng.normal(0.0, 1.0, size=200)
    same = rng.normal(0.0, 1.0, size=200)
    shifted = rng.normal(3.0, 1.0, size=200)

    assert _compute_psi(base, same) < 0.15
    assert _compute_psi(base, shifted) > 0.25

    assert _safe_js_distance(np.array([50, 50]), np.array([50, 50])) == 0.0
    assert _safe_js_distance(np.array([100, 0]), np.array([0, 100])) == 1.0


def test_embedding_drift_and_anomalies(sample_workspace: dict[str, str]) -> None:
    rep = detect_embedding_drift(
        sample_workspace["drift_embeddings_ref"],
        sample_workspace["drift_embeddings_cur"],
    )
    assert rep.status == ModuleStatus.FAIL
    cats = {f.category for f in rep.findings}
    assert "embedding_drift" in cats
    assert "embedding_anomaly" in cats
    assert rep.metrics["centroid_cosine_distance"] > 0.08
    assert rep.metrics["rbf_mmd2"] > 0.05
    assert 0 in rep.metrics["anomalous_indices"]


def test_model_behavior_prediction_confidence_and_dominance_drift(sample_workspace: dict[str, str]) -> None:
    rep = detect_model_behavior_drift(
        sample_workspace["drift_predictions_ref"],
        sample_workspace["drift_predictions_cur"],
        model_id="safe_weights.safetensors",
        input_drift_detected=False,
    )
    assert rep.status == ModuleStatus.FAIL
    cats = {f.category for f in rep.findings}
    assert "prediction_distribution_drift" in cats
    assert "unexpected_class_dominance" in cats
    assert "confidence_drift" in cats
    assert "prediction_instability" in cats
    assert any("isolated model behavior" in n for n in rep.runtime_notes)


def test_insufficient_samples_invalid_inputs_and_missing_optional_deps(tmp_path: Path, monkeypatch) -> None:
    # Insufficient sample size
    rep_small = detect_tabular_drift([{"a": 1}], [{"a": 2}])
    assert rep_small.status == ModuleStatus.ERROR

    # Dimension mismatch & NaN embeddings
    rep_dim = detect_embedding_drift(np.ones((5, 4)), np.ones((5, 8)))
    assert rep_dim.status == ModuleStatus.ERROR
    bad_emb = np.ones((5, 4))
    bad_emb[0, 0] = np.nan
    rep_nan = detect_embedding_drift(bad_emb, np.ones((5, 4)))
    assert rep_nan.status == ModuleStatus.ERROR

    # Missing optional torch / onnxruntime
    fake_caps = RuntimeCapabilities(
        python_version="3.11.9",
        torch_available=False,
        onnx_available=False,
        onnxruntime_available=False,
    )
    monkeypatch.setattr("modules.drift_detection.detect_runtime_capabilities", lambda: fake_caps)
    rep_emb = detect_embedding_drift(np.ones((6, 4)), np.ones((6, 4)))
    assert rep_emb.status == ModuleStatus.PASS
    assert any("not installed" in n for n in rep_emb.runtime_notes)


def test_historical_trends_audit_risk_and_provenance_correlation(tmp_path: Path, sample_workspace: dict[str, str]) -> None:
    db_path = tmp_path / "phase2d_audit.db"
    logger = AuditLogger(db_path=db_path)

    # 1. Increasing drift series
    for idx, score in enumerate((0.02, 0.12, 0.28)):
        logger.log_event(
            event_type="IMAGE_DRIFT_CHECK",
            module="drift_detection",
            actor="monitor",
            target_artifact="stream-a",
            status="PASS" if score < 0.1 else "FAIL",
            severity=Severity.INFO if score < 0.1 else Severity.HIGH,
            summary=f"Obs {idx}",
            details={"metrics": {"histogram_js_distance": score}},
        )
    inc = analyze_historical_drift_trends(logger, target_artifact="stream-a")
    assert inc["trend"] == "INCREASING_DRIFT"
    assert inc["observations_count"] == 3

    # 2. Recovery observation
    logger.log_event(
        event_type="IMAGE_DRIFT_CHECK",
        module="drift_detection",
        actor="monitor",
        target_artifact="stream-a",
        status="PASS",
        severity=Severity.INFO,
        summary="Recovered",
        details={"metrics": {"histogram_js_distance": 0.01}},
    )
    rec = analyze_historical_drift_trends(logger, target_artifact="stream-a")
    assert rec["trend"] == "RECOVERING"

    # 3. Provenance correlation + Risk engine + Audit integration
    rep = detect_distribution_shift(
        baseline_dir=sample_workspace["drift_baseline"],
        target_dir=sample_workspace["drift_shifted"],
        provenance_source=sample_workspace["workflow_multihop_valid"],
        dataset_batch="batch-west-09",
        audit_logger=logger,
    )
    assert rep.status in (ModuleStatus.WARN, ModuleStatus.FAIL)
    prov = rep.metrics["provenance"]
    assert prov["workflow_id"] == "wf-multihop-001"
    assert prov["dataset_batch"] == "batch-west-09"
    assert "safe_weights.safetensors" in prov["model_id"]

    risk = assess_pipeline_risk([rep])
    assert risk.risk_level in (RiskLevel.MEDIUM, RiskLevel.HIGH, RiskLevel.CRITICAL)
    assert logger.verify_chain_integrity()["valid"] is True
