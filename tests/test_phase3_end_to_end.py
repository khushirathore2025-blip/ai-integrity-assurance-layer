"""Phase 3 End-to-End Integration Tests across Workflows A, B, C, D, and E."""

from __future__ import annotations

from pathlib import Path

from modules.audit_logger import AuditLogger
from modules.dataset_integrity import verify_dataset_integrity
from modules.drift_detection import detect_distribution_shift, detect_model_behavior_drift
from modules.inference_provenance import verify_workflow_lineage
from modules.model_integrity import verify_model_integrity
from modules.risk_engine import assess_pipeline_risk, export_risk_assessment
from modules.schemas import ModuleStatus, RiskLevel


def test_workflow_a_dataset_to_risk_and_audit(tmp_path: Path, sample_workspace: dict[str, str]) -> None:
    """Workflow A: Dataset -> Dataset Integrity -> Risk Engine -> Audit Logger."""
    logger = AuditLogger(db_path=tmp_path / "wf_a.db")
    atk_dir = Path(sample_workspace["attack_label_flip"])

    ds_rep = verify_dataset_integrity(
        dataset_dir=atk_dir,
        contributor_id="pipeline-data-stage",
        format_hint="yolo",
        reference_labels_path=atk_dir / "reference_labels.json",
        audit_logger=logger,
    )
    assert ds_rep.status == ModuleStatus.FAIL

    risk = assess_pipeline_risk([ds_rep])
    assert risk.risk_level in (RiskLevel.HIGH, RiskLevel.CRITICAL)
    assert "contrib_mallory" in risk.contributor_summary
    assert risk.contributor_summary["contrib_mallory"]["findings"] >= 1

    events = logger.query_events(module="dataset_integrity")
    assert len(events) == 1
    assert events[0]["event_type"] == "DATASET_INTEGRITY_SCAN"
    assert logger.verify_chain_integrity()["valid"] is True


def test_workflow_b_model_to_risk_and_audit(tmp_path: Path, sample_workspace: dict[str, str]) -> None:
    """Workflow B: Model Artifact -> Model Integrity -> Risk Engine -> Audit Logger."""
    logger = AuditLogger(db_path=tmp_path / "wf_b.db")
    md_rep = verify_model_integrity(
        model_path=sample_workspace["unsafe_pkl"],
        contributor_id="model-vendor-x",
        audit_logger=logger,
    )
    assert md_rep.status == ModuleStatus.FAIL

    risk = assess_pipeline_risk([md_rep])
    assert risk.risk_level in (RiskLevel.HIGH, RiskLevel.CRITICAL)
    events = logger.query_events(module="model_integrity")
    assert events[0]["event_type"] == "MODEL_CRITICAL_SECURITY_FINDING"
    assert logger.verify_chain_integrity()["valid"] is True


def test_workflow_c_multihop_provenance_dag_verification(tmp_path: Path, sample_workspace: dict[str, str]) -> None:
    """Workflow C: Input -> Model A -> Model B -> Provenance DAG -> Verification."""
    logger = AuditLogger(db_path=tmp_path / "wf_c.db")
    ln_rep = verify_workflow_lineage(
        workflow_or_path=sample_workspace["workflow_multihop_valid"],
        reference_models=sample_workspace["reference_fingerprints"],
        audit_logger=logger,
    )
    assert ln_rep.status == ModuleStatus.PASS
    assert ln_rep.metrics["is_valid_dag"] is True
    assert ln_rep.metrics["events_count"] == 7
    assert logger.query_events(module="inference_provenance")[0]["event_type"] == "LINEAGE_VERIFIED"
    assert logger.verify_chain_integrity()["valid"] is True


def test_workflow_d_drift_to_risk_and_audit(tmp_path: Path, sample_workspace: dict[str, str]) -> None:
    """Workflow D: Reference Dataset -> Current Dataset -> Drift Detection -> Risk Engine."""
    logger = AuditLogger(db_path=tmp_path / "wf_d.db")
    dr_rep = detect_distribution_shift(
        baseline_dir=sample_workspace["drift_baseline"],
        target_dir=sample_workspace["drift_shifted"],
        provenance_source=sample_workspace["workflow_multihop_valid"],
        dataset_batch="stream-batch-1",
        audit_logger=logger,
    )
    assert dr_rep.status in (ModuleStatus.WARN, ModuleStatus.FAIL)
    risk = assess_pipeline_risk([dr_rep])
    assert risk.overall_score > 0.0
    assert logger.verify_chain_integrity()["valid"] is True


def test_workflow_e_combined_four_pillar_pipeline_and_error_isolation(
    tmp_path: Path, sample_workspace: dict[str, str]
) -> None:
    """Workflow E: Dataset + Model + Provenance + Drift -> Combined Risk Assessment + Export."""
    logger = AuditLogger(db_path=tmp_path / "wf_e.db")

    ds_rep = verify_dataset_integrity(
        sample_workspace["yolo_clean"],
        contributor_id="team-data",
        format_hint="yolo",
        manifest_path=Path(sample_workspace["yolo_clean"]) / "manifest.json",
        audit_logger=logger,
    )
    md_rep = verify_model_integrity(
        sample_workspace["safe_safetensors"],
        contributor_id="team-model",
        reference_fingerprint_path=sample_workspace["reference_fingerprints"],
        audit_logger=logger,
    )
    ln_rep = verify_workflow_lineage(
        sample_workspace["workflow_tampered_lineage"],
        contributor_id="team-serving",
        reference_models=sample_workspace["reference_fingerprints"],
        audit_logger=logger,
    )
    bhv_rep = detect_model_behavior_drift(
        sample_workspace["drift_predictions_ref"],
        sample_workspace["drift_predictions_cur"],
        model_id="safe_weights.safetensors",
        contributor_id="team-monitor",
        input_drift_detected=False,
        provenance_source=sample_workspace["workflow_multihop_valid"],
        audit_logger=logger,
    )
    # Invalid path error handling check
    err_rep = verify_dataset_integrity(tmp_path / "missing_dir")
    assert err_rep.status == ModuleStatus.ERROR

    combined = assess_pipeline_risk([ds_rep, md_rep, ln_rep, bhv_rep])
    assert combined.risk_level in (RiskLevel.HIGH, RiskLevel.CRITICAL)
    assert len(combined.module_scores) == 4  # dataset_integrity, model_integrity, inference_provenance, drift_detection
    assert len(combined.prioritized_actions) >= 1

    exported = export_risk_assessment(combined, [ds_rep, md_rep, ln_rep, bhv_rep], output_dir=tmp_path / "reports")
    assert exported["json"].is_file()
    assert exported["markdown"].is_file()
    assert logger.verify_chain_integrity()["valid"] is True
