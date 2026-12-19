"""Phase 2C pytest suite: multi-hop provenance events, DAG validation, lineage reconstruction, audit, and risk."""

from __future__ import annotations

from pathlib import Path

from modules.audit_logger import AuditLogger
from modules.inference_provenance import (
    create_provenance_event,
    create_workflow_manifest,
    reconstruct_workflow_lineage,
    verify_workflow_lineage,
)
from modules.risk_engine import assess_pipeline_risk
from modules.schemas import ModuleStatus, RiskLevel, Severity


def test_single_stage_workflow_passes() -> None:
    wf_id = "wf-single-01"
    e1 = create_provenance_event(
        wf_id,
        "FINAL_PREDICTION",
        event_id="single-01",
        model_id="det.safetensors",
        model_version="1.0",
        model_fingerprint="a" * 64,
        input_data={"frame": "f0"},
        output_data={"label": "car"},
    )
    wf = create_workflow_manifest(wf_id, [e1])
    report = verify_workflow_lineage(wf, reference_models={"det.safetensors": "a" * 64})
    assert report.status == ModuleStatus.PASS
    assert report.metrics["is_valid_dag"] is True
    assert report.metrics["events_count"] == 1


def test_multihop_and_multiple_model_workflow_passes(sample_workspace: dict[str, str]) -> None:
    report = verify_workflow_lineage(
        workflow_or_path=sample_workspace["workflow_multihop_valid"],
        reference_models=sample_workspace["reference_fingerprints"],
    )
    assert report.status == ModuleStatus.PASS
    assert report.metrics["is_valid_dag"] is True
    assert report.metrics["events_count"] == 7

    recon = report.metrics["reconstruction"]
    assert recon["topological_order"] == [
        "evt-01-input",
        "evt-02-preprocess",
        "evt-03-model-a",
        "evt-04-intermediate",
        "evt-05-model-b",
        "evt-06-postprocess",
        "evt-07-final",
    ]
    assert len(recon["model_execution_history"]) == 2
    assert recon["model_dependency_chains"] == [["safe_weights.safetensors@1.0.0", "safe_checkpoint.pt@1.0.0"]]
    assert len(recon["input_to_output_lineage"]["final_prediction_origins"]) == 1


def test_branching_and_merging_dag_passes(sample_workspace: dict[str, str]) -> None:
    report = verify_workflow_lineage(
        workflow_or_path=sample_workspace["workflow_branch_merge_valid"],
        reference_models=sample_workspace["reference_fingerprints"],
    )
    assert report.status == ModuleStatus.PASS
    assert report.metrics["is_valid_dag"] is True
    assert report.metrics["branch_nodes_count"] == 1
    assert report.metrics["merge_nodes_count"] == 1

    recon = report.metrics["reconstruction"]
    assert recon["branch_nodes"] == ["bm-01-input"]
    assert recon["merge_nodes"] == ["bm-04-merge"]
    assert len(recon["model_dependency_chains"]) == 2


def test_branching_without_merge_passes_with_two_terminals() -> None:
    wf_id = "wf-branch-only"
    root = create_provenance_event(wf_id, "INPUT_INGESTION", event_id="r0")
    b1 = create_provenance_event(wf_id, "FINAL_PREDICTION", parent_events=[root], event_id="b1")
    b2 = create_provenance_event(wf_id, "FINAL_PREDICTION", parent_events=[root], event_id="b2")
    wf = create_workflow_manifest(wf_id, [root, b1, b2])
    report = verify_workflow_lineage(wf)
    assert report.status == ModuleStatus.PASS
    assert report.metrics["branch_nodes_count"] == 1
    assert report.metrics["reconstruction"]["terminals"] == ["b1", "b2"]


def test_circular_dependency_detected() -> None:
    wf_id = "wf-cycle"
    e1 = create_provenance_event(wf_id, "PREPROCESSING", event_id="c1", parent_event_ids=["c2"])
    e2 = create_provenance_event(wf_id, "MODEL_INFERENCE", event_id="c2", parent_event_ids=["c1"], model_id="m1", model_fingerprint="b" * 64)
    wf = create_workflow_manifest(wf_id, [e1, e2])
    report = verify_workflow_lineage(wf)
    assert report.status == ModuleStatus.FAIL
    assert report.metrics["has_cycle"] is True
    assert report.metrics["is_valid_dag"] is False
    assert any(f.category == "invalid_graph_structure" and f.severity == Severity.CRITICAL for f in report.findings)


def test_missing_events_and_invalid_parent_references() -> None:
    wf_id = "wf-missing-parent"
    e1 = create_provenance_event(wf_id, "INPUT_INGESTION", event_id="n1")
    e2 = create_provenance_event(wf_id, "FINAL_PREDICTION", event_id="n2", parent_event_ids=["ghost-parent"])
    wf = create_workflow_manifest(wf_id, [e1, e2])
    report = verify_workflow_lineage(wf)
    assert report.status == ModuleStatus.FAIL
    cats = {f.category for f in report.findings}
    assert "missing_provenance" in cats
    assert "incomplete_execution_chain" in cats
    assert report.metrics["missing_parents_count"] == 1
    assert report.metrics["disconnected_components"] == 2
    assert len(report.metrics["reconstruction"]["incomplete_or_unavailable"]) >= 2


def test_modified_event_fingerprint_and_broken_parent_linkage(sample_workspace: dict[str, str]) -> None:
    report = verify_workflow_lineage(
        workflow_or_path=sample_workspace["workflow_tampered_lineage"],
        reference_models=sample_workspace["reference_fingerprints"],
    )
    assert report.status == ModuleStatus.FAIL
    cats = {f.category for f in report.findings}
    assert "tampered_event" in cats
    assert "broken_lineage" in cats
    assert report.metrics["tampered_events_count"] >= 1


def test_unverified_model_dependency_detected(sample_workspace: dict[str, str]) -> None:
    wf_id = "wf-bad-model"
    e1 = create_provenance_event(wf_id, "INPUT_INGESTION", event_id="u1")
    e2 = create_provenance_event(
        wf_id,
        "FINAL_PREDICTION",
        parent_events=[e1],
        event_id="u2",
        model_id="safe_weights.safetensors",
        model_version="1.0",
        model_fingerprint="0" * 64,
    )
    wf = create_workflow_manifest(wf_id, [e1, e2])
    report = verify_workflow_lineage(wf, reference_models=sample_workspace["reference_fingerprints"])
    assert report.status == ModuleStatus.FAIL
    assert any(f.category == "unverified_model_dependency" and f.severity == Severity.CRITICAL for f in report.findings)


def test_workflow_reconstruction_standalone(sample_workspace: dict[str, str]) -> None:
    recon = reconstruct_workflow_lineage(sample_workspace["workflow_multihop_valid"])
    assert recon["workflow_id"] == "wf-multihop-001"
    assert recon["is_valid_dag"] is True
    assert recon["incomplete_or_unavailable"] == []
    assert recon["input_to_output_lineage"]["root_inputs"][0]["event_id"] == "evt-01-input"
    assert recon["input_to_output_lineage"]["final_prediction_origins"][0]["terminal_event_id"] == "evt-07-final"


def test_audit_logger_and_risk_engine_integration(tmp_path: Path, sample_workspace: dict[str, str]) -> None:
    db_path = tmp_path / "phase2c_audit.db"
    logger = AuditLogger(db_path=db_path)

    wf_id = "wf-audit-test"
    e1 = create_provenance_event(
        wf_id,
        "INPUT_INGESTION",
        event_id="a1",
        operation_metadata={"secret_token": "must-be-redacted"},
        audit_logger=logger,
    )
    e2 = create_provenance_event(
        wf_id,
        "FINAL_PREDICTION",
        parent_events=[e1],
        event_id="a2",
        audit_logger=logger,
    )
    wf = create_workflow_manifest(wf_id, [e1, e2], audit_logger=logger)

    clean_rep = verify_workflow_lineage(wf, audit_logger=logger)
    assert clean_rep.status == ModuleStatus.PASS
    assert assess_pipeline_risk([clean_rep]).risk_level == RiskLevel.LOW

    tampered_rep = verify_workflow_lineage(
        sample_workspace["workflow_tampered_lineage"],
        reference_models=sample_workspace["reference_fingerprints"],
        audit_logger=logger,
    )
    assert tampered_rep.status == ModuleStatus.FAIL
    risk = assess_pipeline_risk([tampered_rep])
    assert risk.risk_level in (RiskLevel.HIGH, RiskLevel.CRITICAL)

    events = logger.query_events(module="inference_provenance", limit=20)
    etypes = {e["event_type"] for e in events}
    assert "PROVENANCE_EVENT_CREATED" in etypes
    assert "WORKFLOW_CREATED" in etypes
    assert "LINEAGE_VERIFIED" in etypes
    assert "PROVENANCE_TAMPERING_DETECTED" in etypes
    assert all("must-be-redacted" not in e["details_json"] for e in events)
    assert logger.verify_chain_integrity()["valid"] is True
