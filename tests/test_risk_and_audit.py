"""Tests for risk_engine aggregation, report export, and SQLite hash-chained audit logs."""

from __future__ import annotations

from pathlib import Path
import sqlite3

from modules.audit_logger import AuditLogger
from modules.dataset_integrity import verify_dataset_integrity
from modules.model_integrity import verify_model_integrity
from modules.risk_engine import assess_pipeline_risk, export_risk_assessment
from modules.schemas import RiskLevel, Severity


def test_risk_assessment_and_export(tmp_path: Path, sample_workspace: dict[str, str]) -> None:
    ds_rep = verify_dataset_integrity(sample_workspace["yolo_tampered"], contributor_id="team-data")
    md_rep = verify_model_integrity(sample_workspace["unsafe_pkl"], contributor_id="team-model")

    assessment = assess_pipeline_risk([ds_rep, md_rep])
    assert assessment.risk_level in (RiskLevel.HIGH, RiskLevel.CRITICAL)
    assert assessment.overall_score >= 45.0
    assert "team-data" in assessment.contributor_summary
    assert "team-model" in assessment.contributor_summary

    exported = export_risk_assessment(assessment, [ds_rep, md_rep], output_dir=tmp_path / "reports")
    assert exported["json"].is_file()
    assert exported["markdown"].is_file()


def test_audit_logger_chain_verification_and_tamper_detection(tmp_path: Path) -> None:
    db_file = tmp_path / "audit.db"
    logger = AuditLogger(db_path=db_file)

    logger.log_event(
        event_type="SCAN",
        module="dataset_integrity",
        actor="alice",
        target_artifact="data/yolo",
        status="PASS",
        severity=Severity.INFO,
        summary="Clean scan",
        details={"private_key": "must-not-appear"},
    )
    logger.log_event(
        event_type="SCAN",
        module="model_integrity",
        actor="bob",
        target_artifact="model.pt",
        status="FAIL",
        severity=Severity.CRITICAL,
        summary="Unsafe opcode",
    )

    events = logger.query_events()
    assert len(events) == 2
    assert "must-not-appear" not in events[1]["details_json"]

    check_ok = logger.verify_chain_integrity()
    assert check_ok["valid"] is True
    assert check_ok["total_events"] == 2

    # Simulate direct SQLite tampering
    with sqlite3.connect(str(db_file)) as conn:
        conn.execute("UPDATE audit_events SET summary = 'Forged clean' WHERE id = 2")
        conn.commit()

    check_bad = logger.verify_chain_integrity()
    assert check_bad["valid"] is False
    assert check_bad["broken_at_id"] == 2
