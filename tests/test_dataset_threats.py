"""Dedicated pytest tests (positive & negative) for advanced dataset_integrity threats."""

from __future__ import annotations

from pathlib import Path
from PIL import Image
import numpy as np

from modules.dataset_integrity import (
    _aggregate_contributor_and_batch_risk,
    verify_dataset_integrity,
)
from modules.schemas import Finding, ModuleStatus, Severity
from utils.file_utils import safe_write_json
from utils.sample_generator import _draw_synthetic_scene


def _assert_evidence_contract(findings: list[Finding]) -> None:
    """Verify every finding satisfies SIH26228 evidence & disposition requirements."""
    for f in findings:
        assert f.affected_artifact, f"Missing affected_artifact on {f.title}"
        assert f.category, f"Missing category on {f.title}"
        assert isinstance(f.evidence, dict) and f.evidence, f"Missing evidence dict on {f.title}"
        assert "asset_path" in f.evidence
        assert f.recommended_disposition, f"Missing recommended_disposition on {f.title}"


def test_label_flipping_confirmed_and_suspicious_positive(sample_workspace: dict[str, str]) -> None:
    atk_dir = Path(sample_workspace["attack_label_flip"])
    report = verify_dataset_integrity(
        dataset_dir=atk_dir,
        format_hint="yolo",
        reference_labels_path=atk_dir / "reference_labels.json",
    )
    assert report.status == ModuleStatus.FAIL
    lf_findings = [f for f in report.findings if f.category == "label_flipping"]
    assert len(lf_findings) >= 2
    statuses = {f.evidence.get("finding_status") for f in lf_findings}
    assert "CONFIRMED_ERROR" in statuses
    assert "SUSPICIOUS_PATTERN" in statuses
    assert report.metrics["confirmed_label_mismatches_count"] == 3
    assert report.metrics["similarity_label_conflicts_count"] >= 3
    _assert_evidence_contract(report.findings)


def test_label_flipping_clean_negative(sample_workspace: dict[str, str]) -> None:
    report = verify_dataset_integrity(
        dataset_dir=sample_workspace["yolo_clean"],
        format_hint="yolo",
    )
    assert report.status == ModuleStatus.PASS
    assert not any(f.category == "label_flipping" for f in report.findings)


def test_systematic_mislabeling_positive_and_contributor_isolation(sample_workspace: dict[str, str]) -> None:
    sm_dir = Path(sample_workspace["attack_systematic_mislabeling"])
    report = verify_dataset_integrity(
        dataset_dir=sm_dir,
        format_hint="yolo",
        reference_labels_path=sm_dir / "reference_labels.json",
    )
    assert report.status == ModuleStatus.FAIL
    sm_findings = [f for f in report.findings if f.category == "systematic_mislabeling"]
    assert len(sm_findings) >= 2
    assert any(f.contributor_id == "contrib_mallory" for f in sm_findings)
    assert not any(f.contributor_id in {"contrib_alice", "contrib_bob"} for f in sm_findings)
    assert report.metrics["directed_substitutions_count"] >= 1
    _assert_evidence_contract(report.findings)


def test_systematic_mislabeling_balanced_negative(tmp_path: Path) -> None:
    (tmp_path / "images").mkdir()
    (tmp_path / "labels").mkdir()
    meta = {}
    for idx in range(18):
        cid = "contrib_a" if idx < 9 else "contrib_b"
        fname = f"bal_{idx:03d}.png"
        _draw_synthetic_scene(2000 + idx).save(tmp_path / "images" / fname)
        (tmp_path / "labels" / f"bal_{idx:03d}.txt").write_text(f"{idx % 3} 0.5 0.5 0.25 0.25\n", encoding="utf-8")
        meta[fname] = {"contributor_id": cid, "batch_id": "batch_bal"}
    safe_write_json(tmp_path / "contributor_metadata.json", meta)

    report = verify_dataset_integrity(dataset_dir=tmp_path, format_hint="yolo")
    assert not any(f.category == "systematic_mislabeling" for f in report.findings)


def test_backdoor_patch_screening_positive_with_disclaimer(sample_workspace: dict[str, str]) -> None:
    bd_dir = Path(sample_workspace["attack_backdoor_patch"])
    report = verify_dataset_integrity(
        dataset_dir=bd_dir,
        format_hint="yolo",
    )
    assert report.status == ModuleStatus.FAIL
    bd_findings = [f for f in report.findings if f.category == "backdoor_trigger_screening"]
    assert len(bd_findings) >= 1
    f0 = bd_findings[0]
    assert f0.contributor_id == "contrib_mallory"
    assert f0.evidence["target_class"] == 2
    assert f0.evidence["group_size"] == 5
    assert "not proof of a backdoor" in f0.evidence["disclaimer"].lower()
    _assert_evidence_contract(report.findings)


def test_backdoor_patch_screening_benign_negative(sample_workspace: dict[str, str]) -> None:
    report = verify_dataset_integrity(
        dataset_dir=sample_workspace["yolo_clean"],
        format_hint="yolo",
    )
    assert not any(f.category == "backdoor_trigger_screening" for f in report.findings)


def test_near_duplicate_flooding_positive_and_negative(sample_workspace: dict[str, str]) -> None:
    fl_dir = Path(sample_workspace["attack_duplicate_flooding"])
    report = verify_dataset_integrity(dataset_dir=fl_dir, format_hint="yolo")
    assert report.status == ModuleStatus.FAIL
    flood_findings = [f for f in report.findings if f.category == "near_duplicate_flooding"]
    assert len(flood_findings) >= 1
    assert flood_findings[0].contributor_id == "contrib_mallory"
    stats = report.metrics["contributor_flooding_stats"]
    assert stats["contrib_mallory"]["redundant_images"] == 5
    assert stats["contrib_alice"]["redundant_images"] == 0
    _assert_evidence_contract(report.findings)

    # Negative: clean dataset has zero flooding findings
    clean_rep = verify_dataset_integrity(dataset_dir=sample_workspace["yolo_clean"], format_hint="yolo")
    assert not any(f.category == "near_duplicate_flooding" for f in clean_rep.findings)


def test_ood_assessment_reference_positive_and_negative(sample_workspace: dict[str, str]) -> None:
    ref_dir = sample_workspace["ood_reference"]
    targ_dir = sample_workspace["ood_target_with_anomalies"]

    report = verify_dataset_integrity(
        dataset_dir=targ_dir,
        format_hint="image_dir",
        reference_dataset_dir=ref_dir,
    )
    assert report.status == ModuleStatus.FAIL
    ood_findings = [f for f in report.findings if f.category == "ood_assessment"]
    assert len(ood_findings) == 1
    assert ood_findings[0].contributor_id == "contrib_mallory"
    flagged_files = {a["file"] for a in ood_findings[0].evidence["anomalies"]}
    assert flagged_files == {"ood_overexposed_red.png", "ood_dark_blurred.png", "ood_extreme_aspect_blur.png"}
    assert all(a["anomalous_features"] for a in ood_findings[0].evidence["anomalies"])
    _assert_evidence_contract(report.findings)

    # Negative: reference vs itself has 0 OOD findings
    clean_ood = verify_dataset_integrity(
        dataset_dir=ref_dir,
        format_hint="image_dir",
        reference_dataset_dir=ref_dir,
    )
    assert clean_ood.status == ModuleStatus.PASS
    assert not any(f.category == "ood_assessment" for f in clean_ood.findings)


def test_contributor_risk_deduplication_avoids_double_counting() -> None:
    """Two correlated findings on the same correlation_group must score less than naive sum."""
    f1 = Finding(
        finding_id="F1",
        category="duplication",
        title="Exact duplicates",
        description="desc",
        severity=Severity.HIGH,
        evidence={"correlation_group": "grp_same", "affected_assets": ["a.png", "b.png"]},
        affected_artifact="a.png",
        contributor_id="contrib_x",
        batch_id="batch_1",
        recommended_disposition="DEDUPLICATE",
    )
    f2 = Finding(
        finding_id="F2",
        category="near_duplicate_flooding",
        title="Flood cluster",
        description="desc",
        severity=Severity.HIGH,
        evidence={"correlation_group": "grp_same", "affected_assets": ["a.png", "b.png"]},
        affected_artifact="a.png",
        contributor_id="contrib_x",
        batch_id="batch_1",
        recommended_disposition="DEDUPLICATE_AND_THROTTLE",
    )
    dummy_records = [
        {"rel_path": "a.png", "contributor_id": "contrib_x", "batch_id": "batch_1"},
        {"rel_path": "b.png", "contributor_id": "contrib_x", "batch_id": "batch_1"},
    ]
    contrib_sum, batch_sum = _aggregate_contributor_and_batch_risk([f1, f2], dummy_records, "contrib_x", "batch_1")
    # Naive sum of 2 HIGH findings would be 35 + 35 = 70; deduplicated = 35 + 0.25 * 35 = 43.75
    assert contrib_sum["contrib_x"]["risk_score"] == 43.75
    assert contrib_sum["contrib_x"]["deduplicated_finding_groups"] == 1
    assert contrib_sum["contrib_x"]["flagged_unique_assets_count"] == 2
    assert batch_sum["batch_1"]["risk_score"] == 43.75


def test_coco_dataset_supports_label_flip_and_contributor_risk(tmp_path: Path) -> None:
    (tmp_path / "images").mkdir()
    img0 = _draw_synthetic_scene(3100)
    img0.save(tmp_path / "images" / "c0.png")
    # Exact duplicate file with conflicting category_id in COCO JSON
    (tmp_path / "images" / "c0_dup.png").write_bytes((tmp_path / "images" / "c0.png").read_bytes())

    coco_payload = {
        "images": [
            {"id": 1, "file_name": "c0.png", "width": 256, "height": 256, "contributor_id": "alice", "batch_id": "b1"},
            {"id": 2, "file_name": "c0_dup.png", "width": 256, "height": 256, "contributor_id": "mallory", "batch_id": "b2"},
        ],
        "annotations": [
            {"id": 1, "image_id": 1, "category_id": 1, "bbox": [20, 20, 80, 80], "area": 6400, "iscrowd": 0},
            {"id": 2, "image_id": 2, "category_id": 2, "bbox": [20, 20, 80, 80], "area": 6400, "iscrowd": 0},
        ],
        "categories": [{"id": 1, "name": "car"}, {"id": 2, "name": "truck"}],
    }
    safe_write_json(tmp_path / "annotations.json", coco_payload)

    report = verify_dataset_integrity(dataset_dir=tmp_path, format_hint="coco")
    assert report.status == ModuleStatus.FAIL
    assert any(f.category == "label_flipping" for f in report.findings)
    assert "mallory" in report.metrics["contributor_risk_summary"]
    assert "alice" in report.metrics["contributor_risk_summary"]
