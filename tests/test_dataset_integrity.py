"""Tests for dataset_integrity verification across YOLO, COCO, and tampered inputs."""

from __future__ import annotations

from pathlib import Path

from modules.dataset_integrity import verify_dataset_integrity
from modules.schemas import ModuleStatus


def test_clean_yolo_dataset_passes(sample_workspace: dict[str, str]) -> None:
    yolo_dir = Path(sample_workspace["yolo_clean"])
    report = verify_dataset_integrity(
        dataset_dir=yolo_dir,
        contributor_id="contrib-clean",
        format_hint="yolo",
        manifest_path=yolo_dir / "manifest.json",
        num_classes=3,
    )
    assert report.status == ModuleStatus.PASS
    assert report.metrics["valid_images_count"] == 6
    assert report.metrics["corrupt_images_count"] == 0
    assert report.findings == []


def test_tampered_yolo_dataset_flags_corruption_duplicates_and_boxes(sample_workspace: dict[str, str]) -> None:
    report = verify_dataset_integrity(
        dataset_dir=sample_workspace["yolo_tampered"],
        contributor_id="contrib-bad",
        format_hint="yolo",
    )
    assert report.status == ModuleStatus.FAIL
    categories = {f.category for f in report.findings}
    assert "file_corruption" in categories
    assert "duplication" in categories
    assert "annotation_geometry" in categories
    assert "annotation_alignment" in categories


def test_clean_coco_dataset_passes(sample_workspace: dict[str, str]) -> None:
    coco_dir = Path(sample_workspace["coco_clean"])
    report = verify_dataset_integrity(
        dataset_dir=coco_dir,
        contributor_id="contrib-coco",
        format_hint="coco",
        coco_json_path=coco_dir / "annotations.json",
    )
    assert report.status == ModuleStatus.PASS
    assert report.metrics["coco_valid_schema"] is True
    assert report.metrics["coco_annotations_count"] == 4
