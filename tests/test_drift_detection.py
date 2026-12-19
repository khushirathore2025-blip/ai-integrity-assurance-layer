"""Tests for distribution shift and domain drift detection."""

from __future__ import annotations

from modules.drift_detection import detect_distribution_shift
from modules.schemas import ModuleStatus


def test_identical_baseline_has_no_drift(sample_workspace: dict[str, str]) -> None:
    base_dir = sample_workspace["drift_baseline"]
    report = detect_distribution_shift(baseline_dir=base_dir, target_dir=base_dir)
    assert report.status == ModuleStatus.PASS
    assert report.metrics["shifted_features_count"] == 0
    assert report.metrics["histogram_js_distance"] == 0.0


def test_shifted_batch_triggers_drift_findings(sample_workspace: dict[str, str]) -> None:
    report = detect_distribution_shift(
        baseline_dir=sample_workspace["drift_baseline"],
        target_dir=sample_workspace["drift_shifted"],
    )
    assert report.status in (ModuleStatus.WARN, ModuleStatus.FAIL)
    assert report.metrics["shifted_features_count"] >= 1
    assert "mean_luminance" in report.metrics["shifted_features"]
