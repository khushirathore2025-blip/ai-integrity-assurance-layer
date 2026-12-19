"""Cross-module Risk Assessment Engine and compliance report exporter."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional

from modules.schemas import (
    ModuleStatus,
    RiskAssessmentResult,
    RiskLevel,
    Severity,
    VerificationReport,
    new_uuid,
    utc_now_iso,
)
from utils.config import load_settings
from utils.file_utils import resolve_safe_path, safe_write_json

MODULE_WEIGHTS: Dict[str, float] = {
    "dataset_integrity": 0.30,
    "model_integrity": 0.35,
    "inference_provenance": 0.20,
    "drift_detection": 0.15,
}


def _score_report(report: VerificationReport) -> float:
    """Compute a bounded [0, 100] risk score for a single VerificationReport."""
    if report.status == ModuleStatus.ERROR:
        return 75.0
    score = 0.0
    for finding in report.findings:
        score += float(finding.severity.weight)
    return min(100.0, round(score, 2))


def _classify_risk(score: float) -> RiskLevel:
    if score >= 75.0:
        return RiskLevel.CRITICAL
    if score >= 45.0:
        return RiskLevel.HIGH
    if score >= 20.0:
        return RiskLevel.MEDIUM
    return RiskLevel.LOW


def assess_pipeline_risk(reports: List[VerificationReport]) -> RiskAssessmentResult:
    """Aggregate verification reports across pipeline stages into a unified risk posture."""
    assessment_id = new_uuid("RSK")
    generated_at = utc_now_iso()

    if not reports:
        return RiskAssessmentResult(
            assessment_id=assessment_id,
            generated_at_utc=generated_at,
            overall_score=0.0,
            risk_level=RiskLevel.LOW,
            module_scores={},
            module_statuses={},
            contributor_summary={},
            total_findings=0,
            severity_breakdown={s.value: 0 for s in Severity},
            prioritized_actions=[],
            executive_summary="No verification reports have been run yet. Execute dataset, model, inference, or drift checks to generate a risk posture.",
            source_report_ids=[],
        )

    # Keep latest report per module for weighted scoring, while aggregating all findings/contributors
    latest_by_module: Dict[str, VerificationReport] = {}
    for rep in reports:
        latest_by_module[rep.module_name] = rep

    module_scores: Dict[str, float] = {}
    module_statuses: Dict[str, str] = {}
    weighted_sum = 0.0
    total_weight = 0.0

    for mod_name, rep in latest_by_module.items():
        mod_score = _score_report(rep)
        module_scores[mod_name] = mod_score
        module_statuses[mod_name] = rep.status.value
        weight = MODULE_WEIGHTS.get(mod_name, 0.25)
        weighted_sum += mod_score * weight
        total_weight += weight

    base_weighted = (weighted_sum / total_weight) if total_weight > 0 else 0.0
    # Ensure a critical finding in any pillar elevates overall risk appropriately
    max_mod_score = max(module_scores.values()) if module_scores else 0.0
    overall_score = round(min(100.0, max(base_weighted, max_mod_score * 0.75)), 2)
    risk_level = _classify_risk(overall_score)

    severity_breakdown = {s.value: 0 for s in Severity}
    contributor_buckets: Dict[str, Dict[str, Any]] = defaultdict(
        lambda: {"reports": 0, "findings": 0, "max_severity": "INFO", "statuses": []}
    )
    severity_rank = {
        Severity.INFO.value: 0,
        Severity.LOW.value: 1,
        Severity.MEDIUM.value: 2,
        Severity.HIGH.value: 3,
        Severity.CRITICAL.value: 4,
    }

    action_items: List[tuple[int, Dict[str, str]]] = []
    seen_actions: set[str] = set()
    total_findings = 0

    for rep in reports:
        rep_entry = contributor_buckets[rep.contributor_id]
        rep_entry["reports"] += 1
        rep_entry["statuses"].append(rep.status.value)
        for finding in rep.findings:
            total_findings += 1
            sev_val = finding.severity.value
            severity_breakdown[sev_val] += 1
            f_contrib = finding.contributor_id or rep.contributor_id
            c_entry = contributor_buckets[f_contrib]
            c_entry["findings"] += 1
            if severity_rank[sev_val] > severity_rank[c_entry["max_severity"]]:
                c_entry["max_severity"] = sev_val

            action_key = f"{rep.module_name}:{finding.title}"
            if finding.recommended_action and action_key not in seen_actions and finding.severity != Severity.INFO:
                seen_actions.add(action_key)
                action_items.append(
                    (
                        severity_rank[sev_val],
                        {
                            "severity": sev_val,
                            "module": rep.module_name,
                            "finding": finding.title,
                            "action": finding.recommended_action,
                            "contributor_id": f_contrib,
                        },
                    )
                )

    action_items.sort(key=lambda item: item[0], reverse=True)
    prioritized_actions = [item[1] for item in action_items[:15]]

    executive_summary = (
        f"Assessed {len(reports)} report(s) across {len(latest_by_module)} pillar(s). "
        f"Overall Risk Score: {overall_score}/100 ({risk_level.value}). "
        f"Detected {total_findings} finding(s) "
        f"({severity_breakdown['CRITICAL']} critical, {severity_breakdown['HIGH']} high)."
    )

    return RiskAssessmentResult(
        assessment_id=assessment_id,
        generated_at_utc=generated_at,
        overall_score=overall_score,
        risk_level=risk_level,
        module_scores=module_scores,
        module_statuses=module_statuses,
        contributor_summary=dict(contributor_buckets),
        total_findings=total_findings,
        severity_breakdown=severity_breakdown,
        prioritized_actions=prioritized_actions,
        executive_summary=executive_summary,
        source_report_ids=[r.report_id for r in reports],
    )


def export_risk_assessment(
    assessment: RiskAssessmentResult,
    reports: List[VerificationReport],
    output_dir: Optional[str | Path] = None,
) -> Dict[str, Path]:
    """Export RiskAssessmentResult and source reports as JSON and Markdown to reports/."""
    target_dir = resolve_safe_path(output_dir or load_settings().reports_dir, must_exist=False)
    target_dir.mkdir(parents=True, exist_ok=True)

    json_path = target_dir / f"{assessment.assessment_id}.json"
    md_path = target_dir / f"{assessment.assessment_id}.md"

    payload = {
        "assessment": assessment.to_dict(),
        "reports": [r.to_dict() for r in reports],
    }
    safe_write_json(json_path, payload)

    md_lines = [
        f"# AI Integrity Assurance Report ({assessment.assessment_id})",
        "",
        f"- **Generated (UTC):** {assessment.generated_at_utc}",
        f"- **Overall Risk Score:** {assessment.overall_score} / 100",
        f"- **Risk Level:** {assessment.risk_level.value}",
        "",
        "## Executive Summary",
        assessment.executive_summary,
        "",
        "## Module Posture",
        "| Module | Status | Risk Score |",
        "| --- | --- | --- |",
    ]
    for mod, score in assessment.module_scores.items():
        st = assessment.module_statuses.get(mod, "UNKNOWN")
        md_lines.append(f"| `{mod}` | {st} | {score} |")

    md_lines.extend(["", "## Prioritized Remediation Actions"])
    if assessment.prioritized_actions:
        for idx, act in enumerate(assessment.prioritized_actions, start=1):
            md_lines.append(
                f"{idx}. **[{act['severity']}] {act['module']}** — {act['finding']}: {act['action']}"
            )
    else:
        md_lines.append("No actionable security or integrity findings recorded.")

    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return {"json": json_path, "markdown": md_path}
