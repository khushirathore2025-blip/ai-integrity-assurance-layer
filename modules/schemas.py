"""Shared data structures, enums, and exceptions for the AI Integrity Assurance Layer."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional
import uuid


def utc_now_iso() -> str:
    """Return the current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat()


def new_uuid(prefix: str = "") -> str:
    """Generate a compact unique identifier with an optional prefix."""
    token = uuid.uuid4().hex[:12]
    return f"{prefix}-{token}" if prefix else token


class IntegrityAssuranceError(Exception):
    """Base exception for all AI Integrity Assurance Layer errors."""


class ValidationError(IntegrityAssuranceError):
    """Raised when input files, schemas, or paths fail validation."""


class PathSecurityError(IntegrityAssuranceError):
    """Raised when a file path violates traversal or boundary rules."""


class CryptographicError(IntegrityAssuranceError):
    """Raised when hashing, signing, or signature verification fails."""


class AuditStorageError(IntegrityAssuranceError):
    """Raised when reading or writing the SQLite audit database fails."""


class Severity(str, Enum):
    """Standardized security and data-integrity severity levels."""

    INFO = "INFO"
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"

    @property
    def weight(self) -> int:
        """Numeric weight used by the risk aggregation engine."""
        weights = {
            Severity.INFO: 0,
            Severity.LOW: 5,
            Severity.MEDIUM: 15,
            Severity.HIGH: 35,
            Severity.CRITICAL: 60,
        }
        return weights[self]


class ModuleStatus(str, Enum):
    """Execution outcome status for a verification module."""

    PASS = "PASS"
    WARN = "WARN"
    FAIL = "FAIL"
    PARTIAL = "PARTIAL"
    ERROR = "ERROR"


class RiskLevel(str, Enum):
    """Overall pipeline risk posture classification."""

    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"


@dataclass
class Finding:
    """Structured finding emitted by any integrity verification module."""

    finding_id: str
    category: str
    title: str
    description: str
    severity: Severity
    evidence: Dict[str, Any] = field(default_factory=dict)
    confidence: Optional[float] = None
    recommended_action: str = ""
    affected_artifact: Optional[str] = None
    contributor_id: Optional[str] = None
    batch_id: Optional[str] = None
    recommended_disposition: str = ""

    def __post_init__(self) -> None:
        if isinstance(self.severity, str):
            self.severity = Severity(self.severity)
        if self.confidence is not None:
            if not (0.0 <= float(self.confidence) <= 1.0):
                raise ValueError("Finding confidence must be within [0.0, 1.0].")
            self.confidence = round(float(self.confidence), 4)

    def to_dict(self) -> Dict[str, Any]:
        """Serialize finding into a JSON-compatible dictionary."""
        data = asdict(self)
        data["severity"] = self.severity.value
        return data


@dataclass
class VerificationReport:
    """Unified verification report produced by integrity, drift, and provenance modules."""

    report_id: str
    module_name: str
    target: str
    status: ModuleStatus
    summary: str
    contributor_id: str = "unassigned"
    started_at_utc: str = field(default_factory=utc_now_iso)
    completed_at_utc: str = field(default_factory=utc_now_iso)
    artifact_sha256: Optional[str] = None
    metrics: Dict[str, Any] = field(default_factory=dict)
    findings: List[Finding] = field(default_factory=list)
    runtime_notes: List[str] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if isinstance(self.status, str):
            self.status = ModuleStatus(self.status)

    def severity_counts(self) -> Dict[str, int]:
        """Count findings grouped by severity level."""
        counts = {sev.value: 0 for sev in Severity}
        for finding in self.findings:
            counts[finding.severity.value] += 1
        return counts

    def max_severity(self) -> Severity:
        """Return the highest severity among all findings, or INFO if empty."""
        if not self.findings:
            return Severity.INFO
        order = [
            Severity.INFO,
            Severity.LOW,
            Severity.MEDIUM,
            Severity.HIGH,
            Severity.CRITICAL,
        ]
        return max(self.findings, key=lambda f: order.index(f.severity)).severity

    def to_dict(self) -> Dict[str, Any]:
        """Serialize report and nested findings into a JSON-compatible dictionary."""
        return {
            "report_id": self.report_id,
            "module_name": self.module_name,
            "target": self.target,
            "contributor_id": self.contributor_id,
            "status": self.status.value,
            "started_at_utc": self.started_at_utc,
            "completed_at_utc": self.completed_at_utc,
            "artifact_sha256": self.artifact_sha256,
            "summary": self.summary,
            "severity_counts": self.severity_counts(),
            "metrics": self.metrics,
            "findings": [f.to_dict() for f in self.findings],
            "runtime_notes": self.runtime_notes,
            "errors": self.errors,
        }


@dataclass
class RuntimeCapabilities:
    """Availability status of optional ML/CV model runtimes in the offline environment."""

    python_version: str
    torch_available: bool
    onnx_available: bool
    onnxruntime_available: bool
    torch_version: Optional[str] = None
    onnx_version: Optional[str] = None
    onnxruntime_version: Optional[str] = None
    cv2_available: bool = True
    pil_available: bool = True
    imagehash_available: bool = True
    scipy_available: bool = True
    cryptography_available: bool = True

    def to_dict(self) -> Dict[str, Any]:
        """Return dictionary representation of runtime capabilities."""
        return asdict(self)


@dataclass
class RiskAssessmentResult:
    """Cross-module pipeline risk score, posture classification, and remediation plan."""

    assessment_id: str
    generated_at_utc: str
    overall_score: float
    risk_level: RiskLevel
    module_scores: Dict[str, float]
    module_statuses: Dict[str, str]
    contributor_summary: Dict[str, Dict[str, Any]]
    total_findings: int
    severity_breakdown: Dict[str, int]
    prioritized_actions: List[Dict[str, str]]
    executive_summary: str
    source_report_ids: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        """Serialize risk assessment result to dictionary."""
        data = asdict(self)
        data["risk_level"] = self.risk_level.value
        return data
