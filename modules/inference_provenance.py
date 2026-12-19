"""Inference output verification, cryptographic provenance, and multi-hop lineage DAG assurance.

Phase 1 capabilities (preserved):
- Single/batch inference provenance envelope creation, signing (Ed25519 / HMAC-SHA256), and verification
- Input/model SHA-256 binding, nonce replay protection, timestamp freshness, and CV prediction sanity

Phase 2C capabilities:
- Structured multi-hop ProvenanceEvent creation with deterministic SHA-256 event fingerprints
- Parent-child cryptographic linkage across linear, branching, and merging workflows
- DAG validation: topological sorting, cycle detection, missing/invalid parent & disconnected node detection
- Workflow lineage reconstruction (input-to-output, model execution history, dependency chains, final origin)
- Model dependency verification against Phase 2B reference model fingerprints
- AuditLogger and RiskEngine integration
"""

from __future__ import annotations

from collections import defaultdict, deque
from datetime import datetime, timezone
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple
import uuid

from modules.schemas import (
    Finding,
    ModuleStatus,
    Severity,
    ValidationError,
    VerificationReport,
    new_uuid,
    utc_now_iso,
)
from utils.file_utils import redact_secrets, resolve_safe_path, safe_read_json, safe_write_json
from utils.hash_utils import (
    constant_time_compare,
    ed25519_sign_payload,
    ed25519_verify_payload,
    hmac_sign_payload,
    hmac_verify_payload,
    sha256_file,
    sha256_json,
)

REQUIRED_PROVENANCE_FIELDS = (
    "inference_id",
    "model_sha256",
    "input_sha256",
    "contributor_id",
    "timestamp_utc",
    "predictions",
)

REQUIRED_EVENT_FIELDS = (
    "event_id",
    "workflow_id",
    "event_type",
    "timestamp",
    "parent_event_ids",
    "input_fingerprint",
    "output_fingerprint",
    "operation_metadata",
    "integrity_status",
)

VALID_EVENT_TYPES = {
    "INPUT_INGESTION",
    "PREPROCESSING",
    "MODEL_INFERENCE",
    "INTERMEDIATE_OUTPUT",
    "POSTPROCESSING",
    "MERGE_FUSION",
    "FINAL_PREDICTION",
}


def _canonical_signable_body(record: Dict[str, Any]) -> Dict[str, Any]:
    """Return a copy of inference record excluding signature metadata for signing/verification."""
    return {
        k: v
        for k, v in record.items()
        if k not in {"signature", "signature_algorithm"}
    }


def create_signed_inference_record(
    model_sha256: str,
    input_sha256: str,
    predictions: List[Dict[str, Any]],
    contributor_id: str,
    pipeline_stage: str = "inference_worker",
    inference_id: Optional[str] = None,
    timestamp_utc: Optional[str] = None,
    nonce: Optional[str] = None,
    hmac_secret: Optional[str] = None,
    ed25519_private_pem: Optional[bytes] = None,
    image_dimensions: Optional[Sequence[int]] = None,
) -> Dict[str, Any]:
    """Create and optionally sign an offline inference provenance envelope."""
    record: Dict[str, Any] = {
        "inference_id": inference_id or new_uuid("INF"),
        "model_sha256": model_sha256.strip().lower(),
        "input_sha256": input_sha256.strip().lower(),
        "contributor_id": contributor_id,
        "pipeline_stage": pipeline_stage,
        "timestamp_utc": timestamp_utc or utc_now_iso(),
        "nonce": nonce or uuid.uuid4().hex,
        "predictions": predictions,
    }
    if image_dimensions is not None:
        record["image_dimensions"] = [int(image_dimensions[0]), int(image_dimensions[1])]

    body = _canonical_signable_body(record)
    if ed25519_private_pem:
        record["signature_algorithm"] = "Ed25519"
        record["signature"] = ed25519_sign_payload(body, ed25519_private_pem)
    elif hmac_secret:
        record["signature_algorithm"] = "HMAC-SHA256"
        record["signature"] = hmac_sign_payload(body, hmac_secret)
    else:
        record["signature_algorithm"] = "NONE"
        record["signature"] = None

    return record


def _validate_predictions(
    predictions: Any,
    image_dimensions: Optional[Sequence[int]],
) -> List[Dict[str, Any]]:
    """Validate structure, confidence bounds, and bbox geometry of CV predictions."""
    issues: List[Dict[str, Any]] = []
    if not isinstance(predictions, list):
        return [{"index": -1, "reason": "predictions field must be a list"}]

    img_w = int(image_dimensions[0]) if image_dimensions and len(image_dimensions) >= 2 else None
    img_h = int(image_dimensions[1]) if image_dimensions and len(image_dimensions) >= 2 else None

    for idx, pred in enumerate(predictions):
        if not isinstance(pred, dict):
            issues.append({"index": idx, "reason": "Prediction entry must be a JSON object"})
            continue

        if "label" not in pred and "class_id" not in pred:
            issues.append({"index": idx, "reason": "Missing 'label' or 'class_id'"})

        if "confidence" in pred:
            try:
                conf = float(pred["confidence"])
                if math.isnan(conf) or math.isinf(conf) or not (0.0 <= conf <= 1.0):
                    issues.append({"index": idx, "reason": f"Confidence out of [0,1]: {pred['confidence']}"})
            except (TypeError, ValueError):
                issues.append({"index": idx, "reason": f"Non-numeric confidence: {pred['confidence']}"})

        if "bbox" in pred and pred["bbox"] is not None:
            bbox = pred["bbox"]
            if not isinstance(bbox, list) or len(bbox) != 4:
                issues.append({"index": idx, "reason": "bbox must be a 4-element list [x1, y1, x2, y2]"})
                continue
            try:
                x1, y1, x2, y2 = [float(v) for v in bbox]
            except (TypeError, ValueError):
                issues.append({"index": idx, "reason": "Non-numeric bbox coordinates"})
                continue
            if any(math.isnan(v) or math.isinf(v) for v in (x1, y1, x2, y2)):
                issues.append({"index": idx, "reason": "NaN or Inf bbox coordinate"})
                continue
            if x1 < 0 or y1 < 0 or x2 <= x1 or y2 <= y1:
                issues.append({"index": idx, "reason": f"Invalid bbox geometry [x1,y1,x2,y2]={bbox}"})
                continue
            if img_w is not None and img_h is not None:
                if x2 > img_w + 1.0 or y2 > img_h + 1.0:
                    issues.append(
                        {
                            "index": idx,
                            "reason": f"Prediction bbox {bbox} exceeds image bounds {img_w}x{img_h}",
                        }
                    )
    return issues


def verify_inference_provenance(
    record_or_path: Dict[str, Any] | List[Dict[str, Any]] | str | Path,
    contributor_id: str = "verifier",
    expected_model_sha256: Optional[str] = None,
    input_file_path: Optional[str | Path] = None,
    hmac_secret: Optional[str] = None,
    public_key_pem_path: Optional[str | Path] = None,
    max_age_seconds: int = 86400,
) -> VerificationReport:
    """Verify inference output provenance, input/model hash bindings, signature, and geometry."""
    started_at = utc_now_iso()
    report_id = new_uuid("IFR")
    findings: List[Finding] = []
    errors: List[str] = []
    runtime_notes: List[str] = [
        "Verified envelope schema, SHA-256 input/model bindings, cryptographic signature (when key provided), timestamp freshness, and CV prediction sanity."
    ]

    try:
        if isinstance(record_or_path, (str, Path)):
            target_label = str(record_or_path)
            loaded = safe_read_json(record_or_path)
        else:
            target_label = "in_memory_inference_payload"
            loaded = record_or_path

        records: List[Dict[str, Any]]
        if isinstance(loaded, dict):
            records = [loaded]
        elif isinstance(loaded, list):
            records = loaded
        else:
            raise ValidationError("Inference payload must be a JSON object or list of objects.")
    except Exception as exc:
        return VerificationReport(
            report_id=report_id,
            module_name="inference_provenance",
            target=str(record_or_path),
            contributor_id=contributor_id,
            status=ModuleStatus.ERROR,
            summary=f"Failed to load inference provenance payload: {exc}",
            started_at_utc=started_at,
            errors=[str(exc)],
            runtime_notes=runtime_notes,
        )

    pub_pem: Optional[bytes] = None
    if public_key_pem_path:
        try:
            pub_pem = resolve_safe_path(public_key_pem_path, must_exist=True).read_bytes()
        except Exception as exc:
            errors.append(f"Public key load error: {exc}")

    actual_input_sha: Optional[str] = None
    if input_file_path:
        try:
            actual_input_sha = sha256_file(input_file_path)
        except Exception as exc:
            errors.append(f"Input file hash error: {exc}")

    seen_nonces: set[str] = set()
    verified_signatures = 0
    unsigned_count = 0
    now = datetime.now(timezone.utc)

    for idx, rec in enumerate(records):
        if not isinstance(rec, dict):
            findings.append(
                Finding(
                    finding_id=new_uuid("IF"),
                    category="provenance_schema",
                    title="Malformed inference record",
                    description=f"Record at index {idx} is not a JSON object.",
                    severity=Severity.HIGH,
                    evidence={"record_index": idx},
                    confidence=1.0,
                    recommended_action="Ensure all inference logs conform to the provenance envelope schema.",
                    affected_artifact=target_label,
                )
            )
            continue

        inf_id = str(rec.get("inference_id", f"record[{idx}]"))
        missing_fields = [f for f in REQUIRED_PROVENANCE_FIELDS if f not in rec or rec[f] is None]
        if missing_fields:
            findings.append(
                Finding(
                    finding_id=new_uuid("IF"),
                    category="provenance_schema",
                    title="Missing required provenance fields",
                    description=f"Inference '{inf_id}' is missing required field(s): {', '.join(missing_fields)}.",
                    severity=Severity.HIGH,
                    evidence={"inference_id": inf_id, "missing_fields": missing_fields},
                    confidence=1.0,
                    recommended_action="Enforce provenance middleware on every model-serving worker.",
                    affected_artifact=inf_id,
                )
            )

        if expected_model_sha256 and rec.get("model_sha256"):
            if not constant_time_compare(str(rec["model_sha256"]), expected_model_sha256):
                findings.append(
                    Finding(
                        finding_id=new_uuid("IF"),
                        category="model_binding",
                        title="Inference model SHA-256 mismatch",
                        description=f"Inference '{inf_id}' claims model digest {rec.get('model_sha256')}, expected {expected_model_sha256}.",
                        severity=Severity.CRITICAL,
                        evidence={
                            "inference_id": inf_id,
                            "claimed_model_sha256": rec.get("model_sha256"),
                            "expected_model_sha256": expected_model_sha256,
                        },
                        confidence=1.0,
                        recommended_action="Reject inference output; verify which model version was actually deployed.",
                        affected_artifact=inf_id,
                    )
                )

        if actual_input_sha and rec.get("input_sha256"):
            if not constant_time_compare(str(rec["input_sha256"]), actual_input_sha):
                findings.append(
                    Finding(
                        finding_id=new_uuid("IF"),
                        category="input_binding",
                        title="Inference input SHA-256 mismatch",
                        description=f"Inference '{inf_id}' input_sha256 does not match the supplied input file digest.",
                        severity=Severity.CRITICAL,
                        evidence={
                            "inference_id": inf_id,
                            "claimed_input_sha256": rec.get("input_sha256"),
                            "actual_input_sha256": actual_input_sha,
                        },
                        confidence=1.0,
                        recommended_action="Quarantine output; input frame may have been swapped or modified post-inference.",
                        affected_artifact=inf_id,
                    )
                )

        nonce = rec.get("nonce")
        if nonce:
            nonce_str = str(nonce)
            if nonce_str in seen_nonces:
                findings.append(
                    Finding(
                        finding_id=new_uuid("IF"),
                        category="replay_protection",
                        title="Duplicate provenance nonce detected",
                        description=f"Nonce '{nonce_str}' appeared multiple times in batch (potential replay).",
                        severity=Severity.HIGH,
                        evidence={"inference_id": inf_id, "nonce": nonce_str},
                        confidence=1.0,
                        recommended_action="Reject duplicate nonces and enforce server-side nonce tracking.",
                        affected_artifact=inf_id,
                    )
                )
            seen_nonces.add(nonce_str)

        ts_raw = rec.get("timestamp_utc")
        if ts_raw:
            try:
                parsed_ts = datetime.fromisoformat(str(ts_raw).replace("Z", "+00:00"))
                if parsed_ts.tzinfo is None:
                    parsed_ts = parsed_ts.replace(tzinfo=timezone.utc)
                age_sec = (now - parsed_ts).total_seconds()
                if age_sec < -300:
                    findings.append(
                        Finding(
                            finding_id=new_uuid("IF"),
                            category="timestamp_integrity",
                            title="Future-dated inference timestamp",
                            description=f"Inference '{inf_id}' timestamp is {-age_sec:.1f}s in the future.",
                            severity=Severity.MEDIUM,
                            evidence={"inference_id": inf_id, "timestamp_utc": ts_raw},
                            confidence=1.0,
                            recommended_action="Check contributor clock synchronization (NTP) or reject forged timestamps.",
                            affected_artifact=inf_id,
                        )
                    )
                elif max_age_seconds > 0 and age_sec > max_age_seconds:
                    findings.append(
                        Finding(
                            finding_id=new_uuid("IF"),
                            category="timestamp_integrity",
                            title="Stale inference provenance record",
                            description=f"Inference '{inf_id}' age ({age_sec:.0f}s) exceeds max allowed ({max_age_seconds}s).",
                            severity=Severity.LOW,
                            evidence={"inference_id": inf_id, "age_seconds": round(age_sec, 1)},
                            confidence=1.0,
                            recommended_action="Confirm whether stale archive verification is intentional.",
                            affected_artifact=inf_id,
                        )
                    )
            except ValueError:
                findings.append(
                    Finding(
                        finding_id=new_uuid("IF"),
                        category="provenance_schema",
                        title="Invalid ISO-8601 timestamp",
                        description=f"Inference '{inf_id}' has unparseable timestamp '{ts_raw}'.",
                        severity=Severity.MEDIUM,
                        evidence={"inference_id": inf_id, "timestamp_utc": ts_raw},
                        confidence=1.0,
                        recommended_action="Emit timestamps in UTC ISO-8601 format.",
                        affected_artifact=inf_id,
                    )
                )

        sig = rec.get("signature")
        alg = str(rec.get("signature_algorithm", "")).upper()
        body = _canonical_signable_body(rec)

        if not sig or alg == "NONE":
            unsigned_count += 1
            findings.append(
                Finding(
                    finding_id=new_uuid("IF"),
                    category="cryptographic_signature",
                    title="Unsigned inference output",
                    description=f"Inference '{inf_id}' carries no cryptographic signature.",
                    severity=Severity.MEDIUM,
                    evidence={"inference_id": inf_id, "signature_algorithm": alg or "MISSING"},
                    confidence=1.0,
                    recommended_action="Sign inference envelopes with Ed25519 or HMAC-SHA256 at the contributor node.",
                    affected_artifact=inf_id,
                )
            )
        else:
            if alg == "ED25519":
                if pub_pem is None:
                    runtime_notes.append(f"Inference '{inf_id}' is Ed25519-signed; no public key supplied to verify.")
                elif ed25519_verify_payload(body, str(sig), pub_pem):
                    verified_signatures += 1
                else:
                    findings.append(
                        Finding(
                            finding_id=new_uuid("IF"),
                            category="cryptographic_signature",
                            title="Inference Ed25519 signature verification failed",
                            description=f"Payload of inference '{inf_id}' was altered or signed with an untrusted key.",
                            severity=Severity.CRITICAL,
                            evidence={"inference_id": inf_id, "signature_algorithm": alg},
                            confidence=1.0,
                            recommended_action="Reject tampered inference output and audit contributor signing credentials.",
                            affected_artifact=inf_id,
                        )
                    )
            elif alg == "HMAC-SHA256":
                if not hmac_secret:
                    runtime_notes.append(f"Inference '{inf_id}' is HMAC-SHA256-signed; no shared secret supplied to verify.")
                elif hmac_verify_payload(body, str(sig), hmac_secret):
                    verified_signatures += 1
                else:
                    findings.append(
                        Finding(
                            finding_id=new_uuid("IF"),
                            category="cryptographic_signature",
                            title="Inference HMAC-SHA256 signature verification failed",
                            description=f"Payload of inference '{inf_id}' failed HMAC-SHA256 authentication.",
                            severity=Severity.CRITICAL,
                            evidence={"inference_id": inf_id, "signature_algorithm": alg},
                            confidence=1.0,
                            recommended_action="Reject tampered output and rotate compromised HMAC credentials.",
                            affected_artifact=inf_id,
                        )
                    )
            else:
                findings.append(
                    Finding(
                        finding_id=new_uuid("IF"),
                        category="cryptographic_signature",
                        title="Unsupported signature algorithm",
                        description=f"Inference '{inf_id}' specifies unsupported algorithm '{alg}'.",
                        severity=Severity.HIGH,
                        evidence={"inference_id": inf_id, "signature_algorithm": alg},
                        confidence=1.0,
                        recommended_action="Use Ed25519 or HMAC-SHA256.",
                        affected_artifact=inf_id,
                    )
                )

        pred_issues = _validate_predictions(rec.get("predictions"), rec.get("image_dimensions"))
        if pred_issues:
            findings.append(
                Finding(
                    finding_id=new_uuid("IF"),
                    category="prediction_sanity",
                    title="Invalid CV prediction structure or geometry",
                    description=f"Inference '{inf_id}' has {len(pred_issues)} prediction validation error(s).",
                    severity=Severity.HIGH,
                    evidence={"inference_id": inf_id, "issues": pred_issues[:20]},
                    confidence=1.0,
                    recommended_action="Sanitize model post-processing outputs before downstream consumption.",
                    affected_artifact=inf_id,
                )
            )

    payload_sha256 = sha256_json(records)
    severities = {f.severity for f in findings}
    if Severity.CRITICAL in severities or Severity.HIGH in severities:
        status = ModuleStatus.FAIL
    elif Severity.MEDIUM in severities or Severity.LOW in severities or errors:
        status = ModuleStatus.WARN
    else:
        status = ModuleStatus.PASS

    metrics = {
        "records_checked": len(records),
        "verified_signatures": verified_signatures,
        "unsigned_records": unsigned_count,
        "payload_sha256": payload_sha256,
    }
    summary = (
        f"Checked {len(records)} inference provenance record(s): "
        f"{verified_signatures} signature(s) verified, {unsigned_count} unsigned, {len(findings)} finding(s)."
    )

    return VerificationReport(
        report_id=report_id,
        module_name="inference_provenance",
        target=target_label,
        contributor_id=contributor_id,
        status=status,
        summary=summary,
        started_at_utc=started_at,
        completed_at_utc=utc_now_iso(),
        artifact_sha256=payload_sha256,
        metrics=metrics,
        findings=findings,
        runtime_notes=runtime_notes,
        errors=errors,
    )


# ==============================================================================
# Phase 2C: Multi-Hop Inference Provenance Events & Lineage DAG
# ==============================================================================


def compute_event_fingerprint(event: Dict[str, Any]) -> str:
    """Compute deterministic SHA-256 fingerprint over canonical provenance event fields."""
    canonical = {
        "event_id": event.get("event_id"),
        "workflow_id": event.get("workflow_id"),
        "event_type": event.get("event_type"),
        "timestamp": event.get("timestamp"),
        "parent_event_ids": list(event.get("parent_event_ids") or []),
        "parent_event_fingerprints": dict(event.get("parent_event_fingerprints") or {}),
        "model_id": event.get("model_id"),
        "model_version": event.get("model_version"),
        "model_fingerprint": event.get("model_fingerprint"),
        "input_fingerprint": event.get("input_fingerprint"),
        "output_fingerprint": event.get("output_fingerprint"),
        "operation_metadata": redact_secrets(event.get("operation_metadata") or {}),
    }
    return sha256_json(canonical)


def create_provenance_event(
    workflow_id: str,
    event_type: str,
    parent_events: Optional[Sequence[Dict[str, Any]]] = None,
    parent_event_ids: Optional[Sequence[str]] = None,
    event_id: Optional[str] = None,
    timestamp: Optional[str] = None,
    model_id: Optional[str] = None,
    model_version: Optional[str] = None,
    model_fingerprint: Optional[str] = None,
    input_fingerprint: Optional[str] = None,
    output_fingerprint: Optional[str] = None,
    input_data: Any = None,
    output_data: Any = None,
    operation_metadata: Optional[Dict[str, Any]] = None,
    hmac_secret: Optional[str] = None,
    ed25519_private_pem: Optional[bytes] = None,
    audit_logger: Optional[Any] = None,
) -> Dict[str, Any]:
    """Create a cryptographically fingerprinted multi-hop provenance event.

    Raw input_data / output_data are hashed into SHA-256 fingerprints and never stored raw.
    """
    eid = event_id or new_uuid("EVT")
    ts = timestamp or utc_now_iso()
    parents_list = list(parent_events or [])
    resolved_parent_ids = list(parent_event_ids) if parent_event_ids is not None else [p["event_id"] for p in parents_list]
    parent_fps: Dict[str, str] = {
        p["event_id"]: p["event_fingerprint"]
        for p in parents_list
        if isinstance(p, dict) and p.get("event_id") and p.get("event_fingerprint")
    }

    if input_fingerprint:
        in_fp = input_fingerprint.strip().lower()
    elif input_data is not None:
        in_fp = sha256_json(input_data)
    elif len(parents_list) == 1 and parents_list[0].get("output_fingerprint"):
        in_fp = str(parents_list[0]["output_fingerprint"]).strip().lower()
    elif len(parents_list) > 1:
        in_fp = sha256_json([p.get("output_fingerprint") for p in parents_list])
    else:
        in_fp = sha256_json({"empty_input": eid})

    if output_fingerprint:
        out_fp = output_fingerprint.strip().lower()
    elif output_data is not None:
        out_fp = sha256_json(output_data)
    else:
        out_fp = sha256_json({"event_id": eid, "input_fingerprint": in_fp, "stage": event_type})

    safe_meta = redact_secrets(operation_metadata or {})
    event: Dict[str, Any] = {
        "event_id": eid,
        "workflow_id": workflow_id,
        "event_type": event_type,
        "timestamp": ts,
        "parent_event_ids": resolved_parent_ids,
        "parent_event_fingerprints": parent_fps,
        "model_id": model_id,
        "model_version": model_version,
        "model_fingerprint": model_fingerprint.strip().lower() if model_fingerprint else None,
        "input_fingerprint": in_fp,
        "output_fingerprint": out_fp,
        "operation_metadata": safe_meta,
        "integrity_status": "VERIFIED",
    }
    event["event_fingerprint"] = compute_event_fingerprint(event)

    if ed25519_private_pem:
        event["signature_algorithm"] = "Ed25519"
        event["signature"] = ed25519_sign_payload({"event_fingerprint": event["event_fingerprint"]}, ed25519_private_pem)
    elif hmac_secret:
        event["signature_algorithm"] = "HMAC-SHA256"
        event["signature"] = hmac_sign_payload({"event_fingerprint": event["event_fingerprint"]}, hmac_secret)

    if audit_logger is not None:
        audit_logger.log_event(
            event_type="PROVENANCE_EVENT_CREATED",
            module="inference_provenance",
            actor=str(safe_meta.get("contributor_id") or model_id or "pipeline-worker"),
            target_artifact=f"{workflow_id}/{eid}",
            artifact_sha256=event["event_fingerprint"],
            status="PASS",
            severity=Severity.INFO,
            summary=f"Created provenance event {eid} ({event_type}) in workflow {workflow_id}.",
            details={
                "workflow_id": workflow_id,
                "event_id": eid,
                "event_type": event_type,
                "parent_event_ids": resolved_parent_ids,
                "model_id": model_id,
            },
        )
    return event


def create_workflow_manifest(
    workflow_id: str,
    events: Sequence[Dict[str, Any]],
    workflow_name: Optional[str] = None,
    metadata: Optional[Dict[str, Any]] = None,
    audit_logger: Optional[Any] = None,
) -> Dict[str, Any]:
    """Bundle multi-hop provenance events into a deterministic workflow manifest."""
    ev_list = list(events)
    manifest = {
        "workflow_id": workflow_id,
        "workflow_name": workflow_name or workflow_id,
        "created_at_utc": utc_now_iso(),
        "metadata": redact_secrets(metadata or {}),
        "events": ev_list,
        "workflow_fingerprint": sha256_json([e.get("event_fingerprint") for e in ev_list]),
    }
    if audit_logger is not None:
        audit_logger.log_event(
            event_type="WORKFLOW_CREATED",
            module="inference_provenance",
            actor="pipeline-orchestrator",
            target_artifact=workflow_id,
            artifact_sha256=manifest["workflow_fingerprint"],
            status="PASS",
            severity=Severity.INFO,
            summary=f"Created multi-hop workflow '{workflow_id}' with {len(ev_list)} event(s).",
            details={"workflow_id": workflow_id, "event_count": len(ev_list)},
        )
    return manifest


def save_workflow_manifest(workflow: Dict[str, Any], output_path: str | Path) -> Path:
    """Persist a multi-hop workflow manifest JSON cleanly."""
    return safe_write_json(output_path, workflow)


def _find_cycle_nodes(event_ids: List[str], children_map: Dict[str, List[str]], in_degree: Dict[str, int]) -> List[str]:
    """Identify nodes participating in or blocked by directed cycles."""
    return sorted(eid for eid in event_ids if in_degree.get(eid, 0) > 0)


def _analyze_dag_structure(events: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Validate DAG properties: duplicates, missing parents, cycles, topological order, and connectivity."""
    event_map: Dict[str, Dict[str, Any]] = {}
    duplicate_ids: List[str] = []
    for idx, ev in enumerate(events):
        eid = str(ev.get("event_id") or f"__missing_{idx}")
        if eid in event_map:
            duplicate_ids.append(eid)
        else:
            event_map[eid] = ev

    ordered_ids = list(event_map.keys())
    children_map: Dict[str, List[str]] = defaultdict(list)
    undirected_adj: Dict[str, Set[str]] = defaultdict(set)
    in_degree: Dict[str, int] = {eid: 0 for eid in ordered_ids}
    missing_parents: List[Dict[str, str]] = []
    self_loops: List[str] = []

    for eid in ordered_ids:
        ev = event_map[eid]
        parents = ev.get("parent_event_ids") or []
        if not isinstance(parents, list):
            continue
        for pid in parents:
            pid_str = str(pid)
            if pid_str == eid:
                self_loops.append(eid)
                continue
            if pid_str not in event_map:
                missing_parents.append({"child_event_id": eid, "missing_parent_id": pid_str})
                continue
            children_map[pid_str].append(eid)
            in_degree[eid] += 1
            undirected_adj[pid_str].add(eid)
            undirected_adj[eid].add(pid_str)

    # Kahn's topological sort
    queue: deque[str] = deque(eid for eid in ordered_ids if in_degree[eid] == 0)
    topo_order: List[str] = []
    deg_copy = dict(in_degree)
    while queue:
        curr = queue.popleft()
        topo_order.append(curr)
        for ch in children_map.get(curr, []):
            deg_copy[ch] -= 1
            if deg_copy[ch] == 0:
                queue.append(ch)

    cycle_nodes = _find_cycle_nodes(ordered_ids, children_map, deg_copy)
    has_cycle = len(self_loops) > 0 or len(cycle_nodes) > 0

    # Connected components (undirected) to detect disconnected/orphaned subgraphs
    visited: Set[str] = set()
    components: List[List[str]] = []
    for eid in ordered_ids:
        if eid in visited:
            continue
        comp: List[str] = []
        stack = [eid]
        visited.add(eid)
        while stack:
            cur = stack.pop()
            comp.append(cur)
            for nxt in undirected_adj.get(cur, set()):
                if nxt not in visited:
                    visited.add(nxt)
                    stack.append(nxt)
        components.append(sorted(comp))

    roots = [eid for eid in ordered_ids if not (event_map[eid].get("parent_event_ids") or [])]
    terminals = [eid for eid in ordered_ids if not children_map.get(eid)]
    branch_nodes = [eid for eid in ordered_ids if len(children_map.get(eid, [])) >= 2]
    merge_nodes = [eid for eid in ordered_ids if len(event_map[eid].get("parent_event_ids") or []) >= 2]

    return {
        "event_map": event_map,
        "children_map": dict(children_map),
        "duplicate_ids": duplicate_ids,
        "missing_parents": missing_parents,
        "self_loops": self_loops,
        "has_cycle": has_cycle,
        "cycle_nodes": sorted(set(cycle_nodes) | set(self_loops)),
        "topological_order": topo_order,
        "components": components,
        "roots": roots,
        "terminals": terminals,
        "branch_nodes": branch_nodes,
        "merge_nodes": merge_nodes,
        "is_valid_dag": (not has_cycle) and (not missing_parents) and (not duplicate_ids),
    }


def _normalize_reference_models(
    reference_models: Optional[Dict[str, Any] | str | Path],
) -> Dict[str, str]:
    """Normalize reference model fingerprints from dict or Phase 2B reference_fingerprints.json."""
    if reference_models is None:
        return {}
    if isinstance(reference_models, (str, Path)):
        raw = safe_read_json(reference_models)
    else:
        raw = reference_models
    if not isinstance(raw, dict):
        raise ValidationError("Reference model fingerprints must be a JSON object.")

    normalized: Dict[str, str] = {}
    for key, val in raw.items():
        if isinstance(val, str):
            normalized[str(key)] = val.strip().lower()
        elif isinstance(val, dict):
            fp = val.get("fingerprint_sha256") or val.get("sha256")
            if fp:
                normalized[str(key)] = str(fp).strip().lower()
    return normalized


def reconstruct_workflow_lineage(
    workflow_or_path: Dict[str, Any] | List[Dict[str, Any]] | str | Path,
) -> Dict[str, Any]:
    """Reconstruct ordered execution stages, model history, dependency chains, and prediction origin."""
    if isinstance(workflow_or_path, (str, Path)):
        loaded = safe_read_json(workflow_or_path)
    else:
        loaded = workflow_or_path

    if isinstance(loaded, dict) and "events" in loaded:
        wf_id = str(loaded.get("workflow_id") or "workflow-unknown")
        events = loaded.get("events") or []
    elif isinstance(loaded, list):
        events = loaded
        wf_id = str(events[0].get("workflow_id")) if events and isinstance(events[0], dict) else "workflow-unknown"
    else:
        raise ValidationError("Workflow must be a dict with 'events' or a list of event objects.")

    dag = _analyze_dag_structure(events)
    event_map = dag["event_map"]
    children_map = dag["children_map"]
    order = dag["topological_order"] if dag["topological_order"] else list(event_map.keys())
    # Include any cyclic nodes at end so reconstruction shows full picture
    remaining = [eid for eid in event_map.keys() if eid not in order]
    display_order = order + remaining

    stages: List[Dict[str, Any]] = []
    model_history: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

    for eid in display_order:
        ev = event_map[eid]
        meta = ev.get("operation_metadata") or {}
        stage_info = {
            "event_id": eid,
            "event_type": ev.get("event_type"),
            "stage_name": meta.get("stage_name") or ev.get("event_type"),
            "timestamp": ev.get("timestamp"),
            "parent_event_ids": ev.get("parent_event_ids") or [],
            "children_event_ids": children_map.get(eid, []),
            "model_id": ev.get("model_id"),
            "model_version": ev.get("model_version"),
            "model_fingerprint": ev.get("model_fingerprint"),
            "input_fingerprint": ev.get("input_fingerprint"),
            "output_fingerprint": ev.get("output_fingerprint"),
            "event_fingerprint": ev.get("event_fingerprint"),
            "integrity_status": ev.get("integrity_status", "UNVERIFIED"),
        }
        stages.append(stage_info)
        if ev.get("model_id"):
            model_history[str(ev["model_id"])].append(
                {
                    "event_id": eid,
                    "model_version": ev.get("model_version"),
                    "model_fingerprint": ev.get("model_fingerprint"),
                    "timestamp": ev.get("timestamp"),
                    "stage_name": stage_info["stage_name"],
                }
            )

    # Reconstruct model-to-model dependency chains along DAG paths
    model_chains: List[List[str]] = []

    def _walk_models(curr_id: str, chain: List[str], visited_path: Set[str]) -> None:
        ev = event_map.get(curr_id, {})
        next_chain = list(chain)
        if ev.get("model_id"):
            label = f"{ev['model_id']}@{ev.get('model_version') or '?'}"
            if not next_chain or next_chain[-1] != label:
                next_chain.append(label)
        children = [c for c in children_map.get(curr_id, []) if c not in visited_path]
        if not children:
            if next_chain and next_chain not in model_chains:
                model_chains.append(next_chain)
            return
        for ch in children:
            _walk_models(ch, next_chain, visited_path | {ch})

    for root_id in dag["roots"]:
        _walk_models(root_id, [], {root_id})

    terminal_origins = [
        {
            "terminal_event_id": tid,
            "event_type": event_map[tid].get("event_type"),
            "output_fingerprint": event_map[tid].get("output_fingerprint"),
            "root_ancestors": dag["roots"],
        }
        for tid in dag["terminals"]
    ]

    incomplete_reasons: List[str] = []
    if dag["missing_parents"]:
        incomplete_reasons.append(f"Missing parent references: {dag['missing_parents']}")
    if len(dag["components"]) > 1:
        incomplete_reasons.append(f"Workflow has {len(dag['components'])} disconnected components.")
    if dag["has_cycle"]:
        incomplete_reasons.append(f"Cycle detected involving nodes: {dag['cycle_nodes']}")
    if not dag["roots"]:
        incomplete_reasons.append("No root ingestion event found.")

    return {
        "workflow_id": wf_id,
        "is_valid_dag": dag["is_valid_dag"],
        "topological_order": dag["topological_order"],
        "roots": dag["roots"],
        "terminals": dag["terminals"],
        "branch_nodes": dag["branch_nodes"],
        "merge_nodes": dag["merge_nodes"],
        "stages": stages,
        "model_execution_history": dict(model_history),
        "model_dependency_chains": model_chains,
        "input_to_output_lineage": {
            "root_inputs": [
                {"event_id": r, "input_fingerprint": event_map[r].get("input_fingerprint")}
                for r in dag["roots"]
            ],
            "final_prediction_origins": terminal_origins,
        },
        "incomplete_or_unavailable": incomplete_reasons,
    }


def verify_workflow_lineage(
    workflow_or_path: Dict[str, Any] | List[Dict[str, Any]] | str | Path,
    contributor_id: str = "lineage-verifier",
    reference_models: Optional[Dict[str, Any] | str | Path] = None,
    require_terminal_prediction: bool = True,
    hmac_secret: Optional[str] = None,
    public_key_pem_path: Optional[str | Path] = None,
    audit_logger: Optional[Any] = None,
) -> VerificationReport:
    """Verify multi-hop inference provenance DAG, event fingerprints, parent linkage, and model bindings."""
    started_at = utc_now_iso()
    report_id = new_uuid("LNR")
    findings: List[Finding] = []
    errors: List[str] = []
    runtime_notes: List[str] = [
        "Verified DAG acyclicity, topological ordering, parent-child cryptographic linkage, event SHA-256 fingerprints, data-flow handoffs, and model dependencies."
    ]

    try:
        if isinstance(workflow_or_path, (str, Path)):
            target_label = str(workflow_or_path)
            loaded = safe_read_json(workflow_or_path)
        else:
            target_label = "in_memory_workflow"
            loaded = workflow_or_path

        if isinstance(loaded, dict) and "events" in loaded:
            workflow_id = str(loaded.get("workflow_id") or "workflow-unknown")
            events = loaded.get("events")
        elif isinstance(loaded, list):
            events = loaded
            workflow_id = str(events[0].get("workflow_id")) if events and isinstance(events[0], dict) else "workflow-unknown"
        else:
            raise ValidationError("Workflow payload must be a JSON object with 'events' or a list of events.")

        if not isinstance(events, list) or len(events) == 0:
            raise ValidationError("Workflow contains no provenance events.")
    except Exception as exc:
        return VerificationReport(
            report_id=report_id,
            module_name="inference_provenance",
            target=str(workflow_or_path),
            contributor_id=contributor_id,
            status=ModuleStatus.ERROR,
            summary=f"Failed to load workflow provenance: {exc}",
            started_at_utc=started_at,
            errors=[str(exc)],
            runtime_notes=runtime_notes,
        )

    pub_pem: Optional[bytes] = None
    if public_key_pem_path:
        try:
            pub_pem = resolve_safe_path(public_key_pem_path, must_exist=True).read_bytes()
        except Exception as exc:
            errors.append(f"Public key load error: {exc}")

    try:
        ref_model_map = _normalize_reference_models(reference_models)
    except Exception as exc:
        ref_model_map = {}
        errors.append(f"Reference models load error: {exc}")

    # 1. Schema, workflow ID consistency, and cryptographic event fingerprint verification
    tampered_events: List[str] = []
    for idx, ev in enumerate(events):
        if not isinstance(ev, dict):
            findings.append(
                Finding(
                    finding_id=new_uuid("LN"),
                    category="missing_provenance",
                    title="Malformed provenance event entry",
                    description=f"Event at index {idx} is not a JSON object.",
                    severity=Severity.HIGH,
                    evidence={"index": idx},
                    confidence=1.0,
                    recommended_action="Ensure all pipeline stages emit valid JSON provenance events.",
                    affected_artifact=target_label,
                )
            )
            continue

        eid = str(ev.get("event_id") or f"event[{idx}]")
        missing = [f for f in REQUIRED_EVENT_FIELDS if f not in ev or ev[f] is None]
        if missing:
            findings.append(
                Finding(
                    finding_id=new_uuid("LN"),
                    category="missing_provenance",
                    title=f"Event '{eid}' missing required provenance fields",
                    description=f"Missing required field(s): {', '.join(missing)}.",
                    severity=Severity.HIGH,
                    evidence={"event_id": eid, "missing_fields": missing},
                    confidence=1.0,
                    recommended_action="Enforce provenance event schema validation at stage emission.",
                    affected_artifact=eid,
                )
            )

        if ev.get("workflow_id") and str(ev["workflow_id"]) != workflow_id:
            findings.append(
                Finding(
                    finding_id=new_uuid("LN"),
                    category="broken_lineage",
                    title=f"Cross-workflow event contamination ({eid})",
                    description=f"Event '{eid}' declares workflow_id '{ev.get('workflow_id')}' inside workflow '{workflow_id}'.",
                    severity=Severity.HIGH,
                    evidence={"event_id": eid, "expected_workflow_id": workflow_id, "actual_workflow_id": ev.get("workflow_id")},
                    confidence=1.0,
                    recommended_action="Isolate events per workflow_id and reject cross-workflow injection.",
                    affected_artifact=eid,
                )
            )

        stored_fp = str(ev.get("event_fingerprint") or "").strip().lower()
        recomputed_fp = compute_event_fingerprint(ev)
        if not stored_fp:
            ev["integrity_status"] = "UNVERIFIED"
            findings.append(
                Finding(
                    finding_id=new_uuid("LN"),
                    category="missing_provenance",
                    title=f"Missing event fingerprint on '{eid}'",
                    description=f"Event '{eid}' does not carry an event_fingerprint SHA-256 digest.",
                    severity=Severity.MEDIUM,
                    evidence={"event_id": eid, "recomputed_fingerprint": recomputed_fp},
                    confidence=1.0,
                    recommended_action="Compute and attach deterministic event_fingerprint at event creation.",
                    affected_artifact=eid,
                )
            )
        elif not constant_time_compare(stored_fp, recomputed_fp):
            ev["integrity_status"] = "TAMPERED"
            tampered_events.append(eid)
            findings.append(
                Finding(
                    finding_id=new_uuid("LN"),
                    category="tampered_event",
                    title=f"Tampered provenance event detected ({eid})",
                    description=f"Stored event_fingerprint on '{eid}' does not match recomputed SHA-256.",
                    severity=Severity.CRITICAL,
                    evidence={
                        "event_id": eid,
                        "expected_event_fingerprint": recomputed_fp,
                        "actual_event_fingerprint": stored_fp,
                    },
                    confidence=1.0,
                    recommended_action="Quarantine workflow output and investigate unauthorized event modification.",
                    affected_artifact=eid,
                )
            )

        # Optional signature verification on event
        sig = ev.get("signature")
        alg = str(ev.get("signature_algorithm") or "").upper()
        if sig and alg == "ED25519" and pub_pem is not None:
            if not ed25519_verify_payload({"event_fingerprint": stored_fp}, str(sig), pub_pem):
                ev["integrity_status"] = "TAMPERED"
                findings.append(
                    Finding(
                        finding_id=new_uuid("LN"),
                        category="tampered_event",
                        title=f"Invalid Ed25519 signature on event '{eid}'",
                        description=f"Event '{eid}' signature failed verification.",
                        severity=Severity.CRITICAL,
                        evidence={"event_id": eid, "signature_algorithm": alg},
                        confidence=1.0,
                        recommended_action="Reject signed event and rotate compromised worker key.",
                        affected_artifact=eid,
                    )
                )
        elif sig and alg == "HMAC-SHA256" and hmac_secret:
            if not hmac_verify_payload({"event_fingerprint": stored_fp}, str(sig), hmac_secret):
                ev["integrity_status"] = "TAMPERED"
                findings.append(
                    Finding(
                        finding_id=new_uuid("LN"),
                        category="tampered_event",
                        title=f"Invalid HMAC-SHA256 signature on event '{eid}'",
                        description=f"Event '{eid}' HMAC authentication failed.",
                        severity=Severity.CRITICAL,
                        evidence={"event_id": eid, "signature_algorithm": alg},
                        confidence=1.0,
                        recommended_action="Reject signed event and rotate shared HMAC secret.",
                        affected_artifact=eid,
                    )
                )

    # 2. DAG Structure & Graph Integrity Checks
    dag = _analyze_dag_structure([e for e in events if isinstance(e, dict)])
    event_map = dag["event_map"]

    if dag["duplicate_ids"]:
        findings.append(
            Finding(
                finding_id=new_uuid("LN"),
                category="invalid_graph_structure",
                title="Duplicate event IDs in provenance DAG",
                description=f"Found duplicate event_id(s): {', '.join(dag['duplicate_ids'])}.",
                severity=Severity.HIGH,
                evidence={"duplicate_event_ids": dag["duplicate_ids"]},
                confidence=1.0,
                recommended_action="Enforce unique event_id generation per inference stage.",
                affected_artifact=workflow_id,
            )
        )

    if dag["has_cycle"]:
        findings.append(
            Finding(
                finding_id=new_uuid("LN"),
                category="invalid_graph_structure",
                title="Circular dependency detected in provenance graph",
                description=f"Provenance graph contains a cycle involving node(s): {', '.join(dag['cycle_nodes'])}.",
                severity=Severity.CRITICAL,
                evidence={"cycle_nodes": dag["cycle_nodes"], "self_loops": dag["self_loops"]},
                confidence=1.0,
                recommended_action="Reject cyclic provenance graph; enforce strict DAG ordering.",
                affected_artifact=workflow_id,
            )
        )

    if dag["missing_parents"]:
        findings.append(
            Finding(
                finding_id=new_uuid("LN"),
                category="missing_provenance",
                title="Missing parent provenance event(s)",
                description=f"{len(dag['missing_parents'])} parent reference(s) point to missing events.",
                severity=Severity.HIGH,
                evidence={"missing_parents": dag["missing_parents"]},
                confidence=1.0,
                recommended_action="Restore missing upstream stage events or reject incomplete lineage.",
                affected_artifact=workflow_id,
            )
        )

    if len(dag["components"]) > 1:
        findings.append(
            Finding(
                finding_id=new_uuid("LN"),
                category="incomplete_execution_chain",
                title="Disconnected provenance subgraphs detected",
                description=f"Workflow contains {len(dag['components'])} disconnected components instead of a unified lineage DAG.",
                severity=Severity.MEDIUM,
                evidence={"components": dag["components"]},
                confidence=1.0,
                recommended_action="Link orphaned stages to upstream parent_event_ids.",
                affected_artifact=workflow_id,
            )
        )

    # 3. Parent-Child Cryptographic Linkage, Data-Flow Continuity & Timestamp Order
    for eid, ev in event_map.items():
        parents = ev.get("parent_event_ids") or []
        parent_fps = ev.get("parent_event_fingerprints") or {}
        valid_parents = [event_map[p] for p in parents if p in event_map]

        for p_ev in valid_parents:
            pid = p_ev["event_id"]
            if pid in parent_fps:
                expected_pfp = str(parent_fps[pid]).strip().lower()
                actual_pfp = str(p_ev.get("event_fingerprint") or "").strip().lower()
                if not constant_time_compare(expected_pfp, actual_pfp):
                    ev["integrity_status"] = "BROKEN_LINEAGE"
                    findings.append(
                        Finding(
                            finding_id=new_uuid("LN"),
                            category="broken_lineage",
                            title=f"Parent-child fingerprint linkage mismatch ({pid} -> {eid})",
                            description=f"Child '{eid}' references parent '{pid}' fingerprint {expected_pfp[:12]}..., but parent has {actual_pfp[:12]}...",
                            severity=Severity.CRITICAL,
                            evidence={
                                "parent_event_id": pid,
                                "child_event_id": eid,
                                "expected_parent_fingerprint": expected_pfp,
                                "actual_parent_fingerprint": actual_pfp,
                            },
                            confidence=1.0,
                            recommended_action="Reject broken lineage chain; upstream event was replaced or altered.",
                            affected_artifact=eid,
                        )
                    )

            # Timestamp monotonicity check
            try:
                p_ts = datetime.fromisoformat(str(p_ev["timestamp"]).replace("Z", "+00:00"))
                c_ts = datetime.fromisoformat(str(ev["timestamp"]).replace("Z", "+00:00"))
                if c_ts < p_ts:
                    findings.append(
                        Finding(
                            finding_id=new_uuid("LN"),
                            category="broken_lineage",
                            title=f"Child event timestamp precedes parent ({pid} -> {eid})",
                            description=f"Child '{eid}' ({ev['timestamp']}) predates parent '{pid}' ({p_ev['timestamp']}).",
                            severity=Severity.MEDIUM,
                            evidence={"parent_event_id": pid, "child_event_id": eid},
                            confidence=1.0,
                            recommended_action="Audit node clock synchronization or timestamp tampering.",
                            affected_artifact=eid,
                        )
                    )
            except Exception:
                pass

        # Single-parent output->input data continuity check
        if len(valid_parents) == 1:
            p_out = str(valid_parents[0].get("output_fingerprint") or "").strip().lower()
            c_in = str(ev.get("input_fingerprint") or "").strip().lower()
            if p_out and c_in and not constant_time_compare(p_out, c_in):
                ev["integrity_status"] = "BROKEN_LINEAGE"
                findings.append(
                    Finding(
                        finding_id=new_uuid("LN"),
                        category="broken_lineage",
                        title=f"Intermediate data-flow fingerprint break ({valid_parents[0]['event_id']} -> {eid})",
                        description=f"Child '{eid}' input_fingerprint does not match parent '{valid_parents[0]['event_id']}' output_fingerprint.",
                        severity=Severity.HIGH,
                        evidence={
                            "parent_event_id": valid_parents[0]["event_id"],
                            "child_event_id": eid,
                            "parent_output_fingerprint": p_out,
                            "child_input_fingerprint": c_in,
                        },
                        confidence=1.0,
                        recommended_action="Investigate intermediate artifact tampering or unrecorded transformation.",
                        affected_artifact=eid,
                    )
                )

    # 4. Model Dependency Verification
    for eid, ev in event_map.items():
        etype = str(ev.get("event_type") or "")
        mid = ev.get("model_id")
        mfp = str(ev.get("model_fingerprint") or "").strip().lower()
        if etype == "MODEL_INFERENCE" or mid:
            if not mfp:
                findings.append(
                    Finding(
                        finding_id=new_uuid("LN"),
                        category="unverified_model_dependency",
                        title=f"Missing model fingerprint on model stage '{eid}'",
                        description=f"Model execution event '{eid}' (model_id='{mid}') lacks a Phase 2B model_fingerprint.",
                        severity=Severity.HIGH,
                        evidence={"event_id": eid, "model_id": mid},
                        confidence=1.0,
                        recommended_action="Attach verified Phase 2B model_fingerprint to every model inference event.",
                        affected_artifact=eid,
                    )
                )
            elif ref_model_map and mid and str(mid) in ref_model_map:
                if not constant_time_compare(mfp, ref_model_map[str(mid)]):
                    ev["integrity_status"] = "UNVERIFIED"
                    findings.append(
                        Finding(
                            finding_id=new_uuid("LN"),
                            category="unverified_model_dependency",
                            title=f"Unverified model fingerprint for '{mid}' in event '{eid}'",
                            description=f"Model '{mid}' executed with fingerprint {mfp[:12]}..., expected {ref_model_map[str(mid)][:12]}...",
                            severity=Severity.CRITICAL,
                            evidence={
                                "event_id": eid,
                                "model_id": mid,
                                "expected_model_fingerprint": ref_model_map[str(mid)],
                                "actual_model_fingerprint": mfp,
                            },
                            confidence=1.0,
                            recommended_action="Quarantine workflow outputs; an unapproved or tampered model executed in the pipeline.",
                            affected_artifact=eid,
                        )
                    )
            elif ref_model_map and mid and str(mid) not in ref_model_map:
                findings.append(
                    Finding(
                        finding_id=new_uuid("LN"),
                        category="unverified_model_dependency",
                        title=f"Unregistered model '{mid}' in event '{eid}'",
                        description=f"Model '{mid}' is not present in the trusted reference model registry.",
                        severity=Severity.MEDIUM,
                        evidence={"event_id": eid, "model_id": mid, "model_fingerprint": mfp},
                        confidence=1.0,
                        recommended_action="Register and verify the model artifact via Phase 2B before production use.",
                        affected_artifact=eid,
                    )
                )

    # 5. Completeness check (terminal prediction presence)
    if require_terminal_prediction and dag["terminals"]:
        terminal_types = {str(event_map[t].get("event_type") or "") for t in dag["terminals"]}
        if "FINAL_PREDICTION" not in terminal_types:
            findings.append(
                Finding(
                    finding_id=new_uuid("LN"),
                    category="incomplete_execution_chain",
                    title="Workflow missing FINAL_PREDICTION terminal stage",
                    description=f"Terminal node(s) {dag['terminals']} do not include a 'FINAL_PREDICTION' event.",
                    severity=Severity.MEDIUM,
                    evidence={"terminal_events": dag["terminals"], "terminal_types": sorted(terminal_types)},
                    confidence=1.0,
                    recommended_action="Verify whether pipeline execution terminated prematurely.",
                    affected_artifact=workflow_id,
                )
            )

    reconstruction = reconstruct_workflow_lineage({"workflow_id": workflow_id, "events": list(event_map.values())})

    severities = {f.severity for f in findings}
    if Severity.CRITICAL in severities or Severity.HIGH in severities:
        status = ModuleStatus.FAIL
    elif Severity.MEDIUM in severities or Severity.LOW in severities or errors:
        status = ModuleStatus.WARN
    else:
        status = ModuleStatus.PASS

    workflow_fp = sha256_json([e.get("event_fingerprint") for e in events if isinstance(e, dict)])
    metrics = {
        "workflow_id": workflow_id,
        "events_count": len(events),
        "is_valid_dag": dag["is_valid_dag"],
        "has_cycle": dag["has_cycle"],
        "missing_parents_count": len(dag["missing_parents"]),
        "disconnected_components": len(dag["components"]),
        "branch_nodes_count": len(dag["branch_nodes"]),
        "merge_nodes_count": len(dag["merge_nodes"]),
        "tampered_events_count": len(tampered_events),
        "topological_order": dag["topological_order"],
        "reconstruction": reconstruction,
    }
    summary = (
        f"Verified workflow '{workflow_id}' ({len(events)} event(s), valid_dag={dag['is_valid_dag']}): "
        f"status={status.value}, {len(findings)} finding(s)."
    )

    report = VerificationReport(
        report_id=report_id,
        module_name="inference_provenance",
        target=target_label,
        contributor_id=contributor_id,
        status=status,
        summary=summary,
        started_at_utc=started_at,
        completed_at_utc=utc_now_iso(),
        artifact_sha256=workflow_fp,
        metrics=metrics,
        findings=findings,
        runtime_notes=runtime_notes,
        errors=errors,
    )

    if audit_logger is not None:
        log_provenance_audit_events(audit_logger, report)

    return report


def log_provenance_audit_events(audit_logger: Any, report: VerificationReport) -> None:
    """Record standardized Phase 2C provenance/DAG events in AuditLogger."""
    categories = {f.category for f in report.findings}
    if "tampered_event" in categories:
        event_type = "PROVENANCE_TAMPERING_DETECTED"
    elif categories & {"invalid_graph_structure", "broken_lineage", "missing_provenance"}:
        event_type = "DAG_INTEGRITY_FAILED"
    else:
        event_type = "LINEAGE_VERIFIED"
    audit_logger.log_report(report, event_type=event_type)
