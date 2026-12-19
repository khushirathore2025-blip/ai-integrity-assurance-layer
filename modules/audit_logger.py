"""Tamper-evident local SQLite audit logging with SHA-256 hash chaining."""

from __future__ import annotations

import json
from pathlib import Path
import sqlite3
from typing import Any, Dict, List, Optional

from modules.schemas import (
    AuditStorageError,
    Severity,
    VerificationReport,
    utc_now_iso,
)
from utils.config import load_settings
from utils.file_utils import redact_secrets, resolve_safe_path
from utils.hash_utils import sha256_json

GENESIS_HASH = "GENESIS"


class AuditLogger:
    """Offline SQLite audit trail with cryptographic hash-chain verification."""

    def __init__(self, db_path: Optional[str | Path] = None) -> None:
        resolved_default = load_settings().audit_db_path
        self.db_path = resolve_safe_path(db_path or resolved_default, must_exist=False)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        try:
            conn = sqlite3.connect(str(self.db_path), timeout=15.0)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            conn.execute("PRAGMA busy_timeout=10000")
            return conn
        except sqlite3.Error as exc:
            raise AuditStorageError(f"Failed to open SQLite audit database '{self.db_path}': {exc}") from exc

    def _init_db(self) -> None:
        try:
            with self._connect() as conn:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS audit_events (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        timestamp_utc TEXT NOT NULL,
                        event_type TEXT NOT NULL,
                        module TEXT NOT NULL,
                        actor TEXT NOT NULL,
                        target_artifact TEXT NOT NULL,
                        artifact_sha256 TEXT,
                        status TEXT NOT NULL,
                        severity TEXT NOT NULL,
                        summary TEXT NOT NULL,
                        details_json TEXT NOT NULL,
                        prev_hash TEXT NOT NULL,
                        entry_hash TEXT NOT NULL
                    )
                    """
                )
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_audit_module ON audit_events(module)"
                )
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_audit_severity ON audit_events(severity)"
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS pipeline_runs (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        run_id TEXT NOT NULL,
                        timestamp_utc TEXT NOT NULL,
                        pipeline_name TEXT NOT NULL,
                        stage TEXT NOT NULL,
                        contributor_id TEXT NOT NULL,
                        target_artifact TEXT NOT NULL,
                        artifact_sha256 TEXT,
                        status TEXT NOT NULL,
                        severity TEXT NOT NULL,
                        summary TEXT NOT NULL,
                        details_json TEXT NOT NULL
                    )
                    """
                )
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_runs_pipeline ON pipeline_runs(pipeline_name)"
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS security_alerts (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        alert_id TEXT NOT NULL UNIQUE,
                        timestamp_utc TEXT NOT NULL,
                        source_module TEXT NOT NULL,
                        category TEXT NOT NULL,
                        severity TEXT NOT NULL,
                        title TEXT NOT NULL,
                        description TEXT NOT NULL,
                        target_artifact TEXT NOT NULL,
                        contributor_id TEXT,
                        acknowledged INTEGER NOT NULL DEFAULT 0,
                        details_json TEXT NOT NULL
                    )
                    """
                )
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_alerts_severity ON security_alerts(severity)"
                )
                conn.commit()
        except sqlite3.Error as exc:
            raise AuditStorageError(f"Failed to initialize audit schema: {exc}") from exc

    @staticmethod
    def _compute_entry_hash(record: Dict[str, Any]) -> str:
        canonical_fields = {
            "timestamp_utc": record["timestamp_utc"],
            "event_type": record["event_type"],
            "module": record["module"],
            "actor": record["actor"],
            "target_artifact": record["target_artifact"],
            "artifact_sha256": record["artifact_sha256"],
            "status": record["status"],
            "severity": record["severity"],
            "summary": record["summary"],
            "details_json": record["details_json"],
            "prev_hash": record["prev_hash"],
        }
        return sha256_json(canonical_fields)

    def log_event(
        self,
        event_type: str,
        module: str,
        actor: str,
        target_artifact: str,
        status: str,
        severity: str | Severity,
        summary: str,
        details: Optional[Dict[str, Any]] = None,
        artifact_sha256: Optional[str] = None,
        timestamp_utc: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Append a tamper-evident audit event to the SQLite chain.

        All details are passed through secret redaction prior to persistence.
        """
        sev_value = severity.value if isinstance(severity, Severity) else Severity(str(severity)).value
        ts = timestamp_utc or utc_now_iso()
        sanitized_details = redact_secrets(details or {})
        details_json = json.dumps(sanitized_details, sort_keys=True, ensure_ascii=False)
        safe_summary = str(redact_secrets(summary))

        try:
            with self._connect() as conn:
                conn.execute("BEGIN IMMEDIATE")
                row = conn.execute(
                    "SELECT entry_hash FROM audit_events ORDER BY id DESC LIMIT 1"
                ).fetchone()
                prev_hash = str(row["entry_hash"]) if row else GENESIS_HASH

                record = {
                    "timestamp_utc": ts,
                    "event_type": event_type,
                    "module": module,
                    "actor": actor or "system",
                    "target_artifact": target_artifact,
                    "artifact_sha256": artifact_sha256,
                    "status": status,
                    "severity": sev_value,
                    "summary": safe_summary,
                    "details_json": details_json,
                    "prev_hash": prev_hash,
                }
                entry_hash = self._compute_entry_hash(record)
                cursor = conn.execute(
                    """
                    INSERT INTO audit_events (
                        timestamp_utc, event_type, module, actor, target_artifact,
                        artifact_sha256, status, severity, summary, details_json,
                        prev_hash, entry_hash
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        record["timestamp_utc"],
                        record["event_type"],
                        record["module"],
                        record["actor"],
                        record["target_artifact"],
                        record["artifact_sha256"],
                        record["status"],
                        record["severity"],
                        record["summary"],
                        record["details_json"],
                        record["prev_hash"],
                        entry_hash,
                    ),
                )
                conn.commit()
                record["id"] = cursor.lastrowid
                record["entry_hash"] = entry_hash
                return record
        except sqlite3.Error as exc:
            raise AuditStorageError(f"Failed to append audit event: {exc}") from exc

    def log_report(self, report: VerificationReport, event_type: str = "VERIFICATION_RUN") -> Dict[str, Any]:
        """Log a VerificationReport summary and metadata into the audit chain."""
        details = {
            "report_id": report.report_id,
            "severity_counts": report.severity_counts(),
            "metrics": report.metrics,
            "finding_titles": [f.title for f in report.findings[:25]],
            "errors": report.errors,
        }
        return self.log_event(
            event_type=event_type,
            module=report.module_name,
            actor=report.contributor_id,
            target_artifact=report.target,
            artifact_sha256=report.artifact_sha256,
            status=report.status.value,
            severity=report.max_severity(),
            summary=report.summary,
            details=details,
        )

    def query_events(
        self,
        module: Optional[str] = None,
        severity: Optional[str] = None,
        status: Optional[str] = None,
        actor: Optional[str] = None,
        limit: int = 200,
    ) -> List[Dict[str, Any]]:
        """Query audit events filtered by optional criteria, newest first."""
        clauses: List[str] = []
        params: List[Any] = []
        if module and module != "ALL":
            clauses.append("module = ?")
            params.append(module)
        if severity and severity != "ALL":
            clauses.append("severity = ?")
            params.append(severity)
        if status and status != "ALL":
            clauses.append("status = ?")
            params.append(status)
        if actor:
            clauses.append("actor = ?")
            params.append(actor)

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT * FROM audit_events {where_sql} ORDER BY id DESC LIMIT ?"
        params.append(max(1, int(limit)))

        try:
            with self._connect() as conn:
                rows = conn.execute(sql, params).fetchall()
                results: List[Dict[str, Any]] = []
                for r in rows:
                    item = dict(r)
                    try:
                        item["details"] = json.loads(item["details_json"])
                    except json.JSONDecodeError:
                        item["details"] = {}
                    results.append(item)
                return results
        except sqlite3.Error as exc:
            raise AuditStorageError(f"Failed to query audit events: {exc}") from exc

    def verify_chain_integrity(self) -> Dict[str, Any]:
        """Verify SHA-256 linkage and entry digests across all rows in audit_events."""
        try:
            with self._connect() as conn:
                rows = conn.execute(
                    "SELECT * FROM audit_events ORDER BY id ASC"
                ).fetchall()
        except sqlite3.Error as exc:
            raise AuditStorageError(f"Failed to read audit chain for verification: {exc}") from exc

        expected_prev = GENESIS_HASH
        for row in rows:
            record = dict(row)
            if record["prev_hash"] != expected_prev:
                return {
                    "valid": False,
                    "total_events": len(rows),
                    "broken_at_id": record["id"],
                    "message": (
                        f"Hash chain break at event ID {record['id']}: "
                        f"expected prev_hash={expected_prev}, got {record['prev_hash']}."
                    ),
                }
            recomputed = self._compute_entry_hash(record)
            if record["entry_hash"] != recomputed:
                return {
                    "valid": False,
                    "total_events": len(rows),
                    "broken_at_id": record["id"],
                    "message": (
                        f"Tampered payload detected at event ID {record['id']}: "
                        f"stored entry_hash does not match recomputed SHA-256."
                    ),
                }
            expected_prev = record["entry_hash"]

        return {
            "valid": True,
            "total_events": len(rows),
            "broken_at_id": None,
            "message": (
                f"Audit chain verified intact across {len(rows)} event(s)."
                if rows
                else "Audit log is empty (no events recorded yet)."
            ),
        }

    def record_pipeline_run(
        self,
        run_id: str,
        pipeline_name: str,
        stage: str,
        target_artifact: str,
        status: str,
        severity: str | Severity,
        summary: str,
        details: Optional[Dict[str, Any]] = None,
        artifact_sha256: Optional[str] = None,
        contributor_id: str = "pipeline",
        timestamp_utc: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Record a pipeline checkpoint execution in SQLite without altering audit_events."""
        sev_value = severity.value if isinstance(severity, Severity) else Severity(str(severity)).value
        ts = timestamp_utc or utc_now_iso()
        sanitized_details = redact_secrets(details or {})
        details_json = json.dumps(sanitized_details, sort_keys=True, ensure_ascii=False)
        safe_summary = str(redact_secrets(summary))
        try:
            with self._connect() as conn:
                conn.execute("BEGIN IMMEDIATE")
                cursor = conn.execute(
                    """
                    INSERT INTO pipeline_runs (
                        run_id, timestamp_utc, pipeline_name, stage, contributor_id,
                        target_artifact, artifact_sha256, status, severity, summary, details_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        run_id,
                        ts,
                        pipeline_name,
                        stage,
                        contributor_id or "pipeline",
                        target_artifact,
                        artifact_sha256,
                        status,
                        sev_value,
                        safe_summary,
                        details_json,
                    ),
                )
                conn.commit()
                return {
                    "id": cursor.lastrowid,
                    "run_id": run_id,
                    "timestamp_utc": ts,
                    "pipeline_name": pipeline_name,
                    "stage": stage,
                    "status": status,
                    "severity": sev_value,
                }
        except sqlite3.Error as exc:
            raise AuditStorageError(f"Failed to record pipeline run: {exc}") from exc

    def query_pipeline_runs(
        self,
        pipeline_name: Optional[str] = None,
        status: Optional[str] = None,
        limit: int = 100,
    ) -> List[Dict[str, Any]]:
        """Query recorded pipeline checkpoint runs, newest first."""
        clauses: List[str] = []
        params: List[Any] = []
        if pipeline_name and pipeline_name != "ALL":
            clauses.append("pipeline_name = ?")
            params.append(pipeline_name)
        if status and status != "ALL":
            clauses.append("status = ?")
            params.append(status)
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT * FROM pipeline_runs {where_sql} ORDER BY id DESC LIMIT ?"
        params.append(max(1, int(limit)))
        try:
            with self._connect() as conn:
                rows = conn.execute(sql, params).fetchall()
                results: List[Dict[str, Any]] = []
                for r in rows:
                    item = dict(r)
                    try:
                        item["details"] = json.loads(item["details_json"])
                    except json.JSONDecodeError:
                        item["details"] = {}
                    results.append(item)
                return results
        except sqlite3.Error as exc:
            raise AuditStorageError(f"Failed to query pipeline runs: {exc}") from exc

    def record_security_alert(
        self,
        alert_id: str,
        source_module: str,
        category: str,
        severity: str | Severity,
        title: str,
        description: str,
        target_artifact: str,
        contributor_id: Optional[str] = None,
        details: Optional[Dict[str, Any]] = None,
        timestamp_utc: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Persist a deduplicated security alert in SQLite."""
        sev_value = severity.value if isinstance(severity, Severity) else Severity(str(severity)).value
        ts = timestamp_utc or utc_now_iso()
        sanitized_details = redact_secrets(details or {})
        details_json = json.dumps(sanitized_details, sort_keys=True, ensure_ascii=False)
        safe_desc = str(redact_secrets(description))
        try:
            with self._connect() as conn:
                conn.execute("BEGIN IMMEDIATE")
                conn.execute(
                    """
                    INSERT OR IGNORE INTO security_alerts (
                        alert_id, timestamp_utc, source_module, category, severity,
                        title, description, target_artifact, contributor_id, acknowledged, details_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?)
                    """,
                    (
                        alert_id,
                        ts,
                        source_module,
                        category,
                        sev_value,
                        str(redact_secrets(title)),
                        safe_desc,
                        target_artifact,
                        contributor_id,
                        details_json,
                    ),
                )
                conn.commit()
                return {"alert_id": alert_id, "severity": sev_value, "timestamp_utc": ts}
        except sqlite3.Error as exc:
            raise AuditStorageError(f"Failed to record security alert: {exc}") from exc

    def query_security_alerts(
        self,
        severity: Optional[str] = None,
        acknowledged: Optional[bool] = None,
        limit: int = 100,
    ) -> List[Dict[str, Any]]:
        """Query persisted security alerts, newest first."""
        clauses: List[str] = []
        params: List[Any] = []
        if severity and severity != "ALL":
            clauses.append("severity = ?")
            params.append(severity)
        if acknowledged is not None:
            clauses.append("acknowledged = ?")
            params.append(1 if acknowledged else 0)
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT * FROM security_alerts {where_sql} ORDER BY id DESC LIMIT ?"
        params.append(max(1, int(limit)))
        try:
            with self._connect() as conn:
                rows = conn.execute(sql, params).fetchall()
                results: List[Dict[str, Any]] = []
                for r in rows:
                    item = dict(r)
                    item["acknowledged"] = bool(item["acknowledged"])
                    try:
                        item["details"] = json.loads(item["details_json"])
                    except json.JSONDecodeError:
                        item["details"] = {}
                    results.append(item)
                return results
        except sqlite3.Error as exc:
            raise AuditStorageError(f"Failed to query security alerts: {exc}") from exc

    def acknowledge_alert(self, alert_id: str) -> bool:
        """Mark a security alert as acknowledged."""
        try:
            with self._connect() as conn:
                conn.execute("BEGIN IMMEDIATE")
                cur = conn.execute(
                    "UPDATE security_alerts SET acknowledged = 1 WHERE alert_id = ?",
                    (alert_id,),
                )
                conn.commit()
                return cur.rowcount > 0
        except sqlite3.Error as exc:
            raise AuditStorageError(f"Failed to acknowledge security alert: {exc}") from exc
