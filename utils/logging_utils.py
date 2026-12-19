"""Production application logging with secret redaction and system health diagnostics."""

from __future__ import annotations

import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path
import shutil
from typing import Any, Dict, Optional

from utils.config import AssuranceSettings, detect_runtime_capabilities
from utils.file_utils import get_project_root, redact_secrets


class SecretRedactingFilter(logging.Filter):
    """Logging filter that strips PEM private keys and secret patterns from log records."""

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.msg, str):
            record.msg = redact_secrets(record.msg)
        if record.args:
            if isinstance(record.args, dict):
                record.args = redact_secrets(record.args)
            elif isinstance(record.args, tuple):
                record.args = tuple(redact_secrets(a) for a in record.args)
        return True


def configure_app_logger(
    log_level: str = "INFO",
    log_file_path: Optional[str | Path] = None,
) -> logging.Logger:
    """Configure a rotating file logger with automatic secret redaction."""
    logger = logging.getLogger("ai_integrity_assurance")
    level = getattr(logging, str(log_level).upper(), logging.INFO)
    logger.setLevel(level)

    if logger.handlers:
        return logger

    target_log = Path(log_file_path) if log_file_path else (get_project_root() / "logs" / "app.log")
    target_log.parent.mkdir(parents=True, exist_ok=True)

    handler = RotatingFileHandler(
        filename=str(target_log),
        maxBytes=5 * 1024 * 1024,
        backupCount=3,
        encoding="utf-8",
    )
    handler.setLevel(level)
    handler.addFilter(SecretRedactingFilter())
    handler.setFormatter(
        logging.Formatter("%(asctime)sZ | %(levelname)s | %(name)s | %(message)s")
    )
    logger.addHandler(handler)
    logger.propagate = False
    return logger


def get_system_health_status(
    settings: AssuranceSettings,
    audit_logger: Optional[Any] = None,
) -> Dict[str, Any]:
    """Collect offline health, storage, audit chain, and runtime capability diagnostics."""
    caps = detect_runtime_capabilities()
    root = get_project_root()
    usage = shutil.disk_usage(str(root))

    chain_info: Dict[str, Any] = {"valid": None, "total_events": 0}
    if audit_logger is not None:
        try:
            chain_info = audit_logger.verify_chain_integrity()
        except Exception as exc:
            chain_info = {"valid": False, "error": str(exc), "total_events": 0}

    allowed_dirs_status = {
        d: Path(d).exists() and Path(d).is_dir()
        for d in settings.allowed_directories
    }
    healthy = bool(chain_info.get("valid", True))
    return {
        "status": "HEALTHY" if healthy else "DEGRADED",
        "app_env": settings.app_env,
        "auth_enabled": settings.auth_enabled,
        "enforce_allowed_dirs": settings.enforce_allowed_dirs,
        "offline_only_enforced": settings.offline_only_enforced,
        "audit_chain_valid": chain_info.get("valid"),
        "audit_events_count": chain_info.get("total_events", 0),
        "disk_free_gb": round(usage.free / (1024 ** 3), 2),
        "disk_total_gb": round(usage.total / (1024 ** 3), 2),
        "allowed_directories": allowed_dirs_status,
        "runtimes": caps.to_dict(),
    }
