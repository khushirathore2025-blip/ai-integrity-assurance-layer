"""Offline configuration profiles (development, testing, production) and runtime capability detection."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import importlib
import importlib.util
import os
from pathlib import Path
import sys
from typing import Any, Dict, List

from modules.schemas import RuntimeCapabilities
from utils.file_utils import get_project_root, safe_read_json, safe_write_json

VALID_APP_ENVS = ("development", "testing", "production")


def _default_allowed_dirs() -> List[str]:
    root = get_project_root()
    return [str(root / "data"), str(root / "reports")]


def _parse_bool_env(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def load_dotenv_file(env_path: str | Path | None = None) -> None:
    """Load key=value pairs from a local .env file without overriding existing environment variables."""
    target = Path(env_path) if env_path else (get_project_root() / ".env")
    if not target.is_file():
        return
    try:
        for line in target.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith("#") or "=" not in stripped:
                continue
            key, val = stripped.split("=", 1)
            key = key.strip()
            val = val.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = val
    except OSError:
        pass


@dataclass
class AssuranceSettings:
    """User-configurable offline thresholds, security policies, and local storage paths."""

    duplicate_hamming_threshold: int = 4
    drift_ks_alpha: float = 0.01
    drift_psi_warn: float = 0.10
    drift_psi_high: float = 0.25
    drift_js_warn: float = 0.10
    inference_max_age_seconds: int = 86400
    audit_db_path: str = str(get_project_root() / "data" / "audit_logs.db")
    reports_dir: str = str(get_project_root() / "reports")
    sample_datasets_dir: str = str(get_project_root() / "data" / "sample_datasets")
    reference_models_dir: str = str(get_project_root() / "data" / "reference_models")
    registry_dir: str = str(get_project_root() / "data" / "registry")
    offline_only_enforced: bool = True
    app_env: str = "development"
    auth_enabled: bool = False
    session_timeout_seconds: int = 1800
    enforce_allowed_dirs: bool = False
    allowed_directories: List[str] = field(default_factory=_default_allowed_dirs)
    max_upload_size_mb: int = 100
    log_level: str = "INFO"
    log_file_path: str = str(get_project_root() / "logs" / "app.log")

    def to_dict(self) -> Dict[str, Any]:
        """Serialize settings to a dictionary."""
        return asdict(self)


def get_settings_path() -> Path:
    """Return path to the local offline settings JSON file."""
    return get_project_root() / "data" / "settings.json"


def load_settings(settings_path: str | Path | None = None) -> AssuranceSettings:
    """Load settings from local JSON + environment profile (development/testing/production)."""
    load_dotenv_file()
    path = Path(settings_path) if settings_path else get_settings_path()
    defaults = AssuranceSettings()
    merged = defaults.to_dict()

    if path.exists():
        raw = safe_read_json(path)
        for key in merged:
            if key in raw:
                merged[key] = raw[key]

    env_profile = os.getenv("AI_ASSURANCE_ENV", merged.get("app_env", "development")).strip().lower()
    if env_profile not in VALID_APP_ENVS:
        env_profile = "development"
    merged["app_env"] = env_profile

    if env_profile == "production":
        merged["auth_enabled"] = _parse_bool_env("AI_ASSURANCE_AUTH_ENABLED", True)
        merged["enforce_allowed_dirs"] = _parse_bool_env("AI_ASSURANCE_ENFORCE_ALLOWED_DIRS", True)
    else:
        merged["auth_enabled"] = _parse_bool_env("AI_ASSURANCE_AUTH_ENABLED", bool(merged.get("auth_enabled", False)))
        merged["enforce_allowed_dirs"] = _parse_bool_env(
            "AI_ASSURANCE_ENFORCE_ALLOWED_DIRS", bool(merged.get("enforce_allowed_dirs", False))
        )

    if os.getenv("AI_ASSURANCE_AUDIT_DB_PATH"):
        merged["audit_db_path"] = os.getenv("AI_ASSURANCE_AUDIT_DB_PATH", merged["audit_db_path"])
    if os.getenv("AI_ASSURANCE_REPORTS_DIR"):
        merged["reports_dir"] = os.getenv("AI_ASSURANCE_REPORTS_DIR", merged["reports_dir"])
    if os.getenv("AI_ASSURANCE_REGISTRY_DIR"):
        merged["registry_dir"] = os.getenv("AI_ASSURANCE_REGISTRY_DIR", merged["registry_dir"])
    if os.getenv("AI_ASSURANCE_ALLOWED_DIRS"):
        dirs = [d.strip() for d in os.getenv("AI_ASSURANCE_ALLOWED_DIRS", "").split(",") if d.strip()]
        if dirs:
            merged["allowed_directories"] = dirs
    if os.getenv("AI_ASSURANCE_SESSION_TIMEOUT"):
        try:
            merged["session_timeout_seconds"] = max(60, int(os.getenv("AI_ASSURANCE_SESSION_TIMEOUT", "1800")))
        except ValueError:
            pass
    if os.getenv("AI_ASSURANCE_LOG_LEVEL"):
        merged["log_level"] = os.getenv("AI_ASSURANCE_LOG_LEVEL", "INFO").upper()

    merged["offline_only_enforced"] = True
    return AssuranceSettings(**merged)


def save_settings(settings: AssuranceSettings, settings_path: str | Path | None = None) -> Path:
    """Persist settings locally as JSON."""
    path = Path(settings_path) if settings_path else get_settings_path()
    payload = settings.to_dict()
    payload["offline_only_enforced"] = True
    return safe_write_json(path, payload)


def _probe_package(module_name: str) -> tuple[bool, str | None]:
    """Check if an optional package is importable without crashing on missing native libs."""
    spec = importlib.util.find_spec(module_name)
    if spec is None:
        return False, None
    try:
        mod = importlib.import_module(module_name)
        return True, getattr(mod, "__version__", "installed")
    except Exception:
        return False, None


def detect_runtime_capabilities() -> RuntimeCapabilities:
    """Probe installed optional ML/CV runtimes cleanly and offline."""
    torch_ok, torch_ver = _probe_package("torch")
    onnx_ok, onnx_ver = _probe_package("onnx")
    ort_ok, ort_ver = _probe_package("onnxruntime")
    cv2_ok, _ = _probe_package("cv2")
    pil_ok, _ = _probe_package("PIL")
    ih_ok, _ = _probe_package("imagehash")
    scipy_ok, _ = _probe_package("scipy")
    crypto_ok, _ = _probe_package("cryptography")

    return RuntimeCapabilities(
        python_version=sys.version.split()[0],
        torch_available=torch_ok,
        torch_version=torch_ver,
        onnx_available=onnx_ok,
        onnx_version=onnx_ver,
        onnxruntime_available=ort_ok,
        onnxruntime_version=ort_ver,
        cv2_available=cv2_ok,
        pil_available=pil_ok,
        imagehash_available=ih_ok,
        scipy_available=scipy_ok,
        cryptography_available=crypto_ok,
    )
