"""File system helpers, path safety guards, and secret redaction utilities."""

from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from modules.schemas import PathSecurityError, ValidationError

IMAGE_EXTENSIONS: Tuple[str, ...] = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff")
MODEL_EXTENSIONS: Tuple[str, ...] = (".onnx", ".pt", ".pth", ".ts", ".torchscript", ".safetensors", ".pkl", ".bin")

_SENSITIVE_KEY_PATTERN = re.compile(
    r"(secret|private[_-]?key|api[_-]?key|password|passwd|token|signing[_-]?key|hmac[_-]?key|pem)",
    re.IGNORECASE,
)
_PEM_BLOCK_PATTERN = re.compile(
    r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----.*?-----END [A-Z0-9 ]*PRIVATE KEY-----",
    re.DOTALL,
)


def get_project_root() -> Path:
    """Return the root directory of the AI Integrity Assurance Layer project."""
    return Path(__file__).resolve().parent.parent


def resolve_safe_path(path_input: str | Path, base_dir: Optional[str | Path] = None, must_exist: bool = False) -> Path:
    """Resolve and normalize a path, optionally enforcing containment within base_dir.

    Raises:
        ValidationError: If path_input is empty or missing when must_exist=True.
        PathSecurityError: If resolved path escapes base_dir.
    """
    if path_input is None or str(path_input).strip() == "":
        raise ValidationError("Path cannot be empty.")

    candidate = Path(path_input).expanduser()
    try:
        resolved = candidate.resolve(strict=False)
    except OSError as exc:
        raise ValidationError(f"Invalid path '{path_input}': {exc}") from exc

    if base_dir is not None:
        base_resolved = Path(base_dir).expanduser().resolve(strict=False)
        try:
            resolved.relative_to(base_resolved)
        except ValueError as exc:
            raise PathSecurityError(
                f"Path '{resolved}' is outside allowed boundary '{base_resolved}'."
            ) from exc

    if must_exist and not resolved.exists():
        raise ValidationError(f"Path does not exist: {resolved}")

    return resolved


def list_files_by_extension(
    root_dir: str | Path,
    extensions: Sequence[str],
    recursive: bool = True,
) -> List[Path]:
    """Return sorted list of files under root_dir matching the given extensions."""
    root = resolve_safe_path(root_dir, must_exist=True)
    if not root.is_dir():
        raise ValidationError(f"Expected directory, got file: {root}")

    ext_set = {e.lower() if e.startswith(".") else f".{e.lower()}" for e in extensions}
    iterator: Iterable[Path] = root.rglob("*") if recursive else root.glob("*")
    files = [p for p in iterator if p.is_file() and p.suffix.lower() in ext_set]
    return sorted(files, key=lambda p: str(p).lower())


def list_image_files(root_dir: str | Path, recursive: bool = True) -> List[Path]:
    """Return sorted image files under root_dir."""
    return list_files_by_extension(root_dir, IMAGE_EXTENSIONS, recursive=recursive)


def format_bytes(size_bytes: int) -> str:
    """Format a byte count into a human-readable string."""
    size = float(max(0, size_bytes))
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if size < 1024.0 or unit == "TB":
            return f"{size:.2f} {unit}" if unit != "B" else f"{int(size)} B"
        size /= 1024.0
    return f"{int(size_bytes)} B"


def safe_read_json(file_path: str | Path) -> Any:
    """Safely parse a JSON file and raise ValidationError on invalid JSON or I/O issues."""
    path = resolve_safe_path(file_path, must_exist=True)
    if not path.is_file():
        raise ValidationError(f"Expected JSON file, got directory: {path}")
    try:
        with path.open("r", encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValidationError(f"Failed to parse JSON file '{path}': {exc}") from exc


def safe_write_json(file_path: str | Path, payload: Any, indent: int = 2) -> Path:
    """Atomically write JSON payload to file_path, creating parent directories if needed."""
    path = resolve_safe_path(file_path, must_exist=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    try:
        with tmp_path.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=indent, ensure_ascii=False)
        tmp_path.replace(path)
    except OSError as exc:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise ValidationError(f"Failed to write JSON file '{path}': {exc}") from exc
    return path


def redact_secrets(value: Any) -> Any:
    """Recursively redact private keys, tokens, and secret-like fields before logging."""
    if isinstance(value, dict):
        sanitized: Dict[str, Any] = {}
        for k, v in value.items():
            key_str = str(k)
            if _SENSITIVE_KEY_PATTERN.search(key_str):
                sanitized[key_str] = "[REDACTED]"
            else:
                sanitized[key_str] = redact_secrets(v)
        return sanitized
    if isinstance(value, list):
        return [redact_secrets(item) for item in value]
    if isinstance(value, tuple):
        return [redact_secrets(item) for item in value]
    if isinstance(value, str):
        return _PEM_BLOCK_PATTERN.sub("[REDACTED_PRIVATE_KEY]", value)
    return value


def validate_path_in_allowed_dirs(
    path_input: str | Path,
    allowed_dirs: Sequence[str | Path],
    must_exist: bool = False,
) -> Path:
    """Resolve path_input and verify it resides inside at least one allowed directory."""
    if not allowed_dirs:
        raise PathSecurityError("No allowed directories configured.")
    resolved = resolve_safe_path(path_input, base_dir=None, must_exist=must_exist)
    for base in allowed_dirs:
        base_resolved = Path(base).expanduser().resolve(strict=False)
        try:
            resolved.relative_to(base_resolved)
            return resolved
        except ValueError:
            continue
    raise PathSecurityError(
        f"Path '{resolved}' is outside configured allowed directories."
    )


def validate_file_extension(
    file_path: str | Path,
    allowed_extensions: Sequence[str],
) -> Path:
    """Validate that a file has an allowed extension."""
    path = Path(file_path)
    allowed = {e.lower() if e.startswith(".") else f".{e.lower()}" for e in allowed_extensions}
    if path.suffix.lower() not in allowed:
        raise ValidationError(
            f"Disallowed file extension '{path.suffix}' for '{path.name}'. Allowed: {sorted(allowed)}"
        )
    return path


def validate_file_size(
    file_path: str | Path,
    max_bytes: int,
) -> int:
    """Validate that an existing file does not exceed max_bytes."""
    path = resolve_safe_path(file_path, must_exist=True)
    size = path.stat().st_size
    if size > max_bytes:
        raise ValidationError(
            f"File '{path.name}' ({format_bytes(size)}) exceeds limit ({format_bytes(max_bytes)})."
        )
    return size


def save_uploaded_bytes_safely(
    filename: str,
    data_bytes: bytes,
    target_dir: str | Path,
    allowed_extensions: Sequence[str],
    max_bytes: int = 100 * 1024 * 1024,
) -> Path:
    """Sanitize filename, validate extension & size, and atomically write uploaded bytes inside target_dir."""
    if len(data_bytes) > max_bytes:
        raise ValidationError(
            f"Uploaded payload ({format_bytes(len(data_bytes))}) exceeds limit ({format_bytes(max_bytes)})."
        )
    base_name = Path(filename).name
    safe_name = re.sub(r"[^A-Za-z0-9._-]", "_", base_name).lstrip(".")
    if not safe_name:
        raise ValidationError("Invalid uploaded filename.")
    validate_file_extension(safe_name, allowed_extensions)

    dest_dir = resolve_safe_path(target_dir, must_exist=False)
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_path = resolve_safe_path(dest_dir / safe_name, base_dir=dest_dir, must_exist=False)
    tmp_path = dest_path.with_suffix(dest_path.suffix + ".tmp")
    try:
        tmp_path.write_bytes(data_bytes)
        tmp_path.replace(dest_path)
    except OSError as exc:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise ValidationError(f"Failed to store uploaded file '{safe_name}': {exc}") from exc
    return dest_path
