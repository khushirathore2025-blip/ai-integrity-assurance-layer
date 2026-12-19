"""Model artifact integrity, fingerprinting, architecture/weight verification, and safe static inspection.

Phase 2B capabilities:
- Cryptographic SHA-256 file hashing and Ed25519 signature verification
- Deterministic model artifact, architecture/configuration, and weight fingerprinting
- Reference fingerprint, config, version, and runtime identity comparison
- Per-tensor SafeTensors SHA-256/shape/dtype/parameter verification without executing weights
- Safe PyTorch/TorchScript ZIP storage & static pickle opcode inspection (never calls pickle.load)
- Runtime-aware ONNX structural/graph/initializer checks (graceful fallback when optional packages are absent)
- Missing, modified, and replaced model artifact classification with expected vs actual evidence
"""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
import pickletools
import struct
from typing import Any, Dict, List, Optional, Tuple
import zipfile

from modules.schemas import (
    Finding,
    ModuleStatus,
    Severity,
    ValidationError,
    VerificationReport,
    new_uuid,
    utc_now_iso,
)
from utils.config import detect_runtime_capabilities
from utils.file_utils import format_bytes, resolve_safe_path, safe_read_json, safe_write_json
from utils.hash_utils import (
    constant_time_compare,
    ed25519_verify_payload,
    sha256_bytes,
    sha256_file,
    sha256_json,
)

# Modules/symbols that indicate arbitrary code execution risk inside pickle payloads
UNSAFE_PICKLE_MODULES = {
    "os",
    "posix",
    "nt",
    "subprocess",
    "commands",
    "pty",
    "socket",
    "http",
    "urllib",
    "marshal",
    "runpy",
    "shutil",
    "ctypes",
    "importlib",
    "sys",
    "webbrowser",
    "ftplib",
    "telnetlib",
}

UNSAFE_PICKLE_CALLABLES = {
    ("builtins", "eval"),
    ("builtins", "exec"),
    ("builtins", "__import__"),
    ("builtins", "compile"),
    ("builtins", "open"),
    ("__builtin__", "eval"),
    ("__builtin__", "exec"),
    ("__builtin__", "__import__"),
    ("__builtin__", "compile"),
    ("__builtin__", "open"),
    ("operator", "attrgetter"),
    ("types", "CodeType"),
    ("types", "FunctionType"),
}

SAFETENSORS_DTYPE_SIZES: Dict[str, int] = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "F8_E4M3": 1,
    "F8_E5M2": 1,
    "U16": 2,
    "I16": 2,
    "F16": 2,
    "BF16": 2,
    "U32": 4,
    "I32": 4,
    "F32": 4,
    "U64": 8,
    "I64": 8,
    "F64": 8,
    "C64": 8,
}


def _make_model_finding(
    category: str,
    title: str,
    description: str,
    severity: Severity,
    affected_artifact: str,
    recommended_action: str,
    expected_value: Any = None,
    actual_value: Any = None,
    evidence: Optional[Dict[str, Any]] = None,
    confidence: Optional[float] = 1.0,
    recommended_disposition: str = "QUARANTINE_AND_VERIFY",
    contributor_id: Optional[str] = None,
) -> Finding:
    """Create a structured Phase 2B Finding with explicit expected/actual evidence fields."""
    ev = dict(evidence or {})
    ev.setdefault("asset_path", affected_artifact)
    if expected_value is not None:
        ev.setdefault("expected_value", expected_value)
    if actual_value is not None:
        ev.setdefault("actual_value", actual_value)
    ev.setdefault("recommended_remediation", recommended_action)

    return Finding(
        finding_id=new_uuid("MD"),
        category=category,
        title=title,
        description=description,
        severity=severity,
        evidence=ev,
        confidence=confidence,
        recommended_action=recommended_action,
        affected_artifact=affected_artifact,
        contributor_id=contributor_id,
        recommended_disposition=recommended_disposition,
    )


def _scan_pickle_bytes_statically(pickle_bytes: bytes, source_label: str) -> Tuple[List[Finding], Dict[str, Any]]:
    """Statically disassemble a pickle stream without executing any opcodes."""
    findings: List[Finding] = []
    dangerous_refs: List[Dict[str, str]] = []
    observed_globals: List[str] = []
    stack_strings: List[str] = []
    opcode_count = 0
    top_level_str_keys: List[str] = []

    try:
        for opcode, arg, pos in pickletools.genops(io.BytesIO(pickle_bytes)):
            opcode_count += 1
            op_name = opcode.name
            if op_name in {"SHORT_BINUNICODE", "BINUNICODE", "UNICODE", "STRING", "BINSTRING", "SHORT_BINSTRING"}:
                if isinstance(arg, str):
                    stack_strings.append(arg)
                    if len(stack_strings) > 8:
                        stack_strings.pop(0)
                    if len(top_level_str_keys) < 64 and len(arg) <= 128:
                        top_level_str_keys.append(arg)
            elif op_name in {"GLOBAL", "INST"} and isinstance(arg, str):
                parts = arg.split(" ", 1) if " " in arg else arg.split(".", 1)
                mod = parts[0] if parts else arg
                attr = parts[1] if len(parts) > 1 else ""
                fq = f"{mod}.{attr}" if attr else mod
                observed_globals.append(fq)
                if mod in UNSAFE_PICKLE_MODULES or (mod, attr) in UNSAFE_PICKLE_CALLABLES:
                    dangerous_refs.append({"opcode": op_name, "symbol": fq, "offset": str(pos)})
            elif op_name == "STACK_GLOBAL":
                if len(stack_strings) >= 2:
                    mod, attr = stack_strings[-2], stack_strings[-1]
                    fq = f"{mod}.{attr}"
                    observed_globals.append(fq)
                    if mod in UNSAFE_PICKLE_MODULES or (mod, attr) in UNSAFE_PICKLE_CALLABLES:
                        dangerous_refs.append({"opcode": op_name, "symbol": fq, "offset": str(pos)})
    except Exception as exc:
        findings.append(
            _make_model_finding(
                category="model_container",
                title="Malformed pickle stream in model artifact",
                description=f"Static pickle disassembly failed for '{source_label}': {exc}",
                severity=Severity.HIGH,
                affected_artifact=source_label,
                recommended_action="Do not load this artifact; verify exporter integrity and re-serialize using SafeTensors or ONNX.",
                expected_value="Valid Python pickle opcode stream",
                actual_value=str(exc),
                evidence={"source": source_label, "error": str(exc)},
                recommended_disposition="REJECT_MALFORMED_ARTIFACT",
            )
        )

    if dangerous_refs:
        findings.append(
            _make_model_finding(
                category="deserialization_security",
                title="Unsafe pickle execution opcodes detected",
                description=(
                    f"Static inspection of '{source_label}' identified {len(dangerous_refs)} "
                    "dangerous module/callable reference(s) capable of arbitrary code execution on load."
                ),
                severity=Severity.CRITICAL,
                affected_artifact=source_label,
                recommended_action="BLOCK deployment immediately. Never call pickle.load() or torch.load() on this artifact; convert verified weights to SafeTensors or ONNX.",
                expected_value="Zero unsafe module/callable opcodes",
                actual_value=[r["symbol"] for r in dangerous_refs[:10]],
                evidence={
                    "source": source_label,
                    "dangerous_references": dangerous_refs[:25],
                    "observed_globals_sample": sorted(set(observed_globals))[:25],
                },
                recommended_disposition="BLOCK_CRITICAL_THREAT",
            )
        )

    return findings, {
        "pickle_opcode_count": opcode_count,
        "unique_globals_count": len(set(observed_globals)),
        "observed_globals": sorted(set(observed_globals))[:50],
        "dangerous_references_count": len(dangerous_refs),
        "literal_strings_sample": top_level_str_keys[:30],
    }


def _inspect_safetensors(model_path: Path) -> Tuple[List[Finding], Dict[str, Any]]:
    """Safely inspect SafeTensors metadata, tensor shapes/dtypes, and per-tensor SHA-256 digests."""
    findings: List[Finding] = []
    file_size = model_path.stat().st_size
    if file_size < 8:
        findings.append(
            _make_model_finding(
                category="model_container",
                title="Truncated SafeTensors file",
                description="SafeTensors file is smaller than the required 8-byte header length prefix.",
                severity=Severity.HIGH,
                affected_artifact=str(model_path),
                recommended_action="Re-export or replace the corrupted SafeTensors model file.",
                expected_value=">= 8 bytes header length prefix",
                actual_value=f"{file_size} bytes",
                evidence={"size_bytes": file_size},
                recommended_disposition="REJECT_MALFORMED_ARTIFACT",
            )
        )
        return findings, {"safetensors_valid": False}

    with model_path.open("rb") as handle:
        header_len = struct.unpack("<Q", handle.read(8))[0]
        if header_len == 0 or header_len > min(100 * 1024 * 1024, file_size - 8):
            findings.append(
                _make_model_finding(
                    category="model_container",
                    title="Invalid SafeTensors header size",
                    description=f"Declared header length ({header_len} bytes) is invalid for file size ({file_size} bytes).",
                    severity=Severity.HIGH,
                    affected_artifact=str(model_path),
                    recommended_action="Verify file integrity; artifact may be truncated or malformed.",
                    expected_value=f"1 <= header_len <= {max(1, file_size - 8)}",
                    actual_value=header_len,
                    evidence={"header_len": header_len, "file_size": file_size},
                    recommended_disposition="REJECT_MALFORMED_ARTIFACT",
                )
            )
            return findings, {"safetensors_valid": False}
        header_bytes = handle.read(header_len)

        try:
            header = json.loads(header_bytes.decode("utf-8"))
            if not isinstance(header, dict):
                raise ValueError("SafeTensors header JSON must be an object.")
        except Exception as exc:
            findings.append(
                _make_model_finding(
                    category="model_container",
                    title="Corrupted SafeTensors JSON header",
                    description=f"Failed to decode SafeTensors metadata header: {exc}",
                    severity=Severity.HIGH,
                    affected_artifact=str(model_path),
                    recommended_action="Re-export the model in SafeTensors format.",
                    expected_value="Valid UTF-8 JSON SafeTensors header",
                    actual_value=str(exc),
                    evidence={"error": str(exc)},
                    recommended_disposition="REJECT_MALFORMED_ARTIFACT",
                )
            )
            return findings, {"safetensors_valid": False}

        data_offset_base = 8 + header_len
        data_region_size = file_size - data_offset_base
        tensor_count = 0
        total_params = 0
        total_weight_bytes = 0
        invalid_offsets: List[str] = []
        overlapping_ranges: List[str] = []
        byte_intervals: List[Tuple[int, int, str]] = []
        tensors_meta: Dict[str, Dict[str, Any]] = {}

        for key in sorted(k for k in header.keys() if k != "__metadata__"):
            val = header[key]
            tensor_count += 1
            if not isinstance(val, dict):
                invalid_offsets.append(key)
                continue
            offsets = val.get("data_offsets")
            dtype = str(val.get("dtype", "UNKNOWN"))
            shape = val.get("shape")
            if not isinstance(offsets, list) or len(offsets) != 2:
                invalid_offsets.append(key)
                continue
            try:
                start, end = int(offsets[0]), int(offsets[1])
            except (TypeError, ValueError):
                invalid_offsets.append(key)
                continue

            if start < 0 or end < start or end > data_region_size:
                invalid_offsets.append(key)
                continue

            byte_len = end - start
            num_elems = 1
            if isinstance(shape, list):
                for dim in shape:
                    num_elems *= max(0, int(dim))
            else:
                shape = []
                num_elems = 0

            expected_elem_size = SAFETENSORS_DTYPE_SIZES.get(dtype)
            if expected_elem_size is not None and num_elems * expected_elem_size != byte_len:
                invalid_offsets.append(key)
                continue

            byte_intervals.append((start, end, key))
            total_params += num_elems
            total_weight_bytes += byte_len

            # Stream-hash tensor data slice safely without holding whole model in RAM
            handle.seek(data_offset_base + start)
            remaining = byte_len
            t_digest = hashlib.sha256()
            while remaining > 0:
                chunk = handle.read(min(1024 * 1024, remaining))
                if not chunk:
                    break
                t_digest.update(chunk)
                remaining -= len(chunk)

            tensors_meta[key] = {
                "dtype": dtype,
                "shape": [int(d) for d in shape],
                "num_params": num_elems,
                "byte_len": byte_len,
                "sha256": t_digest.hexdigest(),
            }

        byte_intervals.sort(key=lambda item: (item[0], item[1]))
        for idx in range(1, len(byte_intervals)):
            prev_s, prev_e, prev_k = byte_intervals[idx - 1]
            cur_s, cur_e, cur_k = byte_intervals[idx]
            if cur_s < prev_e:
                overlapping_ranges.append(f"{prev_k} overlaps {cur_k}")

    if invalid_offsets:
        findings.append(
            _make_model_finding(
                category="model_container",
                title="Out-of-bounds or size-mismatched SafeTensors tensor offsets",
                description=f"{len(invalid_offsets)} tensor(s) declare invalid offsets or byte lengths inconsistent with dtype/shape.",
                severity=Severity.HIGH,
                affected_artifact=str(model_path),
                recommended_action="Reject truncated or tampered SafeTensors weights.",
                expected_value="Valid non-negative tensor offsets matching shape*dtype",
                actual_value=invalid_offsets[:20],
                evidence={"tensors": invalid_offsets[:20], "data_region_size": data_region_size},
                recommended_disposition="REJECT_MALFORMED_ARTIFACT",
            )
        )

    if overlapping_ranges:
        findings.append(
            _make_model_finding(
                category="model_container",
                title="Overlapping SafeTensors tensor byte ranges",
                description="SafeTensors header declares overlapping tensor slices, indicating malformed or manipulated metadata.",
                severity=Severity.HIGH,
                affected_artifact=str(model_path),
                recommended_action="Reject artifact and re-export clean SafeTensors weights.",
                expected_value="Disjoint tensor byte intervals",
                actual_value=overlapping_ranges[:10],
                evidence={"overlaps": overlapping_ranges[:20]},
                recommended_disposition="REJECT_MALFORMED_ARTIFACT",
            )
        )

    raw_meta = header.get("__metadata__")
    metadata_dict: Dict[str, Any] = raw_meta if isinstance(raw_meta, dict) else {}
    arch_descriptor = {
        "format": "safetensors",
        "metadata": metadata_dict,
        "tensor_schema": {
            k: {"dtype": v["dtype"], "shape": v["shape"], "num_params": v["num_params"]}
            for k, v in tensors_meta.items()
        },
    }
    weights_sha256 = sha256_json(tensors_meta) if tensors_meta else None
    architecture_sha256 = sha256_json(arch_descriptor)

    return findings, {
        "safetensors_valid": len(invalid_offsets) == 0 and len(overlapping_ranges) == 0,
        "tensor_count": tensor_count,
        "total_parameter_count": total_params,
        "total_weight_bytes": total_weight_bytes,
        "metadata": metadata_dict,
        "metadata_keys": sorted(metadata_dict.keys()),
        "model_version": str(metadata_dict.get("version") or metadata_dict.get("model_version") or "") or None,
        "architecture_name": str(metadata_dict.get("architecture") or metadata_dict.get("arch") or "") or None,
        "architecture_sha256": architecture_sha256,
        "weights_sha256": weights_sha256,
        "tensors": tensors_meta,
    }


def _inspect_pytorch_zip(model_path: Path) -> Tuple[List[Finding], Dict[str, Any], List[str]]:
    """Safely inspect PyTorch/TorchScript ZIP archives without unpickling/executing code."""
    findings: List[Finding] = []
    notes: List[str] = []
    metrics: Dict[str, Any] = {"container_type": "zip_archive"}

    try:
        with zipfile.ZipFile(model_path, "r") as zf:
            infos = zf.infolist()
            names = [info.filename for info in infos]
            metrics["archive_entries_count"] = len(names)
            pkl_entries = [n for n in names if n.endswith(".pkl")]
            if not pkl_entries:
                notes.append("ZIP archive contains no .pkl entries.")

            pickle_scans: Dict[str, Any] = {}
            all_globals: set[str] = set()
            for entry in pkl_entries:
                pkl_bytes = zf.read(entry)
                pkl_findings, pkl_metrics = _scan_pickle_bytes_statically(pkl_bytes, f"{model_path.name}!/{entry}")
                findings.extend(pkl_findings)
                pickle_scans[entry] = pkl_metrics
                all_globals.update(pkl_metrics.get("observed_globals", []))

            # Hash storage tensors & TorchScript code entries safely from ZIP stream
            storage_entries: Dict[str, Dict[str, Any]] = {}
            code_entries: Dict[str, str] = {}
            total_weight_bytes = 0
            version_str: Optional[str] = None
            config_dict: Dict[str, Any] = {}

            for info in sorted(infos, key=lambda item: item.filename):
                fname = info.filename
                if fname.endswith("/"):
                    continue
                if "/data/" in fname and not fname.endswith(".pkl"):
                    raw = zf.read(fname)
                    total_weight_bytes += len(raw)
                    storage_entries[fname] = {
                        "byte_len": len(raw),
                        "sha256": sha256_bytes(raw),
                    }
                elif "/code/" in fname and fname.endswith(".py"):
                    code_entries[fname] = sha256_bytes(zf.read(fname))
                elif fname.endswith("/version") or fname == "version":
                    try:
                        version_str = zf.read(fname).decode("utf-8", errors="replace").strip()
                    except Exception:
                        pass
                elif fname.endswith("config.json") or fname.endswith("metadata.json"):
                    try:
                        parsed_cfg = json.loads(zf.read(fname).decode("utf-8"))
                        if isinstance(parsed_cfg, dict):
                            config_dict.update(parsed_cfg)
                    except Exception:
                        pass

            arch_descriptor = {
                "format": "pytorch_zip",
                "archive_version": version_str,
                "pkl_entries": sorted(pkl_entries),
                "observed_globals": sorted(all_globals),
                "storage_layout": {k: v["byte_len"] for k, v in storage_entries.items()},
                "torchscript_code_hashes": code_entries,
                "config": config_dict,
            }

            metrics.update(
                {
                    "pickle_scans": pickle_scans,
                    "archive_format_version": version_str,
                    "model_version": str(config_dict.get("version") or config_dict.get("model_version") or version_str or "") or None,
                    "storage_tensor_count": len(storage_entries),
                    "total_weight_bytes": total_weight_bytes,
                    "storage_entries": storage_entries,
                    "torchscript_code_files": sorted(code_entries.keys()),
                    "metadata": config_dict,
                    "architecture_sha256": sha256_json(arch_descriptor),
                    "weights_sha256": sha256_json(storage_entries) if storage_entries else sha256_json(
                        {e: pickle_scans[e]["pickle_opcode_count"] for e in sorted(pickle_scans)}
                    ),
                }
            )
    except zipfile.BadZipFile as exc:
        findings.append(
            _make_model_finding(
                category="model_container",
                title="Corrupted PyTorch/TorchScript ZIP archive",
                description=f"Archive could not be read cleanly: {exc}",
                severity=Severity.HIGH,
                affected_artifact=str(model_path),
                recommended_action="Re-export or re-download the model checkpoint.",
                expected_value="Valid PyTorch ZIP archive",
                actual_value=str(exc),
                evidence={"error": str(exc)},
                recommended_disposition="REJECT_MALFORMED_ARTIFACT",
            )
        )

    return findings, metrics, notes


def _inspect_onnx(model_path: Path, onnx_available: bool, ort_available: bool) -> Tuple[List[Finding], Dict[str, Any], List[str]]:
    """Inspect ONNX artifact using optional onnx/onnxruntime if present, or safe structural check."""
    findings: List[Finding] = []
    notes: List[str] = []
    metrics: Dict[str, Any] = {
        "onnx_runtime_checked": False,
        "ort_session_checked": False,
    }

    raw_size = model_path.stat().st_size
    if raw_size == 0:
        findings.append(
            _make_model_finding(
                category="model_container",
                title="Empty ONNX model file",
                description="ONNX file is 0 bytes.",
                severity=Severity.HIGH,
                affected_artifact=str(model_path),
                recommended_action="Provide a valid exported ONNX model file.",
                expected_value="> 0 bytes ONNX protobuf",
                actual_value="0 bytes",
                evidence={"size_bytes": 0},
                recommended_disposition="REJECT_MALFORMED_ARTIFACT",
            )
        )
        return findings, metrics, notes

    if onnx_available:
        try:
            import onnx  # type: ignore

            model = onnx.load(str(model_path))
            onnx.checker.check_model(model)
            opsets = [f"{op.domain or 'ai.onnx'}:v{op.version}" for op in model.opset_import]
            custom_domains = [op.domain for op in model.opset_import if op.domain not in ("", "ai.onnx", "ai.onnx.ml")]

            initializers: Dict[str, Dict[str, Any]] = {}
            total_params = 0
            total_weight_bytes = 0
            for init in sorted(model.graph.initializer, key=lambda x: x.name):
                shape = [int(d) for d in init.dims]
                num_elems = 1
                for d in shape:
                    num_elems *= max(0, d)
                raw = init.raw_data if init.raw_data else b""
                total_params += num_elems
                total_weight_bytes += len(raw)
                initializers[init.name] = {
                    "dtype": str(init.data_type),
                    "shape": shape,
                    "num_params": num_elems,
                    "byte_len": len(raw),
                    "sha256": sha256_bytes(raw),
                }

            op_hist: Dict[str, int] = {}
            for node in model.graph.node:
                op_hist[node.op_type] = op_hist.get(node.op_type, 0) + 1

            meta_props = {p.key: p.value for p in model.metadata_props}
            arch_descriptor = {
                "format": "onnx",
                "ir_version": int(model.ir_version),
                "producer_name": model.producer_name,
                "producer_version": model.producer_version,
                "model_version": int(model.model_version),
                "opsets": opsets,
                "node_count": len(model.graph.node),
                "op_histogram": op_hist,
                "inputs": [i.name for i in model.graph.input],
                "outputs": [o.name for o in model.graph.output],
                "metadata": meta_props,
            }

            metrics.update(
                {
                    "onnx_runtime_checked": True,
                    "ir_version": int(model.ir_version),
                    "producer_name": model.producer_name,
                    "model_version": str(model.model_version),
                    "opsets": opsets,
                    "node_count": len(model.graph.node),
                    "tensor_count": len(initializers),
                    "total_parameter_count": total_params,
                    "total_weight_bytes": total_weight_bytes,
                    "tensors": initializers,
                    "metadata": meta_props,
                    "architecture_sha256": sha256_json(arch_descriptor),
                    "weights_sha256": sha256_json(initializers) if initializers else None,
                }
            )
            if custom_domains:
                findings.append(
                    _make_model_finding(
                        category="model_supply_chain",
                        title="Custom ONNX operator domains detected",
                        description=f"Model imports non-standard ONNX operator domain(s): {', '.join(custom_domains)}.",
                        severity=Severity.MEDIUM,
                        affected_artifact=str(model_path),
                        recommended_action="Verify custom operator libraries are signed and approved before execution.",
                        expected_value=["", "ai.onnx", "ai.onnx.ml"],
                        actual_value=custom_domains,
                        evidence={"custom_domains": custom_domains, "opsets": opsets},
                        recommended_disposition="AUDIT_CUSTOM_OPS",
                    )
                )
        except Exception as exc:
            findings.append(
                _make_model_finding(
                    category="model_container",
                    title="ONNX model validation failed",
                    description=f"onnx.checker reported an invalid model graph: {exc}",
                    severity=Severity.HIGH,
                    affected_artifact=str(model_path),
                    recommended_action="Re-export and validate the ONNX computation graph.",
                    expected_value="Valid ONNX computation graph",
                    actual_value=str(exc),
                    evidence={"error": str(exc)},
                    recommended_disposition="REJECT_MALFORMED_ARTIFACT",
                )
            )
    else:
        notes.append(
            "Optional package 'onnx' is not installed; ONNX graph & initializer weight checks are unavailable (file SHA-256 and structural byte checks completed)."
        )

    if ort_available:
        try:
            import onnxruntime as ort  # type: ignore

            sess = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
            metrics["ort_session_checked"] = True
            metrics["ort_inputs"] = [{"name": i.name, "shape": i.shape, "type": i.type} for i in sess.get_inputs()]
            metrics["ort_outputs"] = [{"name": o.name, "shape": o.shape, "type": o.type} for o in sess.get_outputs()]
        except Exception as exc:
            findings.append(
                _make_model_finding(
                    category="runtime_integrity",
                    title="ONNX Runtime session initialization failed",
                    description=f"onnxruntime failed to instantiate CPU session: {exc}",
                    severity=Severity.HIGH,
                    affected_artifact=str(model_path),
                    recommended_action="Verify ONNX opset compatibility and artifact integrity before deployment.",
                    expected_value="Clean ONNX Runtime CPUExecutionProvider session load",
                    actual_value=str(exc),
                    evidence={"error": str(exc)},
                    recommended_disposition="REJECT_UNLOADABLE_MODEL",
                )
            )
    else:
        notes.append(
            "Optional package 'onnxruntime' is not installed; ONNX Runtime session load check is unavailable."
        )

    return findings, metrics, notes


def generate_model_fingerprint(
    model_path: str | Path,
    contributor_id: str = "model-publisher",
    model_version: Optional[str] = None,
    config_metadata: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Generate a deterministic, structured Phase 2B model artifact/architecture/weight fingerprint.

    Safe to call on untrusted files: never executes pickle.load() or torch.load().
    """
    path = resolve_safe_path(model_path, must_exist=True)
    if not path.is_file():
        raise ValidationError(f"Model path must be a file: {path}")

    caps = detect_runtime_capabilities()
    suffix = path.suffix.lower()
    actual_sha256 = sha256_file(path)
    size_bytes = path.stat().st_size

    fp_metrics: Dict[str, Any] = {}
    if suffix == ".safetensors":
        _, fp_metrics = _inspect_safetensors(path)
        container_type = "safetensors"
    elif suffix in {".pt", ".pth", ".ts", ".torchscript", ".pkl", ".bin"}:
        if zipfile.is_zipfile(path):
            _, fp_metrics, _ = _inspect_pytorch_zip(path)
            container_type = "zip_archive"
        else:
            container_type = "raw_pickle_or_binary"
            if suffix == ".pkl" or path.read_bytes()[:2] in {b"\x80\x02", b"\x80\x03", b"\x80\x04", b"\x80\x05"}:
                _, pkl_metrics = _scan_pickle_bytes_statically(path.read_bytes(), path.name)
                fp_metrics = {
                    "pickle_scans": {path.name: pkl_metrics},
                    "architecture_sha256": sha256_json({"format": "pickle", "globals": pkl_metrics.get("observed_globals", [])}),
                    "weights_sha256": actual_sha256,
                }
    elif suffix == ".onnx":
        _, fp_metrics, _ = _inspect_onnx(path, caps.onnx_available, False)
        container_type = "onnx"
    else:
        container_type = "unrecognized_extension"

    merged_config = dict(fp_metrics.get("metadata") or {})
    if config_metadata:
        merged_config.update(config_metadata)

    resolved_version = model_version or fp_metrics.get("model_version")
    arch_sha = fp_metrics.get("architecture_sha256")
    weights_sha = fp_metrics.get("weights_sha256")

    core = {
        "model_name": path.name,
        "extension": suffix,
        "container_type": container_type,
        "size_bytes": size_bytes,
        "sha256": actual_sha256,
        "model_version": resolved_version,
        "architecture_sha256": arch_sha,
        "weights_sha256": weights_sha,
        "config": merged_config,
    }
    fingerprint_sha256 = sha256_json(core)

    return {
        **core,
        "fingerprint_sha256": fingerprint_sha256,
        "contributor_id": contributor_id,
        "generated_at_utc": utc_now_iso(),
        "tensor_count": fp_metrics.get("tensor_count", fp_metrics.get("storage_tensor_count")),
        "total_parameter_count": fp_metrics.get("total_parameter_count"),
        "total_weight_bytes": fp_metrics.get("total_weight_bytes"),
        "tensors": fp_metrics.get("tensors"),
        "storage_entries": fp_metrics.get("storage_entries"),
        "torchscript_code_files": fp_metrics.get("torchscript_code_files"),
    }


def save_model_fingerprint(
    fingerprint: Dict[str, Any],
    output_path: str | Path,
) -> Path:
    """Persist a model fingerprint dictionary to a JSON baseline file."""
    return safe_write_json(output_path, fingerprint)


def register_model_fingerprint(
    model_path: str | Path,
    output_path: Optional[str | Path] = None,
    contributor_id: str = "model-publisher",
    model_version: Optional[str] = None,
    config_metadata: Optional[Dict[str, Any]] = None,
    audit_logger: Optional[Any] = None,
) -> Dict[str, Any]:
    """Generate a model fingerprint, optionally persist it, and log MODEL_FINGERPRINT_CREATED."""
    fp = generate_model_fingerprint(
        model_path=model_path,
        contributor_id=contributor_id,
        model_version=model_version,
        config_metadata=config_metadata,
    )
    saved_path: Optional[str] = None
    if output_path is not None:
        saved_path = str(save_model_fingerprint(fp, output_path))
    if audit_logger is not None:
        audit_logger.log_event(
            event_type="MODEL_FINGERPRINT_CREATED",
            module="model_integrity",
            actor=contributor_id,
            target_artifact=str(model_path),
            artifact_sha256=fp.get("sha256"),
            status="PASS",
            severity=Severity.INFO,
            summary=f"Created model fingerprint {fp['fingerprint_sha256'][:12]}... for {fp['model_name']}.",
            details={
                "fingerprint_sha256": fp["fingerprint_sha256"],
                "architecture_sha256": fp.get("architecture_sha256"),
                "weights_sha256": fp.get("weights_sha256"),
                "saved_path": saved_path,
            },
        )
    return fp


def build_model_attestation_payload(
    model_path: str | Path,
    contributor_id: str = "model-publisher",
    model_format: Optional[str] = None,
) -> Dict[str, Any]:
    """Create canonical model metadata payload used for offline Ed25519 signing/verification."""
    path = resolve_safe_path(model_path, must_exist=True)
    digest = sha256_file(path)
    return {
        "model_name": path.name,
        "model_format": model_format or path.suffix.lstrip(".").lower(),
        "sha256": digest,
        "size_bytes": path.stat().st_size,
        "contributor_id": contributor_id,
    }


def _resolve_reference_fingerprint(
    path: Path,
    expected_fingerprint: Optional[Dict[str, Any]],
    reference_fingerprint_path: Optional[str | Path],
) -> Optional[Dict[str, Any]]:
    if expected_fingerprint is not None:
        return expected_fingerprint
    if not reference_fingerprint_path:
        return None
    raw = safe_read_json(reference_fingerprint_path)
    if not isinstance(raw, dict):
        raise ValidationError("Reference fingerprint JSON must be an object.")
    if "fingerprint_sha256" in raw or "sha256" in raw:
        return raw
    if path.name in raw and isinstance(raw[path.name], dict):
        return raw[path.name]
    if "models" in raw and isinstance(raw["models"], dict) and path.name in raw["models"]:
        return raw["models"][path.name]
    return None


def _compare_fingerprints(
    path: Path,
    actual_fp: Dict[str, Any],
    ref_fp: Dict[str, Any],
) -> Tuple[List[Finding], Dict[str, Any]]:
    """Compare actual model fingerprint against reference fingerprint across artifact, arch, and weights."""
    findings: List[Finding] = []
    comparison: Dict[str, Any] = {
        "fingerprint_matched": True,
        "replacement_detected": False,
        "architecture_matched": True,
        "weights_matched": True,
        "config_matched": True,
    }

    exp_sha = str(ref_fp.get("sha256") or "").strip().lower()
    act_sha = str(actual_fp.get("sha256") or "").strip().lower()
    exp_size = ref_fp.get("size_bytes")
    act_size = actual_fp.get("size_bytes")
    exp_fp_sha = str(ref_fp.get("fingerprint_sha256") or "").strip().lower()
    act_fp_sha = str(actual_fp.get("fingerprint_sha256") or "").strip().lower()

    if exp_fp_sha and act_fp_sha and not constant_time_compare(act_fp_sha, exp_fp_sha):
        comparison["fingerprint_matched"] = False
        findings.append(
            _make_model_finding(
                category="model_fingerprint",
                title="Model composite fingerprint mismatch",
                description="Current model fingerprint does not match the reference fingerprint baseline.",
                severity=Severity.CRITICAL,
                affected_artifact=str(path),
                recommended_action="Quarantine artifact and compare artifact SHA-256, architecture, and weight metadata against trusted registry.",
                expected_value=exp_fp_sha,
                actual_value=act_fp_sha,
                evidence={"expected_fingerprint_sha256": exp_fp_sha, "actual_fingerprint_sha256": act_fp_sha},
                recommended_disposition="QUARANTINE_AND_AUDIT",
            )
        )

    # Distinguish artifact replacement vs in-place modification
    exp_arch = ref_fp.get("architecture_sha256")
    act_arch = actual_fp.get("architecture_sha256")
    exp_w = ref_fp.get("weights_sha256")
    act_w = actual_fp.get("weights_sha256")

    size_changed = exp_size is not None and int(exp_size) != int(act_size)
    arch_changed = bool(exp_arch and act_arch and not constant_time_compare(str(act_arch), str(exp_arch)))
    weights_changed = bool(exp_w and act_w and not constant_time_compare(str(act_w), str(exp_w)))

    if exp_sha and not constant_time_compare(act_sha, exp_sha):
        if size_changed and arch_changed:
            comparison["replacement_detected"] = True
            findings.append(
                _make_model_finding(
                    category="artifact_replacement",
                    title="Model artifact replacement detected",
                    description=(
                        f"Model '{path.name}' differs in SHA-256, file size ({exp_size} -> {act_size} B), "
                        "and architecture fingerprint, indicating the artifact was replaced."
                    ),
                    severity=Severity.CRITICAL,
                    affected_artifact=str(path),
                    recommended_action="Block deployment immediately and restore signed artifact from immutable model registry.",
                    expected_value={"sha256": exp_sha, "size_bytes": exp_size, "architecture_sha256": exp_arch},
                    actual_value={"sha256": act_sha, "size_bytes": act_size, "architecture_sha256": act_arch},
                    recommended_disposition="BLOCK_REPLACED_ARTIFACT",
                )
            )
        elif weights_changed and not arch_changed:
            findings.append(
                _make_model_finding(
                    category="weight_integrity",
                    title="Model weights modified while architecture remained unchanged",
                    description="Artifact and weight digests changed even though architecture schema matches reference baseline.",
                    severity=Severity.CRITICAL,
                    affected_artifact=str(path),
                    recommended_action="Reject modified weights; inspect per-tensor diffs and contributor pipeline for unauthorized fine-tuning or weight poisoning.",
                    expected_value={"weights_sha256": exp_w},
                    actual_value={"weights_sha256": act_w},
                    recommended_disposition="BLOCK_MODIFIED_WEIGHTS",
                )
            )

    if arch_changed:
        comparison["architecture_matched"] = False
        findings.append(
            _make_model_finding(
                category="architecture_integrity",
                title="Model architecture fingerprint mismatch",
                description="Structural layer/metadata/schema fingerprint differs from expected baseline.",
                severity=Severity.HIGH,
                affected_artifact=str(path),
                recommended_action="Verify model architecture export and reject unauthorized layer or schema changes.",
                expected_value=exp_arch,
                actual_value=act_arch,
                recommended_disposition="QUARANTINE_ARCHITECTURE_DRIFT",
            )
        )

    # Config / Metadata diff
    exp_cfg = ref_fp.get("config") or {}
    act_cfg = actual_fp.get("config") or {}
    if isinstance(exp_cfg, dict) and isinstance(act_cfg, dict) and exp_cfg != act_cfg:
        comparison["config_matched"] = False
        changed_keys = sorted(
            {k for k in set(exp_cfg) | set(act_cfg) if exp_cfg.get(k) != act_cfg.get(k)}
        )
        findings.append(
            _make_model_finding(
                category="configuration_integrity",
                title="Model metadata/configuration mismatch",
                description=f"Model configuration differs across {len(changed_keys)} key(s): {', '.join(changed_keys[:10])}.",
                severity=Severity.HIGH if any(k in {"architecture", "arch", "num_classes", "classes"} for k in changed_keys) else Severity.MEDIUM,
                affected_artifact=str(path),
                recommended_action="Reconcile model configuration and metadata fields with the approved training manifest.",
                expected_value=exp_cfg,
                actual_value=act_cfg,
                evidence={"changed_keys": changed_keys},
                recommended_disposition="REVIEW_CONFIGURATION_DRIFT",
            )
        )

    # Version consistency
    exp_ver = ref_fp.get("model_version")
    act_ver = actual_fp.get("model_version")
    if exp_ver is not None and str(exp_ver) != str(act_ver):
        findings.append(
            _make_model_finding(
                category="version_consistency",
                title="Model version mismatch",
                description=f"Expected model version '{exp_ver}', found '{act_ver}'.",
                severity=Severity.HIGH,
                affected_artifact=str(path),
                recommended_action="Verify model release tag and prevent unintended version downgrade or substitution.",
                expected_value=exp_ver,
                actual_value=act_ver,
                recommended_disposition="VERIFY_MODEL_VERSION",
            )
        )

    # Detailed tensor-level weight comparison (SafeTensors / ONNX initializers)
    exp_tensors = ref_fp.get("tensors")
    act_tensors = actual_fp.get("tensors")
    if isinstance(exp_tensors, dict) and isinstance(act_tensors, dict):
        exp_keys = set(exp_tensors.keys())
        act_keys = set(act_tensors.keys())
        missing_params = sorted(exp_keys - act_keys)
        unexpected_params = sorted(act_keys - exp_keys)
        shape_dtype_diffs: List[Dict[str, Any]] = []
        hash_diffs: List[Dict[str, Any]] = []

        for k in sorted(exp_keys & act_keys):
            et, at = exp_tensors[k], act_tensors[k]
            if et.get("shape") != at.get("shape") or et.get("dtype") != at.get("dtype"):
                shape_dtype_diffs.append(
                    {
                        "tensor": k,
                        "expected": {"shape": et.get("shape"), "dtype": et.get("dtype")},
                        "actual": {"shape": at.get("shape"), "dtype": at.get("dtype")},
                    }
                )
            elif et.get("sha256") and at.get("sha256") and et["sha256"] != at["sha256"]:
                hash_diffs.append(
                    {
                        "tensor": k,
                        "expected_sha256": et["sha256"],
                        "actual_sha256": at["sha256"],
                    }
                )

        if missing_params:
            comparison["weights_matched"] = False
            findings.append(
                _make_model_finding(
                    category="weight_integrity",
                    title="Missing model parameters detected",
                    description=f"{len(missing_params)} expected tensor(s) are missing from model weights.",
                    severity=Severity.CRITICAL,
                    affected_artifact=str(path),
                    recommended_action="Reject incomplete checkpoint; restore full state dictionary.",
                    expected_value=sorted(exp_keys)[:20],
                    actual_value=missing_params[:20],
                    evidence={"missing_tensors": missing_params[:30], "count": len(missing_params)},
                    recommended_disposition="REJECT_INCOMPLETE_WEIGHTS",
                )
            )
        if unexpected_params:
            comparison["weights_matched"] = False
            findings.append(
                _make_model_finding(
                    category="weight_integrity",
                    title="Unexpected model parameters detected",
                    description=f"Model contains {len(unexpected_params)} unexpected tensor(s) absent from reference baseline.",
                    severity=Severity.HIGH,
                    affected_artifact=str(path),
                    recommended_action="Inspect unexpected layers/parameters for backdoor heads or unauthorized modifications.",
                    expected_value=sorted(exp_keys)[:20],
                    actual_value=unexpected_params[:20],
                    evidence={"unexpected_tensors": unexpected_params[:30], "count": len(unexpected_params)},
                    recommended_disposition="QUARANTINE_UNEXPECTED_PARAMS",
                )
            )
        if shape_dtype_diffs:
            comparison["weights_matched"] = False
            findings.append(
                _make_model_finding(
                    category="weight_integrity",
                    title="Tensor shape or dtype mismatch",
                    description=f"{len(shape_dtype_diffs)} tensor(s) changed shape or dtype compared to baseline.",
                    severity=Severity.CRITICAL,
                    affected_artifact=str(path),
                    recommended_action="Reject altered checkpoint and verify model architecture compatibility.",
                    expected_value=[d["expected"] for d in shape_dtype_diffs[:5]],
                    actual_value=[d["actual"] for d in shape_dtype_diffs[:5]],
                    evidence={"diffs": shape_dtype_diffs[:25]},
                    recommended_disposition="REJECT_ALTERED_TENSORS",
                )
            )
        if hash_diffs:
            comparison["weights_matched"] = False
            findings.append(
                _make_model_finding(
                    category="weight_integrity",
                    title="Per-tensor weight digest mismatch",
                    description=f"{len(hash_diffs)} tensor(s) have modified weight values compared to reference SHA-256 digests.",
                    severity=Severity.CRITICAL,
                    affected_artifact=str(path),
                    recommended_action="Do not deploy modified weights without verified retraining provenance.",
                    expected_value=[d["expected_sha256"] for d in hash_diffs[:5]],
                    actual_value=[d["actual_sha256"] for d in hash_diffs[:5]],
                    evidence={"modified_tensors": hash_diffs[:25], "count": len(hash_diffs)},
                    recommended_disposition="BLOCK_MODIFIED_WEIGHTS",
                )
            )

    exp_param_total = ref_fp.get("total_parameter_count")
    act_param_total = actual_fp.get("total_parameter_count")
    if exp_param_total is not None and act_param_total is not None and int(exp_param_total) != int(act_param_total):
        comparison["weights_matched"] = False
        findings.append(
            _make_model_finding(
                category="weight_integrity",
                title="Total parameter count mismatch",
                description=f"Expected {exp_param_total} total parameters, found {act_param_total}.",
                severity=Severity.CRITICAL,
                affected_artifact=str(path),
                recommended_action="Reject model checkpoint due to altered parameter count.",
                expected_value=exp_param_total,
                actual_value=act_param_total,
                recommended_disposition="REJECT_ALTERED_TENSORS",
            )
        )

    # PyTorch ZIP storage-entry comparison
    exp_storage = ref_fp.get("storage_entries")
    act_storage = actual_fp.get("storage_entries")
    if isinstance(exp_storage, dict) and isinstance(act_storage, dict) and exp_storage != act_storage:
        comparison["weights_matched"] = False
        findings.append(
            _make_model_finding(
                category="weight_integrity",
                title="PyTorch storage entry checksum mismatch",
                description="One or more tensor storage blobs inside the PyTorch ZIP archive differ from baseline.",
                severity=Severity.CRITICAL,
                affected_artifact=str(path),
                recommended_action="Reject tampered PyTorch archive and re-verify against signed checkpoint.",
                expected_value=sorted(exp_storage.keys())[:10],
                actual_value=sorted(act_storage.keys())[:10],
                recommended_disposition="BLOCK_MODIFIED_WEIGHTS",
            )
        )

    return findings, comparison


def _verify_runtime_identity(
    path: Path,
    actual_fp: Dict[str, Any],
    runtime_metadata: Dict[str, Any],
) -> Tuple[List[Finding], Dict[str, Any]]:
    """Verify loaded runtime model identity/config against on-disk verified model fingerprint."""
    findings: List[Finding] = []
    status_info: Dict[str, Any] = {"runtime_identity_matched": True}

    rt_sha = str(runtime_metadata.get("loaded_sha256") or runtime_metadata.get("sha256") or "").strip().lower()
    if rt_sha and not constant_time_compare(rt_sha, actual_fp["sha256"]):
        status_info["runtime_identity_matched"] = False
        findings.append(
            _make_model_finding(
                category="runtime_integrity",
                title="Runtime loaded model SHA-256 differs from disk artifact",
                description="Active inference runtime reports a different model SHA-256 than the verified disk artifact.",
                severity=Severity.CRITICAL,
                affected_artifact=str(path),
                recommended_action="Restart inference worker from verified artifact and investigate in-memory/hot-swap replacement.",
                expected_value=actual_fp["sha256"],
                actual_value=rt_sha,
                recommended_disposition="HALT_AND_RELOAD_RUNTIME",
            )
        )

    rt_fp = str(runtime_metadata.get("fingerprint_sha256") or "").strip().lower()
    if rt_fp and not constant_time_compare(rt_fp, actual_fp["fingerprint_sha256"]):
        status_info["runtime_identity_matched"] = False
        findings.append(
            _make_model_finding(
                category="runtime_integrity",
                title="Runtime model fingerprint mismatch",
                description="Runtime-reported model fingerprint does not match disk artifact fingerprint.",
                severity=Severity.CRITICAL,
                affected_artifact=str(path),
                recommended_action="Recycle inference process and re-attest loaded weights.",
                expected_value=actual_fp["fingerprint_sha256"],
                actual_value=rt_fp,
                recommended_disposition="HALT_AND_RELOAD_RUNTIME",
            )
        )

    rt_ver = runtime_metadata.get("model_version")
    if rt_ver is not None and actual_fp.get("model_version") is not None and str(rt_ver) != str(actual_fp["model_version"]):
        status_info["runtime_identity_matched"] = False
        findings.append(
            _make_model_finding(
                category="runtime_integrity",
                title="Runtime model version mismatch",
                description=f"Runtime reports version '{rt_ver}' while verified artifact declares '{actual_fp['model_version']}'.",
                severity=Severity.HIGH,
                affected_artifact=str(path),
                recommended_action="Synchronize runtime deployment manifest with verified artifact version.",
                expected_value=actual_fp["model_version"],
                actual_value=rt_ver,
                recommended_disposition="SYNC_RUNTIME_DEPLOYMENT",
            )
        )

    rt_cfg = runtime_metadata.get("config")
    act_cfg = actual_fp.get("config")
    if isinstance(rt_cfg, dict) and isinstance(act_cfg, dict) and act_cfg and rt_cfg != act_cfg:
        status_info["runtime_identity_matched"] = False
        findings.append(
            _make_model_finding(
                category="runtime_integrity",
                title="Runtime configuration mismatch vs model artifact",
                description="Inference runtime configuration diverges from the configuration embedded in the model artifact.",
                severity=Severity.HIGH,
                affected_artifact=str(path),
                recommended_action="Align runtime preprocessing/label configuration with model artifact metadata.",
                expected_value=act_cfg,
                actual_value=rt_cfg,
                recommended_disposition="SYNC_RUNTIME_DEPLOYMENT",
            )
        )

    return findings, status_info


def verify_model_integrity(
    model_path: str | Path,
    contributor_id: str = "contributor-unknown",
    expected_sha256: Optional[str] = None,
    reference_manifest_path: Optional[str | Path] = None,
    signature_hex: Optional[str] = None,
    public_key_pem_path: Optional[str | Path] = None,
    expected_fingerprint: Optional[Dict[str, Any]] = None,
    reference_fingerprint_path: Optional[str | Path] = None,
    expected_config: Optional[Dict[str, Any]] = None,
    reference_config_path: Optional[str | Path] = None,
    expected_version: Optional[str] = None,
    runtime_metadata: Optional[Dict[str, Any]] = None,
    audit_logger: Optional[Any] = None,
) -> VerificationReport:
    """Verify cryptographic hash, optional Ed25519 signature, container safety, fingerprint, config, weights, and runtime identity."""
    started_at = utc_now_iso()
    report_id = new_uuid("MDR")
    findings: List[Finding] = []
    errors: List[str] = []
    caps = detect_runtime_capabilities()
    runtime_notes: List[str] = [
        f"Optional runtimes — torch: {caps.torch_version if caps.torch_available else 'not installed'}, "
        f"onnx: {caps.onnx_version if caps.onnx_available else 'not installed'}, "
        f"onnxruntime: {caps.onnxruntime_version if caps.onnxruntime_available else 'not installed'}."
    ]

    # 0. Path & missing model detection
    try:
        path = resolve_safe_path(model_path, must_exist=False)
        if not path.exists():
            missing_finding = _make_model_finding(
                category="artifact_availability",
                title="Missing model artifact",
                description=f"Expected model artifact was not found at '{path}'.",
                severity=Severity.CRITICAL,
                affected_artifact=str(path),
                recommended_action="Restore missing model artifact from signed model registry before deployment.",
                expected_value=str(path),
                actual_value="MISSING",
                recommended_disposition="RESTORE_MISSING_ARTIFACT",
                contributor_id=contributor_id,
            )
            report = VerificationReport(
                report_id=report_id,
                module_name="model_integrity",
                target=str(model_path),
                contributor_id=contributor_id,
                status=ModuleStatus.FAIL,
                summary=f"Model artifact missing at '{path}'.",
                started_at_utc=started_at,
                completed_at_utc=utc_now_iso(),
                findings=[missing_finding],
                runtime_notes=runtime_notes,
                errors=[f"Model file does not exist: {path}"],
            )
            if audit_logger is not None:
                audit_logger.log_report(report, event_type="MODEL_VERIFICATION")
            return report
        if not path.is_file():
            raise ValidationError(f"Model path must be a file: {path}")
        actual_sha256 = sha256_file(path)
        size_bytes = path.stat().st_size
    except Exception as exc:
        return VerificationReport(
            report_id=report_id,
            module_name="model_integrity",
            target=str(model_path),
            contributor_id=contributor_id,
            status=ModuleStatus.ERROR,
            summary=f"Model artifact access failed: {exc}",
            started_at_utc=started_at,
            errors=[str(exc)],
            runtime_notes=runtime_notes,
        )

    suffix = path.suffix.lower()
    metrics: Dict[str, Any] = {
        "file_name": path.name,
        "extension": suffix,
        "size_bytes": size_bytes,
        "size_human": format_bytes(size_bytes),
        "sha256": actual_sha256,
        "hash_verified": None,
        "signature_verified": None,
        "runtime_checks": {
            "static_pickle_inspection": "EXECUTED" if suffix in {".pt", ".pth", ".ts", ".torchscript", ".pkl", ".bin"} else "NOT_APPLICABLE",
            "safetensors_header_and_weights": "EXECUTED" if suffix == ".safetensors" else "NOT_APPLICABLE",
            "onnx_graph_validation": "EXECUTED" if (suffix == ".onnx" and caps.onnx_available) else ("UNAVAILABLE_MISSING_FRAMEWORK" if suffix == ".onnx" else "NOT_APPLICABLE"),
            "onnxruntime_session_load": "EXECUTED" if (suffix == ".onnx" and caps.onnxruntime_available) else ("UNAVAILABLE_MISSING_FRAMEWORK" if suffix == ".onnx" else "NOT_APPLICABLE"),
            "torchscript_runtime_load": "AVAILABLE_SKIPPED_FOR_SAFETY" if (suffix in {".ts", ".torchscript"} and caps.torch_available) else ("UNAVAILABLE_MISSING_FRAMEWORK" if suffix in {".ts", ".torchscript"} else "NOT_APPLICABLE"),
        },
    }

    # Resolve reference fingerprint early so expected_sha256 can also inherit from it if omitted
    ref_fp: Optional[Dict[str, Any]] = None
    try:
        ref_fp = _resolve_reference_fingerprint(path, expected_fingerprint, reference_fingerprint_path)
    except Exception as exc:
        errors.append(f"Reference fingerprint read error: {exc}")

    # 1. Expected SHA-256 verification (direct, manifest, or reference fingerprint)
    resolved_expected = expected_sha256.strip().lower() if expected_sha256 else None
    expected_manifest_size: Optional[int] = None
    if not resolved_expected and reference_manifest_path:
        try:
            manifest = safe_read_json(reference_manifest_path)
            if isinstance(manifest, dict):
                if "sha256" in manifest:
                    resolved_expected = str(manifest["sha256"]).strip().lower()
                    expected_manifest_size = manifest.get("size_bytes")
                elif path.name in manifest and isinstance(manifest[path.name], dict):
                    resolved_expected = str(manifest[path.name].get("sha256", "")).strip().lower()
                    expected_manifest_size = manifest[path.name].get("size_bytes")
                elif "models" in manifest and isinstance(manifest["models"], dict) and path.name in manifest["models"]:
                    resolved_expected = str(manifest["models"][path.name].get("sha256", "")).strip().lower()
                    expected_manifest_size = manifest["models"][path.name].get("size_bytes")
        except Exception as exc:
            errors.append(f"Reference manifest read error: {exc}")

    if not resolved_expected and ref_fp and ref_fp.get("sha256"):
        resolved_expected = str(ref_fp["sha256"]).strip().lower()

    if resolved_expected:
        matched = constant_time_compare(actual_sha256, resolved_expected)
        metrics["hash_verified"] = matched
        metrics["expected_sha256"] = resolved_expected
        if not matched:
            findings.append(
                _make_model_finding(
                    category="cryptographic_digest",
                    title="Model SHA-256 checksum mismatch",
                    description="Computed model digest does not match expected reference SHA-256.",
                    severity=Severity.CRITICAL,
                    affected_artifact=str(path),
                    recommended_action="Reject model weights; investigate supply-chain substitution or transfer corruption.",
                    expected_value=resolved_expected,
                    actual_value=actual_sha256,
                    evidence={
                        "expected_sha256": resolved_expected,
                        "actual_sha256": actual_sha256,
                        "size_bytes": size_bytes,
                        "expected_size_bytes": expected_manifest_size,
                    },
                    recommended_disposition="REJECT_HASH_MISMATCH",
                    contributor_id=contributor_id,
                )
            )
    else:
        findings.append(
            _make_model_finding(
                category="provenance_baseline",
                title="No reference SHA-256 baseline provided",
                description="Computed artifact SHA-256, but no expected hash, manifest, or reference fingerprint was supplied.",
                severity=Severity.INFO,
                affected_artifact=str(path),
                recommended_action="Register this SHA-256 and fingerprint in your reference model registry after contributor sign-off.",
                expected_value="Reference SHA-256 or baseline fingerprint",
                actual_value=actual_sha256,
                evidence={"computed_sha256": actual_sha256},
                confidence=None,
                recommended_disposition="REGISTER_BASELINE",
                contributor_id=contributor_id,
            )
        )

    # 2. Optional Ed25519 signature verification
    if signature_hex and public_key_pem_path:
        try:
            pub_path = resolve_safe_path(public_key_pem_path, must_exist=True)
            pub_pem = pub_path.read_bytes()
            attestation = build_model_attestation_payload(path, contributor_id=contributor_id)
            sig_ok = ed25519_verify_payload(attestation, signature_hex, pub_pem)
            if not sig_ok:
                sig_ok = ed25519_verify_payload({"sha256": actual_sha256}, signature_hex, pub_pem)
            metrics["signature_verified"] = sig_ok
            if not sig_ok:
                findings.append(
                    _make_model_finding(
                        category="cryptographic_signature",
                        title="Invalid Ed25519 model signature",
                        description="Model signature verification failed against the supplied public key.",
                        severity=Severity.CRITICAL,
                        affected_artifact=str(path),
                        recommended_action="Do not deploy unverified weights; verify contributor signing key and artifact provenance.",
                        expected_value="Valid Ed25519 signature matching contributor public key",
                        actual_value="INVALID_SIGNATURE",
                        evidence={"model": path.name, "sha256": actual_sha256},
                        recommended_disposition="REJECT_INVALID_SIGNATURE",
                        contributor_id=contributor_id,
                    )
                )
        except Exception as exc:
            metrics["signature_verified"] = False
            errors.append(f"Signature verification error: {exc}")

    # 3. Container, Architecture, Weight, and Static Safety Inspection
    if suffix in {".pt", ".pth", ".ts", ".torchscript", ".pkl", ".bin"}:
        if zipfile.is_zipfile(path):
            z_findings, z_metrics, z_notes = _inspect_pytorch_zip(path)
            findings.extend(z_findings)
            metrics.update(z_metrics)
            runtime_notes.extend(z_notes)
        else:
            metrics["container_type"] = "raw_pickle_or_binary"
            raw_head = path.read_bytes()[:4]
            if suffix == ".pkl" or raw_head[:2] in {b"\x80\x02", b"\x80\x03", b"\x80\x04", b"\x80\x05"}:
                raw_bytes = path.read_bytes()
                if len(raw_bytes) == 0:
                    findings.append(
                        _make_model_finding(
                            category="model_container",
                            title="Empty pickle model file",
                            description=f"Artifact '{path.name}' is 0 bytes.",
                            severity=Severity.HIGH,
                            affected_artifact=str(path),
                            recommended_action="Re-export or replace the empty pickle artifact.",
                            expected_value="> 0 bytes pickle stream",
                            actual_value="0 bytes",
                            recommended_disposition="REJECT_MALFORMED_ARTIFACT",
                            contributor_id=contributor_id,
                        )
                    )
                else:
                    pkl_findings, pkl_metrics = _scan_pickle_bytes_statically(raw_bytes, path.name)
                    findings.extend(pkl_findings)
                    metrics["pickle_scans"] = {path.name: pkl_metrics}
                    metrics["architecture_sha256"] = sha256_json(
                        {"format": "pickle", "globals": pkl_metrics.get("observed_globals", [])}
                    )
                    metrics["weights_sha256"] = actual_sha256
            elif suffix in {".pt", ".pth", ".ts", ".torchscript"}:
                findings.append(
                    _make_model_finding(
                        category="model_container",
                        title="Malformed or unrecognized PyTorch/TorchScript container",
                        description=(
                            f"Artifact '{path.name}' is neither a valid ZIP archive nor a standard "
                            "pickle stream (possible truncation or header corruption)."
                        ),
                        severity=Severity.HIGH,
                        affected_artifact=str(path),
                        recommended_action="Re-export or verify checksum of the PyTorch/TorchScript model file.",
                        expected_value="Valid PyTorch ZIP archive or pickle protocol 2-5 stream",
                        actual_value=f"header_magic={raw_head.hex()}",
                        evidence={"size_bytes": size_bytes, "header_magic_hex": raw_head.hex()},
                        recommended_disposition="REJECT_MALFORMED_ARTIFACT",
                        contributor_id=contributor_id,
                    )
                )
            else:
                runtime_notes.append(
                    f"Binary artifact '{path.name}' is not a ZIP or standard pickle stream; structural tensor inspection skipped."
                )

        if suffix in {".ts", ".torchscript"} and not caps.torch_available:
            runtime_notes.append(
                "Optional package 'torch' is not installed; TorchScript runtime execution check skipped (static ZIP/pickle inspection completed)."
            )
    elif suffix == ".safetensors":
        metrics["container_type"] = "safetensors"
        st_findings, st_metrics = _inspect_safetensors(path)
        findings.extend(st_findings)
        metrics.update(st_metrics)
    elif suffix == ".onnx":
        metrics["container_type"] = "onnx"
        onnx_findings, onnx_metrics, onnx_notes = _inspect_onnx(
            path, caps.onnx_available, caps.onnxruntime_available
        )
        findings.extend(onnx_findings)
        metrics.update(onnx_metrics)
        runtime_notes.extend(onnx_notes)
    else:
        metrics["container_type"] = "unrecognized_extension"
        findings.append(
            _make_model_finding(
                category="model_container",
                title="Unsupported model file extension",
                description=f"Extension '{suffix}' is not a recognized CV model format (.onnx, .pt, .pth, .ts, .safetensors, .pkl).",
                severity=Severity.LOW,
                affected_artifact=str(path),
                recommended_action="Use a standard model serialization format such as SafeTensors or ONNX.",
                expected_value=[".onnx", ".pt", ".pth", ".ts", ".torchscript", ".safetensors", ".pkl", ".bin"],
                actual_value=suffix,
                evidence={"extension": suffix},
                recommended_disposition="CONVERT_TO_SUPPORTED_FORMAT",
                contributor_id=contributor_id,
            )
        )

    # 4. Build actual fingerprint for structured comparisons & reporting
    actual_fp = {
        "model_name": path.name,
        "extension": suffix,
        "container_type": metrics.get("container_type"),
        "size_bytes": size_bytes,
        "sha256": actual_sha256,
        "model_version": metrics.get("model_version"),
        "architecture_sha256": metrics.get("architecture_sha256"),
        "weights_sha256": metrics.get("weights_sha256"),
        "config": metrics.get("metadata") or {},
        "tensors": metrics.get("tensors"),
        "storage_entries": metrics.get("storage_entries"),
        "total_parameter_count": metrics.get("total_parameter_count"),
        "total_weight_bytes": metrics.get("total_weight_bytes"),
    }
    actual_fp["fingerprint_sha256"] = sha256_json(
        {
            "model_name": actual_fp["model_name"],
            "extension": actual_fp["extension"],
            "container_type": actual_fp["container_type"],
            "size_bytes": actual_fp["size_bytes"],
            "sha256": actual_fp["sha256"],
            "model_version": actual_fp["model_version"],
            "architecture_sha256": actual_fp["architecture_sha256"],
            "weights_sha256": actual_fp["weights_sha256"],
            "config": actual_fp["config"],
        }
    )
    metrics["fingerprint_sha256"] = actual_fp["fingerprint_sha256"]
    metrics["actual_fingerprint_summary"] = {
        k: actual_fp[k]
        for k in (
            "fingerprint_sha256",
            "architecture_sha256",
            "weights_sha256",
            "model_version",
            "total_parameter_count",
            "total_weight_bytes",
        )
    }

    # 5. Compare against Reference Fingerprint (if provided)
    if ref_fp is not None:
        fp_findings, fp_comparison = _compare_fingerprints(path, actual_fp, ref_fp)
        findings.extend(fp_findings)
        metrics["fingerprint_comparison"] = fp_comparison

    # 6. Explicit expected_config / reference_config_path & expected_version checks
    resolved_exp_cfg = dict(expected_config or {})
    if not resolved_exp_cfg and reference_config_path:
        try:
            loaded_cfg = safe_read_json(reference_config_path)
            if isinstance(loaded_cfg, dict):
                resolved_exp_cfg = loaded_cfg
            else:
                raise ValidationError("Reference config JSON must be an object.")
        except Exception as exc:
            errors.append(f"Reference config read error: {exc}")

    if resolved_exp_cfg:
        act_cfg = actual_fp["config"]
        mismatched = {
            k: {"expected": v, "actual": act_cfg.get(k)}
            for k, v in resolved_exp_cfg.items()
            if act_cfg.get(k) != v
        }
        metrics["config_verified"] = len(mismatched) == 0
        if mismatched:
            findings.append(
                _make_model_finding(
                    category="configuration_integrity",
                    title="Model configuration does not match expected config",
                    description=f"{len(mismatched)} expected configuration field(s) did not match the model artifact.",
                    severity=Severity.HIGH,
                    affected_artifact=str(path),
                    recommended_action="Reject misconfigured artifact and re-export with approved configuration parameters.",
                    expected_value=resolved_exp_cfg,
                    actual_value=act_cfg,
                    evidence={"mismatched_fields": mismatched},
                    recommended_disposition="REJECT_CONFIGURATION_MISMATCH",
                    contributor_id=contributor_id,
                )
            )

    if expected_version is not None and str(expected_version) != str(actual_fp.get("model_version")):
        metrics["version_verified"] = False
        findings.append(
            _make_model_finding(
                category="version_consistency",
                title="Expected model version mismatch",
                description=f"Expected model version '{expected_version}', but artifact reports '{actual_fp.get('model_version')}'.",
                severity=Severity.HIGH,
                affected_artifact=str(path),
                recommended_action="Verify model release tag before promoting to inference.",
                expected_value=expected_version,
                actual_value=actual_fp.get("model_version"),
                recommended_disposition="VERIFY_MODEL_VERSION",
                contributor_id=contributor_id,
            )
        )
    elif expected_version is not None:
        metrics["version_verified"] = True

    # 7. Runtime Identity Verification (if runtime_metadata provided)
    if runtime_metadata is not None:
        rt_findings, rt_status = _verify_runtime_identity(path, actual_fp, runtime_metadata)
        findings.extend(rt_findings)
        metrics.update(rt_status)

    severities = {f.severity for f in findings}
    if Severity.CRITICAL in severities or Severity.HIGH in severities:
        status = ModuleStatus.FAIL
    elif Severity.MEDIUM in severities or Severity.LOW in severities or errors:
        status = ModuleStatus.WARN
    else:
        status = ModuleStatus.PASS

    summary = (
        f"Verified model '{path.name}' ({format_bytes(size_bytes)}, SHA-256: {actual_sha256[:12]}...): "
        f"status={status.value}, {len(findings)} finding(s)."
    )

    report = VerificationReport(
        report_id=report_id,
        module_name="model_integrity",
        target=str(path),
        contributor_id=contributor_id,
        status=status,
        summary=summary,
        started_at_utc=started_at,
        completed_at_utc=utc_now_iso(),
        artifact_sha256=actual_sha256,
        metrics=metrics,
        findings=findings,
        runtime_notes=runtime_notes,
        errors=errors,
    )

    # 8. Optional AuditLogger Integration
    if audit_logger is not None:
        log_model_audit_events(audit_logger, report)

    return report


def log_model_audit_events(audit_logger: Any, report: VerificationReport) -> None:
    """Record standardized Phase 2B model integrity events in AuditLogger without storing secrets."""
    categories = {f.category for f in report.findings}
    if "artifact_replacement" in categories:
        event_type = "MODEL_ARTIFACT_REPLACED"
    elif any(f.severity == Severity.CRITICAL for f in report.findings):
        event_type = "MODEL_CRITICAL_SECURITY_FINDING"
    elif categories & {"cryptographic_digest", "model_fingerprint", "weight_integrity", "configuration_integrity", "architecture_integrity"}:
        event_type = "MODEL_INTEGRITY_MISMATCH"
    else:
        event_type = "MODEL_VERIFICATION"

    audit_logger.log_report(report, event_type=event_type)
