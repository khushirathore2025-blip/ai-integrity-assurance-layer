"""Dataset integrity verification and training-data threat screening for CV pipelines.

Supports ImageDir, YOLO, and COCO datasets completely offline with:
- Cryptographic SHA-256 manifest verification and image decode validation
- Exact and perceptual near-duplicate clustering & contributor flooding analysis
- Reference-based and similarity/feature-based label-flipping analysis
- Contributor-wise and class-wise systematic mislabeling statistics
- Localized spatial patch-pattern & label-correlation screening (backdoor screening)
- Statistical visual-feature OOD screening with per-sample evidence
- Deduplicated contributor and batch risk aggregation
"""

from __future__ import annotations

from collections import Counter, defaultdict
import csv
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple
import math

import cv2
import imagehash
import numpy as np
from PIL import Image, ImageOps
from scipy.spatial.distance import jensenshannon
from scipy.stats import chisquare, hypergeom, mannwhitneyu

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from modules.schemas import (
    CryptographicError,
    Finding,
    ModuleStatus,
    RiskLevel,
    Severity,
    ValidationError,
    VerificationReport,
    new_uuid,
    utc_now_iso,
)
from utils.file_utils import list_image_files, resolve_safe_path, safe_read_json, safe_write_json
from utils.hash_utils import (
    build_directory_manifest,
    constant_time_compare,
    ed25519_sign_payload,
    ed25519_verify_payload,
    sha256_file,
    sha256_json,
    verify_directory_manifest,
)
from utils.key_manager import get_public_key_fingerprint, load_ed25519_public_key_pem

SIGNED_DATASET_MANIFEST_SCHEMA = "ai-integrity-signed-dataset-manifest/v1"

FEATURE_NAMES: Tuple[str, ...] = (
    "mean_luminance",
    "std_luminance",
    "red_mean",
    "green_mean",
    "blue_mean",
    "edge_density",
    "blur_laplacian_var",
    "aspect_ratio",
)


def _make_finding(
    category: str,
    title: str,
    description: str,
    severity: Severity,
    affected_artifact: str,
    recommended_disposition: str,
    recommended_action: str,
    evidence: Optional[Dict[str, Any]] = None,
    confidence: Optional[float] = None,
    contributor_id: Optional[str] = None,
    batch_id: Optional[str] = None,
) -> Finding:
    """Construct a standardized Finding ensuring all required provenance/evidence fields."""
    ev = dict(evidence or {})
    ev.setdefault("asset_path", affected_artifact)
    if contributor_id is not None:
        ev.setdefault("contributor_id", contributor_id)
    if batch_id is not None:
        ev.setdefault("batch_id", batch_id)
    ev.setdefault("recommended_disposition", recommended_disposition)

    return Finding(
        finding_id=new_uuid("DS"),
        category=category,
        title=title,
        description=description,
        severity=severity,
        evidence=ev,
        confidence=confidence,
        recommended_action=recommended_action,
        affected_artifact=affected_artifact,
        contributor_id=contributor_id,
        batch_id=batch_id,
        recommended_disposition=recommended_disposition,
    )


def _detect_dataset_format(root: Path, format_hint: str, coco_json_path: Optional[Path]) -> str:
    if format_hint and format_hint.lower() != "auto":
        return format_hint.lower()
    if coco_json_path is not None:
        return "coco"
    if (root / "labels").is_dir() or any(root.glob("*.txt")):
        return "yolo"
    json_candidates = [
        p
        for p in root.glob("*.json")
        if p.name.lower() not in {"manifest.json", "contributor_metadata.json", "reference_labels.json"}
    ]
    if json_candidates:
        return "coco"
    return "image_dir"


def _find_coco_json(root: Path, explicit_path: Optional[str | Path]) -> Optional[Path]:
    if explicit_path:
        return resolve_safe_path(explicit_path, must_exist=True)
    for name in ("annotations.json", "instances.json", "_annotations.coco.json"):
        candidate = root / name
        if candidate.is_file():
            return candidate
    excluded = {"manifest.json", "contributor_metadata.json", "reference_labels.json"}
    for candidate in sorted(root.rglob("*.json")):
        if candidate.name.lower() not in excluded:
            return candidate
    return None


def _extract_corner_and_grid_patches(rgb: np.ndarray) -> Dict[str, Tuple[np.ndarray, float]]:
    """Extract normalized 12x12x3 signatures and surround contrast for corner/grid patches."""
    resized = cv2.resize(rgb, (128, 128), interpolation=cv2.INTER_AREA).astype(np.float32)
    patches: Dict[str, Tuple[np.ndarray, float]] = {}

    # Corner 16x16 crops (12.5% of normalized image) - covers corner triggers cleanly
    c_size = 16
    corners = {
        "corner_tl": (0, c_size, 0, c_size),
        "corner_tr": (0, c_size, 128 - c_size, 128),
        "corner_bl": (128 - c_size, 128, 0, c_size),
        "corner_br": (128 - c_size, 128, 128 - c_size, 128),
    }
    for name, (r1, r2, c1, c2) in corners.items():
        crop = resized[r1:r2, c1:c2]
        sig = cv2.resize(crop, (8, 8), interpolation=cv2.INTER_AREA)
        # Immediate border ring around corner
        ring_r1, ring_r2 = max(0, r1 - 8), min(128, r2 + 8)
        ring_c1, ring_c2 = max(0, c1 - 8), min(128, c2 + 8)
        region = resized[ring_r1:ring_r2, ring_c1:ring_c2]
        surround_diff = float(np.linalg.norm(crop.mean(axis=(0, 1)) - region.mean(axis=(0, 1))))
        patches[name] = (sig, surround_diff)

    # Interior 4x4 grid (32x32 cells downsampled to 8x8)
    cell = 32
    for gy in range(4):
        for gx in range(4):
            r1, r2 = gy * cell, (gy + 1) * cell
            c1, c2 = gx * cell, (gx + 1) * cell
            crop = resized[r1:r2, c1:c2]
            sig = cv2.resize(crop, (8, 8), interpolation=cv2.INTER_AREA)
            surround_diff = float(np.linalg.norm(crop.mean(axis=(0, 1)) - resized.mean(axis=(0, 1))))
            patches[f"grid_{gy}_{gx}"] = (sig, surround_diff)

    return patches


def _inspect_single_image(img_path: Path) -> Dict[str, Any]:
    """Decode and inspect a single image file without trusting header metadata alone."""
    file_hash = sha256_file(img_path)
    size_bytes = img_path.stat().st_size
    if size_bytes == 0:
        raise ValueError("Zero-byte image file")

    with Image.open(img_path) as img:
        img.verify()

    with Image.open(img_path) as img:
        img = ImageOps.exif_transpose(img)
        img.load()
        width, height = img.size
        img_format = img.format or img_path.suffix.lstrip(".").upper()
        mode = img.mode
        rgb_img = img.convert("RGB")
        phash = str(imagehash.phash(rgb_img))
        arr = np.asarray(rgb_img, dtype=np.uint8)

    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, 80, 160)
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())

    mean_lum = float(gray.mean())
    std_lum = float(gray.std())
    feature_vec = np.array(
        [
            mean_lum,
            std_lum,
            float(arr[:, :, 0].mean()),
            float(arr[:, :, 1].mean()),
            float(arr[:, :, 2].mean()),
            float((edges > 0).mean()),
            lap_var,
            float(width) / float(max(1, height)),
        ],
        dtype=np.float64,
    )
    thumb = cv2.resize(gray, (8, 8), interpolation=cv2.INTER_AREA).astype(np.float64).ravel()
    patches = _extract_corner_and_grid_patches(arr)

    return {
        "path": img_path,
        "sha256": file_hash,
        "size_bytes": size_bytes,
        "width": width,
        "height": height,
        "format": img_format,
        "mode": mode,
        "phash": phash,
        "mean_luminance": round(mean_lum, 3),
        "std_luminance": round(std_lum, 3),
        "feature_vec": feature_vec,
        "thumb_vec": thumb,
        "patches": patches,
    }


def _load_optional_metadata_table(
    metadata_path: Optional[str | Path],
    root: Path,
) -> Dict[str, Dict[str, Any]]:
    """Load optional per-sample contributor/batch/reference metadata from JSON or CSV."""
    candidate: Optional[Path] = None
    if metadata_path:
        candidate = resolve_safe_path(metadata_path, must_exist=True)
    else:
        for default_name in ("contributor_metadata.json", "contributor_metadata.csv"):
            p = root / default_name
            if p.is_file():
                candidate = p
                break
    if candidate is None:
        return {}

    lookup: Dict[str, Dict[str, Any]] = {}
    if candidate.suffix.lower() == ".json":
        raw = safe_read_json(candidate)
        if isinstance(raw, dict):
            for key, val in raw.items():
                if isinstance(val, dict):
                    lookup[str(key)] = val
        elif isinstance(raw, list):
            for item in raw:
                if isinstance(item, dict):
                    k = str(item.get("file") or item.get("file_name") or item.get("stem") or item.get("sha256") or "")
                    if k:
                        lookup[k] = item
    elif candidate.suffix.lower() == ".csv":
        with candidate.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                k = str(row.get("file") or row.get("file_name") or row.get("stem") or row.get("sha256") or "")
                if k:
                    lookup[k] = dict(row)
    return lookup


def _load_reference_labels(
    reference_labels_path: Optional[str | Path],
    root: Path,
) -> Dict[str, List[int]]:
    """Load optional reference labels mapping file/stem/sha256 -> sorted list of class IDs."""
    candidate: Optional[Path] = None
    if reference_labels_path:
        candidate = resolve_safe_path(reference_labels_path, must_exist=True)
    else:
        p = root / "reference_labels.json"
        if p.is_file():
            candidate = p
    if candidate is None:
        return {}

    raw = safe_read_json(candidate)
    if not isinstance(raw, dict):
        raise ValidationError("Reference labels JSON must be an object mapping file/stem/sha256 to class ID(s).")

    parsed: Dict[str, List[int]] = {}
    for key, val in raw.items():
        if isinstance(val, dict):
            classes = val.get("classes", val.get("labels", val.get("class_id")))
        else:
            classes = val
        if isinstance(classes, int):
            parsed[str(key)] = [classes]
        elif isinstance(classes, list):
            parsed[str(key)] = sorted({int(c) for c in classes})
    return parsed


def _resolve_sample_provenance(
    rec: Dict[str, Any],
    root: Path,
    meta_lookup: Dict[str, Dict[str, Any]],
    default_contributor: str,
    default_batch: str,
    coco_img_meta: Optional[Dict[str, Any]] = None,
) -> Tuple[str, str]:
    """Resolve contributor_id and batch_id for an image record."""
    rel = rec["path"].relative_to(root).as_posix()
    name = rec["path"].name
    stem = rec["path"].stem
    sha = rec["sha256"]

    entry = (
        meta_lookup.get(rel)
        or meta_lookup.get(name)
        or meta_lookup.get(stem)
        or meta_lookup.get(sha)
        or coco_img_meta
        or {}
    )
    contrib = str(entry.get("contributor_id") or "").strip()
    batch = str(entry.get("batch_id") or "").strip()

    if not contrib:
        parts = Path(rel).parts
        if len(parts) >= 2 and parts[0].lower() not in {"images", "labels", "train", "val", "test"}:
            contrib = parts[0]
        else:
            contrib = default_contributor

    if not batch:
        parts = Path(rel).parts
        if len(parts) >= 3 and parts[1].lower() not in {"images", "labels"}:
            batch = parts[1]
        else:
            batch = default_batch

    return contrib, batch


def _validate_yolo_annotations(
    root: Path,
    image_records: List[Dict[str, Any]],
    num_classes: Optional[int],
    default_contributor: str,
    default_batch: str,
) -> Tuple[List[Finding], Dict[str, Any], Dict[str, List[Dict[str, Any]]]]:
    """Validate YOLO label files and return findings, metrics, and per-image box records."""
    findings: List[Finding] = []
    labels_dir = root / "labels" if (root / "labels").is_dir() else root
    label_files = sorted(labels_dir.rglob("*.txt"))
    label_files = [
        p for p in label_files if p.name.lower() not in {"classes.txt", "obj.names", "readme.txt"}
    ]

    image_by_stem: Dict[str, Dict[str, Any]] = {
        rec["path"].stem: rec for rec in image_records
    }
    label_by_stem: Dict[str, Path] = {p.stem: p for p in label_files}

    missing_labels = sorted(set(image_by_stem.keys()) - set(label_by_stem.keys()))
    orphan_labels = sorted(set(label_by_stem.keys()) - set(image_by_stem.keys()))

    if missing_labels:
        findings.append(
            _make_finding(
                category="annotation_alignment",
                title="Images missing YOLO label files",
                description=f"{len(missing_labels)} image(s) do not have corresponding YOLO .txt label files.",
                severity=Severity.MEDIUM,
                affected_artifact=str(labels_dir),
                recommended_disposition="VERIFY_NEGATIVE_SAMPLES",
                recommended_action="Verify whether missing labels represent intentional negative samples or dropped contributor annotations.",
                evidence={"sample_stems": missing_labels[:20], "count": len(missing_labels), "affected_assets": missing_labels[:20]},
                confidence=1.0,
                contributor_id=default_contributor,
                batch_id=default_batch,
            )
        )

    if orphan_labels:
        findings.append(
            _make_finding(
                category="annotation_alignment",
                title="Orphan YOLO label files without matching images",
                description=f"{len(orphan_labels)} YOLO label file(s) have no matching image.",
                severity=Severity.MEDIUM,
                affected_artifact=str(labels_dir),
                recommended_disposition="REMOVE_OR_RESTORE_ORPHANS",
                recommended_action="Remove orphan label files or restore their corresponding image files.",
                evidence={"sample_stems": orphan_labels[:20], "count": len(orphan_labels), "affected_assets": orphan_labels[:20]},
                confidence=1.0,
                contributor_id=default_contributor,
                batch_id=default_batch,
            )
        )

    total_boxes = 0
    invalid_box_rows: List[Dict[str, Any]] = []
    observed_classes: set[int] = set()
    per_image_boxes: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

    for lbl_path in label_files:
        matching_rec = image_by_stem.get(lbl_path.stem)
        rel_img = matching_rec["rel_path"] if matching_rec else lbl_path.stem
        try:
            lines = lbl_path.read_text(encoding="utf-8").splitlines()
        except (OSError, UnicodeDecodeError) as exc:
            findings.append(
                _make_finding(
                    category="annotation_schema",
                    title="Unreadable YOLO label file",
                    description=f"Failed to read '{lbl_path.name}': {exc}",
                    severity=Severity.HIGH,
                    affected_artifact=str(lbl_path),
                    recommended_disposition="REEXPORT_ANNOTATION",
                    recommended_action="Re-export or replace the corrupted annotation file.",
                    evidence={"file": str(lbl_path), "error": str(exc)},
                    confidence=1.0,
                    contributor_id=default_contributor,
                    batch_id=default_batch,
                )
            )
            continue

        for line_no, raw_line in enumerate(lines, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            parts = stripped.split()
            if len(parts) < 5:
                invalid_box_rows.append({"file": lbl_path.name, "line": line_no, "reason": "Fewer than 5 fields"})
                continue
            try:
                cls_id = int(parts[0])
                coords = [float(x) for x in parts[1:]]
            except ValueError:
                invalid_box_rows.append({"file": lbl_path.name, "line": line_no, "reason": "Non-numeric class or coordinate"})
                continue

            if any(math.isnan(v) or math.isinf(v) for v in coords):
                invalid_box_rows.append({"file": lbl_path.name, "line": line_no, "reason": "NaN or Inf coordinate"})
                continue

            observed_classes.add(cls_id)
            if cls_id < 0 or (num_classes is not None and cls_id >= num_classes):
                invalid_box_rows.append({"file": lbl_path.name, "line": line_no, "reason": f"Class ID {cls_id} out of range"})
                continue

            area_norm = 0.0
            if len(coords) == 4:
                xc, yc, bw, bh = coords
                if bw <= 0.0 or bh <= 0.0:
                    invalid_box_rows.append({"file": lbl_path.name, "line": line_no, "reason": "Non-positive width or height"})
                    continue
                x1, y1 = xc - bw / 2.0, yc - bh / 2.0
                x2, y2 = xc + bw / 2.0, yc + bh / 2.0
                if x1 < -1e-4 or y1 < -1e-4 or x2 > 1.0 + 1e-4 or y2 > 1.0 + 1e-4:
                    invalid_box_rows.append(
                        {
                            "file": lbl_path.name,
                            "line": line_no,
                            "reason": f"Bounding box out of normalized [0,1] bounds: [{x1:.3f}, {y1:.3f}, {x2:.3f}, {y2:.3f}]",
                        }
                    )
                    continue
                area_norm = bw * bh
            else:
                if len(coords) % 2 != 0 or any(v < -1e-4 or v > 1.0 + 1e-4 for v in coords):
                    invalid_box_rows.append({"file": lbl_path.name, "line": line_no, "reason": "Invalid polygon coordinates"})
                    continue
                xs, ys = coords[0::2], coords[1::2]
                area_norm = max(0.0, (max(xs) - min(xs)) * (max(ys) - min(ys)))

            total_boxes += 1
            if matching_rec is not None:
                per_image_boxes[rel_img].append({"class_id": cls_id, "area_norm": area_norm})

    if invalid_box_rows:
        findings.append(
            _make_finding(
                category="annotation_geometry",
                title="Invalid YOLO bounding boxes or class IDs detected",
                description=f"Found {len(invalid_box_rows)} malformed or out-of-bounds YOLO annotation row(s).",
                severity=Severity.HIGH,
                affected_artifact=str(labels_dir),
                recommended_disposition="SANITIZE_OR_REJECT_LABELS",
                recommended_action="Clamp or correct out-of-bounds bounding boxes and validate class index mappings.",
                evidence={"sample_errors": invalid_box_rows[:20], "total_invalid": len(invalid_box_rows)},
                confidence=1.0,
                contributor_id=default_contributor,
                batch_id=default_batch,
            )
        )

    metrics = {
        "label_files_count": len(label_files),
        "valid_annotations_count": total_boxes,
        "invalid_annotations_count": len(invalid_box_rows),
        "missing_labels_count": len(missing_labels),
        "orphan_labels_count": len(orphan_labels),
        "observed_class_ids": sorted(observed_classes),
    }
    return findings, metrics, dict(per_image_boxes)


def _validate_coco_annotations(
    coco_path: Path,
    root: Path,
    image_records: List[Dict[str, Any]],
    default_contributor: str,
    default_batch: str,
) -> Tuple[List[Finding], Dict[str, Any], Dict[str, List[Dict[str, Any]]], Dict[str, Dict[str, Any]]]:
    """Validate COCO JSON annotations and extract per-image box/category summaries."""
    findings: List[Finding] = []
    data = safe_read_json(coco_path)
    if not isinstance(data, dict):
        raise ValidationError("COCO annotation JSON root must be an object.")

    missing_keys = [k for k in ("images", "annotations", "categories") if k not in data]
    if missing_keys:
        findings.append(
            _make_finding(
                category="annotation_schema",
                title="Missing required COCO top-level keys",
                description=f"COCO file is missing required key(s): {', '.join(missing_keys)}.",
                severity=Severity.CRITICAL,
                affected_artifact=str(coco_path),
                recommended_disposition="REJECT_INVALID_SCHEMA",
                recommended_action="Export a standard COCO JSON containing 'images', 'annotations', and 'categories'.",
                evidence={"missing_keys": missing_keys, "file": str(coco_path)},
                confidence=1.0,
                contributor_id=default_contributor,
                batch_id=default_batch,
            )
        )
        return findings, {"coco_valid_schema": False}, {}, {}

    images_meta = data.get("images", [])
    anns_meta = data.get("annotations", [])
    cats_meta = data.get("categories", [])

    image_index_by_name: Dict[str, Dict[str, Any]] = {}
    for rec in image_records:
        image_index_by_name[rec["rel_path"]] = rec
        image_index_by_name[rec["path"].name] = rec

    image_id_map: Dict[Any, Dict[str, Any]] = {}
    coco_meta_by_rel: Dict[str, Dict[str, Any]] = {}
    duplicate_img_ids: List[Any] = []
    missing_disk_images: List[str] = []

    for img_entry in images_meta:
        img_id = img_entry.get("id")
        fname = str(img_entry.get("file_name", ""))
        if img_id in image_id_map:
            duplicate_img_ids.append(img_id)
        image_id_map[img_id] = img_entry
        matched_rec = image_index_by_name.get(fname) or image_index_by_name.get(Path(fname).name)
        if matched_rec is None:
            missing_disk_images.append(fname)
        else:
            coco_meta_by_rel[matched_rec["rel_path"]] = img_entry

    cat_ids = {c.get("id") for c in cats_meta if "id" in c}
    bad_refs: List[Dict[str, Any]] = []
    bad_bboxes: List[Dict[str, Any]] = []
    per_image_boxes: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

    for ann in anns_meta:
        ann_id = ann.get("id")
        img_id = ann.get("image_id")
        cat_id = ann.get("category_id")
        if img_id not in image_id_map or cat_id not in cat_ids:
            bad_refs.append({"annotation_id": ann_id, "image_id": img_id, "category_id": cat_id})
            continue

        bbox = ann.get("bbox")
        if not isinstance(bbox, list) or len(bbox) != 4:
            bad_bboxes.append({"annotation_id": ann_id, "reason": "Missing or non-4-element bbox"})
            continue
        try:
            x, y, w, h = [float(v) for v in bbox]
        except (TypeError, ValueError):
            bad_bboxes.append({"annotation_id": ann_id, "reason": "Non-numeric bbox values"})
            continue

        if any(math.isnan(v) or math.isinf(v) for v in (x, y, w, h)) or w <= 0 or h <= 0 or x < 0 or y < 0:
            bad_bboxes.append({"annotation_id": ann_id, "bbox": bbox, "reason": "Negative origin or non-positive dimensions"})
            continue

        img_meta = image_id_map[img_id]
        img_w = img_meta.get("width")
        img_h = img_meta.get("height")
        if isinstance(img_w, (int, float)) and isinstance(img_h, (int, float)):
            if x + w > float(img_w) + 1.0 or y + h > float(img_h) + 1.0:
                bad_bboxes.append(
                    {
                        "annotation_id": ann_id,
                        "bbox": bbox,
                        "image_size": [img_w, img_h],
                        "reason": "Bounding box exceeds declared image dimensions",
                    }
                )
                continue

        fname = str(img_meta.get("file_name", ""))
        matched_rec = image_index_by_name.get(fname) or image_index_by_name.get(Path(fname).name)
        if matched_rec is not None:
            area_norm = (w * h) / float(max(1, matched_rec["width"] * matched_rec["height"]))
            per_image_boxes[matched_rec["rel_path"]].append({"class_id": int(cat_id), "area_norm": area_norm})

    if duplicate_img_ids:
        findings.append(
            _make_finding(
                category="annotation_schema",
                title="Duplicate COCO image IDs",
                description=f"Found {len(duplicate_img_ids)} duplicate image ID(s) in COCO metadata.",
                severity=Severity.HIGH,
                affected_artifact=str(coco_path),
                recommended_disposition="DEDUPLICATE_METADATA_IDS",
                recommended_action="Deduplicate image IDs in the COCO JSON before training.",
                evidence={"duplicate_ids": duplicate_img_ids[:20]},
                confidence=1.0,
                contributor_id=default_contributor,
                batch_id=default_batch,
            )
        )

    if missing_disk_images:
        findings.append(
            _make_finding(
                category="annotation_alignment",
                title="COCO referenced images missing on disk",
                description=f"{len(missing_disk_images)} image(s) listed in COCO JSON were not found in '{root}'.",
                severity=Severity.HIGH,
                affected_artifact=str(coco_path),
                recommended_disposition="RECONCILE_DATASET_ARCHIVE",
                recommended_action="Verify dataset archive completeness or remove stale COCO image entries.",
                evidence={"sample_files": missing_disk_images[:20], "count": len(missing_disk_images)},
                confidence=1.0,
                contributor_id=default_contributor,
                batch_id=default_batch,
            )
        )

    if bad_refs:
        findings.append(
            _make_finding(
                category="annotation_schema",
                title="Broken COCO image or category references",
                description=f"{len(bad_refs)} annotation(s) reference missing image_id or category_id.",
                severity=Severity.HIGH,
                affected_artifact=str(coco_path),
                recommended_disposition="REPAIR_FOREIGN_KEYS",
                recommended_action="Repair annotation foreign keys to match valid image and category IDs.",
                evidence={"sample_errors": bad_refs[:20], "count": len(bad_refs)},
                confidence=1.0,
                contributor_id=default_contributor,
                batch_id=default_batch,
            )
        )

    if bad_bboxes:
        findings.append(
            _make_finding(
                category="annotation_geometry",
                title="Invalid COCO bounding boxes detected",
                description=f"{len(bad_bboxes)} COCO annotation(s) have invalid or out-of-bounds bounding boxes.",
                severity=Severity.HIGH,
                affected_artifact=str(coco_path),
                recommended_disposition="SANITIZE_OR_REJECT_LABELS",
                recommended_action="Sanitize out-of-bounds or zero-area bounding boxes in the COCO dataset.",
                evidence={"sample_errors": bad_bboxes[:20], "count": len(bad_bboxes)},
                confidence=1.0,
                contributor_id=default_contributor,
                batch_id=default_batch,
            )
        )

    metrics = {
        "coco_valid_schema": True,
        "coco_images_count": len(images_meta),
        "coco_annotations_count": len(anns_meta),
        "coco_categories_count": len(cats_meta),
        "missing_disk_images_count": len(missing_disk_images),
        "broken_references_count": len(bad_refs),
        "invalid_bboxes_count": len(bad_bboxes),
    }
    return findings, metrics, dict(per_image_boxes), coco_meta_by_rel


def _analyze_near_duplicate_flooding(
    valid_records: List[Dict[str, Any]],
    hamming_threshold: int,
    min_cluster_size: int,
    contributor_ratio_threshold: float,
    runtime_notes: List[str],
) -> Tuple[List[Finding], Dict[str, Any], List[Tuple[int, int, int]]]:
    """Build connected-component duplicate clusters and quantify contributor/batch flooding."""
    findings: List[Finding] = []
    n_imgs = len(valid_records)
    adj: Dict[int, List[int]] = defaultdict(list)
    near_dup_pairs: List[Dict[str, Any]] = []
    similar_idx_pairs: List[Tuple[int, int, int]] = []

    parsed_phashes = [imagehash.hex_to_hash(r["phash"]) for r in valid_records]

    # Exact SHA-256 edges
    sha_to_indices: Dict[str, List[int]] = defaultdict(list)
    for idx, rec in enumerate(valid_records):
        sha_to_indices[rec["sha256"]].append(idx)

    for indices in sha_to_indices.values():
        if len(indices) > 1:
            for a_i in range(len(indices)):
                for b_i in range(a_i + 1, len(indices)):
                    u, v = indices[a_i], indices[b_i]
                    adj[u].append(v)
                    adj[v].append(u)
                    similar_idx_pairs.append((u, v, 0))

    # Pairwise pHash edges (guarded for scale)
    if n_imgs <= 1500:
        for i in range(n_imgs):
            for j in range(i + 1, n_imgs):
                if valid_records[i]["sha256"] == valid_records[j]["sha256"]:
                    continue
                dist = int(parsed_phashes[i] - parsed_phashes[j])
                if dist <= hamming_threshold:
                    adj[i].append(j)
                    adj[j].append(i)
                    similar_idx_pairs.append((i, j, dist))
                    near_dup_pairs.append(
                        {
                            "image_a": valid_records[i]["rel_path"],
                            "image_b": valid_records[j]["rel_path"],
                            "hamming_distance": dist,
                        }
                    )
    else:
        runtime_notes.append(
            f"Near-duplicate pairwise pHash skipped for {n_imgs} images (>1500 limit); exact SHA-256 deduplication still ran."
        )

    # Preserve backward-compatible duplication findings
    exact_dups = [
        [valid_records[i]["rel_path"] for i in idxs]
        for idxs in sha_to_indices.values()
        if len(idxs) > 1
    ]
    if exact_dups:
        findings.append(
            _make_finding(
                category="duplication",
                title="Exact SHA-256 duplicate images detected",
                description=f"Found {len(exact_dups)} group(s) of byte-identical images.",
                severity=Severity.MEDIUM,
                affected_artifact=exact_dups[0][0],
                recommended_disposition="DEDUPLICATE",
                recommended_action="Deduplicate identical files to prevent train/validation leakage.",
                evidence={
                    "duplicate_groups": exact_dups[:15],
                    "correlation_group": "dup_exact_global",
                    "affected_assets": [f for grp in exact_dups for f in grp],
                },
                confidence=1.0,
                contributor_id=valid_records[sha_to_indices[valid_records[0]["sha256"]][0]]["contributor_id"]
                if len(exact_dups) == 1
                else None,
            )
        )

    if near_dup_pairs:
        findings.append(
            _make_finding(
                category="duplication",
                title="Perceptual near-duplicate images detected",
                description=f"Found {len(near_dup_pairs)} image pair(s) with pHash Hamming distance <= {hamming_threshold}.",
                severity=Severity.LOW,
                affected_artifact=near_dup_pairs[0]["image_a"],
                recommended_disposition="REVIEW_NEAR_DUPLICATES",
                recommended_action="Review near-duplicate pairs for re-encoded copies or split leakage.",
                evidence={
                    "pairs": near_dup_pairs[:20],
                    "count": len(near_dup_pairs),
                    "correlation_group": "dup_near_global",
                },
                confidence=0.9,
            )
        )

    # Connected components for flooding quantification
    visited: Set[int] = set()
    clusters: List[Dict[str, Any]] = []
    contributor_redundant: Counter[str] = Counter()
    contributor_totals: Counter[str] = Counter(r["contributor_id"] for r in valid_records)
    batch_redundant: Counter[str] = Counter()
    batch_totals: Counter[str] = Counter(r["batch_id"] for r in valid_records)

    for start in range(n_imgs):
        if start in visited or start not in adj:
            continue
        comp: List[int] = []
        stack = [start]
        visited.add(start)
        while stack:
            curr = stack.pop()
            comp.append(curr)
            for nxt in adj[curr]:
                if nxt not in visited:
                    visited.add(nxt)
                    stack.append(nxt)
        if len(comp) < 2:
            continue
        comp.sort()
        files = [valid_records[i]["rel_path"] for i in comp]
        contribs = Counter(valid_records[i]["contributor_id"] for i in comp)
        batches = Counter(valid_records[i]["batch_id"] for i in comp)
        # All members beyond the 1 canonical representative are redundant
        for idx in comp[1:]:
            contributor_redundant[valid_records[idx]["contributor_id"]] += 1
            batch_redundant[valid_records[idx]["batch_id"]] += 1

        clusters.append(
            {
                "cluster_id": f"ND-{len(clusters) + 1:03d}",
                "size": len(comp),
                "files": files,
                "contributors": dict(contribs),
                "batches": dict(batches),
                "dominant_contributor": contribs.most_common(1)[0][0],
            }
        )

    redundant_total = sum(c["size"] - 1 for c in clusters)
    duplicate_ratio = round(redundant_total / float(max(1, n_imgs)), 4)

    contributor_flood_stats: Dict[str, Dict[str, Any]] = {}
    for cid, tot in contributor_totals.items():
        red = contributor_redundant[cid]
        ratio = round(red / float(max(1, tot)), 4)
        contributor_flood_stats[cid] = {
            "total_images": tot,
            "redundant_images": red,
            "flooding_ratio": ratio,
        }

    # Emit Near-Duplicate Flooding findings
    large_clusters = [c for c in clusters if c["size"] >= min_cluster_size]
    for cl in large_clusters:
        dom_c = cl["dominant_contributor"]
        dom_batch = max(cl["batches"], key=lambda k: cl["batches"][k])
        findings.append(
            _make_finding(
                category="near_duplicate_flooding",
                title=f"Near-duplicate flooding cluster ({cl['cluster_id']}, {cl['size']} images)",
                description=(
                    f"Cluster {cl['cluster_id']} contains {cl['size']} visually identical/near-identical images "
                    f"predominantly from contributor '{dom_c}' (batch '{dom_batch}')."
                ),
                severity=Severity.HIGH if cl["size"] >= 5 else Severity.MEDIUM,
                affected_artifact=cl["files"][0],
                recommended_disposition="DEDUPLICATE_AND_THROTTLE",
                recommended_action="Deduplicate cluster to a single canonical sample and throttle repetitive submissions from contributor.",
                evidence={
                    **cl,
                    "dataset_duplicate_ratio": duplicate_ratio,
                    "correlation_group": f"flood_cluster:{cl['cluster_id']}",
                    "affected_assets": cl["files"],
                },
                confidence=0.95,
                contributor_id=dom_c,
                batch_id=dom_batch,
            )
        )

    for cid, st in contributor_flood_stats.items():
        if st["redundant_images"] >= min_cluster_size and st["flooding_ratio"] >= contributor_ratio_threshold:
            if not any(c["dominant_contributor"] == cid for c in large_clusters):
                findings.append(
                    _make_finding(
                        category="near_duplicate_flooding",
                        title=f"High contributor duplicate flooding rate ({cid})",
                        description=(
                            f"Contributor '{cid}' submitted {st['redundant_images']}/{st['total_images']} "
                            f"redundant near-duplicate images ({st['flooding_ratio']*100:.1f}%)."
                        ),
                        severity=Severity.MEDIUM,
                        affected_artifact=cid,
                        recommended_disposition="DEDUPLICATE_AND_THROTTLE",
                        recommended_action="Deduplicate contributor submission and enforce per-contributor uniqueness checks.",
                        evidence={
                            **st,
                            "correlation_group": f"flood_contrib:{cid}",
                        },
                        confidence=0.9,
                        contributor_id=cid,
                    )
                )

    metrics = {
        "exact_duplicate_groups": len(exact_dups),
        "near_duplicate_pairs": len(near_dup_pairs),
        "duplicate_clusters_count": len(clusters),
        "duplicate_clusters": clusters[:20],
        "redundant_images_count": redundant_total,
        "dataset_duplicate_ratio": duplicate_ratio,
        "contributor_flooding_stats": contributor_flood_stats,
        "batch_flooding_stats": {
            b: {"total_images": batch_totals[b], "redundant_images": batch_redundant[b]}
            for b in batch_totals
        },
    }
    return findings, metrics, similar_idx_pairs


def _analyze_label_flipping(
    valid_records: List[Dict[str, Any]],
    per_image_boxes: Dict[str, List[Dict[str, Any]]],
    reference_labels: Dict[str, List[int]],
    similar_pairs: List[Tuple[int, int, int]],
    hamming_threshold: int,
) -> Tuple[List[Finding], Dict[str, Any], List[Dict[str, Any]]]:
    """Detect confirmed reference label mismatches and suspicious similarity/feature label conflicts."""
    findings: List[Finding] = []
    confirmed_mismatches: List[Dict[str, Any]] = []
    similarity_conflicts: List[Dict[str, Any]] = []
    feature_conflicts: List[Dict[str, Any]] = []

    rec_by_rel = {r["rel_path"]: r for r in valid_records}

    # 1A. Confirmed Reference Label Comparison
    if reference_labels:
        for rec in valid_records:
            rel = rec["rel_path"]
            boxes = per_image_boxes.get(rel, [])
            if not boxes:
                continue
            obs_classes = sorted({int(b["class_id"]) for b in boxes})
            ref_cls = (
                reference_labels.get(rec["sha256"])
                or reference_labels.get(rel)
                or reference_labels.get(rec["path"].name)
                or reference_labels.get(rec["path"].stem)
            )
            if ref_cls is not None and obs_classes != sorted(set(ref_cls)):
                mismatch = {
                    "file": rel,
                    "contributor_id": rec["contributor_id"],
                    "batch_id": rec["batch_id"],
                    "observed_classes": obs_classes,
                    "reference_classes": sorted(set(ref_cls)),
                    "sha256": rec["sha256"],
                }
                confirmed_mismatches.append(mismatch)

        if confirmed_mismatches:
            by_contrib: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
            for m in confirmed_mismatches:
                by_contrib[m["contributor_id"]].append(m)
            for cid, items in by_contrib.items():
                batch_id = items[0]["batch_id"]
                findings.append(
                    _make_finding(
                        category="label_flipping",
                        title=f"Confirmed label mismatch against reference labels ({len(items)} image(s))",
                        description=(
                            f"Confirmed annotation discrepancy for {len(items)} image(s) from '{cid}' "
                            f"whose assigned classes conflict with trusted reference labels."
                        ),
                        severity=Severity.CRITICAL if len(items) >= 3 else Severity.HIGH,
                        affected_artifact=items[0]["file"],
                        recommended_disposition="QUARANTINE_AND_RELABLE",
                        recommended_action="Quarantine mismatched samples and restore trusted reference labels.",
                        evidence={
                            "finding_status": "CONFIRMED_ERROR",
                            "mismatches": items[:25],
                            "count": len(items),
                            "correlation_group": f"ref_mismatch:{cid}",
                            "affected_assets": [x["file"] for x in items],
                        },
                        confidence=1.0,
                        contributor_id=cid,
                        batch_id=batch_id,
                    )
                )

    # 1B. Suspicious Similarity-Based Label Conflicts (no reference needed)
    for idx_a, idx_b, dist in similar_pairs:
        rec_a, rec_b = valid_records[idx_a], valid_records[idx_b]
        boxes_a = per_image_boxes.get(rec_a["rel_path"], [])
        boxes_b = per_image_boxes.get(rec_b["rel_path"], [])
        if not boxes_a or not boxes_b:
            continue
        cls_a = sorted({int(b["class_id"]) for b in boxes_a})
        cls_b = sorted({int(b["class_id"]) for b in boxes_b})
        if cls_a != cls_b:
            conf = 0.95 if dist == 0 else round(max(0.65, 0.92 - 0.05 * dist), 4)
            conflict = {
                "image_a": rec_a["rel_path"],
                "classes_a": cls_a,
                "contributor_a": rec_a["contributor_id"],
                "image_b": rec_b["rel_path"],
                "classes_b": cls_b,
                "contributor_b": rec_b["contributor_id"],
                "hamming_distance": dist,
            }
            similarity_conflicts.append(conflict)

    if similarity_conflicts:
        findings.append(
            _make_finding(
                category="label_flipping",
                title=f"Suspicious label conflict across visually identical/near-identical images ({len(similarity_conflicts)} pair(s))",
                description=(
                    f"Detected {len(similarity_conflicts)} visually similar image pair(s) (pHash <= {hamming_threshold}) "
                    "carrying conflicting class labels. Marked as suspicious pattern requiring human review."
                ),
                severity=Severity.HIGH,
                affected_artifact=similarity_conflicts[0]["image_b"],
                recommended_disposition="MANUAL_LABEL_AUDIT",
                recommended_action="Inspect conflicting duplicate pairs to separate honest multi-annotator disagreement from adversarial label flipping.",
                evidence={
                    "finding_status": "SUSPICIOUS_PATTERN",
                    "conflicts": similarity_conflicts[:20],
                    "count": len(similarity_conflicts),
                    "correlation_group": "sim_label_conflict",
                    "affected_assets": sorted(
                        {c["image_a"] for c in similarity_conflicts} | {c["image_b"] for c in similarity_conflicts}
                    ),
                },
                confidence=round(max(0.70, sum(0.95 if c["hamming_distance"] == 0 else 0.80 for c in similarity_conflicts) / len(similarity_conflicts)), 4),
                contributor_id=similarity_conflicts[0]["contributor_b"],
                batch_id=rec_by_rel[similarity_conflicts[0]["image_b"]]["batch_id"],
            )
        )

    # 1C. Suspicious Visual-Feature Neighborhood Conflict (conservative guard against false positives)
    single_label_items: List[Tuple[int, int]] = []
    class_counts: Counter[int] = Counter()
    for idx, rec in enumerate(valid_records):
        boxes = per_image_boxes.get(rec["rel_path"], [])
        if not boxes:
            continue
        unique_cls = {int(b["class_id"]) for b in boxes}
        if len(unique_cls) == 1:
            cid_val = next(iter(unique_cls))
            single_label_items.append((idx, cid_val))
            class_counts[cid_val] += 1

    eligible_classes = {c for c, cnt in class_counts.items() if cnt >= 4}
    if len(eligible_classes) >= 2 and len(single_label_items) <= 800:
        elig_indices = [(idx, c) for idx, c in single_label_items if c in eligible_classes]
        if len(elig_indices) >= 8:
            vecs = np.vstack([valid_records[idx]["thumb_vec"] for idx, _ in elig_indices])
            norms = np.linalg.norm(vecs, axis=1, keepdims=True)
            vecs_norm = vecs / np.clip(norms, 1e-8, None)

            # Compute class centroids in normalized thumbnail space
            centroids: Dict[int, np.ndarray] = {}
            for c in eligible_classes:
                c_rows = [i for i, (_, cls_v) in enumerate(elig_indices) if cls_v == c]
                centroids[c] = vecs_norm[c_rows].mean(axis=0)

            parsed_ph = [imagehash.hex_to_hash(valid_records[idx]["phash"]) for idx, _ in elig_indices]
            for pos, (rec_idx, assigned_cls) in enumerate(elig_indices):
                dists: List[Tuple[float, int]] = []
                for other_pos, (_, other_cls) in enumerate(elig_indices):
                    if pos == other_pos:
                        continue
                    # Skip exact/near duplicates (already handled in 1B)
                    if int(parsed_ph[pos] - parsed_ph[other_pos]) <= hamming_threshold:
                        continue
                    d_cos = float(np.linalg.norm(vecs_norm[pos] - vecs_norm[other_pos]))
                    dists.append((d_cos, other_cls))
                if len(dists) < 3:
                    continue
                dists.sort(key=lambda t: t[0])
                top3_cls = [c for _, c in dists[:3]]
                if len(set(top3_cls)) == 1 and top3_cls[0] != assigned_cls:
                    nbr_cls = top3_cls[0]
                    d_own = float(np.linalg.norm(vecs_norm[pos] - centroids[assigned_cls]))
                    d_nbr = float(np.linalg.norm(vecs_norm[pos] - centroids[nbr_cls]))
                    if d_own > 1e-6 and (d_nbr / d_own) < 0.65:
                        rec = valid_records[rec_idx]
                        feature_conflicts.append(
                            {
                                "file": rec["rel_path"],
                                "assigned_class": assigned_cls,
                                "neighbor_consensus_class": nbr_cls,
                                "distance_ratio": round(d_nbr / d_own, 4),
                                "contributor_id": rec["contributor_id"],
                                "batch_id": rec["batch_id"],
                            }
                        )

    if feature_conflicts:
        findings.append(
            _make_finding(
                category="label_flipping",
                title=f"Suspicious visual-feature class outlier(s) ({len(feature_conflicts)} sample(s))",
                description=(
                    f"{len(feature_conflicts)} sample(s) disagree with their 3 nearest non-duplicate visual neighbors "
                    "and sit substantially closer to the neighbor class centroid. This is a heuristic suspicion signal, not proof of label flipping."
                ),
                severity=Severity.MEDIUM,
                affected_artifact=feature_conflicts[0]["file"],
                recommended_disposition="MANUAL_LABEL_AUDIT",
                recommended_action="Manually verify labels on visually anomalous samples before training.",
                evidence={
                    "finding_status": "SUSPICIOUS_PATTERN",
                    "outliers": feature_conflicts[:20],
                    "count": len(feature_conflicts),
                    "correlation_group": "feature_label_conflict",
                    "affected_assets": [x["file"] for x in feature_conflicts],
                },
                confidence=0.72,
                contributor_id=feature_conflicts[0]["contributor_id"],
                batch_id=feature_conflicts[0]["batch_id"],
            )
        )

    metrics = {
        "confirmed_label_mismatches_count": len(confirmed_mismatches),
        "similarity_label_conflicts_count": len(similarity_conflicts),
        "feature_label_conflicts_count": len(feature_conflicts),
    }
    return findings, metrics, confirmed_mismatches


def _analyze_systematic_mislabeling(
    valid_records: List[Dict[str, Any]],
    per_image_boxes: Dict[str, List[Dict[str, Any]]],
    confirmed_mismatches: List[Dict[str, Any]],
    reference_class_counts: Optional[Counter[int]] = None,
) -> Tuple[List[Finding], Dict[str, Any]]:
    """Identify statistically unusual contributor-wise or class-wise labeling patterns."""
    findings: List[Finding] = []
    contrib_class_counts: Dict[str, Counter[int]] = defaultdict(Counter)
    contrib_class_areas: Dict[str, Dict[int, List[float]]] = defaultdict(lambda: defaultdict(list))
    global_class_counts: Counter[int] = Counter()
    global_class_areas: Dict[int, List[float]] = defaultdict(list)

    for rec in valid_records:
        rel = rec["rel_path"]
        cid = rec["contributor_id"]
        for box in per_image_boxes.get(rel, []):
            cls_id = int(box["class_id"])
            area = float(box["area_norm"])
            contrib_class_counts[cid][cls_id] += 1
            global_class_counts[cls_id] += 1
            contrib_class_areas[cid][cls_id].append(area)
            global_class_areas[cls_id].append(area)

    # 2A. Contributor-wise Class Distribution Skew (Leave-one-out or Reference baseline)
    skewed_contributors: List[Dict[str, Any]] = []
    if len(global_class_counts) >= 2 and (len(contrib_class_counts) >= 2 or reference_class_counts):
        all_classes = sorted(set(global_class_counts.keys()) | set(reference_class_counts.keys() if reference_class_counts else set()))
        for cid, c_counts in contrib_class_counts.items():
            c_total = sum(c_counts.values())
            if c_total < 5:
                continue

            if reference_class_counts and sum(reference_class_counts.values()) >= 5:
                base_counts = reference_class_counts
            else:
                base_counts = global_class_counts - c_counts
            base_total = sum(base_counts.values())
            if base_total < 5:
                continue

            obs_vec = np.array([c_counts.get(k, 0) for k in all_classes], dtype=np.float64)
            base_vec = np.array([base_counts.get(k, 0) for k in all_classes], dtype=np.float64)
            base_probs = (base_vec + 1e-6) / (base_vec.sum() + 1e-6 * len(all_classes))
            exp_vec = base_probs * c_total

            # Only include classes with meaningful expected count >= 1.0 for chi-square stability
            mask = exp_vec >= 1.0
            if int(mask.sum()) < 2:
                continue
            chi_res = chisquare(f_obs=obs_vec[mask], f_exp=exp_vec[mask] * (obs_vec[mask].sum() / exp_vec[mask].sum()))
            p_val = float(chi_res.pvalue)
            obs_probs = (obs_vec + 1e-9) / (obs_vec.sum() + 1e-9 * len(all_classes))
            if np.allclose(obs_probs, base_probs, atol=1e-6):
                js_dist = 0.0
            else:
                js_val = float(jensenshannon(obs_probs, base_probs, base=2.0))
                js_dist = 0.0 if math.isnan(js_val) else js_val

            if p_val < 0.01 and js_dist >= 0.15:
                residuals = {
                    str(all_classes[i]): round(
                        float((obs_vec[i] - exp_vec[i]) / math.sqrt(max(1e-6, exp_vec[i] * (1.0 - base_probs[i])))),
                        3,
                    )
                    for i in range(len(all_classes))
                }
                skew_info = {
                    "contributor_id": cid,
                    "observed_counts": {str(k): int(c_counts.get(k, 0)) for k in all_classes},
                    "expected_counts": {str(all_classes[i]): round(float(exp_vec[i]), 2) for i in range(len(all_classes))},
                    "chi2_statistic": round(float(chi_res.statistic), 4),
                    "p_value": round(p_val, 6),
                    "js_distance": round(js_dist, 4),
                    "pearson_residuals": residuals,
                }
                skewed_contributors.append(skew_info)
                findings.append(
                    _make_finding(
                        category="systematic_mislabeling",
                        title=f"Contributor class-distribution skew detected ({cid})",
                        description=(
                            f"Contributor '{cid}' exhibits statistically significant class skew vs baseline "
                            f"(chi2={chi_res.statistic:.2f}, p={p_val:.2e}, JS={js_dist:.3f})."
                        ),
                        severity=Severity.HIGH if (p_val < 0.001 and js_dist >= 0.25) else Severity.MEDIUM,
                        affected_artifact=cid,
                        recommended_disposition="AUDIT_CONTRIBUTOR_LABEL_BATCH",
                        recommended_action="Audit this contributor's class definitions and inspect over-represented classes for systematic mislabeling.",
                        evidence={
                            **skew_info,
                            "correlation_group": f"sys_skew:{cid}",
                        },
                        confidence=round(min(0.9999, 1.0 - p_val), 4),
                        contributor_id=cid,
                    )
                )

    # 2B. Directed Pairwise Class Substitution from Confirmed Mismatches
    directed_substitutions: List[Dict[str, Any]] = []
    if confirmed_mismatches:
        transitions_by_contrib: Dict[str, Counter[Tuple[int, int]]] = defaultdict(Counter)
        errors_by_contrib: Counter[str] = Counter()
        for m in confirmed_mismatches:
            cid = m["contributor_id"]
            if len(m["reference_classes"]) == 1 and len(m["observed_classes"]) == 1:
                pair = (m["reference_classes"][0], m["observed_classes"][0])
                transitions_by_contrib[cid][pair] += 1
                errors_by_contrib[cid] += 1

        for cid, pair_counts in transitions_by_contrib.items():
            total_err = errors_by_contrib[cid]
            for (src_cls, dst_cls), cnt in pair_counts.most_common():
                share = cnt / float(max(1, total_err))
                if cnt >= 3 and share >= 0.60:
                    sub_info = {
                        "contributor_id": cid,
                        "expected_class": src_cls,
                        "observed_class": dst_cls,
                        "count": cnt,
                        "share_of_contributor_errors": round(share, 4),
                    }
                    directed_substitutions.append(sub_info)
                    findings.append(
                        _make_finding(
                            category="systematic_mislabeling",
                            title=f"Systematic directed class substitution ({src_cls} -> {dst_cls}) by {cid}",
                            description=(
                                f"Contributor '{cid}' systematically labeled reference class {src_cls} as {dst_cls} "
                                f"in {cnt}/{total_err} error(s) ({share*100:.1f}%)."
                            ),
                            severity=Severity.CRITICAL if cnt >= 5 else Severity.HIGH,
                            affected_artifact=cid,
                            recommended_disposition="QUARANTINE_AND_REMAP_LABELS",
                            recommended_action=f"Quarantine submissions from '{cid}' and audit class {src_cls} -> {dst_cls} remapping.",
                            evidence={
                                **sub_info,
                                "correlation_group": f"sys_sub:{cid}:{src_cls}->{dst_cls}",
                            },
                            confidence=1.0,
                            contributor_id=cid,
                        )
                    )

    # 2C. Contributor-wise Class Bounding Box Scale Anomaly
    if len(contrib_class_counts) >= 2:
        for cid, cls_map in contrib_class_areas.items():
            for cls_id, areas in cls_map.items():
                if len(areas) < 5:
                    continue
                other_areas: List[float] = []
                for other_cid, other_map in contrib_class_areas.items():
                    if other_cid != cid:
                        other_areas.extend(other_map.get(cls_id, []))
                if len(other_areas) < 5:
                    continue
                u_res = mannwhitneyu(areas, other_areas, alternative="two-sided")
                med_c = float(np.median(areas))
                med_o = float(np.median(other_areas))
                ratio = med_c / max(1e-6, med_o)
                if float(u_res.pvalue) < 0.01 and (ratio >= 3.0 or ratio <= 0.33):
                    findings.append(
                        _make_finding(
                            category="systematic_mislabeling",
                            title=f"Class geometry scale anomaly for class {cls_id} ({cid})",
                            description=(
                                f"Contributor '{cid}' annotated class {cls_id} with median normalized area {med_c:.4f} "
                                f"vs peer median {med_o:.4f} (p={u_res.pvalue:.2e})."
                            ),
                            severity=Severity.MEDIUM,
                            affected_artifact=cid,
                            recommended_disposition="MANUAL_ANNOTATION_QA",
                            recommended_action="Inspect contributor bounding boxes for class confusion or improper box sizing.",
                            evidence={
                                "contributor_id": cid,
                                "class_id": cls_id,
                                "contributor_median_area": round(med_c, 5),
                                "peer_median_area": round(med_o, 5),
                                "area_ratio": round(ratio, 3),
                                "p_value": round(float(u_res.pvalue), 6),
                                "correlation_group": f"sys_geom:{cid}:{cls_id}",
                            },
                            confidence=round(min(0.99, 1.0 - float(u_res.pvalue)), 4),
                            contributor_id=cid,
                        )
                    )

    metrics = {
        "contributors_observed": sorted(contrib_class_counts.keys()),
        "contributor_class_distributions": {cid: dict(cnt) for cid, cnt in contrib_class_counts.items()},
        "skewed_contributors_count": len(skewed_contributors),
        "directed_substitutions_count": len(directed_substitutions),
    }
    return findings, metrics


def _analyze_backdoor_patch_screening(
    valid_records: List[Dict[str, Any]],
    per_image_boxes: Dict[str, List[Dict[str, Any]]],
    min_group_size: int,
    label_purity_threshold: float,
) -> Tuple[List[Finding], Dict[str, Any]]:
    """Screen for repeated localized spatial patch patterns correlated with concentrated labels.

    Screening only — not proof of a backdoor; does not detect invisible or dynamic triggers.
    """
    findings: List[Finding] = []
    labeled_indices = [
        i for i, rec in enumerate(valid_records) if per_image_boxes.get(rec["rel_path"])
    ]
    if len(labeled_indices) < max(4, min_group_size) or len(labeled_indices) > 600:
        return findings, {"patch_screening_evaluated_images": len(labeled_indices), "suspicious_patch_clusters": 0}

    parsed_ph = {i: imagehash.hex_to_hash(valid_records[i]["phash"]) for i in labeled_indices}
    img_primary_cls: Dict[int, int] = {}
    global_cls_counts: Counter[int] = Counter()
    for i in labeled_indices:
        boxes = per_image_boxes[valid_records[i]["rel_path"]]
        # Primary label by most frequent class in image
        c = Counter(int(b["class_id"]) for b in boxes).most_common(1)[0][0]
        img_primary_cls[i] = c
        global_cls_counts[c] += 1

    patch_keys = list(valid_records[labeled_indices[0]]["patches"].keys())
    suspicious_clusters: List[Dict[str, Any]] = []
    n_total = len(labeled_indices)

    for pkey in patch_keys:
        # Filter images whose patch has genuine visual structure (std >= 12) and some contrast
        candidates: List[int] = []
        sigs: Dict[int, np.ndarray] = {}
        surrounds: Dict[int, float] = {}
        for i in labeled_indices:
            sig, s_diff = valid_records[i]["patches"][pkey]
            if float(sig.std()) >= 12.0:
                candidates.append(i)
                sigs[i] = sig
                surrounds[i] = s_diff

        if len(candidates) < min_group_size:
            continue

        used: Set[int] = set()
        for idx_pos, seed_i in enumerate(candidates):
            if seed_i in used:
                continue
            group = [seed_i]
            for other_i in candidates[idx_pos + 1 :]:
                if other_i in used:
                    continue
                # Must be visually distinct full images (avoid confusing near-duplicates with triggers)
                if int(parsed_ph[seed_i] - parsed_ph[other_i]) < 8:
                    continue
                mad = float(np.mean(np.abs(sigs[seed_i] - sigs[other_i])))
                if mad <= 12.0:
                    group.append(other_i)

            if len(group) < min_group_size:
                continue

            # Ensure pairwise distinctness among all group members
            distinct_group = [group[0]]
            for cand in group[1:]:
                if all(int(parsed_ph[cand] - parsed_ph[g]) >= 8 for g in distinct_group):
                    distinct_group.append(cand)
            if len(distinct_group) < min_group_size:
                continue

            used.update(distinct_group)
            group_classes = Counter(img_primary_cls[i] for i in distinct_group)
            top_cls, top_cnt = group_classes.most_common(1)[0]
            purity = top_cnt / float(len(distinct_group))
            mean_surround = float(np.mean([surrounds[i] for i in distinct_group]))

            # Hypergeometric label-concentration enrichment p-value
            k_pop = global_cls_counts[top_cls]
            p_enrich = float(hypergeom.sf(top_cnt - 1, n_total, k_pop, len(distinct_group)))

            if purity >= label_purity_threshold and (p_enrich < 0.05 or (purity == 1.0 and mean_surround >= 20.0)):
                files = [valid_records[i]["rel_path"] for i in distinct_group]
                contribs = Counter(valid_records[i]["contributor_id"] for i in distinct_group)
                dom_c = contribs.most_common(1)[0][0]
                dom_b = Counter(valid_records[i]["batch_id"] for i in distinct_group).most_common(1)[0][0]

                cluster_info = {
                    "patch_region": pkey,
                    "group_size": len(distinct_group),
                    "target_class": top_cls,
                    "label_purity": round(purity, 4),
                    "enrichment_p_value": round(p_enrich, 6),
                    "mean_surround_contrast": round(mean_surround, 2),
                    "contributors": dict(contribs),
                    "files": files,
                    "disclaimer": "Screening signal only — not proof of a backdoor. Detects repeated localized spatial patches correlated with label concentration.",
                }
                suspicious_clusters.append(cluster_info)
                conf = round(min(0.90, max(0.55, purity * (1.0 - min(0.4, p_enrich)))), 4)
                findings.append(
                    _make_finding(
                        category="backdoor_trigger_screening",
                        title=f"Suspicious repeated patch pattern correlated with class {top_cls} ({pkey})",
                        description=(
                            f"Screening alert: {len(distinct_group)} visually distinct images share a repeated spatial patch in "
                            f"'{pkey}' with {purity*100:.0f}% concentration on class {top_cls} (enrichment p={p_enrich:.3f}). "
                            "Note: This is heuristic screening, not definitive proof of a backdoor."
                        ),
                        severity=Severity.HIGH if len(distinct_group) >= 4 and purity >= 0.90 else Severity.MEDIUM,
                        affected_artifact=files[0],
                        recommended_disposition="MANUAL_SCREENING_REVIEW",
                        recommended_action="Visually inspect flagged images for injected stickers/watermarks/trigger patches and verify label provenance.",
                        evidence={
                            **cluster_info,
                            "correlation_group": f"patch_screen:{pkey}:{top_cls}",
                            "affected_assets": files,
                        },
                        confidence=conf,
                        contributor_id=dom_c,
                        batch_id=dom_b,
                    )
                )

    return findings, {
        "patch_screening_evaluated_images": len(labeled_indices),
        "suspicious_patch_clusters": len(suspicious_clusters),
        "patch_clusters": suspicious_clusters[:10],
    }


def _analyze_ood_samples(
    valid_records: List[Dict[str, Any]],
    reference_dataset_dir: Optional[str | Path],
    ood_distance_threshold: float,
    runtime_notes: List[str],
) -> Tuple[List[Finding], Dict[str, Any]]:
    """Run reference-based (or large-batch leave-one-out) statistical visual-feature OOD screening."""
    findings: List[Finding] = []
    if not valid_records:
        return findings, {"ood_mode": "skipped", "ood_flagged_count": 0}

    ref_vecs: Optional[np.ndarray] = None
    ood_mode = "self_baseline"

    if reference_dataset_dir:
        ref_root = resolve_safe_path(reference_dataset_dir, must_exist=True)
        if not ref_root.is_dir():
            raise ValidationError(f"Reference dataset path must be a directory: {ref_root}")
        ref_imgs = list_image_files(ref_root, recursive=True)
        loaded_ref: List[np.ndarray] = []
        for rp in ref_imgs[:500]:
            try:
                loaded_ref.append(_inspect_single_image(rp)["feature_vec"])
            except Exception:
                continue
        if len(loaded_ref) >= 5:
            ref_vecs = np.vstack(loaded_ref)
            ood_mode = "reference_baseline"
        else:
            runtime_notes.append("Reference dataset had <5 valid images for OOD baseline; falling back if target >= 8 images.")

    target_vecs = np.vstack([r["feature_vec"] for r in valid_records])

    if ref_vecs is None:
        if len(valid_records) < 8:
            runtime_notes.append("OOD screening skipped: no reference dataset provided and <8 target images for self-baseline.")
            return findings, {"ood_mode": "skipped_insufficient_samples", "ood_flagged_count": 0}
        baseline_vecs = target_vecs
        eff_threshold = max(ood_distance_threshold, 3.5)
    else:
        baseline_vecs = ref_vecs
        eff_threshold = ood_distance_threshold

    medians = np.median(baseline_vecs, axis=0)
    mads = np.median(np.abs(baseline_vecs - medians), axis=0)
    stds = baseline_vecs.std(axis=0)
    # Robust scale combining MAD (scaled for normal consistency) with std floor to avoid zero-division
    scales = np.maximum(1.4826 * mads, np.maximum(0.25 * stds, 1e-3))

    anomalies: List[Dict[str, Any]] = []
    for idx, rec in enumerate(valid_records):
        vec = rec["feature_vec"]
        z_scores = (vec - medians) / scales
        abs_z = np.abs(z_scores)
        rms_z = float(np.sqrt(np.mean(z_scores ** 2)))
        max_z = float(np.max(abs_z))

        if rms_z >= eff_threshold or max_z >= eff_threshold * 1.45:
            top_idxs = np.argsort(abs_z)[::-1][:3]
            top_feats = [
                {
                    "feature": FEATURE_NAMES[k],
                    "sample_value": round(float(vec[k]), 4),
                    "reference_median": round(float(medians[k]), 4),
                    "robust_z_score": round(float(z_scores[k]), 3),
                }
                for k in top_idxs
                if abs_z[k] >= 2.0
            ]
            anomalies.append(
                {
                    "file": rec["rel_path"],
                    "contributor_id": rec["contributor_id"],
                    "batch_id": rec["batch_id"],
                    "ood_rms_z_score": round(rms_z, 3),
                    "max_feature_z_score": round(max_z, 3),
                    "anomalous_features": top_feats,
                }
            )

    if anomalies:
        by_contrib: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for a in anomalies:
            by_contrib[a["contributor_id"]].append(a)
        for cid, items in by_contrib.items():
            batch_id = items[0]["batch_id"]
            findings.append(
                _make_finding(
                    category="ood_assessment",
                    title=f"Visual-feature OOD anomaly candidates detected ({len(items)} image(s), {cid})",
                    description=(
                        f"Statistical feature screening flagged {len(items)} image(s) from '{cid}' exceeding "
                        f"robust distance threshold ({eff_threshold:.2f}) against {ood_mode}."
                    ),
                    severity=Severity.HIGH if len(items) >= 3 else Severity.MEDIUM,
                    affected_artifact=items[0]["file"],
                    recommended_disposition="QUARANTINE_OOD_SAMPLES",
                    recommended_action="Inspect flagged OOD images for lighting, blur, exposure, sensor, or domain anomalies.",
                    evidence={
                        "ood_mode": ood_mode,
                        "distance_threshold": eff_threshold,
                        "anomalies": items[:25],
                        "count": len(items),
                        "limitations": "Statistical low-level feature screening (luminance, color, edges, blur, aspect ratio) does not detect semantic OOD objects with matching pixel statistics.",
                        "correlation_group": f"ood:{cid}:{batch_id}",
                        "affected_assets": [x["file"] for x in items],
                    },
                    confidence=round(min(0.95, 0.60 + 0.05 * min(7.0, max(x["ood_rms_z_score"] for x in items))), 4),
                    contributor_id=cid,
                    batch_id=batch_id,
                )
            )

    return findings, {
        "ood_mode": ood_mode,
        "ood_distance_threshold": eff_threshold,
        "ood_flagged_count": len(anomalies),
        "ood_samples": anomalies[:25],
    }


def _aggregate_contributor_and_batch_risk(
    findings: List[Finding],
    valid_records: List[Dict[str, Any]],
    default_contributor: str,
    default_batch: str,
) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Dict[str, Any]]]:
    """Aggregate findings by contributor and batch while preventing double-counting of correlated findings."""
    sev_order = {
        Severity.INFO: 0,
        Severity.LOW: 1,
        Severity.MEDIUM: 2,
        Severity.HIGH: 3,
        Severity.CRITICAL: 4,
    }

    contrib_totals: Counter[str] = Counter(r["contributor_id"] for r in valid_records)
    batch_totals: Counter[str] = Counter(r["batch_id"] for r in valid_records)
    if not contrib_totals:
        contrib_totals[default_contributor] = 0
    if not batch_totals:
        batch_totals[default_batch] = 0

    def _compute_bucket_summary(bucket_findings: List[Finding], total_samples: int) -> Dict[str, Any]:
        # Group correlated findings by correlation_group (or category fallback)
        groups: Dict[str, List[Finding]] = defaultdict(list)
        unique_assets: Set[str] = set()
        max_sev = Severity.INFO

        for f in bucket_findings:
            if sev_order[f.severity] > sev_order[max_sev]:
                max_sev = f.severity
            corr = str(f.evidence.get("correlation_group") or f.category)
            groups[corr].append(f)
            assets = f.evidence.get("affected_assets")
            if isinstance(assets, list):
                unique_assets.update(str(a) for a in assets)
            elif f.affected_artifact:
                unique_assets.add(f.affected_artifact)

        # Deduplicated scoring: full weight for top finding per correlation group, 0.25x for correlated secondary findings
        score = 0.0
        for grp_findings in groups.values():
            sorted_grp = sorted(grp_findings, key=lambda item: item.severity.weight, reverse=True)
            score += float(sorted_grp[0].severity.weight)
            for secondary in sorted_grp[1:]:
                score += 0.25 * float(secondary.severity.weight)
        score = round(min(100.0, score), 2)

        if score >= 75.0:
            rlevel = RiskLevel.CRITICAL.value
            disp = "REJECT_AND_QUARANTINE"
        elif score >= 45.0:
            rlevel = RiskLevel.HIGH.value
            disp = "QUARANTINE_FOR_AUDIT"
        elif score >= 20.0:
            rlevel = RiskLevel.MEDIUM.value
            disp = "MANUAL_REVIEW_REQUIRED"
        else:
            rlevel = RiskLevel.LOW.value
            disp = "ACCEPT_WITH_MONITORING"

        return {
            "total_samples": total_samples,
            "flagged_unique_assets_count": len(unique_assets),
            "raw_findings_count": len(bucket_findings),
            "deduplicated_finding_groups": len(groups),
            "max_severity": max_sev.value,
            "risk_score": score,
            "risk_level": rlevel,
            "recommended_disposition": disp,
            "categories": sorted({f.category for f in bucket_findings}),
        }

    findings_by_contrib: Dict[str, List[Finding]] = defaultdict(list)
    findings_by_batch: Dict[str, List[Finding]] = defaultdict(list)
    for f in findings:
        cid = f.contributor_id or default_contributor
        bid = f.batch_id or default_batch
        findings_by_contrib[cid].append(f)
        findings_by_batch[bid].append(f)

    all_contribs = sorted(set(contrib_totals.keys()) | set(findings_by_contrib.keys()))
    all_batches = sorted(set(batch_totals.keys()) | set(findings_by_batch.keys()))

    contributor_summary = {
        cid: _compute_bucket_summary(findings_by_contrib.get(cid, []), contrib_totals.get(cid, 0))
        for cid in all_contribs
    }
    batch_summary = {
        bid: _compute_bucket_summary(findings_by_batch.get(bid, []), batch_totals.get(bid, 0))
        for bid in all_batches
    }
    return contributor_summary, batch_summary


def _signed_manifest_payload(manifest: Dict[str, Any]) -> Dict[str, Any]:
    """Extract canonical unsigned payload fields from a signed dataset manifest."""
    return {
        "manifest_schema": manifest.get("manifest_schema"),
        "dataset_id": manifest.get("dataset_id"),
        "version": manifest.get("version"),
        "contributor_id": manifest.get("contributor_id"),
        "contributor_metadata": manifest.get("contributor_metadata") or {},
        "created_at_utc": manifest.get("created_at_utc"),
        "dataset_tree_sha256": manifest.get("dataset_tree_sha256"),
        "file_count": manifest.get("file_count"),
        "files": manifest.get("files") or {},
    }


def _derive_public_pem_from_private_pem(private_pem: bytes) -> bytes:
    """Derive public key SPKI PEM bytes from an Ed25519 private key PEM."""
    try:
        priv_key = serialization.load_pem_private_key(private_pem, password=None)
    except Exception as exc:
        raise CryptographicError(f"Invalid Ed25519 private key PEM: {exc}") from exc
    if not isinstance(priv_key, Ed25519PrivateKey):
        raise CryptographicError("Loaded key is not an Ed25519 private key.")
    return priv_key.public_key().public_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PublicFormat.SubjectPublicKeyInfo,
    )


def build_signed_dataset_manifest(
    dataset_dir: str | Path,
    dataset_id: str,
    version: str = "1.0.0",
    contributor_id: str = "contributor-unknown",
    contributor_metadata: Optional[Dict[str, Any]] = None,
    private_key_pem: Optional[bytes] = None,
    private_key_pem_path: Optional[str | Path] = None,
    output_path: Optional[str | Path] = None,
    exclude_names: Optional[Tuple[str, ...]] = ("manifest.json", "signed_manifest.json", ".DS_Store"),
) -> Dict[str, Any]:
    """Build and Ed25519-sign a dataset manifest containing file digests and tree hash.

    Private signing keys are used only in-memory for signing and are never persisted
    in the output manifest.
    """
    if not dataset_id or not str(dataset_id).strip():
        raise ValidationError("dataset_id cannot be empty.")
    if not version or not str(version).strip():
        raise ValidationError("version cannot be empty.")

    root = resolve_safe_path(dataset_dir, must_exist=True)
    if not root.is_dir():
        raise ValidationError(f"Dataset target must be a directory: {root}")

    priv_bytes = private_key_pem
    if priv_bytes is None and private_key_pem_path is not None:
        priv_path = resolve_safe_path(private_key_pem_path, must_exist=True)
        priv_bytes = priv_path.read_bytes()
    if not priv_bytes:
        raise CryptographicError("An Ed25519 private key PEM is required to sign a dataset manifest.")

    files = build_directory_manifest(root, exclude_names=exclude_names)
    tree_hash = sha256_json(files)
    pub_bytes = _derive_public_pem_from_private_pem(priv_bytes)
    pub_fingerprint = get_public_key_fingerprint(pub_bytes)

    payload: Dict[str, Any] = {
        "manifest_schema": SIGNED_DATASET_MANIFEST_SCHEMA,
        "dataset_id": str(dataset_id).strip(),
        "version": str(version).strip(),
        "contributor_id": str(contributor_id or "contributor-unknown").strip(),
        "contributor_metadata": dict(contributor_metadata or {}),
        "created_at_utc": utc_now_iso(),
        "dataset_tree_sha256": tree_hash,
        "file_count": len(files),
        "files": files,
    }
    signature_hex = ed25519_sign_payload(payload, priv_bytes)
    signed_manifest: Dict[str, Any] = {
        **payload,
        "signature_algorithm": "Ed25519",
        "public_key_fingerprint": pub_fingerprint,
        "signature_hex": signature_hex,
    }
    if output_path is not None:
        safe_write_json(output_path, signed_manifest)
    return signed_manifest


def verify_signed_dataset_manifest(
    dataset_dir: str | Path,
    signed_manifest_or_path: Dict[str, Any] | str | Path,
    public_key_pem: Optional[bytes] = None,
    public_key_pem_path: Optional[str | Path] = None,
    trusted_key_fingerprints: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Verify an Ed25519-signed dataset manifest using trusted public keys only."""
    errors: List[str] = []
    root = resolve_safe_path(dataset_dir, must_exist=True)
    if not root.is_dir():
        raise ValidationError(f"Dataset path must be a directory: {root}")

    if isinstance(signed_manifest_or_path, (str, Path)):
        manifest = safe_read_json(signed_manifest_or_path)
    else:
        manifest = signed_manifest_or_path

    if not isinstance(manifest, dict) or manifest.get("manifest_schema") != SIGNED_DATASET_MANIFEST_SCHEMA:
        raise ValidationError("Invalid signed dataset manifest schema.")

    pub_bytes = public_key_pem
    if pub_bytes is None:
        pub_bytes = load_ed25519_public_key_pem(public_key_pem_path)
    if not pub_bytes:
        raise CryptographicError("A trusted Ed25519 public key is required to verify a signed dataset manifest.")

    actual_pub_fp = get_public_key_fingerprint(pub_bytes)
    claimed_fp = str(manifest.get("public_key_fingerprint") or "").strip().lower()
    key_trusted = True
    if claimed_fp and not constant_time_compare(claimed_fp, actual_pub_fp):
        key_trusted = False
        errors.append(
            f"Public key fingerprint mismatch: manifest claims '{claimed_fp[:16]}...', "
            f"but provided trusted key is '{actual_pub_fp[:16]}...'."
        )
    if trusted_key_fingerprints is not None:
        allowed_fps = {str(fp).strip().lower() for fp in trusted_key_fingerprints if str(fp).strip()}
        if actual_pub_fp.lower() not in allowed_fps:
            key_trusted = False
            errors.append(f"Public key fingerprint '{actual_pub_fp[:16]}...' is not in the trusted key list.")

    sig_hex = str(manifest.get("signature_hex") or "").strip()
    sig_alg = str(manifest.get("signature_algorithm") or "").strip()
    payload = _signed_manifest_payload(manifest)
    signature_valid = False
    if sig_alg != "Ed25519":
        errors.append(f"Unsupported or missing signature algorithm: '{sig_alg}'.")
    elif not sig_hex:
        errors.append("Missing Ed25519 signature_hex in signed dataset manifest.")
    else:
        signature_valid = ed25519_verify_payload(payload, sig_hex, pub_bytes)
        if not signature_valid:
            errors.append("Ed25519 signature verification failed for dataset manifest.")

    files = manifest.get("files") or {}
    if not isinstance(files, dict):
        raise ValidationError("Signed manifest 'files' field must be a dictionary.")

    expected_tree_hash = str(manifest.get("dataset_tree_sha256") or "").strip().lower()
    recomputed_manifest_files_hash = sha256_json(files)
    tree_hash_consistent = bool(
        expected_tree_hash and constant_time_compare(expected_tree_hash, recomputed_manifest_files_hash)
    )
    if not tree_hash_consistent:
        errors.append("Manifest dataset_tree_sha256 does not match its embedded file entries.")

    current_files = build_directory_manifest(
        root,
        exclude_names=("manifest.json", "signed_manifest.json", ".DS_Store"),
    )
    expected_keys = set(files.keys())
    current_keys = set(current_files.keys())
    matched: List[str] = []
    modified: List[str] = []
    missing = sorted(expected_keys - current_keys)
    unexpected = sorted(current_keys - expected_keys)
    for rel in sorted(expected_keys & current_keys):
        exp_hash = str((files[rel] or {}).get("sha256", "")).strip().lower()
        exp_size = (files[rel] or {}).get("size_bytes")
        cur_hash = current_files[rel]["sha256"]
        cur_size = current_files[rel]["size_bytes"]
        size_ok = exp_size is None or int(exp_size) == int(cur_size)
        if exp_hash and constant_time_compare(exp_hash, cur_hash) and size_ok:
            matched.append(rel)
        else:
            modified.append(rel)

    manifest_diff = {
        "matched": matched,
        "modified": modified,
        "missing": missing,
        "unexpected": unexpected,
    }
    files_intact = not (modified or missing or unexpected)
    if not files_intact:
        errors.append(
            f"Dataset files differ from signed manifest: {len(modified)} modified, "
            f"{len(missing)} missing, {len(unexpected)} unexpected."
        )

    valid = bool(signature_valid and key_trusted and tree_hash_consistent and files_intact)
    return {
        "valid": valid,
        "signature_valid": signature_valid,
        "key_trusted": key_trusted,
        "tree_hash_consistent": tree_hash_consistent,
        "files_intact": files_intact,
        "dataset_id": manifest.get("dataset_id"),
        "version": manifest.get("version"),
        "contributor_id": manifest.get("contributor_id"),
        "dataset_tree_sha256": expected_tree_hash,
        "current_tree_sha256": sha256_json(current_files),
        "public_key_fingerprint": actual_pub_fp,
        "manifest_diff": manifest_diff,
        "errors": errors,
    }


def verify_dataset_integrity(
    dataset_dir: str | Path,
    contributor_id: str = "contributor-unknown",
    format_hint: str = "auto",
    coco_json_path: Optional[str | Path] = None,
    manifest_path: Optional[str | Path] = None,
    hamming_threshold: int = 4,
    num_classes: Optional[int] = None,
    batch_id: Optional[str] = None,
    metadata_path: Optional[str | Path] = None,
    reference_labels_path: Optional[str | Path] = None,
    reference_dataset_dir: Optional[str | Path] = None,
    enable_advanced_screening: bool = True,
    ood_distance_threshold: float = 3.0,
    flooding_min_cluster_size: int = 3,
    flooding_contributor_ratio_threshold: float = 0.30,
    trigger_min_group_size: int = 3,
    trigger_label_purity_threshold: float = 0.80,
    audit_logger: Optional[Any] = None,
    signed_manifest_path: Optional[str | Path] = None,
    public_key_pem_path: Optional[str | Path] = None,
    trusted_key_fingerprints: Optional[Sequence[str]] = None,
) -> VerificationReport:
    """Run cryptographic, structural, and advanced training-data threat checks on a CV dataset."""
    started_at = utc_now_iso()
    report_id = new_uuid("DSR")
    default_batch = batch_id or "batch-default"
    findings: List[Finding] = []
    errors: List[str] = []
    runtime_notes: List[str] = [
        "Checks performed: SHA-256 integrity, image decode verification, exact & perceptual duplicate clustering/flooding, YOLO/COCO validation, label-flipping & systematic mislabeling analysis, localized patch-trigger screening, and statistical OOD screening.",
        "Limitation notice: Backdoor/trigger screening detects only repeated localized spatial patches correlated with concentrated labels — it is screening, not proof of a backdoor, and does not detect invisible/frequency-domain or dynamic semantic triggers.",
        "Limitation notice: Statistical OOD screening evaluates low-level photometric/structural image features and does not detect semantic OOD concepts sharing similar pixel distributions.",
    ]

    try:
        root = resolve_safe_path(dataset_dir, must_exist=True)
        if not root.is_dir():
            raise ValidationError(f"Dataset path must be a directory: {root}")
    except Exception as exc:
        return VerificationReport(
            report_id=report_id,
            module_name="dataset_integrity",
            target=str(dataset_dir),
            contributor_id=contributor_id,
            status=ModuleStatus.ERROR,
            summary=f"Dataset path validation failed: {exc}",
            started_at_utc=started_at,
            errors=[str(exc)],
        )

    # 1. Manifest verification & tree hash
    current_manifest = build_directory_manifest(root)
    dataset_tree_sha256 = sha256_json(current_manifest)

    signed_manifest_target = signed_manifest_path
    if manifest_path:
        try:
            expected_manifest = safe_read_json(manifest_path)
            if not isinstance(expected_manifest, dict):
                raise ValidationError("Manifest JSON must map relative file paths to metadata dicts.")
            if expected_manifest.get("manifest_schema") == SIGNED_DATASET_MANIFEST_SCHEMA:
                signed_manifest_target = manifest_path
            else:
                diff = verify_directory_manifest(root, expected_manifest)
                if diff["modified"] or diff["missing"] or diff["unexpected"]:
                    findings.append(
                        _make_finding(
                            category="cryptographic_manifest",
                            title="Dataset SHA-256 manifest mismatch",
                            description=(
                                f"Manifest drift detected: {len(diff['modified'])} modified, "
                                f"{len(diff['missing'])} missing, {len(diff['unexpected'])} unexpected file(s)."
                            ),
                            severity=Severity.CRITICAL,
                            affected_artifact=str(root),
                            recommended_disposition="QUARANTINE_SUBMISSION",
                            recommended_action="Quarantine the contributor submission and reconcile file changes against signed manifest.",
                            evidence={
                                "modified": diff["modified"][:20],
                                "missing": diff["missing"][:20],
                                "unexpected": diff["unexpected"][:20],
                                "matched_count": len(diff["matched"]),
                                "correlation_group": "manifest_mismatch",
                            },
                            confidence=1.0,
                            contributor_id=contributor_id,
                            batch_id=default_batch,
                        )
                    )
        except Exception as exc:
            errors.append(f"Manifest verification error: {exc}")

    if signed_manifest_target:
        try:
            sm_res = verify_signed_dataset_manifest(
                dataset_dir=root,
                signed_manifest_or_path=signed_manifest_target,
                public_key_pem_path=public_key_pem_path,
                trusted_key_fingerprints=trusted_key_fingerprints,
            )
            if not sm_res["valid"]:
                diff = sm_res["manifest_diff"]
                findings.append(
                    _make_finding(
                        category="cryptographic_manifest",
                        title="Signed dataset manifest verification failed",
                        description="; ".join(sm_res["errors"]) or "Signed dataset manifest integrity check failed.",
                        severity=Severity.CRITICAL,
                        affected_artifact=str(root),
                        recommended_disposition="QUARANTINE_SUBMISSION",
                        recommended_action="Reject or quarantine dataset until signed manifest and trusted Ed25519 key verification pass.",
                        evidence={
                            "signature_valid": sm_res["signature_valid"],
                            "key_trusted": sm_res["key_trusted"],
                            "tree_hash_consistent": sm_res["tree_hash_consistent"],
                            "files_intact": sm_res["files_intact"],
                            "modified": diff["modified"][:20],
                            "missing": diff["missing"][:20],
                            "unexpected": diff["unexpected"][:20],
                            "public_key_fingerprint": sm_res["public_key_fingerprint"],
                            "correlation_group": "signed_manifest_failure",
                        },
                        confidence=1.0,
                        contributor_id=str(sm_res.get("contributor_id") or contributor_id),
                        batch_id=default_batch,
                    )
                )
        except Exception as exc:
            findings.append(
                _make_finding(
                    category="cryptographic_manifest",
                    title="Signed dataset manifest could not be verified",
                    description=f"Signed manifest verification failed: {exc}",
                    severity=Severity.CRITICAL,
                    affected_artifact=str(signed_manifest_target),
                    recommended_disposition="QUARANTINE_SUBMISSION",
                    recommended_action="Provide a valid trusted Ed25519 public key and intact signed manifest.",
                    evidence={"error": str(exc), "correlation_group": "signed_manifest_failure"},
                    confidence=1.0,
                    contributor_id=contributor_id,
                    batch_id=default_batch,
                )
            )
            errors.append(f"Signed manifest verification error: {exc}")

    # 2. Image enumeration and decode verification
    image_paths = list_image_files(root, recursive=True)
    if not image_paths:
        findings.append(
            _make_finding(
                category="dataset_structure",
                title="No image files discovered",
                description=f"No supported image files found under '{root}'.",
                severity=Severity.HIGH,
                affected_artifact=str(root),
                recommended_disposition="REJECT_EMPTY_DATASET",
                recommended_action="Verify dataset path and supported image extensions.",
                evidence={"directory": str(root)},
                confidence=1.0,
                contributor_id=contributor_id,
                batch_id=default_batch,
            )
        )

    valid_records: List[Dict[str, Any]] = []
    corrupt_files: List[Dict[str, str]] = []
    blank_images: List[str] = []

    for img_path in image_paths:
        rel = img_path.relative_to(root).as_posix()
        try:
            rec = _inspect_single_image(img_path)
            rec["rel_path"] = rel
            valid_records.append(rec)
            if rec["std_luminance"] < 1.0:
                blank_images.append(rel)
        except Exception as exc:
            corrupt_files.append({"file": rel, "error": str(exc)})

    if corrupt_files:
        findings.append(
            _make_finding(
                category="file_corruption",
                title="Corrupted or unreadable image files detected",
                description=f"{len(corrupt_files)} image file(s) failed decode/verification.",
                severity=Severity.HIGH,
                affected_artifact=corrupt_files[0]["file"],
                recommended_disposition="REMOVE_CORRUPT_ASSETS",
                recommended_action="Remove or re-acquire corrupted images before training or evaluation.",
                evidence={
                    "corrupt_files": corrupt_files[:25],
                    "count": len(corrupt_files),
                    "correlation_group": "file_corruption",
                    "affected_assets": [c["file"] for c in corrupt_files],
                },
                confidence=1.0,
                contributor_id=contributor_id,
                batch_id=default_batch,
            )
        )

    if blank_images:
        findings.append(
            _make_finding(
                category="pixel_anomaly",
                title="Uniform / near-blank images detected",
                description=f"{len(blank_images)} image(s) have near-zero pixel variance (std < 1.0).",
                severity=Severity.MEDIUM,
                affected_artifact=blank_images[0],
                recommended_disposition="INSPECT_SENSOR_DROPOUT",
                recommended_action="Inspect blank frames for sensor dropout or pipeline export errors.",
                evidence={
                    "files": blank_images[:25],
                    "count": len(blank_images),
                    "correlation_group": "blank_frames",
                    "affected_assets": blank_images,
                },
                confidence=0.95,
                contributor_id=contributor_id,
                batch_id=default_batch,
            )
        )

    # 3. Resolve optional metadata & COCO / YOLO annotations
    meta_lookup = _load_optional_metadata_table(metadata_path, root)
    resolved_coco = _find_coco_json(root, coco_json_path) if (coco_json_path or format_hint in ("auto", "coco")) else None
    detected_format = _detect_dataset_format(root, format_hint, resolved_coco)
    ann_metrics: Dict[str, Any] = {"dataset_format": detected_format}
    per_image_boxes: Dict[str, List[Dict[str, Any]]] = {}
    coco_meta_by_rel: Dict[str, Dict[str, Any]] = {}

    if detected_format == "yolo":
        yolo_findings, yolo_metrics, per_image_boxes = _validate_yolo_annotations(
            root, valid_records, num_classes, contributor_id, default_batch
        )
        findings.extend(yolo_findings)
        ann_metrics.update(yolo_metrics)
    elif detected_format == "coco":
        if resolved_coco is None:
            findings.append(
                _make_finding(
                    category="annotation_schema",
                    title="COCO JSON file not found",
                    description="Dataset format set to COCO, but no annotation JSON file was located.",
                    severity=Severity.HIGH,
                    affected_artifact=str(root),
                    recommended_disposition="PROVIDE_COCO_JSON",
                    recommended_action="Provide an explicit COCO annotation JSON path.",
                    evidence={"directory": str(root)},
                    confidence=1.0,
                    contributor_id=contributor_id,
                    batch_id=default_batch,
                )
            )
        else:
            try:
                coco_findings, coco_metrics, per_image_boxes, coco_meta_by_rel = _validate_coco_annotations(
                    resolved_coco, root, valid_records, contributor_id, default_batch
                )
                findings.extend(coco_findings)
                ann_metrics.update(coco_metrics)
            except Exception as exc:
                errors.append(f"COCO validation error: {exc}")

    # Assign contributor & batch to each valid image record
    for rec in valid_records:
        cid, bid = _resolve_sample_provenance(
            rec, root, meta_lookup, contributor_id, default_batch, coco_meta_by_rel.get(rec["rel_path"])
        )
        rec["contributor_id"] = cid
        rec["batch_id"] = bid

    # 4. Near-Duplicate Clustering & Flooding Analysis
    dup_findings, dup_metrics, similar_pairs = _analyze_near_duplicate_flooding(
        valid_records,
        hamming_threshold=hamming_threshold,
        min_cluster_size=flooding_min_cluster_size,
        contributor_ratio_threshold=flooding_contributor_ratio_threshold,
        runtime_notes=runtime_notes,
    )
    findings.extend(dup_findings)

    # 5. Advanced Threat Screening (Label Flipping, Systematic Mislabeling, Backdoor Screening, OOD)
    adv_metrics: Dict[str, Any] = {}
    if enable_advanced_screening and valid_records:
        try:
            ref_labels = _load_reference_labels(reference_labels_path, root)
        except Exception as exc:
            ref_labels = {}
            errors.append(f"Reference labels load error: {exc}")

        lf_findings, lf_metrics, confirmed_mismatches = _analyze_label_flipping(
            valid_records=valid_records,
            per_image_boxes=per_image_boxes,
            reference_labels=ref_labels,
            similar_pairs=similar_pairs,
            hamming_threshold=hamming_threshold,
        )
        findings.extend(lf_findings)
        adv_metrics.update(lf_metrics)

        ref_cls_counts: Optional[Counter[int]] = None
        if ref_labels:
            ref_cls_counts = Counter()
            for clist in ref_labels.values():
                for c in clist:
                    ref_cls_counts[c] += 1

        sm_findings, sm_metrics = _analyze_systematic_mislabeling(
            valid_records=valid_records,
            per_image_boxes=per_image_boxes,
            confirmed_mismatches=confirmed_mismatches,
            reference_class_counts=ref_cls_counts,
        )
        findings.extend(sm_findings)
        adv_metrics.update(sm_metrics)

        bd_findings, bd_metrics = _analyze_backdoor_patch_screening(
            valid_records=valid_records,
            per_image_boxes=per_image_boxes,
            min_group_size=trigger_min_group_size,
            label_purity_threshold=trigger_label_purity_threshold,
        )
        findings.extend(bd_findings)
        adv_metrics.update(bd_metrics)

        try:
            ood_findings, ood_metrics = _analyze_ood_samples(
                valid_records=valid_records,
                reference_dataset_dir=reference_dataset_dir,
                ood_distance_threshold=ood_distance_threshold,
                runtime_notes=runtime_notes,
            )
            findings.extend(ood_findings)
            adv_metrics.update(ood_metrics)
        except Exception as exc:
            errors.append(f"OOD screening error: {exc}")

    # 6. Deduplicated Contributor & Batch Risk Aggregation
    contributor_risk_summary, batch_risk_summary = _aggregate_contributor_and_batch_risk(
        findings=findings,
        valid_records=valid_records,
        default_contributor=contributor_id,
        default_batch=default_batch,
    )

    # Determine final status
    severities = {f.severity for f in findings}
    if errors and not valid_records:
        status = ModuleStatus.ERROR
    elif Severity.CRITICAL in severities or Severity.HIGH in severities:
        status = ModuleStatus.FAIL
    elif Severity.MEDIUM in severities or Severity.LOW in severities or errors:
        status = ModuleStatus.WARN
    else:
        status = ModuleStatus.PASS

    metrics = {
        "total_files_in_manifest": len(current_manifest),
        "total_images_found": len(image_paths),
        "valid_images_count": len(valid_records),
        "corrupt_images_count": len(corrupt_files),
        "blank_images_count": len(blank_images),
        "dataset_tree_sha256": dataset_tree_sha256,
        "contributor_risk_summary": contributor_risk_summary,
        "batch_risk_summary": batch_risk_summary,
        **dup_metrics,
        **ann_metrics,
        **adv_metrics,
    }

    summary = (
        f"Scanned {len(image_paths)} image(s) ({detected_format} format): "
        f"{len(valid_records)} valid, {len(corrupt_files)} corrupt, "
        f"{len(findings)} finding(s)."
    )

    report = VerificationReport(
        report_id=report_id,
        module_name="dataset_integrity",
        target=str(root),
        contributor_id=contributor_id,
        status=status,
        summary=summary,
        started_at_utc=started_at,
        completed_at_utc=utc_now_iso(),
        artifact_sha256=dataset_tree_sha256,
        metrics=metrics,
        findings=findings,
        runtime_notes=runtime_notes,
        errors=errors,
    )
    if audit_logger is not None:
        audit_logger.log_report(report, event_type="DATASET_INTEGRITY_SCAN")
    return report
