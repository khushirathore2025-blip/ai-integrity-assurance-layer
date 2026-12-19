"""Distribution shift, embedding drift, model behavior monitoring, and historical trend analysis.

Phase 1 capabilities (preserved):
- Visual image feature extraction (luminance, contrast, RGB, Canny edges, Laplacian blur, aspect ratio)
- Two-sample KS test, PSI, and Jensen-Shannon histogram & YOLO class divergence

Phase 2D capabilities:
- Structured numerical, categorical, missing-value, range, and outlier distribution drift
- Precomputed embedding drift analysis (centroid cosine similarity, RBF MMD^2, sample anomaly screening)
- Model behavior drift (class frequency, confidence distribution, Shannon entropy, class dominance, instability)
- Distinction between input-population-driven shift and isolated model behavior drift
- Historical drift trend & recovery monitoring via AuditLogger (zero SQLite schema changes)
- Phase 2C provenance correlation (workflow_id, model_id, model_version, dataset_batch) without fabrication
"""

from __future__ import annotations

from collections import Counter
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image
from scipy.spatial.distance import jensenshannon
from scipy.stats import chi2_contingency, ks_2samp

from modules.inference_provenance import reconstruct_workflow_lineage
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
from utils.file_utils import list_image_files, resolve_safe_path, safe_read_json
from utils.hash_utils import sha256_json

FEATURE_NAMES: Tuple[str, ...] = (
    "mean_luminance",
    "contrast_std",
    "red_mean",
    "green_mean",
    "blue_mean",
    "edge_density",
    "blur_laplacian_var",
    "aspect_ratio",
)


def _make_drift_finding(
    category: str,
    title: str,
    explanation: str,
    severity: Severity,
    feature_or_model_id: str,
    statistical_metric: str,
    reference_value: Any,
    current_value: Any,
    threshold: Any,
    recommended_action: str,
    affected_artifact: str,
    confidence: Optional[float] = None,
    provenance: Optional[Dict[str, Any]] = None,
    extra_evidence: Optional[Dict[str, Any]] = None,
) -> Finding:
    """Build a standardized Phase 2D drift Finding with full statistical and provenance evidence."""
    ev: Dict[str, Any] = {
        "drift_category": category,
        "feature_or_model_id": feature_or_model_id,
        "statistical_metric": statistical_metric,
        "reference_value": reference_value,
        "current_value": current_value,
        "threshold": threshold,
    }
    if provenance:
        ev["provenance"] = provenance
    if extra_evidence:
        ev.update(extra_evidence)

    return Finding(
        finding_id=new_uuid("DF"),
        category=category,
        title=title,
        description=explanation,
        severity=severity,
        evidence=ev,
        confidence=confidence,
        recommended_action=recommended_action,
        affected_artifact=affected_artifact,
        recommended_disposition="INVESTIGATE_DRIFT" if severity in (Severity.LOW, Severity.MEDIUM) else "PAUSE_AND_RECALIBRATE",
    )


def _extract_image_features(root: Path) -> Tuple[List[Dict[str, float]], np.ndarray, List[str]]:
    """Extract deterministic visual statistics and aggregated luminance histogram from images."""
    image_paths = list_image_files(root, recursive=True)
    records: List[Dict[str, float]] = []
    hist_accum = np.zeros(32, dtype=np.float64)
    skipped: List[str] = []

    for img_path in image_paths:
        try:
            with Image.open(img_path) as pil_img:
                rgb = np.asarray(pil_img.convert("RGB"), dtype=np.uint8)
        except Exception as exc:
            skipped.append(f"{img_path.name}: {exc}")
            continue

        h, w = rgb.shape[:2]
        if h == 0 or w == 0:
            skipped.append(f"{img_path.name}: zero dimension")
            continue

        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        edges = cv2.Canny(gray, 80, 160)
        lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())

        hist, _ = np.histogram(gray, bins=32, range=(0, 256))
        hist_accum += hist.astype(np.float64)

        records.append(
            {
                "mean_luminance": float(gray.mean()),
                "contrast_std": float(gray.std()),
                "red_mean": float(rgb[:, :, 0].mean()),
                "green_mean": float(rgb[:, :, 1].mean()),
                "blue_mean": float(rgb[:, :, 2].mean()),
                "edge_density": float((edges > 0).mean()),
                "blur_laplacian_var": lap_var,
                "aspect_ratio": float(w) / float(h),
            }
        )

    total_hist = hist_accum.sum()
    norm_hist = hist_accum / total_hist if total_hist > 0 else hist_accum
    return records, norm_hist, skipped


def _compute_psi(baseline: np.ndarray, target: np.ndarray, bins: int = 10) -> float:
    """Compute Population Stability Index using baseline quantile bin edges."""
    if len(baseline) < 2 or len(target) < 2:
        return 0.0
    quantiles = np.linspace(0.0, 1.0, bins + 1)
    edges = np.unique(np.quantile(baseline, quantiles))
    if len(edges) < 3:
        return 0.0
    edges[0] = -np.inf
    edges[-1] = np.inf

    base_counts, _ = np.histogram(baseline, bins=edges)
    targ_counts, _ = np.histogram(target, bins=edges)

    eps = 1e-6
    base_pct = np.clip(base_counts / max(1, len(baseline)), eps, None)
    targ_pct = np.clip(targ_counts / max(1, len(target)), eps, None)
    psi = float(np.sum((targ_pct - base_pct) * np.log(targ_pct / base_pct)))
    return max(0.0, round(psi, 4))


def _safe_js_distance(p: np.ndarray, q: np.ndarray) -> float:
    """Compute Jensen-Shannon distance safely without NaN warnings on identical distributions."""
    p_norm = np.asarray(p, dtype=np.float64)
    q_norm = np.asarray(q, dtype=np.float64)
    if p_norm.sum() <= 0 or q_norm.sum() <= 0:
        return 0.0
    p_norm = (p_norm + 1e-12) / (p_norm.sum() + 1e-12 * len(p_norm))
    q_norm = (q_norm + 1e-12) / (q_norm.sum() + 1e-12 * len(q_norm))
    if np.allclose(p_norm, q_norm, atol=1e-7):
        return 0.0
    val = float(jensenshannon(p_norm, q_norm, base=2.0))
    return 0.0 if math.isnan(val) else round(val, 4)


def _shannon_entropy(counts: Sequence[int] | np.ndarray) -> float:
    """Compute Shannon entropy in bits over discrete frequency counts."""
    arr = np.asarray(counts, dtype=np.float64)
    total = arr.sum()
    if total <= 0:
        return 0.0
    probs = arr[arr > 0] / total
    return round(float(-np.sum(probs * np.log2(probs))), 4)


def _extract_yolo_class_counts(root: Path) -> Counter[int]:
    """Count class occurrences from YOLO .txt label files if present."""
    labels_dir = root / "labels" if (root / "labels").is_dir() else root
    counts: Counter[int] = Counter()
    for lbl in labels_dir.rglob("*.txt"):
        if lbl.name.lower() in {"classes.txt", "obj.names", "readme.txt"}:
            continue
        try:
            for line in lbl.read_text(encoding="utf-8").splitlines():
                parts = line.strip().split()
                if len(parts) >= 5:
                    counts[int(parts[0])] += 1
        except Exception:
            continue
    return counts


def _classify_drift_severity(
    metric_value: float,
    warn_thr: float,
    high_thr: float,
    crit_thr: Optional[float] = None,
) -> Severity:
    if crit_thr is not None and metric_value >= crit_thr:
        return Severity.CRITICAL
    if metric_value >= high_thr:
        return Severity.HIGH
    if metric_value >= warn_thr:
        return Severity.MEDIUM
    return Severity.LOW


def resolve_provenance_context(
    provenance_source: Optional[Dict[str, Any] | str | Path] = None,
    dataset_batch: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Extract real Phase 2C workflow/model provenance metadata without fabricating missing fields."""
    if provenance_source is None and dataset_batch is None:
        return None

    context: Dict[str, Any] = {
        "workflow_id": None,
        "model_id": None,
        "model_version": None,
        "model_fingerprint": None,
        "dataset_batch": dataset_batch,
    }
    if provenance_source is None:
        return context

    if isinstance(provenance_source, (str, Path)):
        loaded = safe_read_json(provenance_source)
    else:
        loaded = provenance_source

    if isinstance(loaded, dict) and "events" in loaded:
        recon = reconstruct_workflow_lineage(loaded)
        context["workflow_id"] = recon.get("workflow_id")
        hist = recon.get("model_execution_history") or {}
        if hist:
            models_summary = []
            for mid, execs in hist.items():
                last_exec = execs[-1]
                models_summary.append(
                    {
                        "model_id": mid,
                        "model_version": last_exec.get("model_version"),
                        "model_fingerprint": last_exec.get("model_fingerprint"),
                    }
                )
            context["model_id"] = models_summary[0]["model_id"] if len(models_summary) == 1 else [m["model_id"] for m in models_summary]
            context["model_version"] = models_summary[0]["model_version"] if len(models_summary) == 1 else [m["model_version"] for m in models_summary]
            context["model_fingerprint"] = models_summary[0]["model_fingerprint"] if len(models_summary) == 1 else [m["model_fingerprint"] for m in models_summary]
    elif isinstance(loaded, dict):
        for k in ("workflow_id", "model_id", "model_version", "model_fingerprint", "dataset_batch"):
            if k in loaded and loaded[k] is not None:
                context[k] = loaded[k]
    return context


# ==============================================================================
# 1. Structured Tabular / Feature Distribution Drift
# ==============================================================================


def _load_records_input(data_or_path: List[Dict[str, Any]] | str | Path) -> List[Dict[str, Any]]:
    if isinstance(data_or_path, (str, Path)):
        loaded = safe_read_json(data_or_path)
    else:
        loaded = data_or_path
    if isinstance(loaded, dict) and "records" in loaded:
        loaded = loaded["records"]
    if not isinstance(loaded, list):
        raise ValidationError("Feature drift input must be a list of JSON objects (or object with 'records').")
    return [r for r in loaded if isinstance(r, dict)]


def _is_missing_val(v: Any) -> bool:
    if v is None:
        return True
    if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
        return True
    if isinstance(v, str) and v.strip().lower() in {"", "nan", "none", "null"}:
        return True
    return False


def _analyze_tabular_features(
    ref_records: List[Dict[str, Any]],
    cur_records: List[Dict[str, Any]],
    target_label: str,
    ks_alpha: float,
    psi_warn: float,
    psi_high: float,
    js_warn: float,
    missing_delta_warn: float,
    provenance: Optional[Dict[str, Any]],
) -> Tuple[List[Finding], Dict[str, Any]]:
    """Detect numerical, categorical, missing-value, range, and outlier drift on feature records."""
    findings: List[Finding] = []
    all_keys = sorted({k for r in ref_records for k in r.keys()} | {k for r in cur_records for k in r.keys()})
    feature_reports: Dict[str, Dict[str, Any]] = {}
    shifted_features: List[str] = []

    for col in all_keys:
        ref_raw = [r.get(col) for r in ref_records]
        cur_raw = [r.get(col) for r in cur_records]

        ref_missing = sum(1 for v in ref_raw if _is_missing_val(v))
        cur_missing = sum(1 for v in cur_raw if _is_missing_val(v))
        ref_miss_rate = ref_missing / float(max(1, len(ref_raw)))
        cur_miss_rate = cur_missing / float(max(1, len(cur_raw)))
        miss_delta = round(abs(cur_miss_rate - ref_miss_rate), 4)

        if miss_delta >= missing_delta_warn:
            sev = _classify_drift_severity(miss_delta, missing_delta_warn, 0.25, 0.45)
            findings.append(
                _make_drift_finding(
                    category="missing_value_drift",
                    title=f"Missing-value rate shift in feature '{col}'",
                    explanation=f"Missing rate in '{col}' changed from {ref_miss_rate:.2%} to {cur_miss_rate:.2%}.",
                    severity=sev,
                    feature_or_model_id=col,
                    statistical_metric="missing_rate_delta",
                    reference_value=round(ref_miss_rate, 4),
                    current_value=round(cur_miss_rate, 4),
                    threshold=missing_delta_warn,
                    recommended_action="Check upstream sensor/ETL pipeline for dropped fields or null-encoding changes.",
                    affected_artifact=target_label,
                    confidence=0.95,
                    provenance=provenance,
                )
            )

        ref_non_null = [v for v in ref_raw if not _is_missing_val(v)]
        cur_non_null = [v for v in cur_raw if not _is_missing_val(v)]
        if len(ref_non_null) < 3 or len(cur_non_null) < 3:
            feature_reports[col] = {
                "type": "insufficient_non_null",
                "ref_missing_rate": round(ref_miss_rate, 4),
                "cur_missing_rate": round(cur_miss_rate, 4),
            }
            continue

        # Determine numerical vs categorical (booleans treated as categorical)
        is_numeric = all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in ref_non_null + cur_non_null)
        if is_numeric:
            b_arr = np.asarray(ref_non_null, dtype=np.float64)
            t_arr = np.asarray(cur_non_null, dtype=np.float64)
            ks_res = ks_2samp(b_arr, t_arr)
            ks_stat = round(float(ks_res.statistic), 4)
            p_val = round(float(ks_res.pvalue), 6)
            psi = _compute_psi(b_arr, t_arr)

            # Range & outlier shift (1.5 * IQR fences from reference)
            q1, q3 = float(np.percentile(b_arr, 25)), float(np.percentile(b_arr, 75))
            iqr = max(1e-9, q3 - q1)
            low_fence, high_fence = q1 - 1.5 * iqr, q3 + 1.5 * iqr
            ref_out_rate = float(np.mean((b_arr < low_fence) | (b_arr > high_fence)))
            cur_out_rate = float(np.mean((t_arr < low_fence) | (t_arr > high_fence)))
            out_delta = round(cur_out_rate - ref_out_rate, 4)

            ref_min, ref_max = float(b_arr.min()), float(b_arr.max())
            cur_min, cur_max = float(t_arr.min()), float(t_arr.max())
            range_expanded = cur_min < ref_min - 0.5 * iqr or cur_max > ref_max + 0.5 * iqr

            feature_reports[col] = {
                "type": "numerical",
                "baseline_mean": round(float(b_arr.mean()), 4),
                "target_mean": round(float(t_arr.mean()), 4),
                "ks_statistic": ks_stat,
                "p_value": p_val,
                "psi": psi,
                "outlier_rate_ref": round(ref_out_rate, 4),
                "outlier_rate_cur": round(cur_out_rate, 4),
                "ref_range": [round(ref_min, 4), round(ref_max, 4)],
                "cur_range": [round(cur_min, 4), round(cur_max, 4)],
                "ref_missing_rate": round(ref_miss_rate, 4),
                "cur_missing_rate": round(cur_miss_rate, 4),
            }

            if p_val < ks_alpha or psi >= psi_warn:
                shifted_features.append(col)
                sev = _classify_drift_severity(psi, psi_warn, psi_high, crit_thr=0.50)
                if sev == Severity.LOW and p_val < ks_alpha / 10.0:
                    sev = Severity.MEDIUM
                findings.append(
                    _make_drift_finding(
                        category="numerical_feature_drift",
                        title=f"Numerical distribution drift in '{col}'",
                        explanation=f"Feature '{col}' shifted (KS={ks_stat:.3f}, p={p_val:.2e}, PSI={psi:.3f}).",
                        severity=sev,
                        feature_or_model_id=col,
                        statistical_metric="ks_and_psi",
                        reference_value=round(float(b_arr.mean()), 4),
                        current_value=round(float(t_arr.mean()), 4),
                        threshold={"ks_alpha": ks_alpha, "psi_warn": psi_warn},
                        recommended_action="Inspect feature scaling, sensor calibration, or domain shift for this numerical feature.",
                        affected_artifact=target_label,
                        confidence=round(min(0.9999, max(0.5, 1.0 - p_val)), 4),
                        provenance=provenance,
                        extra_evidence=feature_reports[col],
                    )
                )

            if out_delta >= 0.15 or (range_expanded and out_delta >= 0.08):
                findings.append(
                    _make_drift_finding(
                        category="outlier_and_range_drift",
                        title=f"Outlier / range expansion detected in '{col}'",
                        explanation=f"Outlier rate vs reference IQR fences rose from {ref_out_rate:.2%} to {cur_out_rate:.2%}.",
                        severity=Severity.HIGH if out_delta >= 0.30 else Severity.MEDIUM,
                        feature_or_model_id=col,
                        statistical_metric="iqr_outlier_rate",
                        reference_value=round(ref_out_rate, 4),
                        current_value=round(cur_out_rate, 4),
                        threshold=0.15,
                        recommended_action="Clip or quarantine extreme out-of-range values before inference.",
                        affected_artifact=target_label,
                        confidence=0.9,
                        provenance=provenance,
                    )
                )
        else:
            # Categorical feature analysis
            ref_counts = Counter(str(v) for v in ref_non_null)
            cur_counts = Counter(str(v) for v in cur_non_null)
            cats = sorted(set(ref_counts) | set(cur_counts))
            b_vec = np.array([ref_counts.get(c, 0) for c in cats], dtype=np.float64)
            t_vec = np.array([cur_counts.get(c, 0) for c in cats], dtype=np.float64)
            js_cat = _safe_js_distance(b_vec, t_vec)

            chi_p: Optional[float] = None
            if len(cats) >= 2:
                try:
                    _, p_c, _, _ = chi2_contingency(np.vstack([b_vec, t_vec]))
                    chi_p = round(float(p_c), 6)
                except Exception:
                    chi_p = None

            unseen_cats = sorted(set(cur_counts) - set(ref_counts))
            feature_reports[col] = {
                "type": "categorical",
                "js_distance": js_cat,
                "chi2_p_value": chi_p,
                "unseen_categories": unseen_cats,
                "ref_counts": dict(ref_counts),
                "cur_counts": dict(cur_counts),
            }
            if js_cat >= js_warn or (chi_p is not None and chi_p < ks_alpha and js_cat >= js_warn * 0.5):
                shifted_features.append(col)
                sev = _classify_drift_severity(js_cat, js_warn, js_warn * 2.0, crit_thr=0.45)
                findings.append(
                    _make_drift_finding(
                        category="categorical_feature_drift",
                        title=f"Categorical distribution shift in '{col}'",
                        explanation=f"Category frequencies in '{col}' diverged (JS={js_cat:.4f}, unseen={unseen_cats}).",
                        severity=sev,
                        feature_or_model_id=col,
                        statistical_metric="jensen_shannon_and_chi2",
                        reference_value=dict(ref_counts),
                        current_value=dict(cur_counts),
                        threshold=js_warn,
                        recommended_action="Verify category encoding, unseen labels, and upstream data collection balance.",
                        affected_artifact=target_label,
                        confidence=0.92 if chi_p is None else round(min(0.9999, max(0.5, 1.0 - chi_p)), 4),
                        provenance=provenance,
                    )
                )

    return findings, {
        "feature_stats": feature_reports,
        "shifted_features": shifted_features,
        "shifted_features_count": len(shifted_features),
    }


# ==============================================================================
# 2. Embedding-Based Drift Detection
# ==============================================================================


def _load_embeddings_array(emb_or_path: Any) -> np.ndarray:
    if isinstance(emb_or_path, (str, Path)):
        p = resolve_safe_path(emb_or_path, must_exist=True)
        if p.suffix.lower() == ".npy":
            arr = np.load(str(p), allow_pickle=False)
        else:
            loaded = safe_read_json(p)
            if isinstance(loaded, dict) and "embeddings" in loaded:
                loaded = loaded["embeddings"]
            arr = np.asarray(loaded, dtype=np.float64)
    else:
        arr = np.asarray(emb_or_path, dtype=np.float64)

    if arr.ndim != 2:
        raise ValidationError(f"Embeddings must be a 2D matrix (N x D), got shape {arr.shape}.")
    if np.isnan(arr).any() or np.isinf(arr).any():
        raise ValidationError("Embeddings contain NaN or Inf values.")
    return arr


def _pairwise_sq_dists(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Compute pairwise squared Euclidean distances without 3D (N x M x D) broadcasting."""
    a_sq = np.sum(a * a, axis=1, keepdims=True)
    b_sq = np.sum(b * b, axis=1, keepdims=True).T
    return np.maximum(0.0, a_sq + b_sq - 2.0 * (a @ b.T))


def _compute_rbf_mmd2(x: np.ndarray, y: np.ndarray) -> float:
    """Compute RBF-kernel Maximum Mean Discrepancy (MMD^2) with median heuristic."""
    combined = np.vstack([x[:300], y[:300]])
    dists = _pairwise_sq_dists(combined, combined)
    med = float(np.median(dists[dists > 0])) if np.any(dists > 0) else 1.0
    gamma = 1.0 / max(1e-6, 2.0 * med)

    k_xx = np.exp(-gamma * _pairwise_sq_dists(x, x)).mean()
    k_yy = np.exp(-gamma * _pairwise_sq_dists(y, y)).mean()
    k_xy = np.exp(-gamma * _pairwise_sq_dists(x, y)).mean()
    return max(0.0, round(float(k_xx + k_yy - 2.0 * k_xy), 6))


def detect_embedding_drift(
    reference_embeddings: Any,
    current_embeddings: Any,
    contributor_id: str = "drift-monitor",
    cosine_shift_warn: float = 0.08,
    cosine_shift_high: float = 0.20,
    mmd_warn: float = 0.05,
    provenance_source: Optional[Dict[str, Any] | str | Path] = None,
    dataset_batch: Optional[str] = None,
    audit_logger: Optional[Any] = None,
) -> VerificationReport:
    """Detect embedding space shift using centroid cosine distance, similarity KS test, and RBF MMD^2."""
    started_at = utc_now_iso()
    report_id = new_uuid("EMB")
    findings: List[Finding] = []
    errors: List[str] = []
    caps = detect_runtime_capabilities()
    provenance = resolve_provenance_context(provenance_source, dataset_batch)
    runtime_notes: List[str] = [
        f"Precomputed embedding drift evaluated offline. Optional embedding generators — torch: {'installed' if caps.torch_available else 'not installed'}, onnxruntime: {'installed' if caps.onnxruntime_available else 'not installed'}."
    ]

    try:
        ref = _load_embeddings_array(reference_embeddings)
        cur = _load_embeddings_array(current_embeddings)
        if ref.shape[1] != cur.shape[1]:
            raise ValidationError(f"Embedding dimension mismatch: reference D={ref.shape[1]} vs current D={cur.shape[1]}.")
        if len(ref) < 3 or len(cur) < 3:
            raise ValidationError("Need at least 3 reference and 3 current embeddings for drift analysis.")
    except Exception as exc:
        return VerificationReport(
            report_id=report_id,
            module_name="drift_detection",
            target="precomputed_embeddings",
            contributor_id=contributor_id,
            status=ModuleStatus.ERROR,
            summary=f"Embedding drift input error: {exc}",
            started_at_utc=started_at,
            errors=[str(exc)],
            runtime_notes=runtime_notes,
        )

    # Normalize rows for cosine geometry
    ref_norm = ref / np.clip(np.linalg.norm(ref, axis=1, keepdims=True), 1e-9, None)
    cur_norm = cur / np.clip(np.linalg.norm(cur, axis=1, keepdims=True), 1e-9, None)

    ref_centroid = ref_norm.mean(axis=0)
    ref_centroid /= max(1e-9, float(np.linalg.norm(ref_centroid)))
    cur_centroid = cur_norm.mean(axis=0)
    cur_centroid /= max(1e-9, float(np.linalg.norm(cur_centroid)))

    centroid_cos_sim = round(float(np.dot(ref_centroid, cur_centroid)), 6)
    centroid_cos_dist = round(max(0.0, 1.0 - centroid_cos_sim), 6)

    ref_sims = ref_norm @ ref_centroid
    cur_sims = cur_norm @ ref_centroid
    ks_res = ks_2samp(ref_sims, cur_sims)
    ks_stat = round(float(ks_res.statistic), 4)
    ks_p = round(float(ks_res.pvalue), 6)

    mmd2 = _compute_rbf_mmd2(ref_norm[:300], cur_norm[:300])

    # Identify individual embedding anomalies relative to reference similarity spread
    ref_med = float(np.median(ref_sims))
    ref_mad = max(0.02, 1.4826 * float(np.median(np.abs(ref_sims - ref_med))))
    anomalous_indices = [
        int(i) for i, s in enumerate(cur_sims) if ((float(s) - ref_med) / ref_mad) <= -3.0
    ]

    if centroid_cos_dist >= cosine_shift_warn or mmd2 >= mmd_warn:
        sev = _classify_drift_severity(
            max(centroid_cos_dist / max(1e-6, cosine_shift_warn), mmd2 / max(1e-6, mmd_warn)),
            1.0,
            cosine_shift_high / max(1e-6, cosine_shift_warn),
            crit_thr=4.0,
        )
        findings.append(
            _make_drift_finding(
                category="embedding_drift",
                title="Embedding representation distribution shift detected",
                explanation=(
                    f"Embedding centroid cosine distance is {centroid_cos_dist:.4f} (sim={centroid_cos_sim:.4f}), "
                    f"RBF MMD^2={mmd2:.4f}, similarity KS p={ks_p:.2e}."
                ),
                severity=sev,
                feature_or_model_id="embedding_space",
                statistical_metric="cosine_distance_and_mmd2",
                reference_value=1.0,
                current_value=centroid_cos_sim,
                threshold={"cosine_shift_warn": cosine_shift_warn, "mmd_warn": mmd_warn},
                recommended_action="Investigate domain shift, unseen visual concepts, or upstream encoder drift.",
                affected_artifact="precomputed_embeddings",
                confidence=round(min(0.9999, max(0.6, 1.0 - ks_p)), 4),
                provenance=provenance,
                extra_evidence={"mmd2": mmd2, "ks_statistic": ks_stat, "ks_p_value": ks_p},
            )
        )

    if anomalous_indices:
        findings.append(
            _make_drift_finding(
                category="embedding_anomaly",
                title=f"Embedding outlier samples identified ({len(anomalous_indices)} sample(s))",
                explanation=f"{len(anomalous_indices)} current embedding(s) lie >3 robust MADs below reference centroid similarity.",
                severity=Severity.HIGH if len(anomalous_indices) >= max(3, int(0.2 * len(cur))) else Severity.MEDIUM,
                feature_or_model_id="embedding_samples",
                statistical_metric="centroid_similarity_robust_z",
                reference_value=round(ref_med, 4),
                current_value=round(float(np.min(cur_sims)), 4),
                threshold=-3.0,
                recommended_action="Inspect anomalous samples for OOD inputs or corrupted feature extraction.",
                affected_artifact="precomputed_embeddings",
                confidence=0.88,
                provenance=provenance,
                extra_evidence={"anomalous_indices": anomalous_indices[:30], "count": len(anomalous_indices)},
            )
        )

    severities = {f.severity for f in findings}
    status = ModuleStatus.FAIL if (Severity.CRITICAL in severities or Severity.HIGH in severities) else (
        ModuleStatus.WARN if severities else ModuleStatus.PASS
    )
    metrics = {
        "reference_count": int(len(ref)),
        "current_count": int(len(cur)),
        "embedding_dim": int(ref.shape[1]),
        "centroid_cosine_similarity": centroid_cos_sim,
        "centroid_cosine_distance": centroid_cos_dist,
        "rbf_mmd2": mmd2,
        "similarity_ks_stat": ks_stat,
        "similarity_ks_p_value": ks_p,
        "anomalous_embeddings_count": len(anomalous_indices),
        "anomalous_indices": anomalous_indices[:30],
        "provenance": provenance,
    }
    report = VerificationReport(
        report_id=report_id,
        module_name="drift_detection",
        target="precomputed_embeddings",
        contributor_id=contributor_id,
        status=status,
        summary=f"Embedding drift ({len(ref)} ref vs {len(cur)} cur, D={ref.shape[1]}): cos_dist={centroid_cos_dist:.4f}, MMD^2={mmd2:.4f}.",
        started_at_utc=started_at,
        completed_at_utc=utc_now_iso(),
        artifact_sha256=sha256_json({"cos_dist": centroid_cos_dist, "mmd2": mmd2}),
        metrics=metrics,
        findings=findings,
        runtime_notes=runtime_notes,
        errors=errors,
    )
    if audit_logger is not None:
        audit_logger.log_report(report, event_type="EMBEDDING_DRIFT_CHECK")
    return report


# ==============================================================================
# 3. Model Behavior Drift Monitoring
# ==============================================================================


def _extract_prediction_labels_and_conf(records: List[Dict[str, Any]]) -> Tuple[Counter[str], List[float]]:
    counts: Counter[str] = Counter()
    confs: List[float] = []
    for rec in records:
        if "predictions" in rec and isinstance(rec["predictions"], list):
            for p in rec["predictions"]:
                if isinstance(p, dict):
                    lbl = p.get("label", p.get("class_id"))
                    if lbl is not None:
                        counts[str(lbl)] += 1
                    if "confidence" in p and not _is_missing_val(p["confidence"]):
                        confs.append(float(p["confidence"]))
        else:
            lbl = rec.get("label", rec.get("predicted_class", rec.get("class_id")))
            if lbl is not None:
                counts[str(lbl)] += 1
            if "confidence" in rec and not _is_missing_val(rec["confidence"]):
                confs.append(float(rec["confidence"]))
    return counts, confs


def detect_model_behavior_drift(
    reference_predictions: List[Dict[str, Any]] | str | Path,
    current_predictions: List[Dict[str, Any]] | str | Path,
    model_id: str = "cv-model",
    contributor_id: str = "behavior-monitor",
    js_warn: float = 0.10,
    ks_alpha: float = 0.01,
    psi_warn: float = 0.10,
    input_drift_detected: Optional[bool] = None,
    provenance_source: Optional[Dict[str, Any] | str | Path] = None,
    dataset_batch: Optional[str] = None,
    audit_logger: Optional[Any] = None,
) -> VerificationReport:
    """Monitor prediction class frequency, confidence distribution, entropy, and class dominance drift."""
    started_at = utc_now_iso()
    report_id = new_uuid("BHV")
    findings: List[Finding] = []
    errors: List[str] = []
    provenance = resolve_provenance_context(provenance_source, dataset_batch)
    runtime_notes: List[str] = []

    if input_drift_detected is True:
        runtime_notes.append(
            "Attribution note: Input data drift was also observed; prediction shifts may reflect changing input populations rather than standalone model degradation."
        )
    elif input_drift_detected is False:
        runtime_notes.append(
            "Attribution note: Input distributions were stable; observed prediction/confidence changes strongly suggest isolated model behavior or serving drift."
        )

    try:
        ref_recs = _load_records_input(reference_predictions)
        cur_recs = _load_records_input(current_predictions)
        ref_counts, ref_confs = _extract_prediction_labels_and_conf(ref_recs)
        cur_counts, cur_confs = _extract_prediction_labels_and_conf(cur_recs)
        if sum(ref_counts.values()) < 3 or sum(cur_counts.values()) < 3:
            raise ValidationError("Need at least 3 valid prediction entries in both reference and current sets.")
    except Exception as exc:
        return VerificationReport(
            report_id=report_id,
            module_name="drift_detection",
            target=model_id,
            contributor_id=contributor_id,
            status=ModuleStatus.ERROR,
            summary=f"Model behavior drift input error: {exc}",
            started_at_utc=started_at,
            errors=[str(exc)],
            runtime_notes=runtime_notes,
        )

    classes = sorted(set(ref_counts) | set(cur_counts))
    b_vec = np.array([ref_counts.get(c, 0) for c in classes], dtype=np.float64)
    t_vec = np.array([cur_counts.get(c, 0) for c in classes], dtype=np.float64)
    pred_js = _safe_js_distance(b_vec, t_vec)

    ref_entropy = _shannon_entropy(b_vec)
    cur_entropy = _shannon_entropy(t_vec)
    entropy_delta = round(cur_entropy - ref_entropy, 4)

    ref_shares = {c: ref_counts.get(c, 0) / float(b_vec.sum()) for c in classes}
    cur_shares = {c: cur_counts.get(c, 0) / float(t_vec.sum()) for c in classes}

    # 1. Prediction class frequency drift
    if pred_js >= js_warn:
        sev = _classify_drift_severity(pred_js, js_warn, js_warn * 2.0, crit_thr=0.45)
        if input_drift_detected is False and sev == Severity.MEDIUM:
            sev = Severity.HIGH
        findings.append(
            _make_drift_finding(
                category="prediction_distribution_drift",
                title=f"Prediction class distribution shift on '{model_id}'",
                explanation=f"Predicted class frequencies diverged (JS={pred_js:.4f}, input_drift_detected={input_drift_detected}).",
                severity=sev,
                feature_or_model_id=model_id,
                statistical_metric="jensen_shannon_distance",
                reference_value=dict(ref_counts),
                current_value=dict(cur_counts),
                threshold=js_warn,
                recommended_action="Compare against input data drift and verify model weights/thresholds.",
                affected_artifact=model_id,
                confidence=0.92,
                provenance=provenance,
            )
        )

    # 2. Unexpected class dominance
    top_cls = max(classes, key=lambda c: cur_shares[c])
    dom_delta = round(cur_shares[top_cls] - ref_shares[top_cls], 4)
    if cur_shares[top_cls] >= 0.65 and dom_delta >= 0.25:
        findings.append(
            _make_drift_finding(
                category="unexpected_class_dominance",
                title=f"Unexpected dominance of class '{top_cls}' on '{model_id}'",
                explanation=f"Class '{top_cls}' surged from {ref_shares[top_cls]:.1%} to {cur_shares[top_cls]:.1%}.",
                severity=Severity.HIGH if cur_shares[top_cls] >= 0.85 else Severity.MEDIUM,
                feature_or_model_id=model_id,
                statistical_metric="class_share_dominance",
                reference_value=round(ref_shares[top_cls], 4),
                current_value=round(cur_shares[top_cls], 4),
                threshold=0.65,
                recommended_action="Inspect for model collapse, bias, or targeted label/trigger exploitation.",
                affected_artifact=model_id,
                confidence=0.90,
                provenance=provenance,
            )
        )

    # 3. Entropy shift
    if abs(entropy_delta) >= 0.35:
        findings.append(
            _make_drift_finding(
                category="prediction_entropy_drift",
                title=f"Prediction distribution entropy shift on '{model_id}'",
                explanation=f"Prediction entropy changed from {ref_entropy:.3f} to {cur_entropy:.3f} bits (delta={entropy_delta:+.3f}).",
                severity=Severity.MEDIUM,
                feature_or_model_id=model_id,
                statistical_metric="shannon_entropy_delta",
                reference_value=ref_entropy,
                current_value=cur_entropy,
                threshold=0.35,
                recommended_action="Check whether prediction diversity collapsed or became noisy.",
                affected_artifact=model_id,
                confidence=0.85,
                provenance=provenance,
            )
        )

    # 4. Confidence distribution drift & instability
    conf_metrics: Dict[str, Any] = {"confidence_available": len(ref_confs) >= 3 and len(cur_confs) >= 3}
    if len(ref_confs) >= 3 and len(cur_confs) >= 3:
        rc = np.asarray(ref_confs, dtype=np.float64)
        cc = np.asarray(cur_confs, dtype=np.float64)
        ks_c = ks_2samp(rc, cc)
        c_psi = _compute_psi(rc, cc)
        low_conf_ref = float(np.mean(rc < 0.5))
        low_conf_cur = float(np.mean(cc < 0.5))
        conf_metrics.update(
            {
                "ref_confidence_mean": round(float(rc.mean()), 4),
                "cur_confidence_mean": round(float(cc.mean()), 4),
                "confidence_ks_stat": round(float(ks_c.statistic), 4),
                "confidence_p_value": round(float(ks_c.pvalue), 6),
                "confidence_psi": c_psi,
                "low_confidence_rate_ref": round(low_conf_ref, 4),
                "low_confidence_rate_cur": round(low_conf_cur, 4),
            }
        )
        if float(ks_c.pvalue) < ks_alpha or c_psi >= psi_warn:
            sev = _classify_drift_severity(c_psi, psi_warn, 0.25, crit_thr=0.50)
            findings.append(
                _make_drift_finding(
                    category="confidence_drift",
                    title=f"Prediction confidence shift on '{model_id}'",
                    explanation=(
                        f"Mean confidence shifted from {rc.mean():.3f} to {cc.mean():.3f} "
                        f"(KS p={ks_c.pvalue:.2e}, PSI={c_psi:.3f})."
                    ),
                    severity=sev,
                    feature_or_model_id=model_id,
                    statistical_metric="confidence_ks_and_psi",
                    reference_value=round(float(rc.mean()), 4),
                    current_value=round(float(cc.mean()), 4),
                    threshold={"ks_alpha": ks_alpha, "psi_warn": psi_warn},
                    recommended_action="Review calibration, OOD exposure, or preprocessing mismatch.",
                    affected_artifact=model_id,
                    confidence=round(min(0.9999, max(0.5, 1.0 - float(ks_c.pvalue))), 4),
                    provenance=provenance,
                )
            )
        if low_conf_cur - low_conf_ref >= 0.20:
            findings.append(
                _make_drift_finding(
                    category="prediction_instability",
                    title=f"Rising low-confidence prediction instability on '{model_id}'",
                    explanation=f"Sub-0.50 confidence predictions rose from {low_conf_ref:.1%} to {low_conf_cur:.1%}.",
                    severity=Severity.HIGH if low_conf_cur >= 0.45 else Severity.MEDIUM,
                    feature_or_model_id=model_id,
                    statistical_metric="low_confidence_rate",
                    reference_value=round(low_conf_ref, 4),
                    current_value=round(low_conf_cur, 4),
                    threshold=0.20,
                    recommended_action="Route low-confidence predictions to human review and check input quality.",
                    affected_artifact=model_id,
                    confidence=0.90,
                    provenance=provenance,
                )
            )

    severities = {f.severity for f in findings}
    status = ModuleStatus.FAIL if (Severity.CRITICAL in severities or Severity.HIGH in severities) else (
        ModuleStatus.WARN if severities else ModuleStatus.PASS
    )
    metrics = {
        "model_id": model_id,
        "prediction_js_distance": pred_js,
        "reference_entropy_bits": ref_entropy,
        "current_entropy_bits": cur_entropy,
        "entropy_delta_bits": entropy_delta,
        "input_drift_detected": input_drift_detected,
        "provenance": provenance,
        **conf_metrics,
    }
    report = VerificationReport(
        report_id=report_id,
        module_name="drift_detection",
        target=model_id,
        contributor_id=contributor_id,
        status=status,
        summary=f"Model behavior check on '{model_id}': pred_JS={pred_js:.4f}, entropy_delta={entropy_delta:+.3f}, {len(findings)} finding(s).",
        started_at_utc=started_at,
        completed_at_utc=utc_now_iso(),
        artifact_sha256=sha256_json(metrics),
        metrics=metrics,
        findings=findings,
        runtime_notes=runtime_notes,
        errors=errors,
    )
    if audit_logger is not None:
        audit_logger.log_report(report, event_type="MODEL_BEHAVIOR_DRIFT_CHECK")
    return report


# ==============================================================================
# 4. Historical Drift Trend & Recovery Monitoring (via AuditLogger)
# ==============================================================================


def analyze_historical_drift_trends(
    audit_logger: Any,
    target_artifact: Optional[str] = None,
    limit: int = 50,
) -> Dict[str, Any]:
    """Analyze historical drift observations from AuditLogger without altering SQLite schema."""
    events = audit_logger.query_events(module="drift_detection", limit=limit)
    # Chronological order (oldest -> newest)
    events = list(reversed(events))
    if target_artifact:
        events = [e for e in events if e.get("target_artifact") == target_artifact]

    series: List[Dict[str, Any]] = []
    for e in events:
        m = (e.get("details") or {}).get("metrics") or {}
        score = m.get("histogram_js_distance")
        if score is None:
            score = m.get("prediction_js_distance")
        if score is None:
            score = m.get("centroid_cosine_distance")
        if score is None:
            score = float(m.get("shifted_features_count", 0))
        series.append(
            {
                "id": e.get("id"),
                "timestamp_utc": e.get("timestamp_utc"),
                "target": e.get("target_artifact"),
                "status": e.get("status"),
                "severity": e.get("severity"),
                "drift_metric": round(float(score), 4),
            }
        )

    trend = "INSUFFICIENT_HISTORY"
    if len(series) >= 3:
        vals = [s["drift_metric"] for s in series]
        prev_statuses = [s["status"] for s in series[:-1]]
        if series[-1]["status"] == "PASS" and any(st in ("FAIL", "WARN") for st in prev_statuses[-2:]):
            trend = "RECOVERING"
        elif vals[-1] > vals[-2] > vals[-3] and vals[-1] > 0.05:
            trend = "INCREASING_DRIFT"
        elif vals[-1] < vals[-2] and vals[-1] <= 0.05:
            trend = "STABLE_OR_RECOVERING"
        else:
            trend = "STABLE"

    return {
        "observations_count": len(series),
        "trend": trend,
        "history": series,
    }


# ==============================================================================
# 5. Primary Image-Batch Entrypoint (Phase 1 Preserved + Phase 2D Extended)
# ==============================================================================


def detect_distribution_shift(
    baseline_dir: str | Path,
    target_dir: str | Path,
    contributor_id: str = "drift-monitor",
    ks_alpha: float = 0.01,
    psi_warn: float = 0.10,
    psi_high: float = 0.25,
    js_warn: float = 0.10,
    provenance_source: Optional[Dict[str, Any] | str | Path] = None,
    dataset_batch: Optional[str] = None,
    audit_logger: Optional[Any] = None,
) -> VerificationReport:
    """Compare baseline and target CV image batches for statistical distribution shifts."""
    started_at = utc_now_iso()
    report_id = new_uuid("DRF")
    findings: List[Finding] = []
    errors: List[str] = []
    provenance = resolve_provenance_context(provenance_source, dataset_batch)
    runtime_notes: List[str] = [
        "Tests executed: Two-sample Kolmogorov-Smirnov test, Population Stability Index (PSI), and Jensen-Shannon distance on grayscale histograms and YOLO class frequencies (when present)."
    ]

    try:
        base_root = resolve_safe_path(baseline_dir, must_exist=True)
        targ_root = resolve_safe_path(target_dir, must_exist=True)
        if not base_root.is_dir() or not targ_root.is_dir():
            raise ValidationError("Both baseline and target paths must be directories.")
    except Exception as exc:
        return VerificationReport(
            report_id=report_id,
            module_name="drift_detection",
            target=f"{baseline_dir} -> {target_dir}",
            contributor_id=contributor_id,
            status=ModuleStatus.ERROR,
            summary=f"Distribution shift path error: {exc}",
            started_at_utc=started_at,
            errors=[str(exc)],
            runtime_notes=runtime_notes,
        )

    base_feats, base_hist, base_skipped = _extract_image_features(base_root)
    targ_feats, targ_hist, targ_skipped = _extract_image_features(targ_root)

    if base_skipped:
        runtime_notes.append(f"Skipped {len(base_skipped)} unreadable baseline image(s).")
    if targ_skipped:
        runtime_notes.append(f"Skipped {len(targ_skipped)} unreadable target image(s).")

    if len(base_feats) < 3 or len(targ_feats) < 3:
        return VerificationReport(
            report_id=report_id,
            module_name="drift_detection",
            target=f"{base_root} -> {targ_root}",
            contributor_id=contributor_id,
            status=ModuleStatus.ERROR,
            summary="Insufficient valid images (need at least 3 baseline and 3 target images for statistical drift tests).",
            started_at_utc=started_at,
            completed_at_utc=utc_now_iso(),
            metrics={
                "baseline_images": len(base_feats),
                "target_images": len(targ_feats),
            },
            errors=["Need at least 3 valid images in both baseline and target directories."],
            runtime_notes=runtime_notes,
        )

    feature_stats: Dict[str, Dict[str, float]] = {}
    shifted_features: List[str] = []

    for feat in FEATURE_NAMES:
        b_arr = np.array([row[feat] for row in base_feats], dtype=np.float64)
        t_arr = np.array([row[feat] for row in targ_feats], dtype=np.float64)

        ks_res = ks_2samp(b_arr, t_arr)
        ks_stat = float(ks_res.statistic)
        p_val = float(ks_res.pvalue)
        psi = _compute_psi(b_arr, t_arr)

        feature_stats[feat] = {
            "baseline_mean": round(float(b_arr.mean()), 4),
            "baseline_std": round(float(b_arr.std()), 4),
            "target_mean": round(float(t_arr.mean()), 4),
            "target_std": round(float(t_arr.std()), 4),
            "ks_statistic": round(ks_stat, 4),
            "p_value": round(p_val, 6),
            "psi": psi,
        }

        if p_val < ks_alpha or psi >= psi_warn:
            shifted_features.append(feat)
            sev = _classify_drift_severity(psi, psi_warn, psi_high, crit_thr=0.50)
            if sev == Severity.LOW and (p_val < ks_alpha / 10.0 and psi >= psi_warn):
                sev = Severity.HIGH
            elif sev == Severity.LOW and p_val < ks_alpha:
                sev = Severity.MEDIUM

            confidence = round(min(0.9999, max(0.5, 1.0 - p_val)), 4)
            findings.append(
                _make_drift_finding(
                    category="feature_drift",
                    title=f"Visual distribution shift detected in '{feat}'",
                    explanation=(
                        f"Feature '{feat}' shifted from mean {b_arr.mean():.3f} (baseline) "
                        f"to {t_arr.mean():.3f} (target): KS={ks_stat:.3f}, p={p_val:.2e}, PSI={psi:.3f}."
                    ),
                    severity=sev,
                    feature_or_model_id=feat,
                    statistical_metric="ks_and_psi",
                    reference_value=round(float(b_arr.mean()), 4),
                    current_value=round(float(t_arr.mean()), 4),
                    threshold={"ks_alpha": ks_alpha, "psi_warn": psi_warn},
                    recommended_action="Audit camera calibration, lighting/domain conditions, or preprocessing normalization before inference.",
                    affected_artifact=str(targ_root),
                    confidence=confidence,
                    provenance=provenance,
                    extra_evidence=feature_stats[feat],
                )
            )

    js_hist = _safe_js_distance(base_hist, targ_hist)
    if js_hist >= js_warn:
        findings.append(
            _make_drift_finding(
                category="pixel_histogram_drift",
                title="Luminance histogram divergence exceeds threshold",
                explanation=f"Jensen-Shannon distance between baseline and target intensity histograms is {js_hist:.4f} (threshold {js_warn:.4f}).",
                severity=_classify_drift_severity(js_hist, js_warn, js_warn * 2.0, crit_thr=0.45),
                feature_or_model_id="luminance_histogram",
                statistical_metric="jensen_shannon_distance",
                reference_value="baseline_32bin_histogram",
                current_value=js_hist,
                threshold=js_warn,
                recommended_action="Inspect target batch exposure/contrast changes and recalibrate augmentation or input normalization.",
                affected_artifact=str(targ_root),
                confidence=0.95,
                provenance=provenance,
            )
        )

    base_classes = _extract_yolo_class_counts(base_root)
    targ_classes = _extract_yolo_class_counts(targ_root)
    class_js: Optional[float] = None
    if base_classes and targ_classes:
        all_cls = sorted(set(base_classes.keys()) | set(targ_classes.keys()))
        b_vec = np.array([base_classes.get(c, 0) for c in all_cls], dtype=np.float64)
        t_vec = np.array([targ_classes.get(c, 0) for c in all_cls], dtype=np.float64)
        class_js = _safe_js_distance(b_vec, t_vec)
        if class_js >= js_warn:
            findings.append(
                _make_drift_finding(
                    category="label_prior_shift",
                    title="Class prior distribution shift detected",
                    explanation=f"YOLO label class frequencies diverged with Jensen-Shannon distance {class_js:.4f}.",
                    severity=_classify_drift_severity(class_js, js_warn, js_warn * 2.0),
                    feature_or_model_id="yolo_class_priors",
                    statistical_metric="jensen_shannon_distance",
                    reference_value=dict(base_classes),
                    current_value=dict(targ_classes),
                    threshold=js_warn,
                    recommended_action="Review contributor sampling balance and class priors.",
                    affected_artifact=str(targ_root),
                    confidence=0.9,
                    provenance=provenance,
                )
            )

    severities = {f.severity for f in findings}
    if Severity.CRITICAL in severities or Severity.HIGH in severities:
        status = ModuleStatus.FAIL
    elif Severity.MEDIUM in severities or Severity.LOW in severities:
        status = ModuleStatus.WARN
    else:
        status = ModuleStatus.PASS

    metrics = {
        "baseline_images": len(base_feats),
        "target_images": len(targ_feats),
        "shifted_features_count": len(shifted_features),
        "shifted_features": shifted_features,
        "histogram_js_distance": js_hist,
        "class_js_distance": class_js,
        "feature_stats": feature_stats,
        "baseline_histogram": [round(float(x), 6) for x in base_hist],
        "target_histogram": [round(float(x), 6) for x in targ_hist],
        "provenance": provenance,
    }

    target_hash = sha256_json({"baseline": str(base_root), "target": str(targ_root), "hist_js": js_hist})
    summary = (
        f"Compared {len(base_feats)} baseline vs {len(targ_feats)} target image(s): "
        f"{len(shifted_features)}/{len(FEATURE_NAMES)} feature(s) shifted, histogram JS={js_hist:.4f}."
    )

    report = VerificationReport(
        report_id=report_id,
        module_name="drift_detection",
        target=f"{base_root} -> {targ_root}",
        contributor_id=contributor_id,
        status=status,
        summary=summary,
        started_at_utc=started_at,
        completed_at_utc=utc_now_iso(),
        artifact_sha256=target_hash,
        metrics=metrics,
        findings=findings,
        runtime_notes=runtime_notes,
        errors=errors,
    )
    if audit_logger is not None:
        audit_logger.log_report(report, event_type="IMAGE_DRIFT_CHECK")
    return report


def detect_tabular_drift(
    reference_data: List[Dict[str, Any]] | str | Path,
    current_data: List[Dict[str, Any]] | str | Path,
    target_label: str = "tabular_features",
    contributor_id: str = "drift-monitor",
    ks_alpha: float = 0.01,
    psi_warn: float = 0.10,
    psi_high: float = 0.25,
    js_warn: float = 0.10,
    missing_delta_warn: float = 0.10,
    provenance_source: Optional[Dict[str, Any] | str | Path] = None,
    dataset_batch: Optional[str] = None,
    audit_logger: Optional[Any] = None,
) -> VerificationReport:
    """Detect numerical, categorical, missing-value, range, and outlier drift on structured records."""
    started_at = utc_now_iso()
    report_id = new_uuid("TDF")
    provenance = resolve_provenance_context(provenance_source, dataset_batch)
    runtime_notes = [
        "Tests executed: KS & PSI (numerical), IQR outlier/range checks, Jensen-Shannon & Chi-square (categorical), missing-value rate delta."
    ]
    try:
        ref_recs = _load_records_input(reference_data)
        cur_recs = _load_records_input(current_data)
        if len(ref_recs) < 3 or len(cur_recs) < 3:
            raise ValidationError("Need at least 3 records in both reference and current datasets.")
    except Exception as exc:
        return VerificationReport(
            report_id=report_id,
            module_name="drift_detection",
            target=target_label,
            contributor_id=contributor_id,
            status=ModuleStatus.ERROR,
            summary=f"Tabular drift input error: {exc}",
            started_at_utc=started_at,
            errors=[str(exc)],
            runtime_notes=runtime_notes,
        )

    findings, tab_metrics = _analyze_tabular_features(
        ref_recs,
        cur_recs,
        target_label=target_label,
        ks_alpha=ks_alpha,
        psi_warn=psi_warn,
        psi_high=psi_high,
        js_warn=js_warn,
        missing_delta_warn=missing_delta_warn,
        provenance=provenance,
    )
    severities = {f.severity for f in findings}
    status = ModuleStatus.FAIL if (Severity.CRITICAL in severities or Severity.HIGH in severities) else (
        ModuleStatus.WARN if severities else ModuleStatus.PASS
    )
    metrics = {
        "reference_count": len(ref_recs),
        "current_count": len(cur_recs),
        "provenance": provenance,
        **tab_metrics,
    }
    report = VerificationReport(
        report_id=report_id,
        module_name="drift_detection",
        target=target_label,
        contributor_id=contributor_id,
        status=status,
        summary=f"Tabular drift ({len(ref_recs)} ref vs {len(cur_recs)} cur): {tab_metrics['shifted_features_count']} shifted feature(s), {len(findings)} finding(s).",
        started_at_utc=started_at,
        completed_at_utc=utc_now_iso(),
        artifact_sha256=sha256_json({"target": target_label, "shifted": tab_metrics["shifted_features"]}),
        metrics=metrics,
        findings=findings,
        runtime_notes=runtime_notes,
    )
    if audit_logger is not None:
        audit_logger.log_report(report, event_type="TABULAR_DRIFT_CHECK")
    return report
