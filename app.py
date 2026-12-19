"""AI Integrity Assurance Layer (SIH26228) - Offline Streamlit Dashboard."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from modules.audit_logger import AuditLogger
from modules.dataset_integrity import verify_dataset_integrity
from modules.drift_detection import (
    analyze_historical_drift_trends,
    detect_distribution_shift,
    detect_embedding_drift,
    detect_model_behavior_drift,
    detect_tabular_drift,
)
from modules.inference_provenance import (
    log_provenance_audit_events,
    verify_inference_provenance,
    verify_workflow_lineage,
)
from modules.model_integrity import (
    log_model_audit_events,
    register_model_fingerprint,
    verify_model_integrity,
)
from modules.risk_engine import assess_pipeline_risk, export_risk_assessment
from modules.schemas import ModuleStatus, Severity, VerificationReport
from utils.auth import (
    AuthSession,
    allowed_pages_for_role,
    authenticate_operator,
    load_users_store,
    save_user_account,
)
from utils.config import (
    AssuranceSettings,
    detect_runtime_capabilities,
    load_settings,
    save_settings,
)
from utils.file_utils import (
    MODEL_EXTENSIONS,
    get_project_root,
    save_uploaded_bytes_safely,
    validate_path_in_allowed_dirs,
)
from utils.logging_utils import configure_app_logger, get_system_health_status
from utils.sample_generator import generate_all_samples
from utils.ui_components import (
    SEVERITY_COLORS,
    STATUS_COLORS,
    STATUS_DISPLAY_LABELS,
    STATUS_MESSAGES,
    TERM_GLOSSARY,
    inject_saas_light_theme,
    render_badge,
    render_metric_tile,
    render_page_intro,
)

st.set_page_config(
    page_title="AI Integrity Assurance Layer",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _get_session_reports() -> List[VerificationReport]:
    if "reports" not in st.session_state:
        st.session_state["reports"] = []
    return st.session_state["reports"]


def _record_report(report: VerificationReport, logger: AuditLogger) -> None:
    reports = _get_session_reports()
    reports.append(report)
    try:
        if report.module_name == "model_integrity":
            log_model_audit_events(logger, report)
        elif report.module_name == "inference_provenance" and "workflow_id" in report.metrics:
            log_provenance_audit_events(logger, report)
        else:
            logger.log_report(report)
    except Exception as exc:
        st.warning(f"Audit log write warning: {exc}")


def _render_status_badge(status: str) -> str:
    display = STATUS_DISPLAY_LABELS.get(status.upper(), status)
    return render_badge(display, {**STATUS_COLORS, "WARNING": STATUS_COLORS["WARN"]})


def _render_severity_badge(severity: str) -> str:
    return render_badge(severity, SEVERITY_COLORS)


def _render_report_panel(report: VerificationReport, how_it_works: str | None = None) -> None:
    status_key = report.status.value
    friendly_status = STATUS_DISPLAY_LABELS.get(status_key, status_key)
    plain_msg = STATUS_MESSAGES.get(status_key, "")

    st.markdown(
        f"""
        <div class="saas-card">
            <div style="display:flex;justify-content:space-between;align-items:center;">
                <div>
                    <strong style="font-size:1.05rem;color:#0F172A;">Check Result: {friendly_status}</strong>
                    <span style="color:#64748B;margin-left:10px;">ID: {report.report_id}</span>
                </div>
                {_render_status_badge(status_key)}
            </div>
            <p style="margin:8px 0 4px 0;color:#0F172A;font-weight:500;">{plain_msg}</p>
            <p style="margin:4px 0 0 0;color:#475569;font-size:0.92rem;"><strong>Why this status:</strong> {report.summary}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    counts = report.severity_counts()
    cols = st.columns(5)
    for idx, sev in enumerate(["CRITICAL", "HIGH", "MEDIUM", "LOW", "INFO"]):
        cols[idx].metric(sev, counts[sev])

    if report.errors:
        for err in report.errors:
            st.error(err)

    if report.findings:
        st.subheader("Issues Found")
        for f in report.findings:
            with st.expander(f"[{f.severity.value}] {f.title}", expanded=f.severity in (Severity.CRITICAL, Severity.HIGH)):
                st.markdown(_render_severity_badge(f.severity.value), unsafe_allow_html=True)
                st.write(f.description)
                if f.affected_artifact:
                    st.write(f"**Affected Item:** `{f.affected_artifact}`")
                st.info(f"**Suggested Next Step:** {f.recommended_action or 'Review this item manually.'}")
                if f.evidence:
                    with st.expander("Technical Evidence"):
                        if "expected_value" in f.evidence or "actual_value" in f.evidence:
                            ev_c1, ev_c2 = st.columns(2)
                            ev_c1.write(f"**Expected:** `{f.evidence.get('expected_value', 'N/A')}`")
                            ev_c2.write(f"**Actual:** `{f.evidence.get('actual_value', 'N/A')}`")
                        st.write(f"**Category:** `{f.category}` | **Confidence:** `{f.confidence if f.confidence is not None else 'Deterministic / Metadata'}`")
                        st.json(f.evidence)
    else:
        st.success(STATUS_MESSAGES["PASS"])

    if how_it_works:
        with st.expander("How This Check Works"):
            st.write(how_it_works)
            for term, definition in TERM_GLOSSARY.items():
                st.caption(f"**{term}:** {definition}")

    with st.expander("Technical Details"):
        st.write(f"**Target:** `{report.target}`")
        st.write(f"**Contributor:** `{report.contributor_id}`")
        st.write(f"**SHA-256:** `{report.artifact_sha256 or 'N/A'}`")
        if report.runtime_notes:
            st.write("**Runtime & Scope Notes:**")
            for note in report.runtime_notes:
                st.caption(f"- {note}")
        st.write("**Raw Metrics JSON:**")
        st.json(report.metrics)


def _navigate_to(nav_label: str) -> None:
    st.session_state["_pending_nav_page"] = nav_label
    st.rerun()


def page_overview(logger: AuditLogger, settings: AssuranceSettings, session: AuthSession) -> None:
    st.markdown(
        """
        <div class="saas-hero">
            <div class="saas-hero-title">AI Integrity Assurance Layer</div>
            <div class="saas-hero-sub">Make sure your AI system is working with trustworthy data and models.</div>
            <p class="saas-hero-desc">
                This application checks your AI system for unwanted changes, damaged files,
                suspicious data and unexpected behaviour.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    reports = _get_session_reports()
    assessment = assess_pipeline_risk(reports)
    chain_check = logger.verify_chain_integrity()
    health = get_system_health_status(settings, logger)

    last_raw = reports[-1].status.value if reports else "NOT RUN"
    last_label = STATUS_DISPLAY_LABELS.get(last_raw, last_raw)
    issues_display = str(assessment.total_findings) if reports else "0 (Not run)"
    issues_color = (
        STATUS_COLORS["FAIL"]
        if reports and assessment.risk_level.value in ("HIGH", "CRITICAL")
        else STATUS_COLORS["WARN"]
        if reports and assessment.total_findings > 0
        else STATUS_COLORS["PASS"]
        if reports
        else STATUS_COLORS["NOT RUN"]
    )
    app_status_label = "Ready" if health["status"] == "HEALTHY" else "Needs Attention"
    app_status_color = STATUS_COLORS["HEALTHY"] if health["status"] == "HEALTHY" else STATUS_COLORS["DEGRADED"]

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        render_metric_tile(
            "Last Check",
            last_label,
            STATUS_COLORS.get(last_raw, STATUS_COLORS["NOT RUN"]),
            help_text="Result of the most recent check run in this session.",
        )
    with m2:
        render_metric_tile(
            "Recorded Activities",
            str(chain_check["total_events"]),
            help_text="Total checks and security events saved in local history.",
        )
    with m3:
        render_metric_tile(
            "Detected Issues",
            issues_display,
            issues_color,
            help_text="Number of potential issues found by completed checks.",
        )
    with m4:
        render_metric_tile(
            "Application Status",
            app_status_label,
            app_status_color,
            help_text="Indicates whether this offline tool is ready to run checks.",
        )

    if not reports:
        st.info(STATUS_MESSAGES["NOT RUN"] + " Choose one of the four checks below to begin.")

    st.markdown("### What do you want to check?")
    module_cards = [
        (
            "Check Your Dataset",
            "Check whether your images and labels are correct, readable and free from suspicious changes.",
            ["Damaged images", "Duplicate images", "Incorrect labels", "Suspicious patterns"],
            "Open Dataset Check",
            "Check Your Dataset",
            "run_dataset_scan",
        ),
        (
            "Check Your AI Model",
            "Check whether your saved AI model files have been changed or tampered with.",
            ["Model file changes", "Configuration changes", "Weight file verification"],
            "Open Model Check",
            "Check Your AI Model",
            "run_model_scan",
        ),
        (
            "Track AI Predictions",
            "Understand where a prediction came from and which processing steps were involved.",
            ["Original input", "Processing steps", "Model execution", "Final prediction"],
            "Open Prediction History",
            "Track AI Predictions",
            "run_inference_scan",
        ),
        (
            "Check Data Changes",
            "Find out whether new data looks different from the data your AI system originally used.",
            ["Example: A model trained on daytime images may now receive mostly nighttime images."],
            "Open Data Change Check",
            "Check Data Changes",
            "run_drift_scan",
        ),
    ]

    row1 = st.columns(2)
    row2 = st.columns(2)
    card_slots = [row1[0], row1[1], row2[0], row2[1]]
    for slot, (title, desc, bullets, btn_label, target_nav, perm) in zip(card_slots, module_cards):
        with slot:
            bullet_html = "".join(f"<li>{b}</li>" for b in bullets)
            st.markdown(
                f"""
                <div class="saas-module-card">
                    <div class="saas-module-title">{title}</div>
                    <p class="saas-module-desc">{desc}</p>
                    <ul class="saas-module-list">{bullet_html}</ul>
                </div>
                """,
                unsafe_allow_html=True,
            )
            can_open = session.has_permission(perm)
            if st.button(btn_label, key=f"home_nav_{perm}", type="primary", disabled=not can_open, width="stretch"):
                _navigate_to(target_nav)

    with st.expander("Advanced Configuration"):
        st.caption(
            f"Offline Mode Active | Python {health['runtimes']['python_version']} | "
            f"Activity Record Integrity: {'Verified' if chain_check['valid'] else 'Attention Needed'}"
        )
        if session.has_permission("regenerate_samples"):
            if st.button("Regenerate Offline Synthetic Samples"):
                created = generate_all_samples()
                st.success(f"Generated {len(created)} sample paths under data/.")
        else:
            st.caption("Sample regeneration requires the admin role.")


def page_dataset_integrity(logger: AuditLogger, settings: AssuranceSettings) -> None:
    st.title("Check Your Dataset")
    st.markdown(
        "<div class='section-sub'>Select your training dataset and check whether its images and labels contain errors or suspicious changes.</div>",
        unsafe_allow_html=True,
    )

    sample_base = Path(settings.sample_datasets_dir)
    preset_options = [
        "yolo_clean",
        "yolo_tampered",
        "coco_clean",
        "attacks/yolo_label_flip_attack",
        "attacks/yolo_systematic_mislabeling",
        "attacks/yolo_backdoor_patch_screening",
        "attacks/yolo_duplicate_flooding",
        "attacks/ood_target_with_anomalies",
    ]

    # Step 1 - Select Your Dataset
    st.markdown("### Step 1 - Select Your Dataset")
    dataset_source = st.radio(
        "Where is your dataset located?",
        ["Sample Dataset", "My Own Dataset"],
        horizontal=True,
        help="Choose a built-in sample dataset for testing, or point to your own dataset folder.",
    )

    preset = None
    if dataset_source == "Sample Dataset":
        st.caption("Sample datasets are built-in test folders so you can try clean and suspicious examples right away.")
        preset = st.selectbox("Choose a sample dataset", preset_options, index=0)
        default_dir = str(sample_base / preset)
        default_manifest = str(sample_base / "yolo_clean" / "manifest.json") if preset == "yolo_clean" else ""
        default_coco = str(sample_base / "coco_clean" / "annotations.json") if preset == "coco_clean" else ""
        default_meta = str(sample_base / preset / "contributor_metadata.json") if preset.startswith("attacks/") else ""
        default_ref_lbl = (
            str(sample_base / preset / "reference_labels.json")
            if preset in {"attacks/yolo_label_flip_attack", "attacks/yolo_systematic_mislabeling"}
            else ""
        )
        default_ref_ds = (
            str(sample_base / "attacks" / "ood_reference")
            if preset == "attacks/ood_target_with_anomalies"
            else ""
        )
    else:
        st.caption(
            "Select the main folder that contains your training images (and your 'labels/' folder for YOLO or 'annotations.json' for COCO)."
        )
        default_dir = ""
        default_manifest = ""
        default_coco = ""
        default_meta = ""
        default_ref_lbl = ""
        default_ref_ds = ""

    with st.form("dataset_form"):
        # Step 2 - Dataset Information
        st.markdown("### Step 2 - Dataset Information")
        c1, c2 = st.columns(2)
        dataset_dir = c1.text_input(
            "Dataset Folder",
            value=default_dir,
            placeholder=r"e.g. D:\my_project\training_dataset",
            help="Full path to the folder containing your dataset images and labels.",
        )
        c1.caption("The folder on your computer containing the dataset images you want to check.")

        contributor_id = c2.text_input(
            "Contributor Name",
            value="data-contributor-01",
            placeholder="e.g. annotator-team-a",
            help="Who provided this dataset? Used to group findings by contributor.",
        )
        c2.caption("Who Provided This Dataset? Enter a name or team ID to track where this data came from.")

        # Step 3 - What Should We Check?
        st.markdown("### Step 3 - What Should We Check?")
        st.markdown(
            """
            <div class="saas-card" style="margin-bottom:10px;">
                <ul style="margin:0;padding-left:20px;color:#334155;font-size:0.92rem;line-height:1.6;">
                    <li><strong>Damaged Images:</strong> Find images that cannot be opened properly.</li>
                    <li><strong>Duplicate Images:</strong> Find repeated or visually similar images.</li>
                    <li><strong>Incorrect Labels:</strong> Identify suspicious label inconsistencies (when YOLO or COCO labels are present).</li>
                    <li><strong>Suspicious Patterns:</strong> Screen for unusual image patches and suspicious label patterns.</li>
                    <li><strong>Unusual Images:</strong> Identify images that differ from the reference data when a reference dataset folder is provided.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Advanced Settings (Optional)
        with st.expander("Advanced Settings (Optional)", expanded=False):
            st.caption(
                "These settings are optional. Most users can leave them unchanged. "
                "Use them only when you have specific reference files or want custom verification."
            )
            c3, c4, c5 = st.columns(3)
            format_hint = c3.selectbox(
                "Dataset Format",
                ["auto", "yolo", "coco", "image_dir"],
                help="Choose how labels are stored, or leave on 'auto' to detect automatically (e.g. YOLO, COCO, or plain images).",
            )
            c3.caption("Format of your dataset labels (leave 'auto' unless you need to force one).")

            hamming_thr = c4.number_input(
                "Duplicate Similarity Threshold (pHash Hamming)",
                min_value=0,
                max_value=16,
                value=settings.duplicate_hamming_threshold,
                help="Controls how similar two images must look to be flagged as near-duplicates (0 = exact match only, 4 = default).",
            )
            c4.caption("Lower values are stricter (e.g. 4 catches slight edits; 0 catches only identical visuals).")

            num_classes_raw = c5.text_input(
                "Declared Class Count",
                value="",
                placeholder="e.g. 3",
                help="Optional number of object classes expected in YOLO labels (for example, 3 for classes 0, 1, 2).",
            )
            c5.caption("Total number of expected label classes in YOLO format (leave blank if unsure).")

            a1, a2 = st.columns(2)
            coco_json = a1.text_input(
                "COCO Annotation JSON",
                value=default_coco,
                placeholder="e.g. .../coco_clean/annotations.json",
                help="Optional path to a COCO annotations JSON file if it is not named annotations.json in the dataset folder.",
            )
            a1.caption("Path to your COCO JSON label file, if using a custom location.")

            manifest_path = a2.text_input(
                "Expected SHA-256 Manifest JSON",
                value=default_manifest,
                placeholder="e.g. .../yolo_clean/manifest.json",
                help="Optional file listing expected SHA-256 file fingerprints to verify no files were added, removed, or edited.",
            )
            a2.caption("Trusted file-fingerprint manifest to check for modified or missing files.")

            p1, p2 = st.columns(2)
            batch_id = p1.text_input(
                "Batch ID",
                value="batch-default",
                placeholder="e.g. batch-2026-01",
                help="Optional label for the upload batch so issues can be grouped by batch.",
            )
            p1.caption("Name or ID for this upload batch (e.g. batch-default).")

            metadata_path = p2.text_input(
                "Contributor Metadata JSON/CSV",
                value=default_meta,
                placeholder="e.g. .../contributor_metadata.json",
                help="Optional JSON or CSV file mapping individual images to their contributor and batch.",
            )
            p2.caption("Optional table mapping each image file to a specific contributor or batch.")

            p3, p4 = st.columns(2)
            ref_labels_path = p3.text_input(
                "Reference Labels JSON",
                value=default_ref_lbl,
                placeholder="e.g. .../reference_labels.json",
                help="Optional trusted reference labels JSON used to confirm label-flipping errors.",
            )
            p3.caption("Trusted reference labels to confirm if any image labels were flipped.")

            ref_dataset_dir = p4.text_input(
                "Reference Dataset Folder",
                value=default_ref_ds,
                placeholder="e.g. .../ood_reference",
                help="Optional baseline dataset folder used to spot unusual images that look different from normal data.",
            )
            p4.caption("Baseline image folder to compare against for unusual image screening.")

            p5, p6 = st.columns(2)
            enable_adv = p5.checkbox(
                "Suspicious Pattern & Label Screening",
                value=True,
                help="Runs label consistency checks, repeated patch-pattern screening, and unusual image comparison.",
            )
            p5.caption("Enable screening for incorrect labels, suspicious patch patterns, and unusual images.")

            ood_thr = p6.number_input(
                "Outlier Sensitivity Threshold",
                min_value=1.5,
                max_value=10.0,
                value=3.0,
                step=0.5,
                help="Controls how different an image must be from the reference dataset to be flagged as unusual (3.0 = default).",
            )
            p6.caption("Higher values flag fewer images; lower values are more sensitive (default 3.0).")

        submitted = st.form_submit_button("Start Dataset Check", type="primary")

    if submitted:
        if not dataset_dir.strip():
            st.error("Please enter a Dataset Folder path in Step 2 before starting the check.")
            return

        candidate_dir = Path(dataset_dir.strip())
        if not candidate_dir.exists() or not candidate_dir.is_dir():
            st.error(f"Dataset Folder does not exist or is not a directory: `{dataset_dir.strip()}`")
            return

        if not all(
            _check_ui_path_allowed(p, settings)
            for p in (dataset_dir, coco_json, manifest_path, metadata_path, ref_labels_path, ref_dataset_dir)
        ):
            return

        num_classes = int(num_classes_raw) if num_classes_raw.strip().isdigit() else None
        with st.status("Running Dataset Check...", expanded=True) as status_box:
            status_box.write("1. Validated dataset folder path and local security rules.")
            status_box.write("2. Scanning images, duplicates, labels, and suspicious patterns...")
            report = verify_dataset_integrity(
                dataset_dir=dataset_dir.strip(),
                contributor_id=contributor_id.strip() or "data-contributor-01",
                format_hint=format_hint,
                coco_json_path=coco_json.strip() or None,
                manifest_path=manifest_path.strip() or None,
                hamming_threshold=int(hamming_thr),
                num_classes=num_classes,
                batch_id=batch_id.strip() or None,
                metadata_path=metadata_path.strip() or None,
                reference_labels_path=ref_labels_path.strip() or None,
                reference_dataset_dir=ref_dataset_dir.strip() or None,
                enable_advanced_screening=enable_adv,
                ood_distance_threshold=float(ood_thr),
            )
            status_box.write("3. Saving check result to local activity history...")
            _record_report(report, logger)
            status_box.update(label="Dataset Check Complete", state="complete", expanded=False)

        # Simple Results Summary First
        st.markdown("### Check Summary")
        overall_label = STATUS_DISPLAY_LABELS.get(report.status.value, report.status.value)
        dup_val = report.metrics.get("redundant_images_count")
        dup_display = str(dup_val) if dup_val is not None else "N/A"

        s1, s2, s3, s4, s5, s6 = st.columns(6)
        s1.metric("Overall Result", overall_label)
        s2.metric("Images Checked", report.metrics.get("total_images_found", 0))
        s3.metric("Valid Images", report.metrics.get("valid_images_count", 0))
        s4.metric("Damaged Images", report.metrics.get("corrupt_images_count", 0))
        s5.metric("Duplicate Images", dup_display)
        s6.metric("Issues Found", len(report.findings))

        _render_report_panel(
            report,
            how_it_works=(
                "This check reads every image file to confirm it opens cleanly, compares image fingerprints to "
                "find exact or near-duplicate photos, checks YOLO/COCO label formatting, and screens for "
                "unusual label patterns, repeated patch artifacts, or statistical outliers."
            ),
        )

        contrib_sum = report.metrics.get("contributor_risk_summary")
        batch_sum = report.metrics.get("batch_risk_summary")
        if contrib_sum or batch_sum:
            with st.expander("Technical Details: Contributor & Batch Breakdown"):
                if contrib_sum:
                    st.write("**Contributor Risk Breakdown (Deduplicated)**")
                    c_rows = [{"Contributor": k, **v} for k, v in contrib_sum.items()]
                    st.dataframe(pd.DataFrame(c_rows), width="stretch", hide_index=True)
                if batch_sum:
                    st.write("**Batch Risk Breakdown (Deduplicated)**")
                    b_rows = [{"Batch": k, **v} for k, v in batch_sum.items()]
                    st.dataframe(pd.DataFrame(b_rows), width="stretch", hide_index=True)


def page_model_integrity(logger: AuditLogger, settings: AssuranceSettings) -> None:
    st.title("Check Your AI Model")
    render_page_intro(
        what_does_it_do=(
            "Checks your saved AI model file, its configuration, and its internal weights to spot "
            "unexpected changes or unsafe file contents."
        ),
        why_use_it=(
            "If an attacker or teammate accidentally replaces a model file or alters its settings, "
            "your AI system may produce wrong answers or run unsafe code."
        ),
        steps=[
            "Select a sample model or upload/enter your model file path.",
            "Enter the publisher or contributor name.",
            "Optionally open 'Advanced Settings (Optional)' to compare against a saved fingerprint or signature.",
            "Click 'Start Model Check'.",
            "Review the result and expand 'Technical Details' for file and weight hashes.",
        ],
    )

    ref_dir = Path(settings.reference_models_dir)
    preset = st.selectbox(
        "Sample Model Preset (or choose Custom Path)",
        ["Custom Path", "safe_weights.safetensors", "safe_checkpoint.pt", "unsafe_payload.pkl"],
    )
    default_model = str(ref_dir / preset) if preset != "Custom Path" else str(ref_dir / "safe_weights.safetensors")
    default_manifest = str(ref_dir / "model_manifest.json") if preset in {"safe_weights.safetensors", "safe_checkpoint.pt"} else ""
    default_fp = str(ref_dir / "reference_fingerprints.json") if preset in {"safe_weights.safetensors", "safe_checkpoint.pt"} else ""

    uploaded_model = st.file_uploader(
        "Or upload a model file safely to data/uploads/ (file type and size checked)",
        type=[ext.lstrip(".") for ext in MODEL_EXTENSIONS],
    )
    if uploaded_model is not None:
        try:
            saved_up = save_uploaded_bytes_safely(
                filename=uploaded_model.name,
                data_bytes=uploaded_model.getvalue(),
                target_dir=get_project_root() / "data" / "uploads",
                allowed_extensions=MODEL_EXTENSIONS,
                max_bytes=settings.max_upload_size_mb * 1024 * 1024,
            )
            default_model = str(saved_up)
            st.success(f"Safely staged uploaded model at `{saved_up}`.")
        except Exception as exc:
            st.error(f"Upload rejected: {exc}")

    with st.form("model_form"):
        c1, c2 = st.columns(2)
        model_path = c1.text_input("Model File Path (.onnx, .pt, .pth, .ts, .safetensors, .pkl)", value=default_model)
        contributor_id = c2.text_input("Publisher / Contributor Name", value="model-trainer-01")

        with st.expander("Advanced Settings (Optional)"):
            c3, c4 = st.columns(2)
            expected_sha = c3.text_input("Expected SHA-256 (optional)", value="")
            manifest_path = c4.text_input("Reference Manifest JSON (optional)", value=default_manifest)
            c5, c6 = st.columns(2)
            sig_hex = c5.text_input("Ed25519 Signature Hex (optional)", value="")
            pub_pem = c6.text_input("Ed25519 Public Key PEM Path (optional)", value="")
            f_c1, f_c2 = st.columns(2)
            fp_path = f_c1.text_input("Reference Fingerprint JSON (optional)", value=default_fp)
            expected_version = f_c2.text_input("Expected Model Version (optional)", value="")
            expected_cfg_raw = st.text_input("Expected Config JSON Object (optional)", value="")
            runtime_meta_raw = st.text_input("Runtime Identity JSON Object (optional)", value="")
            register_fp = st.checkbox("Save baseline fingerprint JSON after a passing check", value=False)

        submitted = st.form_submit_button("Start Model Check", type="primary")

    if submitted:
        parsed_cfg = None
        parsed_rt = None
        parse_err = False
        if expected_cfg_raw.strip():
            try:
                parsed_cfg = json.loads(expected_cfg_raw)
                if not isinstance(parsed_cfg, dict):
                    st.error("Expected Config JSON must be a JSON object.")
                    parse_err = True
            except json.JSONDecodeError as exc:
                st.error(f"Invalid Expected Config JSON: {exc}")
                parse_err = True
        if runtime_meta_raw.strip():
            try:
                parsed_rt = json.loads(runtime_meta_raw)
                if not isinstance(parsed_rt, dict):
                    st.error("Runtime Identity JSON must be a JSON object.")
                    parse_err = True
            except json.JSONDecodeError as exc:
                st.error(f"Invalid Runtime Identity JSON: {exc}")
                parse_err = True

        if not parse_err and all(
            _check_ui_path_allowed(p, settings)
            for p in (model_path, manifest_path, pub_pem, fp_path)
        ):
            with st.spinner("Checking model file fingerprint, structure, weights, and safety..."):
                report = verify_model_integrity(
                    model_path=model_path,
                    contributor_id=contributor_id,
                    expected_sha256=expected_sha.strip() or None,
                    reference_manifest_path=manifest_path.strip() or None,
                    signature_hex=sig_hex.strip() or None,
                    public_key_pem_path=pub_pem.strip() or None,
                    reference_fingerprint_path=fp_path.strip() or None,
                    expected_config=parsed_cfg,
                    expected_version=expected_version.strip() or None,
                    runtime_metadata=parsed_rt,
                )
            _record_report(report, logger)
            if register_fp and report.status == ModuleStatus.PASS:
                out_fp = ref_dir / "registered_fingerprints" / f"{Path(model_path).name}.fingerprint.json"
                fp_obj = register_model_fingerprint(
                    model_path=model_path,
                    output_path=out_fp,
                    contributor_id=contributor_id,
                    audit_logger=logger,
                )
                st.success(f"Saved baseline fingerprint `{fp_obj['fingerprint_sha256'][:16]}...` at `{out_fp}`.")

            _render_report_panel(
                report,
                how_it_works=(
                    "This check computes the SHA-256 fingerprint of the model file, inspects pickle-based archives "
                    "statically without executing unsafe code, verifies Ed25519 signatures if provided, and compares "
                    "layer structure, tensor shapes, parameter counts, and weight hashes against your reference baseline."
                ),
            )

            fp_summary = report.metrics.get("actual_fingerprint_summary")
            if fp_summary:
                with st.expander("Technical Details: Fingerprint, Architecture & Tensor Summary"):
                    m1, m2, m3, m4 = st.columns(4)
                    m1.metric("Fingerprint SHA-256", str(fp_summary.get("fingerprint_sha256", "N/A"))[:14] + "...")
                    m2.metric("Architecture SHA-256", str(fp_summary.get("architecture_sha256") or "N/A")[:14] + ("..." if fp_summary.get("architecture_sha256") else ""))
                    m3.metric("Tensor Count", report.metrics.get("tensor_count", report.metrics.get("storage_tensor_count", "N/A")))
                    m4.metric("Total Parameters", fp_summary.get("total_parameter_count") if fp_summary.get("total_parameter_count") is not None else "N/A")

                    fp_cmp = report.metrics.get("fingerprint_comparison")
                    if fp_cmp:
                        st.write("**Fingerprint Comparison:**", fp_cmp)
                    rt_checks = report.metrics.get("runtime_checks")
                    if rt_checks:
                        st.write("**Runtime & Structural Checks:**", rt_checks)


def _render_lineage_dag(reconstruction: Dict[str, Any]) -> None:
    """Render an interactive Plotly DAG of multi-hop inference provenance stages."""
    stages = reconstruction.get("stages") or []
    if not stages:
        return

    stage_by_id = {s["event_id"]: s for s in stages}
    layers: Dict[str, int] = {}
    for s in stages:
        eid = s["event_id"]
        parents = [p for p in (s.get("parent_event_ids") or []) if p in layers]
        layers[eid] = (1 + max(layers[p] for p in parents)) if parents else 0

    by_layer: Dict[int, List[str]] = {}
    for s in stages:
        eid = s["event_id"]
        by_layer.setdefault(layers[eid], []).append(eid)

    pos: Dict[str, tuple[float, float]] = {}
    for l_idx, eids in by_layer.items():
        n = len(eids)
        for i, eid in enumerate(eids):
            pos[eid] = (float(l_idx), float(i - (n - 1) / 2.0))

    fig = go.Figure()
    for s in stages:
        cid = s["event_id"]
        cx, cy = pos[cid]
        for pid in s.get("parent_event_ids") or []:
            if pid not in pos:
                continue
            px_coord, py_coord = pos[pid]
            fig.add_trace(
                go.Scatter(
                    x=[px_coord, cx],
                    y=[py_coord, cy],
                    mode="lines",
                    line=dict(width=2, color="#475569"),
                    hoverinfo="none",
                    showlegend=False,
                )
            )
            fig.add_annotation(
                x=cx,
                y=cy,
                ax=px_coord,
                ay=py_coord,
                xref="x",
                yref="y",
                axref="x",
                ayref="y",
                showarrow=True,
                arrowhead=2,
                arrowsize=1.2,
                arrowwidth=1.5,
                arrowcolor="#64748b",
            )

    node_colors = {
        "VERIFIED": "#2ec4b6",
        "UNVERIFIED": "#f5c542",
        "TAMPERED": "#ff4d6d",
        "BROKEN_LINEAGE": "#ff8800",
    }
    xs, ys, texts, hovers, colors = [], [], [], [], []
    for s in stages:
        eid = s["event_id"]
        x_val, y_val = pos[eid]
        xs.append(x_val)
        ys.append(y_val)
        texts.append(f"{s.get('stage_name') or eid}")
        st_status = str(s.get("integrity_status") or "UNVERIFIED")
        colors.append(node_colors.get(st_status, "#4ea8de"))
        hovers.append(
            f"<b>{eid}</b> ({s.get('event_type')})<br>"
            f"Status: {st_status}<br>"
            f"Model: {s.get('model_id') or 'None'} ({s.get('model_version') or '-'})<br>"
            f"Model FP: {str(s.get('model_fingerprint') or '-')[:16]}<br>"
            f"Input FP: {str(s.get('input_fingerprint') or '-')[:16]}<br>"
            f"Output FP: {str(s.get('output_fingerprint') or '-')[:16]}"
        )

    fig.add_trace(
        go.Scatter(
            x=xs,
            y=ys,
            mode="markers+text",
            text=texts,
            textposition="top center",
            hovertext=hovers,
            hoverinfo="text",
            marker=dict(size=22, color=colors, line=dict(width=2, color="#0f172a")),
            showlegend=False,
        )
    )
    fig.update_layout(
        title=f"Prediction Step Flow — {reconstruction.get('workflow_id')}",
        template="plotly_white",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False, title="Processing Stage"),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        height=380,
        margin=dict(l=20, r=20, t=45, b=20),
    )
    st.plotly_chart(fig, width="stretch")


def page_inference_verification(logger: AuditLogger, settings: AssuranceSettings) -> None:
    st.title("Track AI Predictions")
    render_page_intro(
        what_does_it_do=(
            "Traces how an AI prediction was produced, from the original input through each processing "
            "step and model execution."
        ),
        why_use_it=(
            "If an AI system produces a surprising decision, you can verify which input image, "
            "preprocessing step, and model version actually created that output."
        ),
        steps=[
            "Choose 'Single Prediction Record' or 'Multi-Step Prediction Chain'.",
            "Select a sample preset or enter your prediction record path.",
            "Optionally open 'Advanced Settings (Optional)' for keys or model fingerprint files.",
            "Click 'Start Prediction Check'.",
            "Review the result, step diagram, and expand 'Technical Details' if needed.",
        ],
    )

    ref_dir = Path(settings.reference_models_dir)
    ds_dir = Path(settings.sample_datasets_dir)

    tab_env, tab_dag = st.tabs(["Single Prediction Record", "Multi-Step Prediction Chain"])

    with tab_env:
        preset = st.selectbox(
            "Sample Prediction Record Preset",
            ["Custom Path", "sample_inference_valid.json", "sample_inference_tampered.json"],
        )
        default_rec = str(ref_dir / preset) if preset != "Custom Path" else str(ref_dir / "sample_inference_valid.json")
        default_pub = str(ref_dir / "demo_keys" / "contributor_ed25519_pub.pem") if preset != "Custom Path" else ""
        default_input = str(ds_dir / "yolo_clean" / "images" / "frame_000.png") if preset != "Custom Path" else ""

        with st.form("inference_form"):
            c1, c2 = st.columns(2)
            record_path = c1.text_input("Prediction Record Path (JSON)", value=default_rec)
            contributor_id = c2.text_input("Reviewer Name", value="edge-verifier")
            with st.expander("Advanced Settings (Optional)"):
                c3, c4 = st.columns(2)
                expected_model_sha = c3.text_input("Expected Model SHA-256 (optional)", value="")
                input_img_path = c4.text_input("Input Image Path for Hash Binding (optional)", value=default_input)
                c5, c6, c7 = st.columns(3)
                pub_key_path = c5.text_input("Ed25519 Public Key PEM Path (optional)", value=default_pub)
                hmac_secret = c6.text_input("HMAC Secret (optional)", value="", type="password")
                max_age = c7.number_input("Max Record Age (seconds)", min_value=0, value=settings.inference_max_age_seconds)
            submitted = st.form_submit_button("Start Prediction Check", type="primary")

        if submitted:
            with st.spinner("Checking prediction record signature, input link, and output bounds..."):
                report = verify_inference_provenance(
                    record_or_path=record_path,
                    contributor_id=contributor_id,
                    expected_model_sha256=expected_model_sha.strip() or None,
                    input_file_path=input_img_path.strip() or None,
                    hmac_secret=hmac_secret or None,
                    public_key_pem_path=pub_key_path.strip() or None,
                    max_age_seconds=int(max_age),
                )
            _record_report(report, logger)
            _render_report_panel(
                report,
                how_it_works=(
                    "Checks the digital signature (Ed25519 or HMAC) on the prediction record, confirms the "
                    "input file fingerprint matches, and validates prediction coordinates and timestamps."
                ),
            )

    with tab_dag:
        wf_dir = ref_dir / "workflows"
        wf_preset = st.selectbox(
            "Sample Multi-Step Workflow Preset",
            [
                "workflow_multihop_valid.json",
                "workflow_branch_merge_valid.json",
                "workflow_tampered_lineage.json",
                "Custom Path",
            ],
        )
        default_wf = str(wf_dir / wf_preset) if wf_preset != "Custom Path" else str(wf_dir / "workflow_multihop_valid.json")
        default_ref_models = str(ref_dir / "reference_fingerprints.json")

        with st.form("workflow_dag_form"):
            w1, w2 = st.columns(2)
            wf_path = w1.text_input("Workflow Record Path (JSON)", value=default_wf)
            wf_verifier = w2.text_input("Reviewer Name", value="lineage-auditor")
            with st.expander("Advanced Settings (Optional)"):
                w3, w4 = st.columns(2)
                ref_models_path = w3.text_input("Reference Model Fingerprints JSON (optional)", value=default_ref_models)
                require_final = w4.checkbox("Require a final prediction step at the end", value=True)
            wf_submitted = st.form_submit_button("Start Prediction Chain Check", type="primary")

        if wf_submitted:
            with st.spinner("Tracing processing steps, verifying fingerprints, and checking model links..."):
                wf_report = verify_workflow_lineage(
                    workflow_or_path=wf_path,
                    contributor_id=wf_verifier,
                    reference_models=ref_models_path.strip() or None,
                    require_terminal_prediction=require_final,
                )
            _record_report(wf_report, logger)

            recon = wf_report.metrics.get("reconstruction")
            if recon:
                _render_lineage_dag(recon)
                if recon.get("incomplete_or_unavailable"):
                    for warn_msg in recon["incomplete_or_unavailable"]:
                        st.warning(f"Incomplete / Unavailable History: {warn_msg}")

                with st.expander("Technical Details: Step History & Model Dependencies"):
                    col_m1, col_m2 = st.columns(2)
                    with col_m1:
                        st.write("**Model Dependency Chains**")
                        chains = recon.get("model_dependency_chains") or []
                        if chains:
                            for ch in chains:
                                st.code(" -> ".join(ch))
                        else:
                            st.info("No model execution dependencies recorded.")
                    with col_m2:
                        st.write("**Final Prediction Origin**")
                        st.json(recon.get("input_to_output_lineage") or {})

                    st.write("**Reconstructed Step History**")
                    stage_rows = [
                        {
                            "Event ID": s["event_id"],
                            "Type": s["event_type"],
                            "Stage": s["stage_name"],
                            "Parents": ", ".join(s["parent_event_ids"]) or "ROOT",
                            "Model": s["model_id"] or "-",
                            "Status": s["integrity_status"],
                            "Event FP": str(s["event_fingerprint"] or "")[:14] + "...",
                        }
                        for s in recon.get("stages", [])
                    ]
                    st.dataframe(pd.DataFrame(stage_rows), width="stretch", hide_index=True)

            _render_report_panel(
                wf_report,
                how_it_works=(
                    "Reconstructs the Directed Acyclic Graph (DAG) of processing steps, checks that no steps "
                    "are missing or circular, verifies each step's SHA-256 fingerprint, and confirms every model "
                    "used matches a trusted baseline if provided."
                ),
            )


def page_distribution_shift(logger: AuditLogger, settings: AssuranceSettings) -> None:
    st.title("Check Data Changes")
    render_page_intro(
        what_does_it_do=(
            "Compares new incoming data or AI predictions against your original baseline to spot "
            "meaningful shifts in appearance, values, or model behaviour."
        ),
        why_use_it=(
            "A model trained on daytime images may now receive mostly nighttime images, causing "
            "accuracy to drop even if no files were damaged."
        ),
        steps=[
            "Choose the tab for the type of data you want to compare (Images, Table Features, Embeddings/Predictions, or Past History).",
            "Select your original baseline data and your new incoming data.",
            "Optionally open 'Advanced Settings (Optional)' to adjust sensitivity thresholds.",
            "Click 'Start Data Change Check'.",
            "Review the result and expand 'Technical Details' for statistical scores.",
        ],
    )

    ds_dir = Path(settings.sample_datasets_dir)
    scen_dir = ds_dir / "drift_scenarios"
    ref_wf_default = str(Path(settings.reference_models_dir) / "workflows" / "workflow_multihop_valid.json")

    tab_img, tab_tab, tab_emb_bhv, tab_hist = st.tabs(
        ["Image Changes", "Table Feature Changes", "Embedding & Prediction Changes", "Past History"]
    )

    with tab_img:
        with st.form("drift_form"):
            c1, c2 = st.columns(2)
            baseline_dir = c1.text_input("Original Baseline Image Folder", value=str(ds_dir / "drift_baseline"))
            target_dir = c2.text_input("New Incoming Image Folder", value=str(ds_dir / "drift_shifted"))
            with st.expander("Advanced Settings (Optional)"):
                c3, c4, c5 = st.columns(3)
                contributor_id = c3.text_input("Camera / Data Stream Name", value="camera-stream-west")
                ks_alpha = c4.number_input("KS Test p-value Threshold (alpha)", min_value=0.0001, max_value=0.20, value=settings.drift_ks_alpha, format="%.4f")
                psi_warn = c5.number_input("PSI Warning Threshold", min_value=0.01, max_value=1.0, value=settings.drift_psi_warn, format="%.2f")
                prov_wf_img = st.text_input("Linked Prediction Workflow JSON (optional)", value="")
            submitted = st.form_submit_button("Start Image Change Check", type="primary")

        if submitted:
            with st.spinner("Comparing visual properties between baseline and incoming images..."):
                report = detect_distribution_shift(
                    baseline_dir=baseline_dir,
                    target_dir=target_dir,
                    contributor_id=contributor_id,
                    ks_alpha=float(ks_alpha),
                    psi_warn=float(psi_warn),
                    psi_high=settings.drift_psi_high,
                    js_warn=settings.drift_js_warn,
                    provenance_source=prov_wf_img.strip() or None,
                    dataset_batch=Path(target_dir).name if target_dir else None,
                )
            _record_report(report, logger)
            _render_report_panel(
                report,
                how_it_works=(
                    "Extracts brightness, contrast, color, and sharpness statistics from both folders and "
                    "compares them using PSI, KS test, and Jensen-Shannon distance."
                ),
            )

            feat_stats = report.metrics.get("feature_stats")
            if feat_stats:
                with st.expander("Technical Details: Statistical Comparison & Brightness Chart"):
                    rows = [{"Feature": name, **vals} for name, vals in feat_stats.items()]
                    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

                    base_hist = report.metrics.get("baseline_histogram", [])
                    targ_hist = report.metrics.get("target_histogram", [])
                    if base_hist and targ_hist:
                        bins = list(range(len(base_hist)))
                        fig = go.Figure()
                        fig.add_trace(go.Scatter(x=bins, y=base_hist, mode="lines+markers", name="Baseline Brightness"))
                        fig.add_trace(go.Scatter(x=bins, y=targ_hist, mode="lines+markers", name="Incoming Brightness"))
                        fig.update_layout(
                            title="Normalized 32-Bin Grayscale Brightness Distribution",
                            xaxis_title="Intensity Bin (0-31)",
                            yaxis_title="Probability Density",
                            template="plotly_white",
                            paper_bgcolor="rgba(0,0,0,0)",
                            plot_bgcolor="rgba(0,0,0,0)",
                        )
                        st.plotly_chart(fig, width="stretch")

    with tab_tab:
        with st.form("tabular_drift_form"):
            t1, t2 = st.columns(2)
            tab_ref_path = t1.text_input("Original Feature Records JSON", value=str(scen_dir / "tabular_reference.json"))
            tab_cur_path = t2.text_input("New Feature Records JSON", value=str(scen_dir / "tabular_shifted.json"))
            with st.expander("Advanced Settings (Optional)"):
                t3, t4 = st.columns(2)
                tab_label = t3.text_input("Feature Set Identifier", value="cv_tabular_features")
                tab_wf = t4.text_input("Linked Prediction Workflow JSON (optional)", value="")
            tab_sub = st.form_submit_button("Start Table Feature Check", type="primary")

        if tab_sub:
            with st.spinner("Checking numerical, categorical, missing-value, range, and outlier changes..."):
                t_rep = detect_tabular_drift(
                    reference_data=tab_ref_path,
                    current_data=tab_cur_path,
                    target_label=tab_label,
                    ks_alpha=settings.drift_ks_alpha,
                    psi_warn=settings.drift_psi_warn,
                    psi_high=settings.drift_psi_high,
                    js_warn=settings.drift_js_warn,
                    provenance_source=tab_wf.strip() or None,
                )
            _record_report(t_rep, logger)
            _render_report_panel(
                t_rep,
                how_it_works=(
                    "Compares numeric features (PSI, KS test, range, outliers), categorical frequencies "
                    "(Chi-square, JS distance), and missing-value rates."
                ),
            )

    with tab_emb_bhv:
        st.subheader("Embedding Changes")
        with st.form("embedding_drift_form"):
            e1, e2 = st.columns(2)
            emb_ref_path = e1.text_input("Original Embeddings (.npy or .json)", value=str(scen_dir / "embeddings_reference.npy"))
            emb_cur_path = e2.text_input("New Embeddings (.npy or .json)", value=str(scen_dir / "embeddings_shifted.npy"))
            with st.expander("Advanced Settings (Optional)"):
                emb_wf = st.text_input("Linked Prediction Workflow JSON (optional)", value=ref_wf_default)
            emb_sub = st.form_submit_button("Start Embedding Change Check", type="primary")

        if emb_sub:
            with st.spinner("Comparing embedding vectors and checking for outliers..."):
                e_rep = detect_embedding_drift(
                    reference_embeddings=emb_ref_path,
                    current_embeddings=emb_cur_path,
                    provenance_source=emb_wf.strip() or None,
                )
            _record_report(e_rep, logger)
            if "centroid_cosine_distance" in e_rep.metrics:
                ec1, ec2, ec3 = st.columns(3)
                ec1.metric("Centroid Distance", e_rep.metrics["centroid_cosine_distance"])
                ec2.metric("Distribution Shift (MMD^2)", e_rep.metrics["rbf_mmd2"])
                ec3.metric("Unusual Embeddings", e_rep.metrics["anomalous_embeddings_count"])
            _render_report_panel(
                e_rep,
                how_it_works="Measures how much feature vectors shifted using cosine distance, similarity KS test, and RBF MMD^2.",
            )

        st.divider()
        st.subheader("AI Prediction Behaviour Changes")
        with st.form("behavior_drift_form"):
            b1, b2 = st.columns(2)
            pred_ref_path = b1.text_input("Original Predictions JSON", value=str(scen_dir / "predictions_reference.json"))
            pred_cur_path = b2.text_input("New Predictions JSON", value=str(scen_dir / "predictions_shifted.json"))
            with st.expander("Advanced Settings (Optional)"):
                b3, b4, b5 = st.columns(3)
                bhv_model_id = b3.text_input("Model Name", value="safe_weights.safetensors")
                input_drift_opt = b4.selectbox("Did the input data change?", ["Unknown", "Yes (Input Shifted)", "No (Input Stable)"])
                bhv_wf = b5.text_input("Linked Prediction Workflow JSON (optional)", value=ref_wf_default)
            bhv_sub = st.form_submit_button("Start Behaviour Check", type="primary")

        if bhv_sub:
            in_drift_flag = True if input_drift_opt.startswith("Yes") else (False if input_drift_opt.startswith("No") else None)
            with st.spinner("Checking class frequencies, confidence scores, and prediction balance..."):
                b_rep = detect_model_behavior_drift(
                    reference_predictions=pred_ref_path,
                    current_predictions=pred_cur_path,
                    model_id=bhv_model_id,
                    input_drift_detected=in_drift_flag,
                    provenance_source=bhv_wf.strip() or None,
                )
            _record_report(b_rep, logger)
            if "prediction_js_distance" in b_rep.metrics:
                bc1, bc2, bc3 = st.columns(3)
                bc1.metric("Prediction Shift (JS)", b_rep.metrics["prediction_js_distance"])
                bc2.metric("Entropy Change (bits)", b_rep.metrics["entropy_delta_bits"])
                bc3.metric("Average Confidence", b_rep.metrics.get("cur_confidence_mean", "N/A"))
            _render_report_panel(
                b_rep,
                how_it_works="Compares predicted class distributions, confidence scores, and entropy to detect unexpected model behaviour.",
            )

    with tab_hist:
        trends = analyze_historical_drift_trends(logger, limit=100)
        hc1, hc2 = st.columns(2)
        hc1.metric("Recorded Data Change Checks", trends["observations_count"])
        hc2.metric("Overall Trend", trends["trend"])
        hist = trends.get("history") or []
        if hist:
            hist_df = pd.DataFrame(hist)
            fig_h = px.line(
                hist_df,
                x="id",
                y="drift_metric",
                color="target",
                markers=True,
                title="Data Change History Over Time",
            )
            fig_h.update_layout(template="plotly_white", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig_h, width="stretch")
            with st.expander("Technical Details: Recorded History Table"):
                st.dataframe(hist_df, width="stretch", hide_index=True)
        else:
            st.info("No past data change checks recorded yet. Run a check in the other tabs first.")


def page_risk_assessment(logger: AuditLogger, settings: AssuranceSettings) -> None:
    st.title("Security Issues")
    st.markdown("<div class='section-sub'>Summary of all issues detected across your dataset, model, prediction history, and data change checks.</div>", unsafe_allow_html=True)

    reports = _get_session_reports()
    if not reports:
        st.info("No checks have been run in this session yet. Run a check on the Dataset, Model, Prediction, or Data Changes page first.")
        return

    assessment = assess_pipeline_risk(reports)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Overall Risk Score", f"{assessment.overall_score} / 100")
    c2.metric("Overall Level", assessment.risk_level.value)
    c3.metric("Detected Issues", assessment.total_findings)
    c4.metric("Completed Checks", len(reports))

    st.info(assessment.executive_summary)

    col_a, col_b = st.columns(2)
    with col_a:
        if assessment.module_scores:
            mod_df = pd.DataFrame(
                [
                    {
                        "Check": k.replace("_", " ").title(),
                        "Risk Score": v,
                        "Status": assessment.module_statuses.get(k, "NOT RUN"),
                    }
                    for k, v in assessment.module_scores.items()
                ]
            )
            fig = px.bar(
                mod_df,
                x="Check",
                y="Risk Score",
                color="Status",
                color_discrete_map=STATUS_COLORS,
                title="Risk Score by Check (0-100)",
                range_y=[0, 100],
            )
            fig.update_layout(template="plotly_white", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig, width="stretch")

    with col_b:
        sev_df = pd.DataFrame(
            [{"Severity": k, "Count": v} for k, v in assessment.severity_breakdown.items()]
        )
        fig2 = px.bar(
            sev_df,
            x="Severity",
            y="Count",
            color="Severity",
            color_discrete_map=SEVERITY_COLORS,
            title="Issues by Severity",
        )
        fig2.update_layout(template="plotly_white", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig2, width="stretch")

    st.subheader("Suggested Next Actions")
    if assessment.prioritized_actions:
        st.dataframe(pd.DataFrame(assessment.prioritized_actions), width="stretch", hide_index=True)
    else:
        st.success("No follow-up actions required based on the checks run so far.")

    if assessment.contributor_summary:
        with st.expander("Technical Details: Contributor Attribution Summary"):
            contrib_rows = [
                {
                    "Contributor": cid,
                    "Checks": info["reports"],
                    "Total Issues": info["findings"],
                    "Highest Severity": info["max_severity"],
                    "Statuses": ", ".join(info["statuses"]),
                }
                for cid, info in assessment.contributor_summary.items()
            ]
            st.dataframe(pd.DataFrame(contrib_rows), width="stretch", hide_index=True)

    c_exp1, _ = st.columns([1, 2])
    if c_exp1.button("Export Report (JSON & Markdown)", type="primary"):
        paths = export_risk_assessment(assessment, reports, output_dir=settings.reports_dir)
        logger.log_event(
            event_type="RISK_REPORT_EXPORTED",
            module="risk_engine",
            actor="dashboard_user",
            target_artifact=str(paths["json"]),
            status="PASS",
            severity=Severity.INFO,
            summary=f"Exported risk assessment {assessment.assessment_id} to JSON and Markdown.",
            details={"json": str(paths["json"]), "markdown": str(paths["markdown"])},
        )
        st.success(f"Saved: `{paths['json']}` and `{paths['markdown']}`")


def page_audit_logs(logger: AuditLogger) -> None:
    st.title("Activity History")
    st.markdown("<div class='section-sub'>Complete local record of checks and security events, protected against silent edits.</div>", unsafe_allow_html=True)

    chain = logger.verify_chain_integrity()
    if chain["valid"]:
        st.success(f"Activity Record Integrity: {chain['message']}")
    else:
        st.error(f"Activity Record Integrity Warning: {chain['message']}")

    c1, c2, c3, c4 = st.columns(4)
    mod_filter = c1.selectbox("Filter Module", ["ALL", "dataset_integrity", "model_integrity", "inference_provenance", "drift_detection", "risk_engine"])
    sev_filter = c2.selectbox("Filter Severity", ["ALL", "CRITICAL", "HIGH", "MEDIUM", "LOW", "INFO"])
    status_filter = c3.selectbox("Filter Status", ["ALL", "PASS", "WARN", "FAIL", "ERROR"])
    limit = c4.number_input("Max Rows", min_value=10, max_value=1000, value=100)

    events = logger.query_events(
        module=mod_filter,
        severity=sev_filter,
        status=status_filter,
        limit=int(limit),
    )

    if events:
        display_df = pd.DataFrame(
            [
                {
                    "ID": e["id"],
                    "Timestamp (UTC)": e["timestamp_utc"][:19],
                    "Module": e["module"],
                    "Actor": e["actor"],
                    "Status": e["status"],
                    "Severity": e["severity"],
                    "Target": e["target_artifact"],
                    "Summary": e["summary"],
                    "Entry Hash": e["entry_hash"][:16] + "...",
                }
                for e in events
            ]
        )
        st.dataframe(display_df, width="stretch", hide_index=True)

        st.download_button(
            "Download Filtered Audit Log (JSON)",
            data=json.dumps(events, indent=2),
            file_name="audit_log_export.json",
            mime="application/json",
        )
    else:
        st.info("No audit log entries match the selected filters.")


def _check_ui_path_allowed(path_str: str, settings: AssuranceSettings, must_exist: bool = False) -> bool:
    """Enforce allowed_directories when settings.enforce_allowed_dirs is enabled."""
    if not settings.enforce_allowed_dirs or not path_str.strip():
        return True
    try:
        validate_path_in_allowed_dirs(path_str, settings.allowed_directories, must_exist=must_exist)
        return True
    except Exception as exc:
        st.error(f"Filesystem Security Policy Blocked Path: {exc}")
        return False


def _render_login_gate(settings: AssuranceSettings, logger: AuditLogger) -> Optional[AuthSession]:
    """Enforce operator authentication and session expiration when auth_enabled=True."""
    if not settings.auth_enabled:
        return AuthSession(
            username="local-operator",
            role="admin",
            authenticated_at=0.0,
            last_active_at=0.0,
            expires_at=float("inf"),
        )

    raw_sess = st.session_state.get("auth_session")
    if isinstance(raw_sess, AuthSession):
        if raw_sess.is_expired(idle_timeout_sec=settings.session_timeout_seconds):
            logger.log_event(
                event_type="AUTH_SESSION_EXPIRED",
                module="auth",
                actor=raw_sess.username,
                target_artifact="streamlit_dashboard",
                status="WARN",
                severity=Severity.LOW,
                summary=f"Session expired for operator '{raw_sess.username}'.",
            )
            st.session_state.pop("auth_session", None)
            st.warning("Your session expired. Please sign in again.")
        else:
            raw_sess.touch()
            return raw_sess

    st.title("AI Integrity Assurance Layer — Operator Sign-In")
    users = load_users_store()
    if not users:
        st.info("No operator accounts configured yet. Bootstrap the initial admin account (stored as scrypt hash in data/users.json).")
        with st.form("bootstrap_admin_form"):
            b_user = st.text_input("Admin Username", value="admin")
            b_pass = st.text_input("Password (min 8 chars)", type="password")
            b_sub = st.form_submit_button("Create Initial Admin", type="primary")
        if b_sub:
            try:
                save_user_account(b_user, b_pass, role="admin")
                st.success("Initial admin created. Please sign in below.")
                st.rerun()
            except Exception as exc:
                st.error(str(exc))
        return None

    with st.form("login_form"):
        username = st.text_input("Operator Username")
        password = st.text_input("Password", type="password")
        submitted = st.form_submit_button("Sign In", type="primary")
    if submitted:
        sess = authenticate_operator(
            username=username,
            password=password,
            users_store=users,
            session_timeout_seconds=settings.session_timeout_seconds,
            audit_logger=logger,
        )
        if sess is None:
            st.error("Invalid username or password.")
            return None
        st.session_state["auth_session"] = sess
        st.rerun()
    return None


def page_settings(settings: AssuranceSettings, logger: AuditLogger) -> None:
    st.title("Settings")
    st.markdown("<div class='section-sub'>Manage check thresholds, local folders, security rules, and view application status.</div>", unsafe_allow_html=True)

    health = get_system_health_status(settings, logger)
    hc1, hc2, hc3, hc4 = st.columns(4)
    hc1.metric("Application Status", "Ready" if health["status"] == "HEALTHY" else "Needs Attention")
    hc2.metric("Mode", health["app_env"].title())
    hc3.metric("Sign-In / Path Guard", f"{'ON' if health['auth_enabled'] else 'OFF'} / {'ON' if health['enforce_allowed_dirs'] else 'OFF'}")
    hc4.metric("Free Disk", f"{health['disk_free_gb']} GB")

    with st.expander("Technical Details: System Health & Runtime Diagnostics"):
        st.json(health)

    st.subheader("Threshold, Security & Path Configuration")
    with st.form("settings_form"):
        c1, c2 = st.columns(2)
        dup_thr = c1.number_input("Duplicate pHash Hamming Threshold", min_value=0, max_value=16, value=settings.duplicate_hamming_threshold)
        ks_alpha = c2.number_input("Drift KS Alpha", min_value=0.0001, max_value=0.20, value=settings.drift_ks_alpha, format="%.4f")
        c3, c4 = st.columns(2)
        psi_warn = c3.number_input("Drift PSI Warning Threshold", min_value=0.01, max_value=1.0, value=settings.drift_psi_warn, format="%.2f")
        psi_high = c4.number_input("Drift PSI High Threshold", min_value=0.05, max_value=2.0, value=settings.drift_psi_high, format="%.2f")
        c5, c6 = st.columns(2)
        js_warn = c5.number_input("Drift JS Distance Threshold", min_value=0.01, max_value=1.0, value=settings.drift_js_warn, format="%.2f")
        inf_age = c6.number_input("Inference Max Age (seconds)", min_value=60, value=settings.inference_max_age_seconds)

        s1, s2, s3 = st.columns(3)
        app_env = s1.selectbox("Environment Profile", ["development", "testing", "production"], index=["development", "testing", "production"].index(settings.app_env if settings.app_env in ("development", "testing", "production") else "development"))
        auth_en = s2.checkbox("Enable Operator Auth & RBAC", value=settings.auth_enabled)
        dir_en = s3.checkbox("Enforce Allowed Directories", value=settings.enforce_allowed_dirs)

        s4, s5 = st.columns(2)
        sess_timeout = s4.number_input("Session Timeout (seconds)", min_value=60, value=settings.session_timeout_seconds)
        max_upload_mb = s5.number_input("Max Upload Size (MB)", min_value=1, max_value=2048, value=settings.max_upload_size_mb)

        allowed_dirs_raw = st.text_input("Allowed Directories (comma-separated)", value=", ".join(settings.allowed_directories))
        audit_db = st.text_input("SQLite Audit DB Path", value=settings.audit_db_path)
        reports_dir = st.text_input("Reports Output Directory", value=settings.reports_dir)
        sample_ds_dir = st.text_input("Sample Datasets Directory", value=settings.sample_datasets_dir)
        ref_models_dir = st.text_input("Reference Models Directory", value=settings.reference_models_dir)

        saved = st.form_submit_button("Save Settings Locally", type="primary")

    if saved:
        updated = AssuranceSettings(
            duplicate_hamming_threshold=int(dup_thr),
            drift_ks_alpha=float(ks_alpha),
            drift_psi_warn=float(psi_warn),
            drift_psi_high=float(psi_high),
            drift_js_warn=float(js_warn),
            inference_max_age_seconds=int(inf_age),
            audit_db_path=audit_db,
            reports_dir=reports_dir,
            sample_datasets_dir=sample_ds_dir,
            reference_models_dir=ref_models_dir,
            offline_only_enforced=True,
            app_env=app_env,
            auth_enabled=bool(auth_en),
            session_timeout_seconds=int(sess_timeout),
            enforce_allowed_dirs=bool(dir_en),
            allowed_directories=[d.strip() for d in allowed_dirs_raw.split(",") if d.strip()],
            max_upload_size_mb=int(max_upload_mb),
            log_level=settings.log_level,
            log_file_path=settings.log_file_path,
        )
        save_path = save_settings(updated)
        st.success(f"Saved offline settings to `{save_path}`.")


def main() -> None:
    inject_saas_light_theme()
    settings = load_settings()
    app_log = configure_app_logger(settings.log_level, settings.log_file_path)
    logger = AuditLogger(db_path=settings.audit_db_path)

    session = _render_login_gate(settings, logger)
    if session is None:
        return

    app_log.debug("Active operator=%s role=%s env=%s", session.username, session.role, settings.app_env)
    allowed_internal = set(allowed_pages_for_role(session.role))

    nav_items: List[str] = []
    if "Overview" in allowed_internal:
        nav_items.append("Home")
    if "Dataset Integrity" in allowed_internal:
        nav_items.append("Check Your Dataset")
    if "Model Integrity" in allowed_internal:
        nav_items.append("Check Your AI Model")
    if "Inference Verification" in allowed_internal:
        nav_items.append("Track AI Predictions")
    if "Distribution Shift" in allowed_internal:
        nav_items.append("Check Data Changes")
    if "Risk Assessment" in allowed_internal:
        nav_items.append("Security Issues")
    if "Audit Logs" in allowed_internal:
        nav_items.append("Activity History")
    if "Settings" in allowed_internal:
        nav_items.append("Settings")

    pending_nav = st.session_state.pop("_pending_nav_page", None)
    if pending_nav in nav_items:
        st.session_state["nav_page"] = pending_nav
    elif "nav_page" not in st.session_state or st.session_state["nav_page"] not in nav_items:
        st.session_state["nav_page"] = nav_items[0]

    with st.sidebar:
        st.markdown("### AI Integrity Assurance")
        st.caption(f"Offline Mode | {settings.app_env.title()}")
        if settings.auth_enabled:
            st.caption(f"Signed in: `{session.username}` (`{session.role}`)")
            if st.button("Sign Out", width="stretch"):
                logger.log_event(
                    event_type="AUTH_LOGOUT",
                    module="auth",
                    actor=session.username,
                    target_artifact="streamlit_dashboard",
                    status="PASS",
                    severity=Severity.INFO,
                    summary=f"Operator '{session.username}' signed out.",
                )
                st.session_state.pop("auth_session", None)
                st.rerun()
        page = st.radio("Navigation", nav_items, key="nav_page", label_visibility="collapsed")
        st.divider()
        st.caption(f"Completed Checks (Session): {len(_get_session_reports())}")
        if st.button("Clear Session Results", width="stretch"):
            st.session_state["reports"] = []
            st.rerun()

    if page == "Home":
        page_overview(logger, settings, session)
    elif page == "Check Your Dataset":
        page_dataset_integrity(logger, settings)
    elif page == "Check Your AI Model":
        page_model_integrity(logger, settings)
    elif page == "Track AI Predictions":
        page_inference_verification(logger, settings)
    elif page == "Check Data Changes":
        page_distribution_shift(logger, settings)
    elif page == "Security Issues":
        page_risk_assessment(logger, settings)
    elif page == "Activity History":
        page_audit_logs(logger)
    elif page == "Settings":
        page_settings(settings, logger)


if __name__ == "__main__":
    main()
