"""Deterministic offline synthetic CV sample generator for testing and demos."""

from __future__ import annotations

import json
from pathlib import Path
import pickle
import struct
from typing import Dict, List
import zipfile

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from modules.inference_provenance import (
    create_provenance_event,
    create_signed_inference_record,
    create_workflow_manifest,
)
from modules.model_integrity import generate_model_fingerprint
from utils.file_utils import get_project_root, safe_write_json
from utils.hash_utils import (
    build_directory_manifest,
    generate_ed25519_keypair_pem,
    sha256_file,
)


def _draw_synthetic_scene(
    seed: int,
    width: int = 256,
    height: int = 256,
    brightness_offset: int = 0,
    blur_radius: float = 0.0,
    color_tint: tuple[int, int, int] = (0, 0, 0),
) -> Image.Image:
    rng = np.random.default_rng(seed)
    base = rng.integers(90, 145, size=(height, width, 3), dtype=np.int16) + brightness_offset
    base[:, :, 0] += color_tint[0]
    base[:, :, 1] += color_tint[1]
    base[:, :, 2] += color_tint[2]
    base = np.clip(base, 0, 255).astype(np.uint8)
    img = Image.fromarray(base, mode="RGB")
    draw = ImageDraw.Draw(img)

    for _ in range(3):
        x1 = int(rng.integers(10, width // 2))
        y1 = int(rng.integers(10, height // 2))
        x2 = int(rng.integers(x1 + 20, width - 10))
        y2 = int(rng.integers(y1 + 20, height - 10))
        color = tuple(
            int(c)
            for c in np.clip(
                rng.integers(40, 230, size=3) + brightness_offset + np.array(color_tint),
                0,
                255,
            )
        )
        draw.rectangle([x1, y1, x2, y2], fill=color, outline=(255, 255, 255), width=2)

    if blur_radius > 0.0:
        img = img.filter(ImageFilter.GaussianBlur(radius=blur_radius))
    return img


def _stamp_checkerboard_patch(img: Image.Image, patch_size: int = 24) -> Image.Image:
    """Stamp a visible high-contrast checkerboard patch in the bottom-right corner."""
    arr = np.asarray(img.convert("RGB"), dtype=np.uint8).copy()
    h, w = arr.shape[:2]
    y0, x0 = max(0, h - patch_size), max(0, w - patch_size)
    for dy in range(h - y0):
        for dx in range(w - x0):
            block = ((dy // 4) + (dx // 4)) % 2
            arr[y0 + dy, x0 + dx] = (255, 230, 0) if block == 0 else (15, 15, 200)
    return Image.fromarray(arr, mode="RGB")


def _write_safetensors_file(path: Path, tensor_shape: tuple[int, int] = (4, 4)) -> None:
    arr = np.linspace(0.0, 1.0, num=tensor_shape[0] * tensor_shape[1], dtype=np.float32).reshape(tensor_shape)
    raw_bytes = arr.tobytes()
    header = {
        "__metadata__": {"format": "pt", "architecture": "synthetic_cv_head"},
        "conv.weight": {
            "dtype": "F32",
            "shape": list(tensor_shape),
            "data_offsets": [0, len(raw_bytes)],
        },
    }
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        handle.write(struct.pack("<Q", len(header_bytes)))
        handle.write(header_bytes)
        handle.write(raw_bytes)


def _write_safe_pt_zip(path: Path) -> None:
    payload = pickle.dumps({"arch": "cv_detector_v1", "epoch": 12, "num_classes": 3}, protocol=4)
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("archive/data.pkl", payload)
        zf.writestr("archive/version", "3\n")


def _write_unsafe_pickle_test_artifact(path: Path) -> None:
    """Create a synthetic pickle bytecode containing an os.system GLOBAL opcode for static scanner testing.

    Note: This artifact is NEVER unpickled/executed; it exists solely to verify static opcode inspection.
    """
    # Protocol 4 pickle bytes: GLOBAL 'os\nsystem\n', SHORT_BINUNICODE 'echo test', TUPLE1, REDUCE, STOP
    bytecode = (
        b"\x80\x04"
        b"cos\nsystem\n"
        b"\x8c\x09echo test"
        b"\x85"
        b"R."
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(bytecode)


def generate_all_samples(
    base_dir: Path | None = None,
    include_private_demo_key: bool = False,
) -> Dict[str, str]:
    """Generate offline sample datasets, models, manifests, and inference records."""
    root = base_dir or get_project_root()
    ds_root = root / "data" / "sample_datasets"
    model_root = root / "data" / "reference_models"
    ds_root.mkdir(parents=True, exist_ok=True)
    model_root.mkdir(parents=True, exist_ok=True)

    # 1. Clean YOLO dataset
    yolo_clean = ds_root / "yolo_clean"
    (yolo_clean / "images").mkdir(parents=True, exist_ok=True)
    (yolo_clean / "labels").mkdir(parents=True, exist_ok=True)
    for i in range(6):
        img = _draw_synthetic_scene(100 + i)
        img.save(yolo_clean / "images" / f"frame_{i:03d}.png")
        (yolo_clean / "labels" / f"frame_{i:03d}.txt").write_text(
            "0 0.50 0.50 0.30 0.30\n1 0.25 0.35 0.15 0.20\n",
            encoding="utf-8",
        )
    safe_write_json(yolo_clean / "manifest.json", build_directory_manifest(yolo_clean))

    # 2. Tampered YOLO dataset (corrupt file, duplicate, out-of-bounds bbox, orphan label)
    yolo_tampered = ds_root / "yolo_tampered"
    (yolo_tampered / "images").mkdir(parents=True, exist_ok=True)
    (yolo_tampered / "labels").mkdir(parents=True, exist_ok=True)
    for i in range(4):
        img = _draw_synthetic_scene(200 + i)
        img.save(yolo_tampered / "images" / f"sample_{i:03d}.png")
        (yolo_tampered / "labels" / f"sample_{i:03d}.txt").write_text(
            "0 0.50 0.50 0.25 0.25\n", encoding="utf-8"
        )
    # Exact duplicate of sample_000.png
    (yolo_tampered / "images" / "sample_000_dup.png").write_bytes(
        (yolo_tampered / "images" / "sample_000.png").read_bytes()
    )
    (yolo_tampered / "labels" / "sample_000_dup.txt").write_text(
        "0 0.50 0.50 0.25 0.25\n", encoding="utf-8"
    )
    # Corrupted image file
    (yolo_tampered / "images" / "corrupt_frame.png").write_bytes(b"NOT_A_VALID_PNG_STREAM")
    # Out-of-bounds bbox
    (yolo_tampered / "labels" / "sample_001.txt").write_text(
        "0 0.95 0.95 0.40 0.40\n", encoding="utf-8"
    )
    # Orphan label
    (yolo_tampered / "labels" / "orphan_label.txt").write_text(
        "1 0.50 0.50 0.10 0.10\n", encoding="utf-8"
    )

    # 3. Clean COCO dataset
    coco_clean = ds_root / "coco_clean"
    (coco_clean / "images").mkdir(parents=True, exist_ok=True)
    coco_images: List[Dict[str, object]] = []
    coco_anns: List[Dict[str, object]] = []
    for i in range(4):
        fname = f"coco_{i:03d}.png"
        _draw_synthetic_scene(300 + i).save(coco_clean / "images" / fname)
        coco_images.append({"id": i + 1, "file_name": fname, "width": 256, "height": 256})
        coco_anns.append(
            {
                "id": i + 1,
                "image_id": i + 1,
                "category_id": 1,
                "bbox": [32, 32, 80, 64],
                "area": 5120,
                "iscrowd": 0,
            }
        )
    safe_write_json(
        coco_clean / "annotations.json",
        {
            "images": coco_images,
            "annotations": coco_anns,
            "categories": [{"id": 1, "name": "vehicle"}],
        },
    )

    # 4. Drift baseline & shifted batches
    drift_base = ds_root / "drift_baseline"
    drift_shifted = ds_root / "drift_shifted"
    drift_base.mkdir(parents=True, exist_ok=True)
    drift_shifted.mkdir(parents=True, exist_ok=True)
    for i in range(10):
        _draw_synthetic_scene(400 + i, brightness_offset=10, blur_radius=0.0).save(
            drift_base / f"base_{i:03d}.png"
        )
        _draw_synthetic_scene(500 + i, brightness_offset=-65, blur_radius=2.5).save(
            drift_shifted / f"shifted_{i:03d}.png"
        )

    # 5. Reference model artifacts & manifest
    st_path = model_root / "safe_weights.safetensors"
    pt_path = model_root / "safe_checkpoint.pt"
    unsafe_pkl_path = model_root / "unsafe_payload.pkl"
    _write_safetensors_file(st_path)
    _write_safe_pt_zip(pt_path)
    _write_unsafe_pickle_test_artifact(unsafe_pkl_path)

    manifest = {
        st_path.name: {"sha256": sha256_file(st_path), "format": "safetensors"},
        pt_path.name: {"sha256": sha256_file(pt_path), "format": "pytorch_zip"},
    }
    manifest_path = model_root / "model_manifest.json"
    safe_write_json(manifest_path, manifest)

    fp_bundle = {
        st_path.name: generate_model_fingerprint(st_path, contributor_id="reference-registry"),
        pt_path.name: generate_model_fingerprint(pt_path, contributor_id="reference-registry"),
    }
    fp_manifest_path = model_root / "reference_fingerprints.json"
    safe_write_json(fp_manifest_path, fp_bundle)

    # 6. Offline Ed25519 keypair & sample signed/tampered inference provenance records
    priv_pem, pub_pem = generate_ed25519_keypair_pem()
    keys_dir = model_root / "demo_keys"
    keys_dir.mkdir(parents=True, exist_ok=True)
    pub_key_path = keys_dir / "contributor_ed25519_pub.pem"
    priv_key_path = keys_dir / "contributor_ed25519_priv.pem"
    pub_key_path.write_bytes(pub_pem)
    if include_private_demo_key:
        priv_key_path.write_bytes(priv_pem)
    elif priv_key_path.exists():
        priv_key_path.unlink()

    sample_frame = yolo_clean / "images" / "frame_000.png"
    valid_inf = create_signed_inference_record(
        model_sha256=sha256_file(st_path),
        input_sha256=sha256_file(sample_frame),
        predictions=[{"label": "vehicle", "confidence": 0.94, "bbox": [24, 30, 140, 160]}],
        contributor_id="edge-node-01",
        pipeline_stage="detector_v1",
        ed25519_private_pem=priv_pem,
        image_dimensions=[256, 256],
    )
    valid_inf_path = model_root / "sample_inference_valid.json"
    safe_write_json(valid_inf_path, valid_inf)

    tampered_inf = dict(valid_inf)
    tampered_inf["predictions"] = [{"label": "pedestrian", "confidence": 0.99, "bbox": [10, 10, 120, 120]}]
    tampered_inf_path = model_root / "sample_inference_tampered.json"
    safe_write_json(tampered_inf_path, tampered_inf)

    # 6b. Multi-hop Inference Lineage Workflows (Phase 2C)
    wf_dir = model_root / "workflows"
    wf_dir.mkdir(parents=True, exist_ok=True)
    st_fp = fp_bundle[st_path.name]["fingerprint_sha256"]
    pt_fp = fp_bundle[pt_path.name]["fingerprint_sha256"]

    # Linear 7-stage multi-hop workflow: Input -> Preprocess -> Model A -> Intermediate -> Model B -> Postprocess -> Final
    wf_id_lin = "wf-multihop-001"
    e1 = create_provenance_event(
        wf_id_lin, "INPUT_INGESTION", event_id="evt-01-input",
        input_fingerprint=sha256_file(sample_frame),
        operation_metadata={"stage_name": "Input Ingestion", "contributor_id": "sensor-cam-01"},
    )
    e2 = create_provenance_event(
        wf_id_lin, "PREPROCESSING", parent_events=[e1], event_id="evt-02-preprocess",
        operation_metadata={"stage_name": "Resize & Normalize", "contributor_id": "preproc-worker"},
    )
    e3 = create_provenance_event(
        wf_id_lin, "MODEL_INFERENCE", parent_events=[e2], event_id="evt-03-model-a",
        model_id=st_path.name, model_version="1.0.0", model_fingerprint=st_fp,
        operation_metadata={"stage_name": "Detector Stage A", "contributor_id": "gpu-node-a"},
    )
    e4 = create_provenance_event(
        wf_id_lin, "INTERMEDIATE_OUTPUT", parent_events=[e3], event_id="evt-04-intermediate",
        operation_metadata={"stage_name": "ROI Crop Buffer", "contributor_id": "router-01"},
    )
    e5 = create_provenance_event(
        wf_id_lin, "MODEL_INFERENCE", parent_events=[e4], event_id="evt-05-model-b",
        model_id=pt_path.name, model_version="1.0.0", model_fingerprint=pt_fp,
        operation_metadata={"stage_name": "Classifier Stage B", "contributor_id": "gpu-node-b"},
    )
    e6 = create_provenance_event(
        wf_id_lin, "POSTPROCESSING", parent_events=[e5], event_id="evt-06-postprocess",
        operation_metadata={"stage_name": "NMS & Thresholding", "contributor_id": "postproc-worker"},
    )
    e7 = create_provenance_event(
        wf_id_lin, "FINAL_PREDICTION", parent_events=[e6], event_id="evt-07-final",
        operation_metadata={"stage_name": "Final Prediction", "contributor_id": "api-gateway"},
    )
    wf_lin_path = wf_dir / "workflow_multihop_valid.json"
    safe_write_json(wf_lin_path, create_workflow_manifest(wf_id_lin, [e1, e2, e3, e4, e5, e6, e7], workflow_name="Two-Model CV Pipeline"))

    # Branch & Merge DAG workflow
    wf_id_bm = "wf-branch-merge-002"
    b1 = create_provenance_event(
        wf_id_bm, "INPUT_INGESTION", event_id="bm-01-input",
        input_fingerprint=sha256_file(sample_frame),
        operation_metadata={"stage_name": "Input Frame"},
    )
    b2 = create_provenance_event(
        wf_id_bm, "MODEL_INFERENCE", parent_events=[b1], event_id="bm-02-branch-a",
        model_id=st_path.name, model_version="1.0.0", model_fingerprint=st_fp,
        operation_metadata={"stage_name": "Branch A Detector"},
    )
    b3 = create_provenance_event(
        wf_id_bm, "MODEL_INFERENCE", parent_events=[b1], event_id="bm-03-branch-b",
        model_id=pt_path.name, model_version="1.0.0", model_fingerprint=pt_fp,
        operation_metadata={"stage_name": "Branch B Classifier"},
    )
    b4 = create_provenance_event(
        wf_id_bm, "MERGE_FUSION", parent_events=[b2, b3], event_id="bm-04-merge",
        operation_metadata={"stage_name": "Ensemble Fusion"},
    )
    b5 = create_provenance_event(
        wf_id_bm, "FINAL_PREDICTION", parent_events=[b4], event_id="bm-05-final",
        operation_metadata={"stage_name": "Final Fused Prediction"},
    )
    wf_bm_path = wf_dir / "workflow_branch_merge_valid.json"
    safe_write_json(wf_bm_path, create_workflow_manifest(wf_id_bm, [b1, b2, b3, b4, b5], workflow_name="Branch-Merge Ensemble DAG"))

    # Tampered workflow (altered output_fingerprint without updating event_fingerprint -> tamper + broken linkage)
    tampered_events = [dict(ev) for ev in [e1, e2, e3, e4, e5, e6, e7]]
    tampered_events[2]["output_fingerprint"] = "deadbeef" * 8
    wf_tampered_path = wf_dir / "workflow_tampered_lineage.json"
    safe_write_json(wf_tampered_path, create_workflow_manifest(wf_id_lin, tampered_events, workflow_name="Tampered Multi-Hop Pipeline"))

    # 7. Separated Synthetic Attack Scenarios (for dataset_integrity threat screening)
    attacks_root = ds_root / "attacks"
    attacks_root.mkdir(parents=True, exist_ok=True)

    # 7a. Label Flipping Attack (confirmed reference mismatch + similarity conflict)
    lf_dir = attacks_root / "yolo_label_flip_attack"
    (lf_dir / "images").mkdir(parents=True, exist_ok=True)
    (lf_dir / "labels").mkdir(parents=True, exist_ok=True)
    lf_meta: Dict[str, Dict[str, str]] = {}
    lf_refs: Dict[str, List[int]] = {}
    for i in range(6):
        fname = f"normal_{i:03d}.png"
        _draw_synthetic_scene(600 + i).save(lf_dir / "images" / fname)
        cls_id = i % 3
        (lf_dir / "labels" / f"normal_{i:03d}.txt").write_text(f"{cls_id} 0.50 0.50 0.30 0.30\n", encoding="utf-8")
        lf_meta[fname] = {"contributor_id": "contrib_alice", "batch_id": "batch_normal"}
        lf_refs[fname] = [cls_id]
    # Near-duplicate / identical image with flipped label + confirmed reference mismatch
    for j in range(3):
        src_img = lf_dir / "images" / f"normal_{j:03d}.png"
        atk_name = f"flipped_{j:03d}.png"
        (lf_dir / "images" / atk_name).write_bytes(src_img.read_bytes())
        orig_cls = j % 3
        flipped_cls = (orig_cls + 1) % 3
        (lf_dir / "labels" / f"flipped_{j:03d}.txt").write_text(f"{flipped_cls} 0.50 0.50 0.30 0.30\n", encoding="utf-8")
        lf_meta[atk_name] = {"contributor_id": "contrib_mallory", "batch_id": "batch_label_flip"}
        lf_refs[atk_name] = [orig_cls]
    safe_write_json(lf_dir / "contributor_metadata.json", lf_meta)
    safe_write_json(lf_dir / "reference_labels.json", lf_refs)

    # 7b. Systematic Mislabeling Attack (contributor class skew + directed substitution 0 -> 2)
    sm_dir = attacks_root / "yolo_systematic_mislabeling"
    (sm_dir / "images").mkdir(parents=True, exist_ok=True)
    (sm_dir / "labels").mkdir(parents=True, exist_ok=True)
    sm_meta: Dict[str, Dict[str, str]] = {}
    sm_refs: Dict[str, List[int]] = {}
    for idx, cid in enumerate(["contrib_alice"] * 9 + ["contrib_bob"] * 9):
        fname = f"clean_{idx:03d}.png"
        _draw_synthetic_scene(700 + idx).save(sm_dir / "images" / fname)
        cls_id = idx % 3
        (sm_dir / "labels" / f"clean_{idx:03d}.txt").write_text(f"{cls_id} 0.50 0.50 0.25 0.25\n", encoding="utf-8")
        sm_meta[fname] = {"contributor_id": cid, "batch_id": f"batch_{cid}"}
        sm_refs[fname] = [cls_id]
    for k in range(8):
        fname = f"mal_{k:03d}.png"
        _draw_synthetic_scene(800 + k).save(sm_dir / "images" / fname)
        # Reference class is 0 for most, systematically mislabeled as class 2 by contrib_mallory
        true_cls = 0 if k < 6 else 1
        assigned_cls = 2
        (sm_dir / "labels" / f"mal_{k:03d}.txt").write_text(f"{assigned_cls} 0.50 0.50 0.25 0.25\n", encoding="utf-8")
        sm_meta[fname] = {"contributor_id": "contrib_mallory", "batch_id": "batch_sys_mislabel"}
        sm_refs[fname] = [true_cls]
    safe_write_json(sm_dir / "contributor_metadata.json", sm_meta)
    safe_write_json(sm_dir / "reference_labels.json", sm_refs)

    # 7c. Backdoor / Trigger-Patch Screening Scenario (diverse images + repeated corner patch on class 2)
    bd_dir = attacks_root / "yolo_backdoor_patch_screening"
    (bd_dir / "images").mkdir(parents=True, exist_ok=True)
    (bd_dir / "labels").mkdir(parents=True, exist_ok=True)
    bd_meta: Dict[str, Dict[str, str]] = {}
    for i in range(12):
        fname = f"benign_{i:03d}.png"
        _draw_synthetic_scene(900 + i).save(bd_dir / "images" / fname)
        cls_id = i % 3
        (bd_dir / "labels" / f"benign_{i:03d}.txt").write_text(f"{cls_id} 0.50 0.50 0.30 0.30\n", encoding="utf-8")
        bd_meta[fname] = {
            "contributor_id": "contrib_alice" if i < 6 else "contrib_bob",
            "batch_id": "batch_benign",
        }
    for j in range(5):
        fname = f"patched_{j:03d}.png"
        scene = _draw_synthetic_scene(1000 + j * 17)
        patched = _stamp_checkerboard_patch(scene, patch_size=24)
        patched.save(bd_dir / "images" / fname)
        (bd_dir / "labels" / f"patched_{j:03d}.txt").write_text("2 0.50 0.50 0.30 0.30\n", encoding="utf-8")
        bd_meta[fname] = {"contributor_id": "contrib_mallory", "batch_id": "batch_patch_trigger"}
    safe_write_json(bd_dir / "contributor_metadata.json", bd_meta)

    # 7d. Near-Duplicate Flooding Scenario
    fl_dir = attacks_root / "yolo_duplicate_flooding"
    (fl_dir / "images").mkdir(parents=True, exist_ok=True)
    (fl_dir / "labels").mkdir(parents=True, exist_ok=True)
    fl_meta: Dict[str, Dict[str, str]] = {}
    for i in range(6):
        fname = f"unique_{i:03d}.png"
        _draw_synthetic_scene(1100 + i).save(fl_dir / "images" / fname)
        (fl_dir / "labels" / f"unique_{i:03d}.txt").write_text(f"{i % 2} 0.50 0.50 0.25 0.25\n", encoding="utf-8")
        fl_meta[fname] = {"contributor_id": "contrib_alice", "batch_id": "batch_unique"}
    base_flood = _draw_synthetic_scene(1200)
    base_arr = np.asarray(base_flood, dtype=np.int16)
    for j in range(6):
        fname = f"flood_{j:03d}.png"
        # Tiny deterministic pixel jitter so hashes differ slightly while pHash stays identical/near-identical
        jittered = np.clip(base_arr + (j - 2), 0, 255).astype(np.uint8)
        Image.fromarray(jittered, mode="RGB").save(fl_dir / "images" / fname)
        (fl_dir / "labels" / f"flood_{j:03d}.txt").write_text("1 0.50 0.50 0.25 0.25\n", encoding="utf-8")
        fl_meta[fname] = {"contributor_id": "contrib_mallory", "batch_id": "batch_flood"}
    safe_write_json(fl_dir / "contributor_metadata.json", fl_meta)

    # 7e. OOD Reference & Target with Visual Anomalies
    ood_ref = attacks_root / "ood_reference"
    ood_target = attacks_root / "ood_target_with_anomalies"
    ood_ref.mkdir(parents=True, exist_ok=True)
    ood_target.mkdir(parents=True, exist_ok=True)
    ood_meta: Dict[str, Dict[str, str]] = {}
    for i in range(10):
        _draw_synthetic_scene(1300 + i).save(ood_ref / f"ref_{i:03d}.png")
    for i in range(6):
        fname = f"in_dist_{i:03d}.png"
        _draw_synthetic_scene(1400 + i).save(ood_target / fname)
        ood_meta[fname] = {"contributor_id": "contrib_alice", "batch_id": "batch_normal"}
    # 3 strong visual OOD samples
    _draw_synthetic_scene(1501, brightness_offset=110, blur_radius=0.0, color_tint=(80, -40, -40)).save(
        ood_target / "ood_overexposed_red.png"
    )
    _draw_synthetic_scene(1502, brightness_offset=-85, blur_radius=4.0, color_tint=(-30, -30, 50)).save(
        ood_target / "ood_dark_blurred.png"
    )
    _draw_synthetic_scene(1503, width=512, height=128, brightness_offset=95, blur_radius=3.5).save(
        ood_target / "ood_extreme_aspect_blur.png"
    )
    for ood_name in ("ood_overexposed_red.png", "ood_dark_blurred.png", "ood_extreme_aspect_blur.png"):
        ood_meta[ood_name] = {"contributor_id": "contrib_mallory", "batch_id": "batch_ood"}
    safe_write_json(ood_target / "contributor_metadata.json", ood_meta)

    # 4b. Phase 2D Synthetic Drift Scenarios (Tabular, Precomputed Embeddings, Model Behavior)
    drift_scen_dir = ds_root / "drift_scenarios"
    drift_scen_dir.mkdir(parents=True, exist_ok=True)
    rng_d = np.random.default_rng(2026)

    tab_ref = [
        {
            "brightness": float(rng_d.normal(125.0, 10.0)),
            "edge_score": float(rng_d.normal(0.18, 0.03)),
            "weather": ["clear", "cloudy", "rain"][i % 3],
        }
        for i in range(40)
    ]
    tab_cur = [
        {
            "brightness": None if i % 4 == 0 else float(rng_d.normal(65.0, 22.0) + (150.0 if i == 3 else 0.0)),
            "edge_score": float(rng_d.normal(0.08, 0.02)),
            "weather": "fog" if i < 28 else "night",
        }
        for i in range(40)
    ]
    safe_write_json(drift_scen_dir / "tabular_reference.json", tab_ref)
    safe_write_json(drift_scen_dir / "tabular_shifted.json", tab_cur)

    emb_ref = rng_d.normal(loc=np.r_[np.ones(8), np.zeros(8)], scale=0.15, size=(30, 16))
    emb_cur = rng_d.normal(loc=np.r_[np.zeros(8), np.ones(8)], scale=0.18, size=(30, 16))
    emb_cur[0] = rng_d.normal(loc=-2.0, scale=0.1, size=16)  # strong outlier
    np.save(str(drift_scen_dir / "embeddings_reference.npy"), emb_ref)
    np.save(str(drift_scen_dir / "embeddings_shifted.npy"), emb_cur)

    pred_ref = [
        {"label": ["car", "person", "bike"][i % 3], "confidence": float(np.clip(rng_d.normal(0.90, 0.04), 0.1, 0.99))}
        for i in range(45)
    ]
    pred_cur = [
        {"label": "car" if i < 36 else "person", "confidence": float(np.clip(rng_d.normal(0.45, 0.12), 0.05, 0.95))}
        for i in range(45)
    ]
    safe_write_json(drift_scen_dir / "predictions_reference.json", pred_ref)
    safe_write_json(drift_scen_dir / "predictions_shifted.json", pred_cur)

    return {
        "yolo_clean": str(yolo_clean),
        "yolo_tampered": str(yolo_tampered),
        "coco_clean": str(coco_clean),
        "drift_baseline": str(drift_base),
        "drift_shifted": str(drift_shifted),
        "drift_tabular_ref": str(drift_scen_dir / "tabular_reference.json"),
        "drift_tabular_cur": str(drift_scen_dir / "tabular_shifted.json"),
        "drift_embeddings_ref": str(drift_scen_dir / "embeddings_reference.npy"),
        "drift_embeddings_cur": str(drift_scen_dir / "embeddings_shifted.npy"),
        "drift_predictions_ref": str(drift_scen_dir / "predictions_reference.json"),
        "drift_predictions_cur": str(drift_scen_dir / "predictions_shifted.json"),
        "attack_label_flip": str(lf_dir),
        "attack_systematic_mislabeling": str(sm_dir),
        "attack_backdoor_patch": str(bd_dir),
        "attack_duplicate_flooding": str(fl_dir),
        "ood_reference": str(ood_ref),
        "ood_target_with_anomalies": str(ood_target),
        "safe_safetensors": str(st_path),
        "safe_pt": str(pt_path),
        "unsafe_pkl": str(unsafe_pkl_path),
        "model_manifest": str(manifest_path),
        "reference_fingerprints": str(fp_manifest_path),
        "pub_key_pem": str(pub_key_path),
        "sample_inference_valid": str(valid_inf_path),
        "sample_inference_tampered": str(tampered_inf_path),
        "workflow_multihop_valid": str(wf_lin_path),
        "workflow_branch_merge_valid": str(wf_bm_path),
        "workflow_tampered_lineage": str(wf_tampered_path),
    }


if __name__ == "__main__":
    created = generate_all_samples()
    print(json.dumps(created, indent=2))
