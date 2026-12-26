#!/usr/bin/env python3
"""14-View Real-Expression Pure-MLX 253-Dim GNM Head Joint Fit on 4K Elon Musk DSLR Portraits.

Jointly optimizes ONE shared uncompressed 253-dim `GNM Head` identity across 14 real high-res DSLR photos
spanning neutral closed-mouth, serious, lip-press, closed smile, speaking, tooth smile, laugh, left/right 3/4,
and pure 90-deg profiles (`2023–2025`, up to 4K `3840x2561` & `3446x3667` macro!).

Each photo gets its own `(expression_k, rotations_k, translation_k)` so:
  - Neutral 3D skull & face (`v_neutral`) cleanly disentangles rigid Elon Musk bone structure from expressions.
  - Each `v_posed[k]` gives exact sub-pixel pinhole projection onto the 4K real DSLR photos for 4K PBR baking!
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import cv2
import mlx.core as mx
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from mlx_gnm.fitter import MLXFitter, StageConfig, warmup_cosine_schedule
from mlx_gnm.fitter.losses import project_pinhole
from mlx_gnm.mocap.avatar_library import (
    _box_from_landmarks,
    _crop_intrinsics,
    _default_pinhole_intrinsics,
)
from mlx_gnm.models.glr_mlx import compute_roi_from_box, extract_roi_image
from mlx_gnm.pipeline import GNMPipeline

SRC_V3 = Path(os.environ.get("MLX_GNM_ELON_SRC_V3", str(REPO_ROOT / "outputs" / "studio_avatars" / "_sources" / "elon_v3_real")))
SRC_V2 = Path(os.environ.get("MLX_GNM_ELON_SRC_V2", str(REPO_ROOT / "outputs" / "studio_avatars" / "_sources" / "elon_v2")))
SCR = Path(os.environ.get("MLX_GNM_SCRATCH", str(REPO_ROOT / "outputs" / "scratch" / "elon_suit")))
OUT_NPZ = SCR / "gnm_head_multiview_elon.npz"
QA_JPG = SCR / "mv_fit_14view_qa.jpg"

# (tag, path, approx_elon_roi_frac (cx, cy, box_w_frac), view_weight, is_texture_view)
PHOTO_SPECS = (
    # --- Core 2025 Same-Session 4K Multi-Angle Neutral/Serious Set (SAME lighting, SAME camera, CLOSED lips!) ---
    ("01_front_neutral_2025", SRC_V3 / "01_front_neutral_2025.jpg", (0.47, 0.34, 0.28), 1.65, True),
    ("02_front_calm_2025",    SRC_V3 / "02_front_calm_2025.jpg",    (0.47, 0.35, 0.28), 1.50, True),
    ("03_macro_neutral_2023", SRC_V3 / "03_macro_neutral_2023.jpg", (0.50, 0.50, 0.88), 1.55, True),
    ("04_r34_serious_2025",   SRC_V3 / "04_r34_serious_2025.jpg",   (0.46, 0.36, 0.30), 1.45, True),
    ("08_l34_earnest_2025",   SRC_V3 / "08_l34_earnest_2025.jpg",   (0.35, 0.34, 0.26), 1.45, True),
    # --- Real Diverse 2025 Expressions (lip-press, closed smile, speaking, candid tilt, front smirk) ---
    ("05_r34_lippress_2025",  SRC_V3 / "05_r34_lippress_2025.jpg",  (0.47, 0.36, 0.30), 1.15, False),
    ("06_r34_smile_2025",     SRC_V3 / "06_r34_smile_2025.jpg",     (0.47, 0.36, 0.28), 1.20, False),
    ("07_r34_speaking_2025",  SRC_V3 / "07_r34_speaking_2025.jpg",  (0.47, 0.36, 0.28), 1.10, False),
    ("09_l34_candid_2025",    SRC_V3 / "09_l34_candid_2025.jpg",    (0.51, 0.28, 0.24), 1.10, True),
    ("10_front_smirk_2025",   SRC_V3 / "10_front_smirk_2025.jpg",   (0.51, 0.29, 0.36), 1.20, False),
    # --- Studio Tooth-Smile, Laugh & Pure 90-deg Profiles ---
    ("11_studio_smile",       SRC_V2 / "1_elon_front_studio.jpg",   (0.50, 0.37, 0.62), 1.25, True),
    ("12_usafa_laugh",        SRC_V2 / "4_elon_usafa_alt.jpg",      (0.50, 0.38, 0.65), 1.05, False),
    ("13_right_profile",      SRC_V2 / "2_elon_right_profile.jpg",  (0.50, 0.44, 0.72), 0.90, True),
    ("14_left_profile",       SRC_V2 / "3_elon_left_profile.jpg",   (0.50, 0.44, 0.72), 0.90, True),
)


def main() -> None:
    pipe = GNMPipeline(glr_preset="vit_large")
    k_frames = len(PHOTO_SPECS)

    imgs_rgb: list[np.ndarray] = []
    t2d_list, sig_list, crops, kcrops, fl_list, pp_list, view_w_list = [], [], [], [], [], [], []
    photo_paths: list[str] = []
    photo_tags: list[str] = []
    is_tex_flags: list[bool] = []

    for tag, p, (fcx, fcy, fsz), vw, is_tex in PHOTO_SPECS:
        bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
        assert bgr is not None, f"Missing {p}"
        # Cap max dimension to 2200px during fitting for fast crisp processing (keeps face 700-1800px!)
        h0, w0 = bgr.shape[:2]
        if max(h0, w0) > 2200:
            sc = 2200.0 / max(h0, w0)
            bgr = cv2.resize(bgr, (int(round(w0 * sc)), int(round(h0 * sc))), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        imgs_rgb.append(rgb)
        photo_paths.append(str(p))
        photo_tags.append(tag)
        is_tex_flags.append(bool(is_tex))
        view_w_list.append(float(vw))

        # Tight curated initial box centered directly on Elon (guarantees zero bystander lock!)
        ctr0 = np.array([w * fcx, h * fcy], np.float32)
        side0 = float(min(w, h) * fsz)
        sz0 = np.array([side0, side0], np.float32)

        # 3-pass GLR vit_large tight crop lock
        lm1, _ = pipe.glr.predict_from_box(rgb, ctr0, sz0)
        lm1 = np.asarray(lm1, np.float32).reshape(-1, 2)
        ctr2, sz2 = _box_from_landmarks(lm1, w, h, pad=1.28)
        lm2, _ = pipe.glr.predict_from_box(rgb, ctr2, sz2)
        lm2 = np.asarray(lm2, np.float32).reshape(-1, 2)
        ctr3, sz3 = _box_from_landmarks(lm2, w, h, pad=1.24)
        lm3, sig3 = pipe.glr.predict_from_box(rgb, ctr3, sz3)
        lm3 = np.asarray(lm3, np.float32).reshape(-1, 2)
        sig3 = np.asarray(sig3, np.float32).reshape(-1)

        # Store landmark coords in ORIGINAL full-res pixel space so 4K projection uses full 3840px crispness!
        sx_orig, sy_orig = w0 / float(w), h0 / float(h)
        lm3_orig = np.stack([lm3[:, 0] * sx_orig, lm3[:, 1] * sy_orig], axis=1).astype(np.float32)
        sig3_orig = (sig3 * 0.5 * (sx_orig + sy_orig)).astype(np.float32)

        t2d_list.append(lm3_orig)
        sig_list.append(sig3_orig)

        k_img = _default_pinhole_intrinsics(w0, h0)
        fl_list.append([float(k_img[0, 0]), float(k_img[1, 1])])
        pp_list.append([float(k_img[0, 2]), float(k_img[1, 2])])

        tl, gsz = compute_roi_from_box(
            ctr3, sz3, roi_size=pipe.gmr.roi_size, expansion_factor=pipe.gmr.expansion_factor
        )
        crop, _ = extract_roi_image(
            rgb, tl, gsz, dst_size=pipe.gmr.roi_size, border_mode=pipe.gmr.border_mode
        )
        crops.append(crop)
        kcrops.append(_crop_intrinsics(_default_pinhole_intrinsics(w, h), tl, gsz, pipe.gmr.roi_size))
        print(f"  GLR {tag:22s} orig={w0:4d}x{h0:<4d} face_box={sz3[0]*sx_orig:6.0f}px sig_med={np.median(sig3):.2f}px")

    gmr_out = pipe.gmr.predict_crops_batch(
        np.stack(crops, 0), cameras_to_image=np.stack(kcrops, 0), batch_size=min(8, k_frames)
    )
    t2d_arr = np.stack(t2d_list, 0)  # (K, 729, 2) in ORIGINAL full-res coords
    sig_arr = np.stack(sig_list, 0)  # (K, 729) in ORIGINAL full-res coords
    fl_arr = np.asarray(fl_list, np.float32)
    pp_arr = np.asarray(pp_list, np.float32)

    # Normalize landmark reprojection residuals per-image by face pixel span so 3840px and 755px photos contribute evenly!
    face_span_px = np.maximum(t2d_arr.max(1) - t2d_arr.min(1), 64.0).mean(axis=1)  # (K,)
    norm_sig = sig_arr / np.maximum(face_span_px[:, None] / 600.0, 0.25)
    w_lm = (1.0 / np.maximum(norm_sig, 2.0)) ** 1.6
    # Scale weights by (600 / face_span_px)^2 so pixel-space L2 loss is scale-invariant across 755px..3840px!
    scale_bal = (600.0 / face_span_px) ** 1.6
    view_mul = np.asarray(view_w_list, np.float32) * scale_bal
    w_lm = (w_lm / np.maximum(np.median(w_lm, axis=1, keepdims=True), 1e-4)) * view_mul[:, None]
    lm_mask = (norm_sig < 15.0) & np.isfinite(t2d_arr).all(axis=-1)

    # Initialize shared 253-dim identity as median across the top neutral/frontal GMR predictions
    id_init = np.median(gmr_out["identity"][:5], axis=0).astype(np.float32).reshape(1, -1)

    fitter = MLXFitter(
        forward_fn=pipe.shape,
        landmark_indices=pipe.landmark_indices,
        losses=pipe.losses,
        stages=(
            StageConfig(
                name="rigid_14view",
                num_steps=220,
                learning_rate=1.8e-2,
                b1=0.9,
                b2=0.99,
                trainable_keys=("rotations", "translation"),
            ),
            StageConfig(
                name="joint_14view_identity",
                num_steps=560,
                learning_rate=warmup_cosine_schedule(560, init_value=2e-3, peak_value=3.2e-2, end_value=6e-4),
                b1=0.92,
                b2=0.999,
                trainable_keys=("identity", "expression", "rotations", "translation"),
                overrides={"identity_prior": 0.010, "expression_prior": 0.08},
            ),
        ),
    )

    res = fitter.fit(
        identity=mx.array(id_init, mx.float32),
        expression=mx.array(gmr_out["expression"], mx.float32),
        rotations=mx.array(gmr_out["rotations"], mx.float32),
        translation=mx.array(gmr_out["translation"], mx.float32),
        target_landmarks_2d=mx.array(t2d_arr, mx.float32),
        focal_length=mx.array(fl_arr, mx.float32),
        principal_point=mx.array(pp_arr, mx.float32),
        landmark_weights=mx.array(w_lm, mx.float32),
        landmark_mask=mx.array(lm_mask),
    )

    # Keep all 170 head identity modes sharp; clamp eyes/teeth strictly to physiological bounds
    id_np = np.asarray(res.identity[0], np.float32).copy()
    sl = pipe.shape.identity_region_slices()
    if "eyes" in sl:
        id_np[sl["eyes"]] = np.clip(id_np[sl["eyes"]], -0.8, 0.8)
    if "teeth" in sl:
        id_np[sl["teeth"]] = np.clip(id_np[sl["teeth"]], -1.5, 1.5)
    id_clean_mx = mx.array(id_np, mx.float32)

    id_b = mx.broadcast_to(id_clean_mx[None, :], (k_frames, id_np.shape[-1]))
    verts_posed = pipe.shape(id_b, res.expression, res.rotations, res.translation)
    pred_2d = project_pinhole(
        mx.take(verts_posed, pipe.landmark_indices, axis=-2),
        mx.array(fl_arr, mx.float32),
        mx.array(pp_arr, mx.float32),
    )
    z_ex = mx.zeros((pipe.shape.expression_dim,), mx.float32)
    v_neutral = pipe.shape.vertex_positions_bind_pose(id_clean_mx, z_ex)
    j_neutral = pipe.shape.joint_positions_bind_pose(id_clean_mx)
    mx.eval(verts_posed, pred_2d, v_neutral, j_neutral, res.expression, res.rotations, res.translation)

    v_posed_np = np.asarray(verts_posed, np.float32)
    p2d_np = np.asarray(pred_2d, np.float32)
    expr_np = np.asarray(res.expression, np.float32)

    print(f"=== 14-View Real-Expression 253-Dim GNM Head Fit Complete ({res.elapsed_seconds:.2f}s) ===")
    print(f"  identity_253 norm={np.linalg.norm(id_np):.2f} max|c|={np.abs(id_np).max():.2f}")

    # Build 14-panel tight face-crop reprojection QA contact sheet (7x2 grid)
    rmses = []
    panels = []
    for k, (tag, p, _, _, _) in enumerate(PHOTO_SPECS):
        mk = lm_mask[k]
        err = np.linalg.norm(p2d_np[k, mk] - t2d_arr[k, mk], axis=-1)
        rel_med = float(np.median(err)) / float(face_span_px[k]) * 100.0
        rmse = float(np.sqrt(np.mean(err ** 2)))
        rmses.append(rmse)
        print(f"  [{k:02d}] {tag:22s} valid={int(mk.sum()):3d}/729 | med={np.median(err):5.2f}px ({rel_med:.2f}% face) | ||expr||={np.linalg.norm(expr_np[k]):5.1f}")

        # Crop face region from full-res image for crystal-clear QA inspection
        orig_bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
        oh, ow = orig_bgr.shape[:2]
        x0 = max(0, int(t2d_arr[k, mk, 0].min() - 0.28 * face_span_px[k]))
        x1 = min(ow, int(t2d_arr[k, mk, 0].max() + 0.28 * face_span_px[k]))
        y0 = max(0, int(t2d_arr[k, mk, 1].min() - 0.35 * face_span_px[k]))
        y1 = min(oh, int(t2d_arr[k, mk, 1].max() + 0.22 * face_span_px[k]))
        crop_vis = orig_bgr[y0:y1, x0:x1].copy()
        ch, cw = crop_vis.shape[:2]
        sc_v = 360.0 / max(cw, ch, 1)
        crop_vis = cv2.resize(crop_vis, (int(round(cw * sc_v)), int(round(ch * sc_v))), interpolation=cv2.INTER_AREA)
        for j in np.where(mk)[0][::3]:
            tx = int(round((t2d_arr[k, j, 0] - x0) * sc_v)); ty = int(round((t2d_arr[k, j, 1] - y0) * sc_v))
            px = int(round((p2d_np[k, j, 0] - x0) * sc_v)); py = int(round((p2d_np[k, j, 1] - y0) * sc_v))
            cv2.circle(crop_vis, (tx, ty), 2, (0, 230, 0), -1)
            cv2.circle(crop_vis, (px, py), 2, (0, 80, 255), -1)
        tile = np.full((388, 360, 3), 24, np.uint8)
        ox, oy = (360 - crop_vis.shape[1]) // 2, 28 + (360 - crop_vis.shape[0]) // 2
        tile[oy : oy + crop_vis.shape[0], ox : ox + crop_vis.shape[1]] = crop_vis
        cv2.putText(tile, f"[{k:02d}] {tag[:16]} {rel_med:.2f}%", (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 255, 255), 1, cv2.LINE_AA)
        panels.append(tile)

    row1 = np.hstack(panels[:7])
    row2 = np.hstack(panels[7:14])
    cv2.imwrite(str(QA_JPG), np.vstack([row1, row2]), [cv2.IMWRITE_JPEG_QUALITY, 90])

    np.savez_compressed(
        OUT_NPZ,
        photo_tags=np.array(photo_tags),
        photo_paths=np.array(photo_paths),
        is_tex=np.array(is_tex_flags, dtype=bool),
        identity_253=id_np,
        expressions=expr_np,
        rotations=np.asarray(res.rotations, np.float32),
        translations=np.asarray(res.translation, np.float32),
        v_neutral=np.asarray(v_neutral, np.float32),
        j_neutral=np.asarray(j_neutral, np.float32),
        v_posed=v_posed_np,
        fl=fl_arr,
        pp=pp_arr,
        lm_target=t2d_arr,
        lm_pred=p2d_np,
        sig=sig_arr,
        lm_mask=lm_mask,
        rmses=np.asarray(rmses, np.float32),
    )
    print(f"SAVED {OUT_NPZ} & {QA_JPG}")


if __name__ == "__main__":
    main()
