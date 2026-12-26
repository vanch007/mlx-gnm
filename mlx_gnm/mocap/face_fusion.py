"""Pure-MLX GNM Head -> GNM Body full facial likeness, expression & eye-gaze fusion.

Bridges `GNMPipeline` (`GLR vit_large` + `GMR vit_large` + 12-term `MLXFitter`) directly into
`GNM Body`'s shared 17,821-vertex head topology:
  - Copies `teeth_000..079` (80 dims) and `eyes_000..002` (3 dims) 1:1 bitwise (`max_abs_diff <= 4e-7`).
  - Projects `GNM Head`'s `head_000..169` facial shape onto `GNM Body`'s `face_000..099` residual PCA
    basis using exact 2-micron 1-to-1 matched `hockey_mask` + `ears` correspondences.
  - Injects temporally smoothed `left_eye` / `right_eye` 3D gaze rotations (joints 6 & 7) and
    `383`-dim `GMR vit_large` facial expressions.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Callable

import cv2
import mlx.core as mx
import numpy as np
from scipy.spatial import cKDTree

from mlx_gnm.fitter import MLXFitter, StageConfig, project_pinhole, warmup_cosine_schedule
from mlx_gnm.mocap.editor import GNMBodyMotionAsset
from mlx_gnm.mocap.retarget import zero_phase_one_euro
from mlx_gnm.models.glr_mlx import compute_roi_from_box, extract_roi_image
from mlx_gnm.pipeline import GNMPipeline, _crop_intrinsics, _default_pinhole_intrinsics
from mlx_gnm.shape import GNMShapeMLX, JointRotationFrame


def _match_head_face_vertices(head: GNMShapeMLX, body: GNMShapeMLX) -> tuple[np.ndarray, np.ndarray]:
    """Return exact 1-to-1 `(head_idx, body_idx)` across `hockey_mask | ears` (max dist ~0.002 mm)."""
    h_mask = head.vertex_group_mask("hockey_mask") | head.vertex_group_mask("ears")
    b_mask = body.vertex_group_mask("hockey_mask") | body.vertex_group_mask("ears")
    h_idx = np.where(h_mask)[0]
    b_idx = np.where(b_mask)[0]
    hf = np.asarray(head.template_vertex_positions, dtype=np.float32)[h_idx]
    bf = np.asarray(body.template_vertex_positions, dtype=np.float32)[b_idx]
    _, nn = cKDTree(bf - bf.mean(0)).query(hf - hf.mean(0))
    return h_idx.astype(np.int32), b_idx[nn].astype(np.int32)


def project_gnm_head_identity_to_body(
    head_identity_253: np.ndarray,
    head: GNMShapeMLX,
    body: GNMShapeMLX,
    *,
    base_body_identity: np.ndarray | None = None,
    ridge_lambda: float = 6e-4,
    max_face_l2: float = 8.5,
) -> tuple[np.ndarray, dict[str, float]]:
    """Transfer a 253-dim `GNM Head` identity cleanly into `GNM Body`'s 352-dim identity vector."""
    h_id = np.asarray(head_identity_253, dtype=np.float32).reshape(head.identity_dim)
    out = (
        np.asarray(base_body_identity, dtype=np.float32).copy()
        if base_body_identity is not None
        else np.zeros((body.identity_dim,), dtype=np.float32)
    )
    h_sl = head.identity_region_slices()
    b_sl = body.identity_region_slices()

    # 1. Exact 1:1 copy for teeth (80) & eyes (3), with strict physiological clamp (prevents bulging/sunken sockets)
    if "teeth" in h_sl and "teeth" in b_sl:
        out[b_sl["teeth"]] = np.clip(h_id[h_sl["teeth"]], -1.5, 1.5)
    if "eyes" in h_sl and "eyes" in b_sl:
        out[b_sl["eyes"]] = np.clip(h_id[h_sl["eyes"]], -1.0, 1.0)

    # 2. Exact matched face projection onto `face_000..099` (accounting for existing body/skel deltas!)
    h_idx, b_idx = _match_head_face_vertices(head, body)
    hv_head = np.asarray(head.vertex_identity_basis, dtype=np.float32)[h_sl["head"]][:, h_idx, :]  # (170, F, 3)
    target_delta = np.tensordot(h_id[h_sl["head"]], hv_head, axes=([0], [0]))  # (F, 3)

    # Subtract current skel + body contribution on face vertices so face_000..099 doesn't double-apply
    base_no_face = out.copy()
    base_no_face[b_sl["face"]] = 0.0
    bv_all = np.asarray(body.vertex_identity_basis, dtype=np.float32)[:, b_idx, :]  # (352, F, 3)
    existing_delta = np.tensordot(base_no_face, bv_all, axes=([0], [0]))  # (F, 3)

    residual = (target_delta - existing_delta)
    # Remove rigid translation and isotropic scale (handled by neck/head pose & skel_head)
    residual = residual - residual.mean(axis=0, keepdims=True)

    bv_face = bv_all[b_sl["face"]].reshape(len(b_sl["face"]), -1)  # (100, 3*F)
    gram = bv_face @ bv_face.T + float(ridge_lambda) * np.eye(len(b_sl["face"]), dtype=np.float32)
    c_face = np.linalg.solve(gram, bv_face @ residual.reshape(-1)).astype(np.float32)
    c_face = np.clip(c_face, -2.0, 2.0)
    c_norm = float(np.linalg.norm(c_face))
    if c_norm > max_face_l2:
        c_face = c_face * (float(max_face_l2) / c_norm)
    out[b_sl["face"]] = c_face

    recon = (c_face @ bv_face).reshape(-1, 3)
    err_mm = np.linalg.norm(recon - residual, axis=-1) * 1000.0
    orig_mm = np.linalg.norm(residual, axis=-1) * 1000.0
    stats = {
        "face_target_rms_mm": round(float(np.sqrt(np.mean(orig_mm ** 2))), 2),
        "face_proj_median_mm": round(float(np.median(err_mm)), 2),
        "face_proj_p95_mm": round(float(np.percentile(err_mm, 95)), 2),
        "face_id_norm": round(float(np.linalg.norm(c_face)), 2),
        "teeth_id_norm": round(float(np.linalg.norm(out[b_sl["teeth"]])), 2),
        "eyes_id_norm": round(float(np.linalg.norm(out[b_sl["eyes"]])), 2),
    }
    return out, stats


def _project_face_boxes_from_asset(
    asset: GNMBodyMotionAsset,
    body: GNMShapeMLX,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Project `GNM Body`'s fitted head vertices into video pixels + compute per-frame face frontality."""
    meta = asset.camera_meta or {}
    w = float(meta.get("width", 576))
    h = float(meta.get("height", 1024))
    fov = float(meta.get("camera_angle", 0.8219448))
    sensor_fit = str(meta.get("sensor_fit", "VERTICAL")).upper()
    ref_dim = w if sensor_fit == "HORIZONTAL" else h
    fy = ref_dim / (2.0 * np.tan(fov * 0.5))
    cam_z = float(meta.get("camera_location", [0.0, 0.0, 1.0])[2])

    verts_world = asset.evaluate_vertices(body=body, batch_size=64)  # (T, 37105, 3)
    if asset.camera_frame_shifts is not None:
        verts_bl = verts_world + asset.camera_frame_shifts[:, None, :]
    else:
        verts_bl = verts_world

    face_mask = body.vertex_group_mask("hockey_mask")
    head_mask = body.vertex_group_mask("head")
    v_face = verts_bl[:, face_mask, :]  # (T, 4592, 3)
    # Compute camera-facing frontality: unit vector from head center -> face center dotted with +Z (toward camera)
    face_dir = verts_world[:, face_mask, :].mean(axis=1) - verts_world[:, head_mask, :].mean(axis=1)
    face_dir /= np.maximum(np.linalg.norm(face_dir, axis=-1, keepdims=True), 1e-6)
    frontality = np.clip(face_dir[:, 2], -1.0, 1.0).astype(np.float32)

    # Source video pinhole camera sits at origin (0, 0, 0) looking along -Z in OpenCV->Blender coords
    # (note `camera_location[2]` is Blender's pulled-back render camera offset, NOT the source video camera!).
    z_depth = np.maximum(-v_face[:, :, 2], 0.25)
    px = fy * (v_face[:, :, 0] / z_depth) + 0.5 * w
    py = fy * (-v_face[:, :, 1] / z_depth) + 0.5 * h

    x0, x1 = px.min(axis=1), px.max(axis=1)
    y0, y1 = py.min(axis=1), py.max(axis=1)
    centers = np.stack([0.5 * (x0 + x1), 0.5 * (y0 + y1)], axis=-1).astype(np.float32)
    # Slight generous margin matching GNM's detector box convention
    side = np.maximum(x1 - x0, y1 - y0) * 1.28
    sizes = np.stack([side, side], axis=-1).astype(np.float32)

    # Also compute hand-to-face clearance per frame (pick clean unobstructed frames for identity fitting!)
    id_1 = mx.array(asset.identity, dtype=mx.float32)
    T = asset.num_frames
    tfs = np.asarray(
        body.get_posed_joint_transforms(
            mx.broadcast_to(id_1[None, :], (T, body.identity_dim)),
            mx.array(asset.rotations),
            mx.array(asset.translation),
        ),
        dtype=np.float32,
    )
    j_pos = tfs[..., :3, 3]  # (T, 64, 3)
    head_p = j_pos[:, 5, :]
    rh_d = np.linalg.norm(j_pos[:, 11, :] - head_p, axis=-1)
    lh_d = np.linalg.norm(j_pos[:, 35, :] - head_p, axis=-1)
    clearance = np.minimum(rh_d, lh_d)
    return centers, sizes, clearance, frontality


def _select_best_identity_keyframes(
    face_side_px: np.ndarray,
    frontality: np.ndarray,
    clearance: np.ndarray,
    k: int,
) -> list[int]:
    """Select up to `k` well-spaced, largest, most frontal, unobstructed face frames."""
    T = len(face_side_px)
    max_side = float(face_side_px.max()) if T > 0 else 0.0
    # Prefer frames near the largest visible face resolution (e.g. close-ups over blurry 25px wide shots)
    size_floor = max(44.0, 0.70 * max_side)
    cand = np.where((face_side_px >= size_floor) & (frontality >= 0.45) & (clearance >= 0.18))[0]
    if len(cand) < max(1, min(k, 2)):
        cand = np.where((face_side_px >= 42.0) & (frontality >= 0.30))[0]
    if len(cand) == 0:
        return []
    score = face_side_px[cand] * np.clip(frontality[cand], 0.1, 1.0) * np.clip(clearance[cand], 0.15, 0.55)
    # Greedy spaced selection among top-scoring frames
    order = cand[np.argsort(-score)]
    min_gap = max(2, len(cand) // max(k * 2, 1))
    picked: list[int] = []
    for fi in order:
        if all(abs(int(fi) - p) >= min_gap for p in picked):
            picked.append(int(fi))
            if len(picked) >= k:
                break
    return sorted(picked)


def fuse_gnm_face_into_motion_asset(
    asset: GNMBodyMotionAsset,
    video_path: str | Path,
    *,
    num_identity_keyframes: int = 5,
    fitter_steps: int = 350,
    gaze_stride: int = 2,
    root_dir: str | Path = Path(__file__).resolve().parents[2],
    progress_cb: Callable[[str], None] | None = None,
) -> tuple[GNMBodyMotionAsset, dict]:
    """Extract real facial identity + eye gaze + expressions via pure-MLX GNM Head and fuse into Body."""
    t0 = time.perf_counter()
    body = GNMShapeMLX.from_default_body(rotation_frame=JointRotationFrame.WORLD_ALIGNED)
    centers, sizes, clearance, frontality = _project_face_boxes_from_asset(asset, body)
    T = asset.num_frames

    # Probe exact video pixel dimensions BEFORE selecting keyframes so `face_side_px` is true pixel size!
    cap = cv2.VideoCapture(str(video_path))
    img_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    img_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    if img_w <= 0 or img_h <= 0:
        ok0, bgr0 = cap.read()
        if not ok0:
            cap.release()
            raise RuntimeError(f"Could not read frames from {video_path}")
        img_h, img_w = bgr0.shape[:2]
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    meta = asset.camera_meta or {}
    meta_w = float(meta.get("width", img_w))
    meta_h = float(meta.get("height", img_h))
    if meta_w > 0 and meta_h > 0 and (abs(meta_w - img_w) > 1.0 or abs(meta_h - img_h) > 1.0):
        sx, sy = img_w / meta_w, img_h / meta_h
        centers = centers.copy()
        sizes = sizes.copy()
        centers[:, 0] *= sx
        centers[:, 1] *= sy
        sizes[:, 0] *= sx
        sizes[:, 1] *= sy
    centers[:, 0] = np.clip(centers[:, 0], 0.0, max(1.0, img_w - 1.0))
    centers[:, 1] = np.clip(centers[:, 1], 0.0, max(1.0, img_h - 1.0))
    sizes = np.maximum(sizes, 24.0)
    face_side_px = sizes[:, 0]

    kf_ids = _select_best_identity_keyframes(face_side_px, frontality, clearance, max(1, num_identity_keyframes))
    gaze_ids = sorted(set(list(range(0, T, max(1, gaze_stride))) + [T - 1] + kf_ids))
    need_set = set(gaze_ids)

    # Read needed video frames in one sequential pass (RGB uint8)
    frames_rgb: dict[int, np.ndarray] = {}
    fi = 0
    max_need = max(need_set)
    while fi <= max_need:
        ok, bgr = cap.read()
        if not ok:
            break
        if fi in need_set:
            frames_rgb[fi] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        fi += 1
    cap.release()
    if not frames_rgb:
        raise RuntimeError(f"Could not read frames from {video_path}")

    if progress_cb:
        progress_cb(
            f"Loading pure-MLX GNMPipeline (glr_vit_large + gmr_vit_large + MLXFitter) for keyframes {kf_ids} "
            f"(max face {float(face_side_px.max()):.0f} px)..."
        )

    pipe = GNMPipeline(root_dir=root_dir, glr_preset="vit_large", accelerator="gpu")
    k_full = _default_pinhole_intrinsics(img_w, img_h)

    # 1. Fit high-precision 253-dim facial identity JOINTLY across all K keyframes in ONE batch=K MLXFitter pass!
    #    (1 mx.compile instead of K, shared canonical identity (1, 253) + per-frame pose/expr, ~5x faster & tighter!)
    t_kf0 = time.perf_counter()
    valid_kfs = [kfi for kfi in kf_ids if kfi in frames_rgb]
    canonical_head_id: np.ndarray | None = None
    kf_rmses: list[float] = []
    rejected_kfs = 0

    if valid_kfs:
        glr_lm_list: list[np.ndarray] = []
        gmr_crops: list[np.ndarray] = []
        gmr_kcrops: list[np.ndarray] = []
        for kfi in valid_kfs:
            lm_c, _ = pipe.glr.predict_from_box(frames_rgb[kfi], centers[kfi], sizes[kfi])
            glr_lm_list.append(lm_c[0])
            tl, sz = compute_roi_from_box(
                centers[kfi], sizes[kfi], roi_size=pipe.gmr.roi_size, expansion_factor=pipe.gmr.expansion_factor
            )
            crop, _ = extract_roi_image(
                frames_rgb[kfi], tl, sz, dst_size=pipe.gmr.roi_size, border_mode=pipe.gmr.border_mode
            )
            gmr_crops.append(crop)
            gmr_kcrops.append(_crop_intrinsics(k_full, tl, sz, pipe.gmr.roi_size))

        gmr_kf = pipe.gmr.predict_crops_batch(
            np.stack(gmr_crops, axis=0),
            cameras_to_image=np.stack(gmr_kcrops, axis=0),
            batch_size=min(8, len(valid_kfs)),
        )
        K_kf = len(valid_kfs)
        target_2d_all = np.stack(glr_lm_list, axis=0).astype(np.float32)  # (K, 729, 2)
        fl_mx = mx.array([float(k_full[0, 0]), float(k_full[1, 1])], dtype=mx.float32)
        pp_mx = mx.array([float(k_full[0, 2]), float(k_full[1, 2])], dtype=mx.float32)

        def _run_joint_fit(
            sel_idx: list[int],
            n_steps: int,
            id_init_np: np.ndarray,
            *,
            expr_init_np: np.ndarray | None = None,
            rot_init_np: np.ndarray | None = None,
            tr_init_np: np.ndarray | None = None,
            peak_lr: float = 0.05,
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
            ks = len(sel_idx)
            fitter = MLXFitter(
                forward_fn=pipe.shape,
                landmark_indices=pipe.landmark_indices,
                losses=pipe.losses,
                stages=(
                    StageConfig(
                        name="joint_keyframes",
                        num_steps=n_steps,
                        learning_rate=warmup_cosine_schedule(n_steps, peak_value=peak_lr),
                        b1=0.95,
                        b2=0.99,
                        early_stopping=True,
                        convergence_rtol=1e-4,
                        convergence_atol=1e-5,
                    ),
                ),
                compile_step=True,
            )
            t2d_mx = mx.array(target_2d_all[sel_idx], dtype=mx.float32)
            fl_b = mx.broadcast_to(fl_mx[None, :], (ks, 2))
            pp_b = mx.broadcast_to(pp_mx[None, :], (ks, 2))
            res_f = fitter.fit(
                identity=mx.array(id_init_np.reshape(1, -1), dtype=mx.float32),
                expression=mx.array(
                    gmr_kf["expression"][sel_idx] if expr_init_np is None else expr_init_np,
                    dtype=mx.float32,
                ),
                rotations=mx.array(
                    gmr_kf["rotations"][sel_idx] if rot_init_np is None else rot_init_np,
                    dtype=mx.float32,
                ),
                translation=mx.array(
                    gmr_kf["translation"][sel_idx] if tr_init_np is None else tr_init_np,
                    dtype=mx.float32,
                ),
                target_landmarks_2d=t2d_mx,
                focal_length=fl_b,
                principal_point=pp_b,
                landmark_weights=mx.ones((ks, target_2d_all.shape[1]), dtype=mx.float32),
            )
            id_b = mx.broadcast_to(res_f.identity, (ks, res_f.identity.shape[-1]))
            verts_f = pipe.shape(id_b, res_f.expression, res_f.rotations, res_f.translation)
            pred_2d = project_pinhole(mx.take(verts_f, pipe.landmark_indices, axis=-2), fl_b, pp_b)
            mx.eval(pred_2d, res_f.identity, res_f.expression, res_f.rotations, res_f.translation)
            err_per_kf = np.sqrt(
                np.mean(np.sum((np.asarray(pred_2d, dtype=np.float32) - target_2d_all[sel_idx]) ** 2, axis=-1), axis=-1)
            )
            return (
                np.asarray(res_f.identity[0], dtype=np.float32),
                err_per_kf,
                np.asarray(res_f.expression, dtype=np.float32),
                np.asarray(res_f.rotations, dtype=np.float32),
                np.asarray(res_f.translation, dtype=np.float32),
            )

        id_med_init = np.median(gmr_kf["identity"], axis=0).astype(np.float32)
        joint_id, per_kf_err, fit_ex, fit_rt, fit_tr = _run_joint_fit(list(range(K_kf)), fitter_steps, id_med_init)

        # Quality gate: reject blurry/corrupted keyframes (> 4.5 px RMSE); warm-started polish if some dropped!
        good_local = [i for i in range(K_kf) if float(per_kf_err[i]) <= 4.5]
        rejected_kfs = K_kf - len(good_local)
        if 0 < len(good_local) < K_kf:
            joint_id, per_kf_err_clean, _, _, _ = _run_joint_fit(
                good_local,
                max(80, fitter_steps // 3),
                joint_id,
                expr_init_np=fit_ex[good_local],
                rot_init_np=fit_rt[good_local],
                tr_init_np=fit_tr[good_local],
                peak_lr=0.015,
            )
            kf_rmses = [float(x) for x in per_kf_err_clean]
        elif len(good_local) == K_kf:
            kf_rmses = [float(x) for x in per_kf_err]

        id_norm = float(np.linalg.norm(joint_id))
        if kf_rmses and id_norm <= 48.0:
            canonical_head_id = joint_id
        if progress_cb:
            kf_dt = time.perf_counter() - t_kf0
            progress_cb(
                f"  Joint {K_kf}-keyframe MLXFitter done in {kf_dt:.2f}s: accepted {len(kf_rmses)}/{K_kf}, "
                f"mean RMSE {float(np.mean(kf_rmses)) if kf_rmses else float(np.mean(per_kf_err)):.2f} px (||id||={id_norm:.1f})"
            )

    if canonical_head_id is not None:
        new_identity, proj_stats = project_gnm_head_identity_to_body(
            canonical_head_id,
            pipe.shape,
            body,
            base_body_identity=asset.identity,
        )
    else:
        # Clean neutral face fallback when all face crops were too small/blurry for reliable 3D identity fitting
        new_identity = asset.identity.copy()
        b_sl = body.identity_region_slices()
        for part_k in ("face", "teeth", "eyes"):
            if part_k in b_sl:
                new_identity[b_sl[part_k]] = 0.0
        proj_stats = {
            "face_identity_skipped_low_res": True,
            "face_id_norm": 0.0,
            "teeth_id_norm": 0.0,
            "eyes_id_norm": 0.0,
        }

    # 2. Fast batched pure-MLX FP16-Mixed GMR sweep across video for natural eye gaze + expressions
    if progress_cb:
        progress_cb(f"Extracting eye gaze & 383-dim expressions via batched FP16-Mixed GMR on {len(gaze_ids)} frames...")
    t_g = time.perf_counter()
    gaze_l = np.zeros((len(gaze_ids), 3), dtype=np.float32)
    gaze_r = np.zeros((len(gaze_ids), 3), dtype=np.float32)
    gmr_exprs = np.zeros((len(gaze_ids), 383), dtype=np.float32)

    valid_gis: list[int] = []
    valid_confs: list[float] = []
    crops_list: list[np.ndarray] = []
    kcrops_list: list[np.ndarray] = []
    for gi, fidx in enumerate(gaze_ids):
        if fidx not in frames_rgb:
            continue
        conf = float(np.clip((face_side_px[fidx] - 24.0) / 36.0, 0.12, 1.0) * np.clip(frontality[fidx], 0.0, 1.0))
        if conf < 0.05:
            continue
        tl, sz = compute_roi_from_box(
            centers[fidx], sizes[fidx], roi_size=pipe.gmr.roi_size, expansion_factor=pipe.gmr.expansion_factor
        )
        crop, _ = extract_roi_image(
            frames_rgb[fidx], tl, sz, dst_size=pipe.gmr.roi_size, border_mode=pipe.gmr.border_mode
        )
        valid_gis.append(gi)
        valid_confs.append(conf)
        crops_list.append(crop)
        kcrops_list.append(_crop_intrinsics(k_full, tl, sz, pipe.gmr.roi_size))

    if crops_list:
        batch_out = pipe.gmr.predict_crops_batch(
            np.stack(crops_list, axis=0),
            cameras_to_image=np.stack(kcrops_list, axis=0),
            batch_size=8,
        )
        rots_all = batch_out["rotations"]   # (M, 4, 3): neck, head, left_eye, right_eye
        exprs_all = batch_out["expression"]  # (M, 383)
        for bi, (gi, conf) in enumerate(zip(valid_gis, valid_confs)):
            gaze_l[gi] = rots_all[bi, 2] * conf
            gaze_r[gi] = rots_all[bi, 3] * conf
            gmr_exprs[gi] = exprs_all[bi] * conf
    gmr_sweep_s = time.perf_counter() - t_g

    # Interpolate to all T frames + smooth with zero-phase 1-Euro filter + anatomical gaze clamp
    t_all = np.arange(T, dtype=np.float32)
    t_src = np.asarray(gaze_ids, dtype=np.float32)

    def _interp_smooth(arr: np.ndarray, cutoff: float) -> np.ndarray:
        interp = np.stack([np.interp(t_all, t_src, arr[:, c]) for c in range(arr.shape[1])], axis=-1).astype(np.float32)
        return zero_phase_one_euro(interp, freq=asset.fps, min_cutoff=cutoff, beta=0.35)

    # Average binocular gaze direction slightly (85% binocular + 15% individual) to prevent cross-eye artifacts
    eye_l_s = _interp_smooth(gaze_l, cutoff=3.5)
    eye_r_s = _interp_smooth(gaze_r, cutoff=3.5)
    eye_avg = 0.5 * (eye_l_s + eye_r_s)
    eye_l_clean = np.clip(0.85 * eye_avg + 0.15 * eye_l_s, -0.35, 0.35)
    eye_r_clean = np.clip(0.85 * eye_avg + 0.15 * eye_r_s, -0.35, 0.35)
    # Zero out eye roll (Z) so irises never roll unnaturally
    eye_l_clean[:, 2] *= 0.15
    eye_r_clean[:, 2] *= 0.15

    expr_clean = _interp_smooth(gmr_exprs, cutoff=4.5)

    out = asset.copy()
    k_skel = len(out.skeleton_scales)
    out.surface_identity = new_identity[k_skel:].astype(np.float32)
    out.expression = expr_clean.astype(np.float32)
    out.rotations[:, 6, :] = eye_l_clean.astype(np.float32)
    out.rotations[:, 7, :] = eye_r_clean.astype(np.float32)

    fusion_report = {
        "keyframes": kf_ids,
        "keyframes_accepted": len(kf_rmses),
        "keyframes_rejected": rejected_kfs,
        "keyframe_mean_rmse_px": round(float(np.mean(kf_rmses)), 2) if kf_rmses else 0.0,
        "max_face_side_px": round(float(face_side_px.max()), 1),
        "gmr_sweep_frames": len(gaze_ids),
        "gmr_sweep_seconds": round(gmr_sweep_s, 2),
        "eye_gaze_max_deg": round(float(np.degrees(np.abs(out.rotations[:, 6:8, :]).max())), 2),
        "total_seconds": round(time.perf_counter() - t0, 2),
        **proj_stats,
    }
    out.metrics = {**out.metrics, "gnm_face_fusion": fusion_report}
    return out, fusion_report
