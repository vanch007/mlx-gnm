"""Unified Pure-MLX Whole-Body Spatio-Temporal Solver (V2.1 — Combo Pack 1).

Globally coupled, physically consistent Pure-MLX optimization solved directly in exact pinhole space:
  1. True SO(3) local right-multiplication (`R_cur = R_base @ Exp(delta)`) in GNM's `BONE_ALIGNED`
     frame with frequency-stratified orthonormal DCT basis (`<=3.0 Hz` torso/root/fingers,
     `<=4.2 Hz` arms/wrists with Sobolev `f^4` damping).
  2. Depth-orthogonal differentiable global lens focal calibration (`focal_cur = focal_0 * exp(log_f)`
     coupled with `z_shift = (exp(log_f) - 1) * z_med_ref` to avoid monocular focal/depth degeneracy).
  3. Automatic static-tripod camera locking via fast background optical flow: locks stationary
     videos to ONE fixed camera shift so all crouch/sway/step motion lives purely on the 3D human.
  4. Full 7-point rigid cranial/jaw 6DoF facial landmark alignment (`nose_tip, bridge, chin, 4 eye
     corners`) + 4-ring differentiable torso silhouette left/right outer edge alignment (`hips,
     waist, ribcage, bust` × 12 perimeter vertices via LogSumExp outer envelope).
  5. Strict occlusion gating, asymmetric GNM anatomical ROM, and height-tapered torso collision.
"""

from __future__ import annotations

import math
import time
from typing import Callable

import mlx.core as mx
import numpy as np

from mlx_gnm.mocap.editor import GNMBodyMotionAsset
from mlx_gnm.mocap.observations import MocapObservations
from mlx_gnm.mocap.silhouette_shape import calibrate_identity_from_silhouette
from mlx_gnm.mocap.so3_mlx import (
    GNMAnatomicalROM,
    J_HIPS,
    J_L_ELB,
    J_L_EYE,
    J_L_HAND,
    J_R_ELB,
    J_R_EYE,
    J_R_HAND,
    J_SPINE1,
    J_SPINE3,
    bone_mats_to_world_aa,
    bone_mats_to_world_mats,
    so3_compose_right,
    so3_geodesic_sq,
    world_aa_to_bone_mats,
)
from mlx_gnm.mocap.solver_targets import (
    apply_vision_finger_curl_init,
    build_dct_basis,
    build_reprojection_targets,
    clean_camera_shifts_per_shot,
    detect_static_tripod_camera,
    extract_gnm_face_anchors_bind,
    extract_torso_contour_rings_bind,
)
from mlx_gnm.shape import GNMShapeMLX, JointRotationFrame
from mlx_gnm.shape.gnm_mlx import joint_transforms_world_from_rotation_matrices


def _compute_calibrated_bind_vertices(body: GNMShapeMLX, identity: np.ndarray) -> np.ndarray:
    """Evaluate posed neutral bind-pose vertices `(V, 3)` for the calibrated `identity` vector."""
    id_mx = mx.array(identity[None, :], dtype=mx.float32)
    expr_z = mx.zeros((1, body.expression_dim), dtype=mx.float32)
    rot_z = mx.zeros((1, body.num_joints, 3), dtype=mx.float32)
    tr_z = mx.zeros((1, 3), dtype=mx.float32)
    v = body(id_mx, expr_z, rot_z, tr_z)
    mx.eval(v)
    return np.asarray(v[0], dtype=np.float32)


def solve_whole_body_unified(
    base_asset: GNMBodyMotionAsset,
    obs: MocapObservations,
    body: GNMShapeMLX | None = None,
    *,
    calibrate_silhouette_shape: bool = True,
    optimize_focal: bool = True,
    detect_tripod: bool = True,
    steps: int = 240,
    lr: float = 0.026,
    progress_cb: Callable[[str], None] | None = None,
) -> tuple[GNMBodyMotionAsset, dict]:
    """Run V2.1 Unified Pure-MLX Whole-Body Spatio-Temporal Optimization in exact pinhole space."""
    t0 = time.perf_counter()
    if body is None:
        body = GNMShapeMLX.from_default_body(rotation_frame=JointRotationFrame.WORLD_ALIGNED)

    T = min(base_asset.num_frames, obs.num_frames)
    if T < 3:
        return base_asset.copy(), {"applied": False, "reason": "too_short"}

    # Step 1: Finger curl initialization + per-shot cam_shifts despiking + automatic tripod check
    if progress_cb:
        progress_cb("统一求解器 V2.1: 初始化 40 指节弯曲、相机深度去毛刺与固定机位检测...")
    rots_init_w, finger_stats = apply_vision_finger_curl_init(base_asset.rotations[:T], obs, body)
    trs_init = base_asset.translation[:T].astype(np.float32).copy()
    identity_cur = base_asset.identity.astype(np.float32).copy()

    cam_shifts_clean, has_hard_cuts = clean_camera_shifts_per_shot(obs.cam_shifts[:T], obs.fps)
    tripod_info: dict = {"is_static": False, "reason": "disabled"}
    if detect_tripod and not has_hard_cuts and T >= 16:
        tripod_info = detect_static_tripod_camera(
            (obs.camera_meta or {}).get("source_video"),
            obs.rtm_kpts[:T],
            obs.width,
            obs.height,
        )
    is_static_tripod = bool(tripod_info.get("is_static", False))
    if is_static_tripod:
        # Lock camera shift to ONE constant median pose and fold per-frame delta into human 3D root translation!
        # Step-0 projection `p_gnm + trs_work + cam_shift_const` is bitwise identical to `p_gnm + trs_init + cam_shifts_clean`.
        cam_shift_const = np.median(cam_shifts_clean, axis=0).astype(np.float32)
        trs_init = trs_init + (cam_shifts_clean - cam_shift_const[None, :])
        cam_shifts_work = np.repeat(cam_shift_const[None, :], T, axis=0)
    else:
        cam_shifts_work = cam_shifts_clean

    # Step 2: Automatic Silhouette-Guided Body Shape Calibration (chest/waist/hip, zero belly bleed!)
    sil_report: dict = {"applied": False}
    if calibrate_silhouette_shape:
        # Temporarily pass clean shifts/trs matching step-0 camera space
        obs_clean = obs if not is_static_tripod else MocapObservations(
            **{**obs.__dict__, "cam_shifts": cam_shifts_work}
        )
        identity_cur, sil_report = calibrate_identity_from_silhouette(
            identity_cur, rots_init_w, trs_init, obs_clean, body
        )

    id_mx = mx.array(identity_cur, dtype=mx.float32)
    j_bind = body.joint_positions_bind_pose(id_mx)
    j_bind_b = mx.broadcast_to(j_bind[None, :, :], (T, body.num_joints, 3))
    orient_b2w = body.bone_aligned_template_joint_orientations
    parents = body.joint_parent_indices

    r_base_ba_mx = world_aa_to_bone_mats(mx.array(rots_init_w, dtype=mx.float32), body)
    trs_base_mx = mx.array(trs_init, dtype=mx.float32)
    r_base_w_mx = bone_mats_to_world_mats(r_base_ba_mx, orient_b2w)
    tfs_init = joint_transforms_world_from_rotation_matrices(j_bind_b, r_base_w_mx, trs_base_mx, parents)
    mx.eval(tfs_init, j_bind, r_base_ba_mx)
    jp_init = np.asarray(tfs_init[..., :3, 3], dtype=np.float32)
    j_bind_np = np.asarray(j_bind, dtype=np.float32)

    # Extract calibrated 7-point cranial/jaw anchors & 4×12 outer-skin torso contour rings
    v_bind_cur = _compute_calibrated_bind_vertices(body, identity_cur)
    face_off_np = extract_gnm_face_anchors_bind(v_bind_cur, j_bind_np, body)          # (7, 3)
    ring_off_np, ring_hw_m = extract_torso_contour_rings_bind(v_bind_cur, j_bind_np, body, n_angles=12)

    tgts = build_reprojection_targets(obs, jp_init, cam_shifts_work, ring_off_np, ring_hw_m)
    if progress_cb:
        progress_cb(
            f"统一求解器 V2.1: 纯 MLX 全身 64 关节真 SO(3) + 6DoF 面部 + 4 环轮廓边 + 可微焦距优化 "
            f"({T} 帧, tripod={is_static_tripod})..."
        )

    # Pre-upload constant tensors onto Apple Silicon Unified Memory
    cam_shifts_mx = mx.array(cam_shifts_work, dtype=mx.float32)
    focal_init = float(obs.focal)
    focal_init_mx = mx.array(focal_init, dtype=mx.float32)
    # Median torso camera Z (negative, e.g. -1.35 m) used for depth-orthogonal focal reparameterization!
    z_med_ref = float(np.median(jp_init[:, J_SPINE1, 2] + cam_shifts_work[:, 2]))
    z_med_ref_mx = mx.array(min(z_med_ref, -0.55), dtype=mx.float32)
    half_w_mx = mx.array(0.5 * obs.width, dtype=mx.float32)
    half_h_mx = mx.array(0.5 * obs.height, dtype=mx.float32)
    inv_diag_mx = mx.array(1.0 / max(float(np.hypot(obs.width, obs.height)), 1.0), dtype=mx.float32)

    body_j_mx = mx.array(tgts["body_j_ids"], dtype=mx.int32)
    body_off_np = np.zeros((1, len(tgts["body_dy"]), 3), dtype=np.float32)
    body_off_np[0, :, 1] = tgts["body_dy"]
    body_off_mx = mx.array(body_off_np, dtype=mx.float32)
    body_xy_mx = mx.array(tgts["body_xy"], dtype=mx.float32)
    body_w_mx = mx.array(tgts["body_w"], dtype=mx.float32)

    face_off_mx = mx.array(face_off_np, dtype=mx.float32)       # (7, 3)
    face_xy_mx = mx.array(tgts["face_xy"], dtype=mx.float32)    # (T, 7, 2)
    face_w_mx = mx.array(tgts["face_w"], dtype=mx.float32)      # (T, 7)
    eye_dir_mx = mx.array(tgts["eye_dir"], dtype=mx.float32)
    eye_cx_mx = mx.array(tgts["eye_cx"], dtype=mx.float32)
    eye_w_mx = mx.array(tgts["eye_w"], dtype=mx.float32)

    hand_j_mx = mx.array(tgts["hand_j_ids"], dtype=mx.int32)
    hand_xy_mx = mx.array(tgts["hand_xy"], dtype=mx.float32)
    hand_w_mx = mx.array(tgts["hand_w"], dtype=mx.float32)
    palm_dir_mx = mx.array(tgts["palm_dir"], dtype=mx.float32)
    palm_w_mx = mx.array(tgts["palm_w"], dtype=mx.float32)
    knuck_dir_mx = mx.array(tgts["knuck_dir"], dtype=mx.float32)
    knuck_w_mx = mx.array(tgts["knuck_w"], dtype=mx.float32)

    ring_off_mx = mx.array(ring_off_np, dtype=mx.float32)       # (4, 12, 3)
    sil_l_mx = mx.array(tgts["sil_l"], dtype=mx.float32)        # (T, 4)
    sil_r_mx = mx.array(tgts["sil_r"], dtype=mx.float32)        # (T, 4)
    sil_wl_mx = mx.array(tgts["sil_wl"], dtype=mx.float32)      # (T, 4)
    sil_wr_mx = mx.array(tgts["sil_wr"], dtype=mx.float32)      # (T, 4)
    hip_cx_mx = mx.array(tgts["hip_cx"], dtype=mx.float32)
    w_hip_cx_mx = mx.array(tgts["w_hip_cx"], dtype=mx.float32)
    waist_cx_mx = mx.array(tgts["waist_cx"], dtype=mx.float32)
    w_waist_cx_mx = mx.array(tgts["w_waist_cx"], dtype=mx.float32)

    prior_w_mx = mx.array(tgts["prior_w"], dtype=mx.float32)
    rel_z_init_mx = mx.array(jp_init[:, :, 2] - jp_init[:, J_HIPS : J_HIPS + 1, 2], dtype=mx.float32)

    j_mask_np = np.ones((1, 64, 1), dtype=np.float32)
    j_mask_np[0, J_L_EYE, 0] = 0.0
    j_mask_np[0, J_R_EYE, 0] = 0.0
    j_mask_np[0, 12:32, 0] = 0.88
    j_mask_np[0, 36:56, 0] = 0.88
    j_mask_mx = mx.array(j_mask_np)
    rom = GNMAnatomicalROM()

    # Frequency-Stratified Orthonormal DCT Trajectory Basis:
    # - Torso / head / legs / root (`c_tr`) band-limited to <= 3.0 Hz
    # - Fingers (`12..31, 36..55`) band-limited to <= 3.6 Hz (crisp finger opens/closes, zero buzz)
    # - Clavicles / arms / elbows / wrists (`8..11, 32..35`) band-limited to <= 4.2 Hz
    B_np, freq_hz = build_dct_basis(T, obs.fps, cutoff_hz=4.2)
    K_dct = int(B_np.shape[1])
    B_mx = mx.array(B_np, dtype=mx.float32)
    is_arm_j = np.zeros((64,), dtype=bool)
    is_arm_j[[8, 9, 10, 11, 32, 33, 34, 35]] = True
    is_finger_j = np.zeros((64,), dtype=bool)
    is_finger_j[12:32] = True
    is_finger_j[36:56] = True
    dct_mask_np = np.ones((K_dct, 64, 3), dtype=np.float32)
    hi_body = freq_hz > 3.0
    hi_finger = freq_hz > 3.6
    dct_mask_np[np.ix_(hi_body, ~(is_arm_j | is_finger_j))] = 0.0
    dct_mask_np[np.ix_(hi_finger, is_finger_j)] = 0.0
    dct_mask_flat_mx = mx.array(dct_mask_np.reshape(K_dct, 64 * 3), dtype=mx.float32)
    tr_mask_mx = mx.array((~hi_body).astype(np.float32)[:, None], dtype=mx.float32)

    fn_arm = freq_hz / max(float(freq_hz[-1]), 1.0)
    fn_fin = np.minimum(freq_hz / 3.6, 1.0)
    fn_body = np.minimum(freq_hz / 3.0, 1.0)
    sob_r_np = np.empty((K_dct, 64, 3), dtype=np.float32)
    sob_r_np[:, is_arm_j, :] = (0.30 * (fn_arm ** 2) + 2.25 * (fn_arm ** 4))[:, None, None]
    sob_r_np[:, is_finger_j, :] = (0.35 * (fn_fin ** 2) + 2.40 * (fn_fin ** 4))[:, None, None]
    sob_r_np[:, ~(is_arm_j | is_finger_j), :] = (0.25 * (fn_body ** 2) + 1.40 * (fn_body ** 4))[:, None, None]
    sob_r_mx = mx.array(sob_r_np.reshape(K_dct, 64 * 3), dtype=mx.float32)
    sob_t_mx = mx.array((0.35 * (fn_body ** 2) + 1.80 * (fn_body ** 4))[:, None], dtype=mx.float32)

    # Enable focal optimization only on real multi-second sequences (>= 30 frames)
    opt_focal_flag = bool(optimize_focal and T >= 30 and not has_hard_cuts)
    focal_grad_scale = mx.array(1.0 if opt_focal_flag else 0.0, dtype=mx.float32)
    # In static-tripod mode, allow gentle root Z depth updates (since cam_shifts Z is locked constant!)
    w_tr_z_prior = mx.array(0.28 if is_static_tripod else 0.90, dtype=mx.float32)

    def _project_uv(pts_3d: mx.array, log_f: mx.array) -> mx.array:
        s_f = mx.exp(mx.clip(log_f * focal_grad_scale, -0.32, 0.32))
        focal_cur = focal_init_mx * s_f
        p_cam = pts_3d + cam_shifts_mx[:, None, :]
        # Depth-orthogonal focal shift keeps torso scale invariant while driving pure perspective foreshortening!
        z_eff = p_cam[..., 2] + (s_f - 1.0) * z_med_ref_mx
        depth = mx.maximum(-z_eff, 0.35)
        u = focal_cur * (p_cam[..., 0] / depth) + half_w_mx
        v = focal_cur * (-p_cam[..., 1] / depth) + half_h_mx
        return mx.stack([u, v], axis=-1)

    def _decode_trajectories(c_rot: mx.array, c_tr: mx.array) -> tuple[mx.array, mx.array]:
        delta_ba = mx.matmul(B_mx, c_rot * dct_mask_flat_mx).reshape(T, 64, 3)
        d_tr = mx.matmul(B_mx, c_tr * tr_mask_mx)
        return delta_ba, d_tr

    def _loss(c_rot: mx.array, c_tr: mx.array, log_f: mx.array) -> mx.array:
        delta_ba, d_tr = _decode_trajectories(c_rot, c_tr)
        r_cur_ba = so3_compose_right(r_base_ba_mx, delta_ba * j_mask_mx)
        r_cur_w = bone_mats_to_world_mats(r_cur_ba, orient_b2w)
        trs_cur = trs_base_mx + d_tr
        tfs = joint_transforms_world_from_rotation_matrices(j_bind_b, r_cur_w, trs_cur, parents)
        jp = tfs[..., :3, 3]

        # 1. Exact Pinhole 2D Reprojection Loss (Body 14 + Hands 20)
        uv_all = _project_uv(jp, log_f)
        jp_b = mx.take(jp, body_j_mx, axis=1) + body_off_mx
        uv_b = _project_uv(jp_b, log_f)
        diff_b = (uv_b - body_xy_mx) * inv_diag_mx
        l_body_2d = 34.0 * mx.mean(body_w_mx * (mx.sqrt(mx.sum(diff_b * diff_b, axis=-1) + 4e-5) - 6.32e-3))

        # 1b. 7-Point Rigid 6DoF Facial Landmark Alignment (Yaw + Pitch + Roll + Head XYZ!) + Eye Roll fallback
        R_head = tfs[:, 5, :3, :3]  # (T, 3, 3)
        p_head = tfs[:, 5, :3, 3]   # (T, 3)
        p_face = mx.einsum("tij,mj->tmi", R_head, face_off_mx) + p_head[:, None, :]
        uv_face = _project_uv(p_face, log_f)  # (T, 7, 2)
        diff_f = (uv_face - face_xy_mx) * inv_diag_mx
        l_face_6dof = 12.0 * mx.mean(face_w_mx * (mx.sqrt(mx.sum(diff_f * diff_f, axis=-1) + 3e-5) - 5.47e-3))

        ve_2d = uv_all[:, J_L_EYE, :] - uv_all[:, J_R_EYE, :]
        ve_up = mx.stack([ve_2d[:, 0], -ve_2d[:, 1]], axis=-1)
        ve_u = ve_up / mx.sqrt(mx.sum(ve_up * ve_up, axis=-1, keepdims=True) + 4.0)
        head_x = 0.5 * (uv_all[:, J_L_EYE, 0] + uv_all[:, J_R_EYE, 0])
        dx_head = (head_x - eye_cx_mx) * inv_diag_mx
        l_head = l_face_6dof + 1.0 * mx.mean(eye_w_mx * (1.0 - mx.sum(ve_u * eye_dir_mx, axis=-1))) + 4.0 * mx.mean(eye_w_mx * (dx_head * dx_head))

        uv_h = mx.take(uv_all, hand_j_mx, axis=1)
        diff_h = (uv_h - hand_xy_mx) * inv_diag_mx
        l_hand_2d = 34.0 * mx.mean(hand_w_mx * (mx.sqrt(mx.sum(diff_h * diff_h, axis=-1) + 4e-5) - 6.32e-3))

        # 2. Scale-invariant 2D palm & knuckle directional orientation
        l_orient = mx.array(0.0, dtype=mx.float32)
        for s_idx, (wj, ij, mj, pj) in enumerate(((J_L_HAND, 40, 44, 52), (J_R_HAND, 16, 20, 28))):
            vp_2d = uv_all[:, mj, :] - uv_all[:, wj, :]
            vp_up = mx.stack([vp_2d[:, 0], -vp_2d[:, 1]], axis=-1)
            vp_u = vp_up / mx.sqrt(mx.sum(vp_up * vp_up, axis=-1, keepdims=True) + 4.0)
            l_orient = l_orient + 2.2 * mx.mean(palm_w_mx[:, s_idx] * (1.0 - mx.sum(vp_u * palm_dir_mx[:, s_idx], axis=-1)))

            vk_2d = uv_all[:, ij, :] - uv_all[:, pj, :]
            vk_up = mx.stack([vk_2d[:, 0], -vk_2d[:, 1]], axis=-1)
            vk_u = vk_up / mx.sqrt(mx.sum(vk_up * vk_up, axis=-1, keepdims=True) + 4.0)
            l_orient = l_orient + 0.70 * mx.mean(knuck_w_mx[:, s_idx] * (1.0 - mx.sum(vk_u * knuck_dir_mx[:, s_idx], axis=-1)))

        # 3. 4-Ring Differentiable Outer-Skin Torso Silhouette Left/Right Edges + Centerline
        l_sil_edge = mx.array(0.0, dtype=mx.float32)
        beta_env = 0.25  # smooth LogSumExp sharpness in pixel^-1
        for r_idx in range(4):
            R_r = tfs[:, r_idx, :3, :3]
            p_r = tfs[:, r_idx, :3, 3]
            p_ring = mx.einsum("tij,mj->tmi", R_r, ring_off_mx[r_idx]) + p_r[:, None, :]
            u_ring = _project_uv(p_ring, log_f)[..., 0]  # (T, 12)
            u_left = -mx.logsumexp(-beta_env * u_ring, axis=-1) / beta_env
            u_right = mx.logsumexp(beta_env * u_ring, axis=-1) / beta_env
            dl = (u_left - sil_l_mx[:, r_idx]) * inv_diag_mx
            dr = (u_right - sil_r_mx[:, r_idx]) * inv_diag_mx
            l_sil_edge = (
                l_sil_edge
                + mx.mean(sil_wl_mx[:, r_idx] * (mx.sqrt(dl * dl + 3e-5) - 5.47e-3))
                + mx.mean(sil_wr_mx[:, r_idx] * (mx.sqrt(dr * dr + 3e-5) - 5.47e-3))
            )
        dx_hp = (uv_all[:, J_HIPS, 0] - hip_cx_mx) * inv_diag_mx
        dx_wa = (uv_all[:, J_SPINE1, 0] - waist_cx_mx) * inv_diag_mx
        l_sil = 2.0 * l_sil_edge + 10.0 * mx.mean(w_hip_cx_mx * (dx_hp * dx_hp)) + 7.0 * mx.mean(w_waist_cx_mx * (dx_wa * dx_wa))

        # 4. Occlusion-Adaptive 3D Prior + Relative Z-Depth Anchor + Mild Focal Prior
        geo_sq = so3_geodesic_sq(r_cur_ba, r_base_ba_mx)
        l_prior = (
            0.90 * mx.mean(prior_w_mx * geo_sq)
            + w_tr_z_prior * mx.mean(d_tr[:, 2] ** 2)
            + 0.10 * mx.mean(d_tr[:, :2] ** 2)
            + 0.025 * (log_f * log_f)
        )
        rel_z = jp[:, :, 2] - jp[:, J_HIPS : J_HIPS + 1, 2]
        l_z = 2.8 * mx.mean((rel_z - rel_z_init_mx) ** 2)

        # 5. Exact Asymmetric GNM Anatomical ROM + Height-Tapered Torso Anti-Clipping Capsule
        l_rom = 0.85 * rom.loss(r_cur_ba)
        y_hips = jp[:, J_HIPS, 1]
        y_chest = jp[:, J_SPINE3, 1]
        y_span = mx.maximum(y_chest - y_hips, 0.15)
        y_lo = y_hips - 0.02
        y_hi = y_chest + 0.08
        l_coll = mx.array(0.0, dtype=mx.float32)
        for ej, wj in ((J_R_ELB, J_R_HAND), (J_L_ELB, J_L_HAND)):
            pe, pw = jp[:, ej, :], jp[:, wj, :]
            for alpha in (0.35, 0.67, 1.0):
                p = pe * (1.0 - alpha) + pw * alpha
                in_y = (p[:, 1] > y_lo) & (p[:, 1] < y_hi)
                ty = mx.clip((p[:, 1] - y_hips) / y_span, 0.0, 1.0)
                t_cx = jp[:, J_HIPS, 0] * (1.0 - ty) + jp[:, J_SPINE3, 0] * ty
                t_cz = jp[:, J_HIPS, 2] * (1.0 - ty) + jp[:, J_SPINE3, 2] * ty
                rx = 0.112 + 0.043 * ty
                dz = p[:, 2] - t_cz
                rz = mx.where(dz >= 0.0, 0.105 + 0.070 * ty, 0.082 + 0.013 * ty)
                dx = (p[:, 0] - t_cx) / rx
                pen = mx.maximum(1.0 - mx.sqrt(dx * dx + (dz / rz) ** 2 + 1e-6), 0.0)
                l_coll = l_coll + mx.mean(mx.where(in_y, pen * pen, 0.0))
        l_coll = 70.0 * l_coll

        # 6. Strong PER-JOINT SO(3) C² temporal coupling + Stratified DCT Sobolev damping
        d1_r = r_cur_ba[1:] - r_cur_ba[:-1]
        d2_r = r_cur_ba[2:] - 2.0 * r_cur_ba[1:-1] + r_cur_ba[:-2]
        d1_t = trs_cur[1:] - trs_cur[:-1]
        d2_t = trs_cur[2:] - 2.0 * trs_cur[1:-1] + trs_cur[:-2]
        l_smooth = (
            48.0 * mx.mean(d1_r * d1_r)
            + 340.0 * mx.mean(d2_r * d2_r)
            + 18.0 * mx.mean(d1_t * d1_t)
            + 110.0 * mx.mean(d2_t * d2_t)
            + 1.40 * mx.mean(sob_r_mx * (c_rot * c_rot))
            + 2.40 * mx.mean(sob_t_mx * (c_tr * c_tr))
        )
        return l_body_2d + l_head + l_hand_2d + l_orient + l_sil + l_prior + l_z + l_rom + l_coll + l_smooth

    vg = mx.value_and_grad(_loss, argnums=(0, 1, 2))

    @mx.compile
    def _step(cr, ct, lf, mr, vr, mt, vt, mf, vf, lr_s, b1t, b2t):
        loss, (gr, gt, gf) = vg(cr, ct, lf)
        b1, b2, eps = 0.9, 0.999, 1e-8
        mr = b1 * mr + (1.0 - b1) * gr
        vr = b2 * vr + (1.0 - b2) * (gr * gr)
        cr = cr - lr_s * (mr / (1.0 - b1t)) / (mx.sqrt(vr / (1.0 - b2t)) + eps)
        mt = b1 * mt + (1.0 - b1) * gt
        vt = b2 * vt + (1.0 - b2) * (gt * gt)
        ct = ct - lr_s * (mt / (1.0 - b1t)) / (mx.sqrt(vt / (1.0 - b2t)) + eps)
        mf = b1 * mf + (1.0 - b1) * gf
        vf = b2 * vf + (1.0 - b2) * (gf * gf)
        lf = lf - (lr_s * 0.65) * (mf / (1.0 - b1t)) / (mx.sqrt(vf / (1.0 - b2t)) + eps)
        return cr, ct, lf, mr, vr, mt, vt, mf, vf, loss

    cr = mx.zeros((K_dct, 64 * 3), dtype=mx.float32)
    ct = mx.zeros((K_dct, 3), dtype=mx.float32)
    lf = mx.array(0.0, dtype=mx.float32)
    mr, vr = mx.zeros_like(cr), mx.zeros_like(cr)
    mt, vt = mx.zeros_like(ct), mx.zeros_like(ct)
    mf, vf = mx.array(0.0, dtype=mx.float32), mx.array(0.0, dtype=mx.float32)
    lr_dct = float(lr) * float(np.sqrt(max(float(T) / max(float(K_dct), 1.0), 1.0))) * 0.65
    l_val = mx.array(0.0, dtype=mx.float32)
    for s in range(1, steps + 1):
        b1t = mx.array(0.9 ** s, dtype=mx.float32)
        b2t = mx.array(0.999 ** s, dtype=mx.float32)
        lr_s = mx.array(lr_dct * (0.5 + 0.5 * np.cos(np.pi * (s - 1) / max(steps, 1))), dtype=mx.float32)
        cr, ct, lf, mr, vr, mt, vt, mf, vf, l_val = _step(cr, ct, lf, mr, vr, mt, vt, mf, vf, lr_s, b1t, b2t)
    mx.eval(cr, ct, lf, l_val)

    dr_final, dt_final = _decode_trajectories(cr, ct)
    r_final_ba = so3_compose_right(r_base_ba_mx, dr_final * j_mask_mx)
    rots_out_w = np.asarray(bone_mats_to_world_aa(r_final_ba, body), dtype=np.float32)
    trs_out = np.asarray(trs_base_mx + dt_final, dtype=np.float32)

    s_f_final = float(np.exp(np.clip(float(lf) * (1.0 if opt_focal_flag else 0.0), -0.32, 0.32)))
    focal_final = focal_init * s_f_final
    cam_shifts_out = cam_shifts_work.copy()
    cam_shifts_out[:, 2] += float((s_f_final - 1.0) * min(z_med_ref, -0.55))

    # Measure exact pinhole 2D reprojection error before vs after (body, hands, 7-pt face!)
    r_fin_w = bone_mats_to_world_mats(r_final_ba, orient_b2w)
    tfs_after = joint_transforms_world_from_rotation_matrices(j_bind_b, r_fin_w, trs_base_mx + dt_final, parents)
    jp_after = tfs_after[..., :3, 3]
    lf_zero = mx.array(0.0, dtype=mx.float32)
    uv_b_init = np.asarray(_project_uv(mx.take(mx.array(jp_init), body_j_mx, axis=1) + body_off_mx, lf_zero), dtype=np.float32)
    uv_b_after = np.asarray(_project_uv(mx.take(jp_after, body_j_mx, axis=1) + body_off_mx, lf), dtype=np.float32)
    uv_h_init = np.asarray(_project_uv(mx.take(mx.array(jp_init), hand_j_mx, axis=1), lf_zero), dtype=np.float32)
    uv_h_after = np.asarray(_project_uv(mx.take(jp_after, hand_j_mx, axis=1), lf), dtype=np.float32)
    p_face_init = mx.einsum("tij,mj->tmi", tfs_init[:, 5, :3, :3], face_off_mx) + tfs_init[:, 5, :3, 3][:, None, :]
    p_face_after = mx.einsum("tij,mj->tmi", tfs_after[:, 5, :3, :3], face_off_mx) + tfs_after[:, 5, :3, 3][:, None, :]
    uv_f_init = np.asarray(_project_uv(p_face_init, lf_zero), dtype=np.float32)
    uv_f_after = np.asarray(_project_uv(p_face_after, lf), dtype=np.float32)
    mx.eval(tfs_after)

    def _mean_px_err(uv_pred: np.ndarray, tgt_xy: np.ndarray, w_arr: np.ndarray) -> float:
        ok = w_arr > 0.25
        if not np.any(ok):
            return 0.0
        return float(np.linalg.norm(uv_pred - tgt_xy, axis=-1)[ok].mean())

    body_err_b = _mean_px_err(uv_b_init, tgts["body_xy"], tgts["body_w"])
    body_err_a = _mean_px_err(uv_b_after, tgts["body_xy"], tgts["body_w"])
    hand_err_b = _mean_px_err(uv_h_init, tgts["hand_xy"], tgts["hand_w"])
    hand_err_a = _mean_px_err(uv_h_after, tgts["hand_xy"], tgts["hand_w"])
    face_err_b = _mean_px_err(uv_f_init, tgts["face_xy"], tgts["face_w"])
    face_err_a = _mean_px_err(uv_f_after, tgts["face_xy"], tgts["face_w"])

    # Persist calibrated identity, rotations, translation, cleaned/tripod cam_shifts & calibrated lens FOV!
    out = base_asset.copy()
    k_skel = int(body.skeletal_pca_mapping.shape[0])
    out.skeleton_scales = identity_cur[:k_skel].copy()
    out.surface_identity = identity_cur[k_skel:].copy()
    out.rotations[:T] = rots_out_w
    out.translation[:T] = trs_out
    if out.camera_frame_shifts is not None and len(out.camera_frame_shifts) >= T:
        out.camera_frame_shifts[:T] = cam_shifts_out
    else:
        out.camera_frame_shifts = cam_shifts_out.copy()

    out_meta = dict(out.camera_meta or {})
    out_meta["is_static_tripod"] = is_static_tripod
    if opt_focal_flag:
        out_meta["focal"] = round(float(focal_final), 3)
        fit = str(out_meta.get("sensor_fit", "VERTICAL")).upper()
        ref_dim = float(obs.width if fit == "HORIZONTAL" else obs.height)
        out_meta["camera_angle"] = float(2.0 * math.atan(ref_dim / max(2.0 * focal_final, 1e-4)))
    out.camera_meta = out_meta

    fov_y_before = math.degrees(2.0 * math.atan(obs.height / max(2.0 * focal_init, 1e-4)))
    fov_y_after = math.degrees(2.0 * math.atan(obs.height / max(2.0 * focal_final, 1e-4)))
    report = {
        "applied": True,
        "version": "v2.1_unified_so3_focal_face6dof_siledge",
        "seconds": round(time.perf_counter() - t0, 2),
        "steps": steps,
        "body_reproj_px_before": round(body_err_b, 2),
        "body_reproj_px_after": round(body_err_a, 2),
        "hand_reproj_px_before": round(hand_err_b, 2),
        "hand_reproj_px_after": round(hand_err_a, 2),
        "face_reproj_px_before": round(face_err_b, 2),
        "face_reproj_px_after": round(face_err_a, 2),
        "focal_before_px": round(focal_init, 2),
        "focal_after_px": round(focal_final, 2),
        "fov_y_before_deg": round(fov_y_before, 2),
        "fov_y_after_deg": round(fov_y_after, 2),
        "is_static_tripod": is_static_tripod,
        "tripod_flow": tripod_info,
        "silhouette_shape": sil_report,
        "finger_stats": finger_stats,
    }
    out.metrics = {**out.metrics, "unified_solver_v2": report}
    if progress_cb:
        progress_cb(
            f"V2.1 统一全身求解完成 ({report['seconds']:.2f}s) | "
            f"身体 {body_err_b:.1f}->{body_err_a:.1f}px | 面部6DoF {face_err_b:.1f}->{face_err_a:.1f}px | "
            f"双手 {hand_err_b:.1f}->{hand_err_a:.1f}px | FOV {fov_y_before:.1f}°->{fov_y_after:.1f}° | tripod={is_static_tripod}"
        )
    return out, report
