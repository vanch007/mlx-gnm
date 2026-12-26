"""Unit tests for V2 Unified Whole-Body SO(3) + Pinhole Solver architecture."""

from __future__ import annotations

import mlx.core as mx
import numpy as np

from mlx_gnm.mocap.editor import GNMBodyMotionAsset
from mlx_gnm.mocap.observations import MocapObservations, compute_focal_from_camera_meta
from mlx_gnm.mocap.so3_mlx import (
    GNMAnatomicalROM,
    J_L_HAND,
    J_R_HAND,
    bone_mats_to_world_aa,
    bone_mats_to_world_mats,
    extract_zyx_euler_from_rotmat,
    so3_compose_right,
    world_aa_to_bone_mats,
)
from mlx_gnm.mocap.unified_solver import solve_whole_body_unified
from mlx_gnm.shape import GNMShapeMLX, JointRotationFrame
from mlx_gnm.shape.gnm_mlx import (
    axis_angle_to_rotation_matrix,
    joint_transforms_world_from_rotation_matrices,
)


def test_so3_fk_parity_and_zyx_decoupling() -> None:
    body = GNMShapeMLX.from_default_body(rotation_frame=JointRotationFrame.WORLD_ALIGNED)
    rng = np.random.default_rng(123)
    rots_w = mx.array(rng.normal(0.0, 0.35, (6, 64, 3)).astype(np.float32))
    trs = mx.array(rng.normal(0.0, 0.08, (6, 3)).astype(np.float32))
    jb = mx.broadcast_to(body.joint_positions_bind_pose(mx.zeros((body.identity_dim,)))[None], (6, 64, 3))

    tf_ref = body.joint_transforms_world(jb, rots_w, trs)
    r_ba = world_aa_to_bone_mats(rots_w, body)
    r_w = bone_mats_to_world_mats(r_ba, body.bone_aligned_template_joint_orientations)
    tf_mat = joint_transforms_world_from_rotation_matrices(jb, r_w, trs, body.joint_parent_indices)
    rots_roundtrip = bone_mats_to_world_aa(r_ba, body)
    tf_rt = body.joint_transforms_world(jb, rots_roundtrip, trs)
    mx.eval(tf_ref, tf_mat, tf_rt)

    assert float(mx.max(mx.abs(tf_ref - tf_mat))) < 1e-4
    assert float(mx.max(mx.abs(tf_ref - tf_rt))) < 1e-4

    # Verify decoupled Z-Y-X wrist extraction under large forearm pronation (120 deg) + wrist flexion (60 deg)
    rx_gt, ry_gt, rz_gt = 0.22, 1.05, 2.10
    r_test = (
        axis_angle_to_rotation_matrix(mx.array([[0.0, 0.0, rz_gt]]))
        @ axis_angle_to_rotation_matrix(mx.array([[0.0, ry_gt, 0.0]]))
        @ axis_angle_to_rotation_matrix(mx.array([[rx_gt, 0.0, 0.0]]))
    )
    rx, ry, rz = extract_zyx_euler_from_rotmat(r_test)
    mx.eval(rx, ry, rz)
    assert abs(float(rx[0]) - rx_gt) < 1e-4
    assert abs(float(ry[0]) - ry_gt) < 1e-4
    assert abs(float(rz[0]) - rz_gt) < 1e-4

    # Verify ROM loss penalizes sideways wrist deviation (X=1.0 rad) much harder than pronation (Z=1.5 rad)
    rom = GNMAnatomicalROM()
    eye64 = mx.broadcast_to(mx.eye(3, dtype=mx.float32), (1, 64, 3, 3))
    d_bad_dev = np.zeros((1, 64, 3), dtype=np.float32)
    d_bad_dev[0, J_L_HAND, 0] = 1.05  # ~60 deg broken sideways deviation!
    d_ok_pron = np.zeros((1, 64, 3), dtype=np.float32)
    d_ok_pron[0, J_L_HAND, 2] = 1.50  # ~86 deg normal forearm pronation!
    l_bad = rom.loss(so3_compose_right(eye64, mx.array(d_bad_dev)))
    l_ok = rom.loss(so3_compose_right(eye64, mx.array(d_ok_pron)))
    mx.eval(l_bad, l_ok)
    assert float(l_bad) > float(l_ok) * 5.0


def test_unified_solver_reduces_pinhole_error_and_respects_occlusion() -> None:
    body = GNMShapeMLX.from_default_body(rotation_frame=JointRotationFrame.WORLD_ALIGNED)
    T = 8
    mw, mh = 540.0, 960.0
    cam_meta = {"width": mw, "height": mh, "sensor_fit": "VERTICAL", "camera_angle": 0.8219448, "framing": "full"}
    _, _, focal = compute_focal_from_camera_meta(cam_meta)
    cam_shifts = np.repeat(np.array([[0.0, -1.0, -2.6]], dtype=np.float32), T, axis=0)

    # Construct a ground-truth raised left arm pose, then perturb initial pose and verify solver recovers it!
    gt_rots = np.zeros((T, 64, 3), dtype=np.float32)
    gt_rots[:, 32, 0] = -0.18  # natural left clavicle shrug
    gt_rots[:, 33, 0] = -0.75  # left shoulder raised
    gt_rots[:, 34, 1] = 0.85   # left elbow flexed
    gt_rots[:, 35, 1] = 0.55   # left wrist flexed
    gt_rots[:, 35, 2] = 0.70   # forearm pronated
    gt_rots_w = np.asarray(body.bone_aligned_to_world_aligned_rotations(mx.array(gt_rots)), dtype=np.float32)
    gt_trs = np.zeros((T, 3), dtype=np.float32)

    id0 = np.zeros((body.identity_dim,), dtype=np.float32)
    jb = mx.broadcast_to(body.joint_positions_bind_pose(mx.array(id0))[None], (T, 64, 3))
    tf_gt = body.joint_transforms_world(jb, mx.array(gt_rots_w), mx.array(gt_trs))
    mx.eval(tf_gt)
    jp_gt = np.asarray(tf_gt[..., :3, 3], dtype=np.float32)

    def _proj(pts):
        pc = pts + cam_shifts[:, None, :]
        d = np.clip(-pc[..., 2], 0.35, None)
        u = focal * (pc[..., 0] / d) + 0.5 * mw
        v = focal * (-pc[..., 1] / d) + 0.5 * mh
        return np.stack([u, v], axis=-1).astype(np.float32)

    uv_gt = _proj(jp_gt)  # (T, 64, 2)
    rtm_kpts = np.zeros((T, 133, 2), dtype=np.float32)
    rtm_scores = np.zeros((T, 133), dtype=np.float32)
    for gnm_j, rtm_j in ((6, 1), (7, 2), (33, 5), (9, 6), (34, 7), (10, 8), (35, 9), (11, 10), (60, 11), (56, 12)):
        rtm_kpts[:, rtm_j] = uv_gt[:, gnm_j]
        rtm_scores[:, rtm_j] = 0.92
    # Left hand fully visible, RIGHT hand occluded (score=0.05) -> right wrist must stay calm!
    hands_kpts = np.zeros((T, 2, 21, 2), dtype=np.float32)
    hands_scores = np.zeros((T, 2, 21), dtype=np.float32)
    hands_kpts[:, 0, 0] = uv_gt[:, 35]
    hands_kpts[:, 0, 1:21] = uv_gt[:, 36:56]
    hands_scores[:, 0, :] = 0.90
    hands_scores[:, 1, :] = 0.05  # occluded right hand!

    obs = MocapObservations(
        num_frames=T,
        width=mw,
        height=mh,
        focal=focal,
        fps=30.0,
        framing="full",
        camera_meta=cam_meta,
        cam_shifts=cam_shifts,
        rtm_kpts=rtm_kpts,
        rtm_scores=rtm_scores,
        hands_kpts=hands_kpts,
        hands_scores=hands_scores,
        seg_rows=np.full((T, 64, 3), -1.0, dtype=np.float32),
    )

    # Neutral perturbed starting asset
    init_asset = GNMBodyMotionAsset(
        skeleton_pca_z=np.zeros((61,), dtype=np.float32),
        skeleton_scales=np.zeros((61,), dtype=np.float32),
        surface_identity=np.zeros((body.identity_dim - 61,), dtype=np.float32),
        expression=np.zeros((T, 383), dtype=np.float32),
        rotations=np.zeros((T, 64, 3), dtype=np.float32),
        translation=np.zeros((T, 3), dtype=np.float32),
        fps=30.0,
        rotation_frame="world_aligned",
        camera_meta=cam_meta,
        camera_frame_shifts=cam_shifts,
    )

    solved, rep = solve_whole_body_unified(
        init_asset, obs, body=body, calibrate_silhouette_shape=False, steps=120, lr=0.04
    )
    assert rep["applied"] is True
    assert rep["body_reproj_px_after"] < rep["body_reproj_px_before"] * 0.35
    assert rep["hand_reproj_px_after"] < rep["hand_reproj_px_before"] * 0.35

    # Verify right wrist (occluded) did NOT twist crazily, and left wrist deviation stayed anatomical (<= 38 deg)!
    r_ba_m = world_aa_to_bone_mats(mx.array(solved.rotations), body)
    rx, _, _ = extract_zyx_euler_from_rotmat(r_ba_m)
    mx.eval(rx)
    rx_deg = np.degrees(np.asarray(rx))
    assert float(np.max(np.abs(rx_deg[:, J_L_HAND]))) < 38.0
    assert float(np.max(np.abs(rx_deg[:, J_R_HAND]))) < 15.0


def test_unified_solver_dct_rejects_high_freq_2d_jitter() -> None:
    """Inject +/-14px alternating-frame 15 Hz detector noise and verify DCT trajectory stays silky smooth."""
    from scipy.spatial.transform import Rotation

    body = GNMShapeMLX.from_default_body(rotation_frame=JointRotationFrame.WORLD_ALIGNED)
    T = 24
    mw, mh = 540.0, 960.0
    cam_meta = {"width": mw, "height": mh, "sensor_fit": "VERTICAL", "camera_angle": 0.8219448, "framing": "full"}
    _, _, focal = compute_focal_from_camera_meta(cam_meta)
    cam_shifts = np.repeat(np.array([[0.0, -1.0, -2.6]], dtype=np.float32), T, axis=0)

    # Smooth ground-truth left arm wave
    t_lin = np.linspace(0.0, 1.0, T, dtype=np.float32)
    gt_rots = np.zeros((T, 64, 3), dtype=np.float32)
    gt_rots[:, 33, 0] = -0.65 - 0.15 * np.sin(2.0 * np.pi * t_lin)
    gt_rots[:, 34, 1] = 0.75 + 0.15 * np.cos(2.0 * np.pi * t_lin)
    gt_rots[:, 35, 1] = 0.45
    gt_rots_w = np.asarray(body.bone_aligned_to_world_aligned_rotations(mx.array(gt_rots)), dtype=np.float32)
    jb = mx.broadcast_to(body.joint_positions_bind_pose(mx.zeros((body.identity_dim,)))[None], (T, 64, 3))
    tf_gt = body.joint_transforms_world(jb, mx.array(gt_rots_w), mx.zeros((T, 3), dtype=mx.float32))
    mx.eval(tf_gt)
    jp_gt = np.asarray(tf_gt[..., :3, 3], dtype=np.float32)

    pc = jp_gt + cam_shifts[:, None, :]
    d = np.clip(-pc[..., 2], 0.35, None)
    uv_gt = np.stack([focal * (pc[..., 0] / d) + 0.5 * mw, focal * (-pc[..., 1] / d) + 0.5 * mh], axis=-1).astype(np.float32)

    # Corrupt with severe +/-14px alternating-frame 15 Hz noise!
    sign_alt = np.where((np.arange(T) % 2) == 0, 1.0, -1.0)[:, None].astype(np.float32)
    rtm_kpts = np.zeros((T, 133, 2), dtype=np.float32)
    rtm_scores = np.zeros((T, 133), dtype=np.float32)
    for gnm_j, rtm_j in ((33, 5), (9, 6), (34, 7), (10, 8), (35, 9), (11, 10), (60, 11), (56, 12)):
        rtm_kpts[:, rtm_j] = uv_gt[:, gnm_j] + sign_alt * np.array([[14.0, -12.0]], dtype=np.float32)
        rtm_scores[:, rtm_j] = 0.90
    hands_kpts = np.zeros((T, 2, 21, 2), dtype=np.float32)
    hands_scores = np.zeros((T, 2, 21), dtype=np.float32)
    hands_kpts[:, 0, 0] = uv_gt[:, 35] + sign_alt * 14.0
    hands_kpts[:, 0, 1:21] = uv_gt[:, 36:56] + sign_alt[:, None, :] * 14.0
    hands_scores[:, 0, :] = 0.90

    obs = MocapObservations(
        num_frames=T, width=mw, height=mh, focal=focal, fps=30.0, framing="full",
        camera_meta=cam_meta, cam_shifts=cam_shifts,
        rtm_kpts=rtm_kpts, rtm_scores=rtm_scores,
        hands_kpts=hands_kpts, hands_scores=hands_scores,
        seg_rows=np.full((T, 64, 3), -1.0, dtype=np.float32),
    )
    init_asset = GNMBodyMotionAsset(
        skeleton_pca_z=np.zeros((61,), dtype=np.float32),
        skeleton_scales=np.zeros((61,), dtype=np.float32),
        surface_identity=np.zeros((body.identity_dim - 61,), dtype=np.float32),
        expression=np.zeros((T, 383), dtype=np.float32),
        rotations=np.zeros((T, 64, 3), dtype=np.float32),
        translation=np.zeros((T, 3), dtype=np.float32),
        fps=30.0, rotation_frame="world_aligned", camera_meta=cam_meta, camera_frame_shifts=cam_shifts,
    )
    solved, _ = solve_whole_body_unified(init_asset, obs, body=body, calibrate_silhouette_shape=False, steps=120)
    R = Rotation.from_rotvec(solved.rotations.reshape(-1, 3)).as_matrix().reshape(T, 64, 3, 3)
    R_rel = np.einsum("tjki,tjkl->tjil", R[:-1], R[1:])
    tr = np.clip((R_rel[..., 0, 0] + R_rel[..., 1, 1] + R_rel[..., 2, 2] - 1.0) * 0.5, -1.0, 1.0)
    ang_step = np.degrees(np.arccos(tr))
    assert float(np.percentile(ang_step, 95)) < 6.0
    assert float(np.max(ang_step)) < 15.0


def test_v21_face_6dof_anchors_and_torso_rings() -> None:
    """Verify V2.1 rigid 7-pt cranial anchors, 4x12 torso contour rings, and 6DoF head tracking."""
    from mlx_gnm.mocap.solver_targets import (
        FACE_KP_SPECS,
        extract_gnm_face_anchors_bind,
        extract_torso_contour_rings_bind,
    )

    body = GNMShapeMLX.from_default_body(rotation_frame=JointRotationFrame.WORLD_ALIGNED)
    v0 = np.asarray(body.template_vertex_positions, dtype=np.float32)
    j0 = np.asarray(body.template_joint_positions, dtype=np.float32)

    face_off = extract_gnm_face_anchors_bind(v0, j0, body)
    assert face_off.shape == (7, 3) and np.isfinite(face_off).all()
    # Nose tip must protrude +Z (> 10 cm) ahead of head joint; L/R outer eyes must be symmetric in X
    assert float(face_off[0, 2]) > 0.10
    assert abs(float(face_off[3, 0] + face_off[5, 0])) < 0.005

    rings, hw = extract_torso_contour_rings_bind(v0, j0, body, n_angles=12)
    assert rings.shape == (4, 12, 3) and np.isfinite(rings).all()
    assert hw.shape == (4,) and float(hw.min()) > 0.10 and float(hw.max()) < 0.28

    # Synthetic 16-frame head yaw (+22 deg) + pitch (-15 deg): verify V2.1 recovers 6DoF head tightly!
    T = 16
    mw, mh = 540.0, 960.0
    cam_meta = {"width": mw, "height": mh, "sensor_fit": "VERTICAL", "camera_angle": 0.8219448, "framing": "half"}
    _, _, focal = compute_focal_from_camera_meta(cam_meta)
    cam_shifts = np.repeat(np.array([[0.0, -1.45, -1.35]], dtype=np.float32), T, axis=0)

    gt_ba = np.zeros((T, 64, 3), dtype=np.float32)
    gt_ba[:, 5, 2] = 0.36   # head yaw
    gt_ba[:, 5, 0] = -0.24  # head pitch
    gt_w = np.asarray(body.bone_aligned_to_world_aligned_rotations(mx.array(gt_ba)), dtype=np.float32)
    jb = mx.broadcast_to(body.joint_positions_bind_pose(mx.zeros((body.identity_dim,)))[None], (T, 64, 3))
    tf_gt = body.joint_transforms_world(jb, mx.array(gt_w), mx.zeros((T, 3), dtype=mx.float32))
    mx.eval(tf_gt)
    R_h = np.asarray(tf_gt[:, 5, :3, :3], dtype=np.float32)
    p_h = np.asarray(tf_gt[:, 5, :3, 3], dtype=np.float32)
    p_face_gt = np.einsum("tij,mj->tmi", R_h, face_off) + p_h[:, None, :] + cam_shifts[:, None, :]
    d = np.clip(-p_face_gt[..., 2], 0.35, None)
    uv_f = np.stack([focal * (p_face_gt[..., 0] / d) + 0.5 * mw, focal * (-p_face_gt[..., 1] / d) + 0.5 * mh], axis=-1)

    rtm_kpts = np.zeros((T, 133, 2), dtype=np.float32)
    rtm_scores = np.zeros((T, 133), dtype=np.float32)
    for fi, (ridx, _) in enumerate(FACE_KP_SPECS):
        rtm_kpts[:, ridx] = uv_f[:, fi]
        rtm_scores[:, ridx] = 0.95

    obs = MocapObservations(
        num_frames=T, width=mw, height=mh, focal=focal, fps=30.0, framing="half",
        camera_meta=cam_meta, cam_shifts=cam_shifts,
        rtm_kpts=rtm_kpts, rtm_scores=rtm_scores,
        hands_kpts=np.zeros((T, 2, 21, 2), dtype=np.float32),
        hands_scores=np.zeros((T, 2, 21), dtype=np.float32),
        seg_rows=np.full((T, 64, 3), -1.0, dtype=np.float32),
    )
    init_asset = GNMBodyMotionAsset(
        skeleton_pca_z=np.zeros((61,), dtype=np.float32),
        skeleton_scales=np.zeros((61,), dtype=np.float32),
        surface_identity=np.zeros((body.identity_dim - 61,), dtype=np.float32),
        expression=np.zeros((T, 383), dtype=np.float32),
        rotations=np.zeros((T, 64, 3), dtype=np.float32),
        translation=np.zeros((T, 3), dtype=np.float32),
        fps=30.0, rotation_frame="world_aligned", camera_meta=cam_meta, camera_frame_shifts=cam_shifts,
    )
    _, rep = solve_whole_body_unified(
        init_asset, obs, body=body, calibrate_silhouette_shape=False, optimize_focal=False, detect_tripod=False, steps=100, lr=0.04
    )
    assert rep["face_reproj_px_before"] > 12.0
    assert rep["face_reproj_px_after"] < rep["face_reproj_px_before"] * 0.30, f"6DoF face failed to converge: {rep}"
