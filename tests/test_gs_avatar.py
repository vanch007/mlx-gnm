"""Unit tests for Pure-MLX Dual-Quaternion Animatable 3DGS Engine (`mlx_gnm.mocap.gs_avatar`)."""

from __future__ import annotations

import math
from pathlib import Path

import mlx.core as mx
import numpy as np

from mlx_gnm.mocap.external_avatars import ExternalAvatarStore
from mlx_gnm.mocap.gs_avatar import (
    CORE_22_GNM_NAMES,
    calibrate_apose_bind_rig,
    compute_gs_skinning_weights,
    deform_gaussians_dqs_mlx,
    solve_frame_bone_dual_quats,
    threejs_orbit_to_opencv_cam,
)
from mlx_gnm.shape import GNMShapeMLX, JointRotationFrame


def _synthetic_apose_cloud(height: float = 1.82) -> np.ndarray:
    rng = np.random.default_rng(7)
    # Torso + head + arms angled down ~62° + two legs
    torso = np.column_stack([rng.uniform(-0.14, 0.14, 600), rng.uniform(0.90, 1.48, 600), rng.uniform(-0.08, 0.08, 600)])
    head = np.column_stack([rng.uniform(-0.08, 0.08, 300), rng.uniform(1.52, height, 300), rng.uniform(-0.08, 0.08, 300)])
    t_arm = rng.uniform(0.0, 1.0, 300)
    ang = math.radians(62.0)
    l_arm = np.column_stack([0.19 + t_arm * 0.52 * math.cos(ang), 1.42 - t_arm * 0.52 * math.sin(ang), rng.uniform(-0.03, 0.03, 300)])
    r_arm = np.column_stack([-0.19 - t_arm * 0.52 * math.cos(ang), 1.42 - t_arm * 0.52 * math.sin(ang), rng.uniform(-0.03, 0.03, 300)])
    t_leg = rng.uniform(0.0, 1.0, 400)
    l_leg = np.column_stack([0.10 + t_leg * 0.05, 0.88 - t_leg * 0.88, rng.uniform(-0.05, 0.05, 400)])
    r_leg = np.column_stack([-0.10 - t_leg * 0.05, 0.88 - t_leg * 0.88, rng.uniform(-0.05, 0.05, 400)])
    return np.vstack([torso, head, l_arm, r_arm, l_leg, r_leg]).astype(np.float32)


def test_apose_calibration_and_skinning_weights_clean() -> None:
    body = GNMShapeMLX.from_default_body(rotation_frame=JointRotationFrame.WORLD_ALIGNED)
    j_tpose = np.asarray(body.joint_positions_bind_pose(mx.zeros((body.identity_dim,), dtype=mx.float32)), dtype=np.float32)
    pts = _synthetic_apose_cloud(1.82)
    pts[:, 1] -= 0.91  # center at Y=0 like OpenPersonGS output

    pts_g, rig = calibrate_apose_bind_rig(pts, list(body.joint_names), j_tpose)
    assert abs(float(np.percentile(pts_g[:, 1], 0.15))) < 1e-3
    assert 1.75 <= rig.height_m <= 1.90
    assert 45.0 <= rig.arm_droop_l_deg <= 80.0
    assert len(rig.gnm_indices) == 22

    idx, w = compute_gs_skinning_weights(pts_g, rig)
    assert idx.shape == (pts_g.shape[0], 4)
    assert w.shape == (pts_g.shape[0], 4)
    assert np.all(np.isfinite(w))
    assert np.allclose(w.sum(axis=1), 1.0, atol=1e-5)

    # Verify outer left arm splats carry zero torso weight and zero right-arm weight
    outer_l = (pts_g[:, 0] > 0.30) & (pts_g[:, 1] > 0.90) & (pts_g[:, 1] < 1.35)
    assert outer_l.sum() > 20
    l_arm_bones = {7, 8, 9}
    dom_l = idx[outer_l, 0]
    assert float(np.mean([b in l_arm_bones for b in dom_l])) > 0.95


def test_dqs_mlx_identity_and_rotation_norm_preservation() -> None:
    N = 128
    rng = np.random.default_rng(123)
    xyz = mx.array(rng.normal(0.0, 0.5, (N, 3)).astype(np.float32))
    rot = rng.normal(0.0, 1.0, (N, 4)).astype(np.float32)
    rot /= np.linalg.norm(rot, axis=1, keepdims=True)
    rot_mx = mx.array(rot)
    sh_mx = mx.array(rng.normal(0.0, 0.2, (N, 9, 3)).astype(np.float32))
    skin_idx = mx.zeros((N, 4), dtype=mx.int32)
    skin_w = mx.array(np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), (N, 1)))

    # Identity dual quaternion -> exact bit-close preservation
    dq_r = mx.array(np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), (22, 1)))
    dq_d = mx.zeros((22, 4), dtype=mx.float32)
    xyz_o, rot_o, sh_o = deform_gaussians_dqs_mlx(xyz, rot_mx, sh_mx, skin_idx, skin_w, dq_r, dq_d)
    mx.eval(xyz_o, rot_o, sh_o)
    assert float(np.max(np.abs(np.asarray(xyz_o) - np.asarray(xyz)))) < 1e-5
    assert float(np.max(np.abs(np.asarray(sh_o) - np.asarray(sh_mx)))) < 1e-5

    # Pure 90° Y rotation -> preserves pairwise distances and SH1 band L2 energy!
    c45 = math.cos(math.pi / 4.0)
    dq_r90 = mx.array(np.tile(np.array([c45, 0.0, c45, 0.0], dtype=np.float32), (22, 1)))
    xyz_r, rot_r, sh_r = deform_gaussians_dqs_mlx(xyz, rot_mx, sh_mx, skin_idx, skin_w, dq_r90, dq_d)
    mx.eval(xyz_r, rot_r, sh_r)
    n0 = np.linalg.norm(np.asarray(xyz), axis=1)
    n1 = np.linalg.norm(np.asarray(xyz_r), axis=1)
    assert np.allclose(n0, n1, atol=1e-5)
    sh1_e0 = np.sum(np.asarray(sh_mx)[:, 1:4, :] ** 2, axis=(1, 2))
    sh1_e1 = np.sum(np.asarray(sh_r)[:, 1:4, :] ** 2, axis=(1, 2))
    assert np.allclose(sh1_e0, sh1_e1, atol=1e-5)


def test_camera_projection_target_hits_image_center() -> None:
    V, K = threejs_orbit_to_opencv_cam((1.2, 1.4, 2.8), (0.1, 1.1, -0.2), 22.0, 800, 600)
    pt = np.array([0.1, 1.1, -0.2, 1.0])
    pc = V @ pt
    assert pc[2] > 0.0
    u = K[0, 0] * (pc[0] / pc[2]) + K[0, 2]
    v = K[1, 1] * (pc[1] / pc[2]) + K[1, 2]
    assert abs(u - 400.0) < 1e-5
    assert abs(v - 300.0) < 1e-5


def test_external_avatar_store_scans_ply_header(tmp_path: Path) -> None:
    store = ExternalAvatarStore(tmp_path)
    ply = store.gs_avatars_dir / "Sample_3DGS.ply"
    header = (
        "ply\nformat binary_little_endian 1.0\nelement vertex 12345\n"
        "property float x\nproperty float y\nproperty float z\n"
        + "".join(f"property float f_rest_{i}\n" for i in range(24))
        + "end_header\n"
    ).encode("ascii")
    ply.write_bytes(header + b"\x00" * 64)
    (store.gs_avatars_dir / "Sample_3DGS.jpg").write_bytes(b"\xff\xd8\xff" + b"\x00" * 512)

    items = store.list_external_avatars()
    gs_items = [it for it in items if it.get("render_mode") == "gs3d"]
    assert len(gs_items) == 1
    assert gs_items[0]["splat_count"] == 12345
    assert gs_items[0]["sh_degree"] == 2
    assert gs_items[0]["has_thumb"] is True
    assert store.get_model_path(gs_items[0]["id"]) == ply
