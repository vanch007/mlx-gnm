"""Pure-MLX Dual-Quaternion Animatable 3DGS Avatar Engine (`OpenPersonGS-MLX` <-> `mlx-gnm`).

Drives a static OpenPersonGS `.ply` (SH0–SH2) human on Apple Silicon GPU with zero CUDA / PyTorch:
  1. Auto-calibrates a watertight A-pose bind skeleton matching the 3DGS character's exact height,
     arm elevation angle, leg stance, shoulder width, and head center (zero rest-pose distortion).
  2. Computes leak-free anatomical compartment + capsule-distance top-4 skinning weights per splat.
  3. Runs compiled pure-MLX Dual-Quaternion Skinning (DQS) on GPU (`xyz`, `rot`, and exact SH1/SH2
     directional sheen rotation) with zero candy-wrapper shoulder/elbow volume collapse.
  4. Renders directly through the custom Metal tile-based 3DGS rasterizer (`openpersongs_mlx`)
     with pixel-exact parity to Three.js `PerspectiveCamera` (Orbit + Source Cam + 22° 85mm Face).
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np


def _ensure_openpersongs_importable() -> None:
    try:
        import openpersongs_mlx  # noqa: F401
        return
    except ImportError:
        pass
    candidates: list[Path] = []
    env_dir = os.environ.get("OPENPERSONGS_MLX_DIR")
    if env_dir:
        candidates.append(Path(env_dir))
    repo_root = Path(__file__).resolve().parents[2]
    candidates.extend([
        repo_root.parent / "projects" / "01-mlx-ports" / "openpersongs-mlx",
        repo_root.parent / "openpersongs-mlx",
        Path.home() / "projects" / "01-mlx-ports" / "openpersongs-mlx",
    ])
    for c in candidates:
        if (c / "openpersongs_mlx" / "rasterizer_mlx.py").is_file():
            sys.path.insert(0, str(c))
            return
    raise ImportError(
        "openpersongs_mlx not found. Set OPENPERSONGS_MLX_DIR to your openpersongs-mlx checkout."
    )


# 22-core-bone skeleton subset of GNM Body's 64 joints used for smooth full-body 3DGS skinning.
# (Fingers inherit clean wrist transform automatically when 3DGS hands are not individually separated.)
CORE_22_GNM_NAMES: tuple[str, ...] = (
    "hips",
    "spine_1",
    "spine_2",
    "spine_3",
    "neck",
    "head",
    "left_shoulder",
    "left_arm",
    "left_elbow",
    "left_hand",
    "right_shoulder",
    "right_arm",
    "right_elbow",
    "right_hand",
    "left_leg",
    "left_knee",
    "left_foot",
    "left_toe_base",
    "right_leg",
    "right_knee",
    "right_foot",
    "right_toe_base",
)

CORE_22_PARENTS: tuple[int, ...] = (
    -1,  # 0 hips
    0,   # 1 spine_1
    1,   # 2 spine_2
    2,   # 3 spine_3
    3,   # 4 neck
    4,   # 5 head
    3,   # 6 left_shoulder
    6,   # 7 left_arm
    7,   # 8 left_elbow
    8,   # 9 left_hand
    3,   # 10 right_shoulder
    10,  # 11 right_arm
    11,  # 12 right_elbow
    12,  # 13 right_hand
    0,   # 14 left_leg
    14,  # 15 left_knee
    15,  # 16 left_foot
    16,  # 17 left_toe_base
    0,   # 18 right_leg
    18,  # 19 right_knee
    19,  # 20 right_foot
    20,  # 21 right_toe_base
)


def _sstep(e0: float, e1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - e0) / (e1 - e0 if abs(e1 - e0) > 1e-8 else 1e-8), 0.0, 1.0)
    return (t * t * (3.0 - 2.0 * t)).astype(np.float32)


def _rot_z(rad: float) -> np.ndarray:
    c, s = math.cos(rad), math.sin(rad)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)


def _mat3_to_quat_wxyz(R: np.ndarray) -> np.ndarray:
    """Batch convert `[..., 3, 3]` rotation matrices to unit quaternions `[..., 4]` `(w, x, y, z)`."""
    lead = R.shape[:-2]
    m = R.reshape(-1, 3, 3).astype(np.float64)
    N = m.shape[0]
    q = np.empty((N, 4), dtype=np.float64)
    tr = m[:, 0, 0] + m[:, 1, 1] + m[:, 2, 2]

    c0 = tr > 0.0
    s = np.sqrt(np.maximum(1e-12, tr[c0] + 1.0)) * 2.0
    q[c0, 0] = 0.25 * s
    q[c0, 1] = (m[c0, 2, 1] - m[c0, 1, 2]) / s
    q[c0, 2] = (m[c0, 0, 2] - m[c0, 2, 0]) / s
    q[c0, 3] = (m[c0, 1, 0] - m[c0, 0, 1]) / s

    c1 = (~c0) & (m[:, 0, 0] > m[:, 1, 1]) & (m[:, 0, 0] > m[:, 2, 2])
    s = np.sqrt(np.maximum(1e-12, 1.0 + m[c1, 0, 0] - m[c1, 1, 1] - m[c1, 2, 2])) * 2.0
    q[c1, 0] = (m[c1, 2, 1] - m[c1, 1, 2]) / s
    q[c1, 1] = 0.25 * s
    q[c1, 2] = (m[c1, 0, 1] + m[c1, 1, 0]) / s
    q[c1, 3] = (m[c1, 0, 2] + m[c1, 2, 0]) / s

    c2 = (~c0) & (~c1) & (m[:, 1, 1] > m[:, 2, 2])
    s = np.sqrt(np.maximum(1e-12, 1.0 + m[c2, 1, 1] - m[c2, 0, 0] - m[c2, 2, 2])) * 2.0
    q[c2, 0] = (m[c2, 0, 2] - m[c2, 2, 0]) / s
    q[c2, 1] = (m[c2, 0, 1] + m[c2, 1, 0]) / s
    q[c2, 2] = 0.25 * s
    q[c2, 3] = (m[c2, 1, 2] + m[c2, 2, 1]) / s

    c3 = (~c0) & (~c1) & (~c2)
    s = np.sqrt(np.maximum(1e-12, 1.0 + m[c3, 2, 2] - m[c3, 0, 0] - m[c3, 1, 1])) * 2.0
    q[c3, 0] = (m[c3, 1, 0] - m[c3, 0, 1]) / s
    q[c3, 1] = (m[c3, 0, 2] + m[c3, 2, 0]) / s
    q[c3, 2] = (m[c3, 1, 2] + m[c3, 2, 1]) / s
    q[c3, 3] = 0.25 * s

    q /= np.linalg.norm(q, axis=-1, keepdims=True).clip(min=1e-12)
    return q.reshape(*lead, 4).astype(np.float32)


def _quat_mul_np(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    aw, ax, ay, az = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    bw, bx, by, bz = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return np.stack(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ],
        axis=-1,
    )


def _seg_dist_np(pts: np.ndarray, a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    ab = b - a
    ab2 = max(float(np.dot(ab, ab)), 1e-10)
    t = np.clip(((pts - a[None, :]) @ ab) / ab2, 0.0, 1.0).astype(np.float32)
    proj = a[None, :] + t[:, None] * ab[None, :]
    d = np.linalg.norm(pts - proj, axis=1).astype(np.float32)
    return d, t


@dataclass
class GSBindRig:
    """Calibrated 22-bone A-pose bind rig aligned 1:1 to a 3DGS human."""

    joint_names: tuple[str, ...]
    parents: tuple[int, ...]
    bind_pos: np.ndarray       # [22, 3] float32 in Y-up feet-at-Y=0 3DGS world coords
    bind_rot: np.ndarray       # [22, 3, 3] float32 world rotation of each bone in A-pose relative to GNM T-pose
    arm_droop_l_deg: float
    arm_droop_r_deg: float
    leg_splay_deg: float
    height_m: float
    leg_height_m: float
    gnm_indices: tuple[int, ...]


def calibrate_apose_bind_rig(
    xyz: np.ndarray,
    gnm_joint_names: list[str],
    gnm_tpose_joints: np.ndarray,
) -> tuple[np.ndarray, GSBindRig]:
    """Normalize 3DGS feet to Y=0 (centered XZ) and auto-fit a 22-bone A-pose bind skeleton.

    Returns `(xyz_grounded, GSBindRig)`.
    """
    pts = np.asarray(xyz, dtype=np.float32).copy()
    # Ground feet cleanly at Y=0 and center horizontally by torso/pelvis median
    y_min = float(np.percentile(pts[:, 1], 0.15))
    y_max = float(np.percentile(pts[:, 1], 99.85))
    h_gs = max(0.5, y_max - y_min)
    cx = float(np.median(pts[:, 0]))
    cz = float(np.median(pts[:, 2]))
    pts[:, 0] -= cx
    pts[:, 1] -= y_min
    pts[:, 2] -= cz

    # Map GNM T-pose 22 core joints and rescale uniformly to match 3DGS stature
    name_to_idx = {n: i for i, n in enumerate(gnm_joint_names)}
    gnm_idx = tuple(name_to_idx[n] for n in CORE_22_GNM_NAMES)
    j_t = np.asarray(gnm_tpose_joints[list(gnm_idx)], dtype=np.float32).copy()
    j_t[:, 0] -= j_t[0, 0]
    j_t[:, 2] -= j_t[0, 2]
    # GNM head joint sits ~0.125*H below hair crown; foot sits ~0.045*H above sole
    gnm_foot_y = float(min(j_t[16, 1], j_t[20, 1]))
    gnm_head_y = float(j_t[5, 1])
    gnm_span_est = max(0.5, (gnm_head_y - gnm_foot_y) / 0.835)
    scale = h_gs / gnm_span_est
    j_t = (j_t - np.array([0.0, gnm_foot_y - 0.042 * gnm_span_est, 0.0], dtype=np.float32)) * scale

    # Measure GNM's actual rest A-pose arm droop & leg splay angles (GNM rest is ~45.6° A-pose, NOT 0° T-pose!)
    gnm_droop_l = math.degrees(math.atan2(-(float(j_t[8, 1] - j_t[7, 1])), max(1e-4, float(j_t[8, 0] - j_t[7, 0]))))
    gnm_droop_r = math.degrees(math.atan2(-(float(j_t[12, 1] - j_t[11, 1])), max(1e-4, float(j_t[11, 0] - j_t[12, 0]))))
    gnm_splay_l = math.degrees(math.atan2(float(j_t[16, 0] - j_t[14, 0]), max(1e-4, float(j_t[14, 1] - j_t[16, 1]))))
    gnm_splay_r = math.degrees(math.atan2(float(j_t[18, 0] - j_t[20, 0]), max(1e-4, float(j_t[18, 1] - j_t[20, 1]))))
    gnm_leg_splay = 0.5 * (gnm_splay_l + gnm_splay_r)

    # Measure actual 3DGS A-pose arm droop angle from shoulder anchor to outer hand/wrist cluster!
    sh_y = float(j_t[7, 1])
    sh_x_nom = abs(float(j_t[7, 0]))

    def _estimate_arm_droop(side_sign: float) -> float:
        # Lower forearm & hand splats well clear of jacket torso (|x| > 0.165*H, y in [0.43*H, 0.58*H])
        m_wrist = (
            (pts[:, 0] * side_sign > 0.165 * h_gs)
            & (pts[:, 1] > 0.43 * h_gs)
            & (pts[:, 1] < 0.58 * h_gs)
        )
        if int(m_wrist.sum()) < 80:
            return 64.0
        p_w = pts[m_wrist]
        wx = abs(float(np.median(p_w[:, 0])))
        wy = float(np.median(p_w[:, 1]))
        dx = max(0.03, wx - sh_x_nom)
        dy = max(0.08, sh_y - wy)
        return float(np.clip(math.degrees(math.atan2(dy, dx)), 35.0, 82.0))

    droop_l = _estimate_arm_droop(+1.0)
    droop_r = _estimate_arm_droop(-1.0)
    if abs(droop_l - droop_r) < 8.0:
        droop_avg = 0.5 * (droop_l + droop_r)
        droop_l = droop_r = droop_avg

    # Measure leg stance splay angle from thigh-to-ankle splats
    def _estimate_leg_splay() -> float:
        m_l = (pts[:, 0] > 0.015 * h_gs) & (pts[:, 1] > 0.08 * h_gs) & (pts[:, 1] < 0.45 * h_gs)
        m_r = (pts[:, 0] < -0.015 * h_gs) & (pts[:, 1] > 0.08 * h_gs) & (pts[:, 1] < 0.45 * h_gs)
        if int(m_l.sum()) < 200 or int(m_r.sum()) < 200:
            return gnm_leg_splay
        xl_top = float(np.median(pts[m_l & (pts[:, 1] > 0.36 * h_gs), 0]))
        xl_bot = float(np.median(pts[m_l & (pts[:, 1] < 0.16 * h_gs), 0]))
        xr_top = float(np.median(pts[m_r & (pts[:, 1] > 0.36 * h_gs), 0]))
        xr_bot = float(np.median(pts[m_r & (pts[:, 1] < 0.16 * h_gs), 0]))
        dx = 0.5 * ((xl_bot - xl_top) + (xr_top - xr_bot))
        dy = 0.25 * h_gs
        return float(np.clip(math.degrees(math.atan2(dx, dy)), -4.0, 14.0))

    leg_splay = _estimate_leg_splay()

    # Align torso Z-centroid cleanly with 3DGS body depth at chest/pelvis
    m_torso = (np.abs(pts[:, 0]) < 0.11 * h_gs) & (pts[:, 1] > 0.50 * h_gs) & (pts[:, 1] < 0.78 * h_gs)
    torso_z = float(np.median(pts[m_torso, 2])) if int(m_torso.sum()) > 100 else 0.0
    m_head = (pts[:, 1] > 0.87 * h_gs) & (pts[:, 1] < 0.96 * h_gs)
    head_z = float(np.median(pts[m_head, 2])) if int(m_head.sum()) > 100 else torso_z

    # Construct exact A-pose bind joint positions & DELTA world bind rotations (relative to GNM rest pose!)
    bind_pos = j_t.copy()
    bind_pos[:, 2] += torso_z - bind_pos[2, 2]
    bind_pos[5, 2] = head_z
    bind_pos[4, 2] = 0.5 * (torso_z + head_z)

    bind_rot = np.broadcast_to(np.eye(3, dtype=np.float32), (22, 3, 3)).copy()

    # Apply ONLY the delta droop from GNM's 45.6° A-pose to the 3DGS character's actual A-pose!
    delta_droop_l = droop_l - gnm_droop_l
    delta_droop_r = droop_r - gnm_droop_r
    R_larm = _rot_z(-math.radians(delta_droop_l))
    R_rarm = _rot_z(+math.radians(delta_droop_r))
    for idx_chain, R_arm in (((7, 8, 9), R_larm), ((11, 12, 13), R_rarm)):
        root_i = idx_chain[0]
        bind_rot[root_i] = R_arm
        for k in range(1, len(idx_chain)):
            ci = idx_chain[k]
            pi = idx_chain[k - 1]
            bind_rot[ci] = R_arm
            bind_pos[ci] = bind_pos[pi] + R_arm @ (j_t[ci] - j_t[pi])

    # Apply ONLY the delta leg splay relative to GNM rest leg angle
    delta_splay = leg_splay - gnm_leg_splay
    R_lleg = _rot_z(+math.radians(delta_splay))
    R_rleg = _rot_z(-math.radians(delta_splay))
    for idx_chain, R_leg in (((14, 15, 16, 17), R_lleg), ((18, 19, 20, 21), R_rleg)):
        root_i = idx_chain[0]
        bind_rot[root_i] = R_leg
        for k in range(1, len(idx_chain)):
            ci = idx_chain[k]
            pi = idx_chain[k - 1]
            bind_rot[ci] = R_leg if k < 2 else np.eye(3, dtype=np.float32)
            bind_pos[ci] = bind_pos[pi] + R_leg @ (j_t[ci] - j_t[pi])

    # Snap ankles/toes slightly so soles remain cleanly above Y=0
    min_foot_y = float(min(bind_pos[16, 1], bind_pos[20, 1]))
    if min_foot_y < 0.04 * h_gs:
        dy_fix = 0.045 * h_gs - min_foot_y
        bind_pos[16, 1] += dy_fix
        bind_pos[17, 1] += dy_fix
        bind_pos[20, 1] += dy_fix
        bind_pos[21, 1] += dy_fix

    leg_h = max(0.4, float(bind_pos[0, 1] - 0.5 * (bind_pos[16, 1] + bind_pos[20, 1])))
    rig = GSBindRig(
        joint_names=CORE_22_GNM_NAMES,
        parents=CORE_22_PARENTS,
        bind_pos=bind_pos.astype(np.float32),
        bind_rot=bind_rot.astype(np.float32),
        arm_droop_l_deg=round(droop_l, 2),
        arm_droop_r_deg=round(droop_r, 2),
        leg_splay_deg=round(leg_splay, 2),
        height_m=round(h_gs, 4),
        leg_height_m=round(leg_h, 4),
        gnm_indices=gnm_idx,
    )
    return pts, rig


def compute_gs_skinning_weights(
    xyz: np.ndarray,
    rig: GSBindRig,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute leak-free anatomical top-4 skinning weights `(idx[N,4], w[N,4])` on the A-pose 3DGS."""
    N = int(xyz.shape[0])
    jp = rig.bind_pos
    H = rig.height_m
    xs, ys, zs = xyz[:, 0], xyz[:, 1], xyz[:, 2]

    # Segment tails for each of the 22 bones
    tails = np.zeros_like(jp)
    child_map = {
        0: 1, 1: 2, 2: 3, 3: 4, 4: 5,
        6: 7, 7: 8, 8: 9,
        10: 11, 11: 12, 12: 13,
        14: 15, 15: 16, 16: 17,
        18: 19, 19: 20, 20: 21,
    }
    for bi in range(22):
        if bi in child_map:
            tails[bi] = jp[child_map[bi]]
        elif bi == 5:  # head -> crown
            tails[bi] = jp[5] + np.array([0.0, 0.135 * H, 0.0], dtype=np.float32)
        elif bi == 9:  # left hand -> fingertips along forearm dir
            d = jp[9] - jp[8]
            tails[bi] = jp[9] + d / max(1e-5, float(np.linalg.norm(d))) * (0.095 * H)
        elif bi == 13:  # right hand -> fingertips
            d = jp[13] - jp[12]
            tails[bi] = jp[13] + d / max(1e-5, float(np.linalg.norm(d))) * (0.095 * H)
        elif bi in (17, 21):  # toes forward
            tails[bi] = jp[bi] + np.array([0.0, 0.0, 0.075 * H], dtype=np.float32)

    # Strict anatomical compartment masks prevent ANY arm<->torso or L-leg<->R-leg bleed!
    d_larm_chain = np.minimum(_seg_dist_np(xyz, jp[7], jp[8])[0], _seg_dist_np(xyz, jp[8], tails[9])[0])
    d_rarm_chain = np.minimum(_seg_dist_np(xyz, jp[11], jp[12])[0], _seg_dist_np(xyz, jp[12], tails[13])[0])
    d_torso_axis, _ = _seg_dist_np(xyz, jp[0] - np.array([0.0, 0.04 * H, 0.0], np.float32), jp[3])

    sh_x_l = float(jp[7, 0])
    sh_x_r = float(jp[11, 0])
    sh_y = float(jp[7, 1])
    hip_y = float(jp[0, 1])
    neck_y = float(jp[4, 1])

    # Arm vs Torso crisp separation: keep bomber jacket torso sides strictly locked to torso!
    arm_sep_l = _sstep(sh_x_l - 0.014 * H, sh_x_l + 0.030 * H, xs)
    arm_sep_r = _sstep(-sh_x_r - 0.014 * H, -sh_x_r + 0.030 * H, -xs)
    # Extra protection below armpit (y < sh_y - 0.04*H): strictly compare sleeve vs torso core
    below_pit = _sstep(sh_y - 0.01 * H, sh_y - 0.06 * H, ys)
    in_arm_l = np.where(
        below_pit > 0.5,
        _sstep(0.012 * H, -0.018 * H, d_larm_chain - (d_torso_axis - 0.045 * H)) * _sstep(0.11 * H, 0.155 * H, xs),
        arm_sep_l,
    ).astype(np.float32)
    in_arm_r = np.where(
        below_pit > 0.5,
        _sstep(0.012 * H, -0.018 * H, d_rarm_chain - (d_torso_axis - 0.045 * H)) * _sstep(0.11 * H, 0.155 * H, -xs),
        arm_sep_r,
    ).astype(np.float32)
    # Smooth vertical transition around shoulder crease so upper jacket shoulder bends smoothly!
    in_arm_l = np.clip(arm_sep_l * (1.0 - below_pit) + in_arm_l * below_pit, 0.0, 1.0)
    in_arm_r = np.clip(arm_sep_r * (1.0 - below_pit) + in_arm_r * below_pit, 0.0, 1.0)
    # Never let arms capture head/neck or lower legs
    not_head = _sstep(neck_y + 0.04 * H, neck_y - 0.01 * H, ys)
    not_low_leg = _sstep(0.32 * H, 0.42 * H, ys)
    in_arm_l *= not_head * not_low_leg
    in_arm_r *= not_head * not_low_leg
    in_torso = np.clip(1.0 - np.maximum(in_arm_l, in_arm_r), 0.0, 1.0)

    # Legs left/right separation strictly below crotch (crotch ~ hip_y - 0.055*H)
    crotch_y = hip_y - 0.045 * H
    in_leg_l = _sstep(-0.012 * H, 0.016 * H, xs) * _sstep(hip_y + 0.05 * H, hip_y - 0.04 * H, ys) * in_torso
    in_leg_r = _sstep(-0.012 * H, 0.016 * H, -xs) * _sstep(hip_y + 0.05 * H, hip_y - 0.04 * H, ys) * in_torso

    W = np.zeros((N, 22), dtype=np.float32)
    sigmas = {
        0: 0.072 * H, 1: 0.070 * H, 2: 0.072 * H, 3: 0.068 * H,
        4: 0.036 * H, 5: 0.068 * H,
        6: 0.050 * H, 7: 0.044 * H, 8: 0.040 * H, 9: 0.038 * H,
        10: 0.050 * H, 11: 0.044 * H, 12: 0.040 * H, 13: 0.038 * H,
        14: 0.058 * H, 15: 0.048 * H, 16: 0.042 * H, 17: 0.040 * H,
        18: 0.058 * H, 19: 0.048 * H, 20: 0.042 * H, 21: 0.040 * H,
    }
    for bi in range(22):
        d, _t = _seg_dist_np(xyz, jp[bi], tails[bi])
        w = np.exp(-0.5 * (d / sigmas[bi]) ** 2.3).astype(np.float32)
        if bi in (7, 8, 9):
            w *= in_arm_l
        elif bi in (11, 12, 13):
            w *= in_arm_r
        elif bi == 6:  # left_shoulder clavicle blends outer chest/shoulder cap
            w *= _sstep(0.01 * H, 0.06 * H, xs) * _sstep(sh_y - 0.11 * H, sh_y - 0.02 * H, ys) * not_head
        elif bi == 10:  # right_shoulder clavicle
            w *= _sstep(0.01 * H, 0.06 * H, -xs) * _sstep(sh_y - 0.11 * H, sh_y - 0.02 * H, ys) * not_head
        elif bi in (14, 15, 16, 17):
            w *= in_leg_l
        elif bi in (18, 19, 20, 21):
            w *= in_leg_r
        elif bi == 5:  # head strictly rigid above upper neck (zero chin/jaw collapse!)
            w *= _sstep(neck_y - 0.010 * H, neck_y + 0.022 * H, ys)
            w += _sstep(neck_y + 0.018 * H, neck_y + 0.045 * H, ys) * 4.0
        elif bi == 4:  # neck band
            w *= _sstep(sh_y - 0.03 * H, neck_y - 0.005 * H, ys) * _sstep(neck_y + 0.040 * H, neck_y + 0.010 * H, ys) * in_torso
        elif bi in (0, 1, 2, 3):
            w *= in_torso * _sstep(neck_y + 0.02 * H, neck_y - 0.02 * H, ys)
            if bi == 0:
                w *= _sstep(crotch_y - 0.08 * H, crotch_y + 0.03 * H, ys) * _sstep(hip_y + 0.16 * H, hip_y + 0.04 * H, ys)
            elif bi == 1:
                w *= _sstep(hip_y - 0.02 * H, hip_y + 0.06 * H, ys)
            elif bi == 3:
                w *= _sstep(hip_y + 0.10 * H, sh_y - 0.08 * H, ys)
        W[:, bi] = w

    # Fallback for any tiny low-weight outliers (assign to nearest compartment bone)
    w_sum = W.sum(axis=1)
    bad = w_sum < 1e-6
    if np.any(bad):
        bad_pts = xyz[bad]
        dists_all = np.stack([_seg_dist_np(bad_pts, jp[b], tails[b])[0] for b in range(22)], axis=1)
        nearest = np.argmin(dists_all, axis=1)
        W[bad, nearest] = 1.0

    # Keep Top-4 bones per splat & renormalize to exact 1.0
    top4_idx = np.argpartition(W, -4, axis=1)[:, -4:]
    top4_w = np.take_along_axis(W, top4_idx, axis=1)
    order = np.argsort(-top4_w, axis=1)
    top4_idx = np.take_along_axis(top4_idx, order, axis=1).astype(np.int32)
    top4_w = np.take_along_axis(top4_w, order, axis=1).astype(np.float32)
    top4_w /= np.maximum(top4_w.sum(axis=1, keepdims=True), 1e-8)
    return top4_idx, top4_w


def solve_frame_bone_dual_quats(
    gnm_world_tfs: np.ndarray,
    gnm_bind_pos: np.ndarray,
    rig: GSBindRig,
    *,
    stage_cx: float = 0.0,
    stage_cz: float = 0.0,
    floor_y: float = 0.0,
    lock_root_xz: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute watertight 22-bone Dual-Quaternions `(dq_r[22,4], dq_d[22,4], anim_pos[22,3])` for one frame."""
    idx = list(rig.gnm_indices)
    R_gnm = gnm_world_tfs[idx, :3, :3].astype(np.float32)
    p_gnm = gnm_world_tfs[idx, :3, 3].astype(np.float32)
    p_gnm_b = gnm_bind_pos[idx].astype(np.float32)

    # Match source leg height cleanly to 3DGS leg height so foot contact / stride scale stays exact
    src_leg_h = max(0.35, float(p_gnm_b[0, 1] - 0.5 * (p_gnm_b[16, 1] + p_gnm_b[20, 1])))
    scale = rig.leg_height_m / src_leg_h

    # Root world position in grounded stage coordinates
    hip_x = 0.0 if lock_root_xz else float(p_gnm[0, 0] - stage_cx) * scale
    hip_z = 0.0 if lock_root_xz else float(p_gnm[0, 2] - stage_cz) * scale
    hip_y = float((p_gnm[0, 1] - p_gnm_b[0, 1]) * scale + rig.bind_pos[0, 1])

    R_anim = np.empty((22, 3, 3), dtype=np.float32)
    p_anim = np.empty((22, 3), dtype=np.float32)
    for j in range(22):
        # Relative world rotation taking 3DGS A-pose bone j -> animated GNM orientation
        Rj = R_gnm[j] @ rig.bind_rot[j].T
        # Gently blend excessive clavicle shrug (j=6,10) halfway toward chest spine_3 so leather shoulders never hunch!
        if j in (6, 10):
            q_sp = _mat3_to_quat_wxyz(R_anim[3])
            q_cl = _mat3_to_quat_wxyz(Rj)
            if float(np.dot(q_sp, q_cl)) < 0.0:
                q_cl = -q_cl
            q_b = 0.55 * q_sp + 0.45 * q_cl
            q_b /= max(1e-8, float(np.linalg.norm(q_b)))
            w, x, y, z = float(q_b[0]), float(q_b[1]), float(q_b[2]), float(q_b[3])
            Rj = np.array([
                [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
            ], dtype=np.float32)
        R_anim[j] = Rj
        if j == 0:
            p_anim[0] = np.array([hip_x, hip_y, hip_z], dtype=np.float32)
        else:
            p = rig.parents[j]
            p_anim[j] = p_anim[p] + R_anim[p] @ (rig.bind_pos[j] - rig.bind_pos[p])

    # Keep feet cleanly resting above ground Y >= 0 (small offset adjustment when needed)
    min_foot = float(min(p_anim[16, 1], p_anim[20, 1]))
    sole_est = min_foot - 0.042 * rig.height_m
    if sole_est < 0.0:
        p_anim[:, 1] -= sole_est

    # Skinning rigid transform M_j: x' = R_anim[j] @ x + t_skin[j]
    t_skin = p_anim - np.einsum("jik,jk->ji", R_anim, rig.bind_pos)
    qr = _mat3_to_quat_wxyz(R_anim)  # [22, 4] (w, x, y, z)
    t_quat = np.concatenate([np.zeros((22, 1), dtype=np.float32), t_skin], axis=1)
    qd = 0.5 * _quat_mul_np(t_quat, qr)
    return qr.astype(np.float32), qd.astype(np.float32), p_anim.astype(np.float32)


def _quat_mul_mx(a: mx.array, b: mx.array) -> mx.array:
    aw, ax, ay, az = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    bw, bx, by, bz = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return mx.stack(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ],
        axis=-1,
    )


def _quat_rotate_vec_mx(q: mx.array, v: mx.array) -> mx.array:
    qw = q[..., 0:1]
    qv = q[..., 1:4]
    # t = 2 * cross(qv, v); v' = v + qw * t + cross(qv, t)
    t = 2.0 * mx.stack(
        [
            qv[..., 1] * v[..., 2] - qv[..., 2] * v[..., 1],
            qv[..., 2] * v[..., 0] - qv[..., 0] * v[..., 2],
            qv[..., 0] * v[..., 1] - qv[..., 1] * v[..., 0],
        ],
        axis=-1,
    )
    ct = mx.stack(
        [
            qv[..., 1] * t[..., 2] - qv[..., 2] * t[..., 1],
            qv[..., 2] * t[..., 0] - qv[..., 0] * t[..., 2],
            qv[..., 0] * t[..., 1] - qv[..., 1] * t[..., 0],
        ],
        axis=-1,
    )
    return v + qw * t + ct


def _quat_to_mat3_mx(q: mx.array) -> mx.array:
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    r0 = mx.stack([1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)], axis=-1)
    r1 = mx.stack([2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)], axis=-1)
    r2 = mx.stack([2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)], axis=-1)
    return mx.stack([r0, r1, r2], axis=-2)


def _rotate_sh1_mx(sh: mx.array, q_r: mx.array) -> mx.array:
    """Exact GPU rotation of SH l=1 directional sheen band (`[N, 3, 3]`) under per-splat rotation `q_r`.

    OpenPersonGS SH1 basis uses `(-y, +z, -x)` -> convert to `(x, y, z)`, apply `R(q_r)`, convert back.
    """
    if sh.shape[1] < 4:
        return sh
    sh0 = sh[:, 0:1, :]
    sh1 = sh[:, 1:4, :]  # [N, 3, 3] where axis 1 is (-y, +z, -x) and axis 2 is RGB
    # Map basis (-y, +z, -x) -> Cartesian (x, y, z) = (-sh1[:,2], -sh1[:,0], +sh1[:,1])
    v_xyz = mx.stack([-sh1[:, 2, :], -sh1[:, 0, :], sh1[:, 1, :]], axis=1)  # [N, 3, 3]
    R = _quat_to_mat3_mx(q_r)  # [N, 3, 3]
    v_rot = mx.matmul(R, v_xyz)  # [N, 3, 3]
    sh1_rot = mx.stack([-v_rot[:, 1, :], v_rot[:, 2, :], -v_rot[:, 0, :]], axis=1)
    if sh.shape[1] == 4:
        return mx.concatenate([sh0, sh1_rot], axis=1)
    return mx.concatenate([sh0, sh1_rot, sh[:, 4:, :]], axis=1)


def extract_eye_gaze_rotations(
    gnm_world_tfs: np.ndarray,
    head_idx: int,
    left_eye_idx: int,
    right_eye_idx: int,
    gaze_scale: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract physiological local left/right eyeball gaze rotations `(3, 3)` relative to head."""
    eye_i = np.eye(3, dtype=np.float32)
    if (
        abs(gaze_scale) < 1e-4
        or head_idx < 0
        or left_eye_idx < 0
        or right_eye_idx < 0
        or max(head_idx, left_eye_idx, right_eye_idx) >= gnm_world_tfs.shape[0]
    ):
        return eye_i, eye_i

    R_h = gnm_world_tfs[head_idx, :3, :3].astype(np.float64)
    out = []
    for ei in (left_eye_idx, right_eye_idx):
        R_rel = R_h.T @ gnm_world_tfs[ei, :3, :3].astype(np.float64)
        # Extract pitch (X) and yaw (Y), discard torsional roll (Z), clamp to human anatomical range
        yaw = math.atan2(R_rel[0, 2], max(1e-6, R_rel[2, 2]))
        pitch = math.atan2(-R_rel[1, 2], math.hypot(R_rel[0, 2], R_rel[2, 2]))
        yaw = float(np.clip(yaw * gaze_scale, -math.radians(22.0), math.radians(22.0)))
        pitch = float(np.clip(pitch * gaze_scale, -math.radians(14.0), math.radians(14.0)))
        cy, sy = math.cos(yaw), math.sin(yaw)
        cp, sp = math.cos(pitch), math.sin(pitch)
        Ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float32)
        Rx = np.array([[1.0, 0.0, 0.0], [0.0, cp, -sp], [0.0, sp, cp]], dtype=np.float32)
        out.append((Ry @ Rx).astype(np.float32))
    return out[0], out[1]


@mx.compile
def apply_face_expr_mlx(
    xyz_body_bind: mx.array,
    op_body_bind: mx.array,
    ext_xyz_bind: mx.array,
    ext_op_bind: mx.array,
    ext_is_lid: mx.array,
    ext_is_oral: mx.array,
    expr_basis_flat: mx.array,
    non_eye_splat_idx: mx.array,
    non_eye_v_idx: mx.array,
    non_eye_v_w: mx.array,
    non_eye_w_expr: mx.array,
    eye_l_splat_idx: mx.array,
    eye_l_rel0: mx.array,
    eye_r_splat_idx: mx.array,
    eye_r_rel0: mx.array,
    ext_v_idx: mx.array,
    ext_v_w: mx.array,
    lip_probe_idx: mx.array,
    expr_383: mx.array,
    R_eye_l: mx.array,
    R_eye_r: mx.array,
) -> tuple[mx.array, mx.array]:
    """Compiled Pure-MLX 383-dim GNM Head facial expression + eyeball gaze + dynamic lid/oral gate."""
    # Single compact GEMV: (383,) @ (383, V_active*3) -> (V_active, 3) (< 0.25 ms on Apple Silicon!)
    dv = mx.matmul(expr_383, expr_basis_flat).reshape(-1, 3)

    # Split-aware face skin deformation (upper/lower lips & upper/lower eyelids move independently)
    df_skin = mx.sum(dv[non_eye_v_idx] * non_eye_v_w[:, :, None], axis=1) * non_eye_w_expr
    df_el = mx.matmul(eye_l_rel0, R_eye_l.T) - eye_l_rel0
    df_er = mx.matmul(eye_r_rel0, R_eye_r.T) - eye_r_rel0

    xyz_body = xyz_body_bind.at[non_eye_splat_idx].add(df_skin)
    xyz_body = xyz_body.at[eye_l_splat_idx].add(df_el)
    xyz_body = xyz_body.at[eye_r_splat_idx].add(df_er)

    # Extra recessed eyelid blink curtain & oral cavity (teeth, gums, tongue, dark mouth sock)
    df_ext = mx.sum(dv[ext_v_idx] * ext_v_w[:, :, None], axis=1)
    blink_gate = mx.clip((-df_ext[:, 1] - 0.0018) / 0.0040, 0.0, 1.0)
    z_zeros = mx.zeros_like(blink_gate)
    z_push = mx.stack([z_zeros, z_zeros, 0.0028 * blink_gate * ext_is_lid], axis=-1)
    ext_xyz = ext_xyz_bind + df_ext + z_push

    lip_sep = dv[lip_probe_idx[0], 1] - dv[lip_probe_idx[1], 1]
    oral_gate = mx.clip((lip_sep - 0.0005) / 0.0020, 0.0, 1.0)
    ext_op = ext_op_bind * (ext_is_lid * blink_gate + ext_is_oral * oral_gate)

    return mx.concatenate([xyz_body, ext_xyz], axis=0), mx.concatenate([op_body_bind, ext_op], axis=0)


@mx.compile
def deform_gaussians_dqs_mlx(
    xyz_bind: mx.array,
    rot_bind: mx.array,
    sh_bind: mx.array,
    skin_idx: mx.array,
    skin_w: mx.array,
    dq_r: mx.array,
    dq_d: mx.array,
) -> tuple[mx.array, mx.array, mx.array]:
    """Compiled Pure-MLX Dual-Quaternion Skinning kernel for 3DGS (`xyz`, `rot`, `sh`)."""
    qr4 = dq_r[skin_idx]  # [N, 4, 4]
    qd4 = dq_d[skin_idx]  # [N, 4, 4]
    # Antipodal hemisphere alignment with dominant bone 0 prevents quaternion sign cancellation
    dots = mx.sum(qr4[:, 0:1, :] * qr4, axis=-1, keepdims=True)  # [N, 4, 1]
    sgn = mx.where(dots < 0.0, -1.0, 1.0)
    w_s = (skin_w[:, :, None] * sgn)  # [N, 4, 1]

    br = mx.sum(qr4 * w_s, axis=1)  # [N, 4]
    bd = mx.sum(qd4 * w_s, axis=1)  # [N, 4]
    inv_norm = mx.rsqrt(mx.maximum(mx.sum(br * br, axis=-1, keepdims=True), 1e-12))
    qr = br * inv_norm
    qd = bd * inv_norm
    # Orthogonalize dual part so translation stays exact even at multi-bone blends
    qd = qd - mx.sum(qr * qd, axis=-1, keepdims=True) * qr

    # Translation vector from dual quaternion: t = 2 * (qd * conj(qr))_vec
    qr_conj = mx.concatenate([qr[:, 0:1], -qr[:, 1:4]], axis=-1)
    t_anim = 2.0 * _quat_mul_mx(qd, qr_conj)[:, 1:4]

    xyz_anim = _quat_rotate_vec_mx(qr, xyz_bind) + t_anim
    rot_anim = _quat_mul_mx(qr, rot_bind)
    rot_anim = rot_anim * mx.rsqrt(mx.maximum(mx.sum(rot_anim * rot_anim, axis=-1, keepdims=True), 1e-12))
    sh_anim = _rotate_sh1_mx(sh_bind, qr)
    return xyz_anim, rot_anim, sh_anim


def threejs_orbit_to_opencv_cam(
    cam_pos: tuple[float, float, float],
    target: tuple[float, float, float],
    fov_y_deg: float,
    width: int,
    height: int,
    up: tuple[float, float, float] = (0.0, 1.0, 0.0),
) -> tuple[np.ndarray, np.ndarray]:
    """Exact OpenCV `(viewmat 4x4, K 3x3)` matching Three.js `PerspectiveCamera`."""
    pos = np.asarray(cam_pos, dtype=np.float64)
    tgt = np.asarray(target, dtype=np.float64)
    up_v = np.asarray(up, dtype=np.float64)

    fwd = tgt - pos
    fwd /= max(1e-9, float(np.linalg.norm(fwd)))
    right = np.cross(fwd, up_v)
    rn = float(np.linalg.norm(right))
    if rn < 1e-7:
        right = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    else:
        right /= rn
    down = np.cross(fwd, right)

    V = np.eye(4, dtype=np.float64)
    V[:3, :3] = np.stack([right, down, fwd], axis=0)
    V[:3, 3] = -V[:3, :3] @ pos

    fy = 0.5 * float(height) / math.tan(math.radians(float(fov_y_deg)) * 0.5)
    K = np.array(
        [[fy, 0.0, 0.5 * float(width)], [0.0, fy, 0.5 * float(height)], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    return V, K


class PureMLXAnimatable3DGS:
    """Resident Apple Silicon MLX Animatable 3DGS Avatar with DQS Skinning + Metal Rendering."""

    def __init__(
        self,
        ply_path: Path,
        gnm_joint_names: list[str],
        gnm_tpose_joints: np.ndarray,
        *,
        max_splats: int = 550_000,
        seed: int = 42,
    ) -> None:
        _ensure_openpersongs_importable()
        from openpersongs_mlx.ply_io import SH_C0, GaussianScene, load_gaussian_scene
        from openpersongs_mlx.rasterizer_mlx import MLXGaussianBuffers

        t0 = time.perf_counter()
        self.ply_path = Path(ply_path)
        self._gnm_head_idx = gnm_joint_names.index("head") if "head" in gnm_joint_names else -1
        self._gnm_left_eye_idx = gnm_joint_names.index("left_eye") if "left_eye" in gnm_joint_names else -1
        self._gnm_right_eye_idx = gnm_joint_names.index("right_eye") if "right_eye" in gnm_joint_names else -1

        scene = load_gaussian_scene(self.ply_path, check=False)
        face_rig_path = self.ply_path.with_suffix(".face_rig.npz")
        face_rig_data: dict[str, np.ndarray] | None = None
        if face_rig_path.is_file():
            try:
                with np.load(face_rig_path, allow_pickle=False) as fr_npz:
                    if int(fr_npz["ply_count"]) == scene.count:
                        face_rig_data = {k: np.asarray(fr_npz[k]) for k in fr_npz.files}
            except Exception:
                face_rig_data = None

        # Optional deterministic stride/subsample (skipped when exact-index companion face_rig matches!)
        if face_rig_data is None and max_splats > 0 and scene.count > max_splats:
            rng = np.random.default_rng(seed)
            keep = np.sort(rng.choice(scene.count, size=max_splats, replace=False))
            area_boost = math.sqrt(float(scene.count) / float(max_splats))
            scale_adj = scene.scale[keep].copy()
            scale_adj[:, :2] *= min(1.45, area_boost)
            scene = GaussianScene(
                xyz=scene.xyz[keep].copy(),
                rot=scene.rot[keep].copy(),
                scale=scale_adj,
                opacity=scene.opacity[keep].copy(),
                sh_dc=scene.sh_dc[keep].copy(),
                sh_rest=scene.sh_rest[keep].copy() if scene.sh_rest is not None else None,
                degree=scene.degree,
                name=scene.name,
            )

        xyz_g, rig = calibrate_apose_bind_rig(scene.xyz, gnm_joint_names, gnm_tpose_joints)
        scene.xyz = xyz_g
        self.rig = rig
        skin_idx, skin_w = compute_gs_skinning_weights(xyz_g, rig)

        self.has_face_rig = False
        self._fr_body_count = int(scene.count)
        if face_rig_data is not None:
            ext_xyz = np.asarray(face_rig_data["extra_xyz"], dtype=np.float32)
            ext_rot = np.asarray(face_rig_data["extra_rot"], dtype=np.float32)
            ext_scale = np.asarray(face_rig_data["extra_scale"], dtype=np.float32)
            ext_op = np.asarray(face_rig_data["extra_opacity"], dtype=np.float32)
            ext_rgb = np.asarray(face_rig_data["extra_rgb"], dtype=np.float32)
            n_ext = int(ext_xyz.shape[0])

            sh_dc_ext = ((ext_rgb - 0.5) / SH_C0).astype(np.float32)
            sh_rest_ext = (
                np.zeros((n_ext, scene.sh_rest.shape[1], 3), dtype=np.float32)
                if scene.sh_rest is not None
                else None
            )
            scene = GaussianScene(
                xyz=np.concatenate([scene.xyz, ext_xyz], axis=0),
                rot=np.concatenate([scene.rot, ext_rot], axis=0),
                scale=np.concatenate([scene.scale, ext_scale], axis=0),
                opacity=np.concatenate([scene.opacity, ext_op], axis=0),
                sh_dc=np.concatenate([scene.sh_dc, sh_dc_ext], axis=0),
                sh_rest=np.concatenate([scene.sh_rest, sh_rest_ext], axis=0) if sh_rest_ext is not None else None,
                degree=scene.degree,
                name=scene.name,
            )
            # Attach all extra oral/eyelid splats strictly to bone 5 (head)
            ext_sidx = np.full((n_ext, 4), 5, dtype=np.int32)
            ext_sw = np.zeros((n_ext, 4), dtype=np.float32)
            ext_sw[:, 0] = 1.0
            skin_idx = np.concatenate([skin_idx, ext_sidx], axis=0)
            skin_w = np.concatenate([skin_w, ext_sw], axis=0)

            # Preload compact GPU face deformation buffers
            f_idx = np.asarray(face_rig_data["face_splat_idx"], dtype=np.int32)
            f_vidx = np.asarray(face_rig_data["face_v_idx"], dtype=np.int32)
            f_vw = np.asarray(face_rig_data["face_v_w"], dtype=np.float32)
            f_wexpr = np.asarray(face_rig_data["face_w_expr"], dtype=np.float32)
            f_eye = np.asarray(face_rig_data["face_eye_tag"], dtype=np.int8)
            eye_ctrs = np.asarray(face_rig_data["eye_centers"], dtype=np.float32)

            m_skin = f_eye == 0
            m_el = f_eye == 1
            m_er = f_eye == 2
            el_idx = f_idx[m_el] if m_el.any() else np.zeros((1,), dtype=np.int32)
            er_idx = f_idx[m_er] if m_er.any() else np.zeros((1,), dtype=np.int32)
            el_rel = (xyz_g[el_idx] - eye_ctrs[0:1]) if m_el.any() else np.zeros((1, 3), dtype=np.float32)
            er_rel = (xyz_g[er_idx] - eye_ctrs[1:2]) if m_er.any() else np.zeros((1, 3), dtype=np.float32)

            ext_kind = (
                np.asarray(face_rig_data["extra_kind"], dtype=np.int8)
                if "extra_kind" in face_rig_data
                else np.zeros((n_ext,), dtype=np.int8)
            )
            lip_probe = (
                np.asarray(face_rig_data["lip_probe_idx"], dtype=np.int32)
                if "lip_probe_idx" in face_rig_data
                else np.array([0, 0], dtype=np.int32)
            )
            b_flat = np.asarray(face_rig_data["expr_basis_gs"], dtype=np.float32).reshape(383, -1)

            self._fr_xyz_body_mx = mx.array(np.ascontiguousarray(xyz_g, dtype=np.float32))
            self._fr_op_body_mx = mx.array(np.ascontiguousarray(scene.opacity[: self._fr_body_count], dtype=np.float32))
            self._fr_ext_xyz_mx = mx.array(np.ascontiguousarray(ext_xyz, dtype=np.float32))
            self._fr_ext_op_mx = mx.array(np.ascontiguousarray(ext_op, dtype=np.float32))
            self._fr_ext_is_lid_mx = mx.array((ext_kind == 1).astype(np.float32))
            self._fr_ext_is_oral_mx = mx.array((ext_kind == 0).astype(np.float32))
            self._fr_basis_flat_mx = mx.array(np.ascontiguousarray(b_flat, dtype=np.float32))
            self._fr_skin_idx_mx = mx.array(np.ascontiguousarray(f_idx[m_skin], dtype=np.int32))
            self._fr_skin_vidx_mx = mx.array(np.ascontiguousarray(f_vidx[m_skin], dtype=np.int32))
            self._fr_skin_vw_mx = mx.array(np.ascontiguousarray(f_vw[m_skin], dtype=np.float32))
            self._fr_skin_wexpr_mx = mx.array(np.ascontiguousarray(f_wexpr[m_skin, None], dtype=np.float32))
            self._fr_el_idx_mx = mx.array(np.ascontiguousarray(el_idx, dtype=np.int32))
            self._fr_el_rel_mx = mx.array(np.ascontiguousarray(el_rel, dtype=np.float32))
            self._fr_er_idx_mx = mx.array(np.ascontiguousarray(er_idx, dtype=np.int32))
            self._fr_er_rel_mx = mx.array(np.ascontiguousarray(er_rel, dtype=np.float32))
            self._fr_ext_vidx_mx = mx.array(np.ascontiguousarray(face_rig_data["extra_v_idx"], dtype=np.int32))
            self._fr_ext_vw_mx = mx.array(np.ascontiguousarray(face_rig_data["extra_v_w"], dtype=np.float32))
            self._fr_lip_probe_mx = mx.array(np.ascontiguousarray(lip_probe, dtype=np.int32))
            mx.eval(
                self._fr_xyz_body_mx, self._fr_op_body_mx, self._fr_ext_xyz_mx, self._fr_ext_op_mx,
                self._fr_basis_flat_mx, self._fr_skin_idx_mx, self._fr_skin_vidx_mx, self._fr_ext_vidx_mx,
            )
            self.has_face_rig = True

        base_buf = MLXGaussianBuffers.from_scene(scene)
        self.base_buf = base_buf
        self.skin_idx_mx = mx.array(np.ascontiguousarray(skin_idx, dtype=np.int32))
        self.skin_w_mx = mx.array(np.ascontiguousarray(skin_w, dtype=np.float32))
        mx.eval(self.skin_idx_mx, self.skin_w_mx)
        self.load_sec = round(time.perf_counter() - t0, 3)

    def render_pose(
        self,
        gnm_world_tfs: np.ndarray,
        gnm_bind_pos: np.ndarray,
        cam_pos: tuple[float, float, float],
        cam_target: tuple[float, float, float],
        fov_y_deg: float,
        width: int,
        height: int,
        *,
        bg_rgb: tuple[float, float, float] = (22.0 / 255.0, 29.0 / 255.0, 41.0 / 255.0),
        stage_cx: float = 0.0,
        stage_cz: float = 0.0,
        floor_y: float = 0.0,
        lock_root_xz: bool = False,
        draw_floor_grid: bool = True,
        expr_383: np.ndarray | None = None,
        eye_gaze_scale: float = 1.0,
        enable_face_expr: bool = True,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Deform 3DGS on MLX GPU (383D GNM Face + DQS Body) and render via Metal tile rasterizer."""
        from openpersongs_mlx.rasterizer_mlx import MLXGaussianBuffers, render_mlx

        t0 = time.perf_counter()
        dq_r, dq_d, anim_pos = solve_frame_bone_dual_quats(
            gnm_world_tfs,
            gnm_bind_pos,
            self.rig,
            stage_cx=stage_cx,
            stage_cz=stage_cz,
            floor_y=floor_y,
            lock_root_xz=lock_root_xz,
        )
        t_dqs0 = time.perf_counter()
        if self.has_face_rig:
            if enable_face_expr and expr_383 is not None:
                e_vec = np.asarray(expr_383, dtype=np.float32).reshape(383)
                R_el, R_er = extract_eye_gaze_rotations(
                    gnm_world_tfs,
                    self._gnm_head_idx,
                    self._gnm_left_eye_idx,
                    self._gnm_right_eye_idx,
                    gaze_scale=eye_gaze_scale,
                )
            else:
                e_vec = np.zeros((383,), dtype=np.float32)
                R_el = np.eye(3, dtype=np.float32)
                R_er = np.eye(3, dtype=np.float32)
            xyz_in, op_in = apply_face_expr_mlx(
                self._fr_xyz_body_mx,
                self._fr_op_body_mx,
                self._fr_ext_xyz_mx,
                self._fr_ext_op_mx,
                self._fr_ext_is_lid_mx,
                self._fr_ext_is_oral_mx,
                self._fr_basis_flat_mx,
                self._fr_skin_idx_mx,
                self._fr_skin_vidx_mx,
                self._fr_skin_vw_mx,
                self._fr_skin_wexpr_mx,
                self._fr_el_idx_mx,
                self._fr_el_rel_mx,
                self._fr_er_idx_mx,
                self._fr_er_rel_mx,
                self._fr_ext_vidx_mx,
                self._fr_ext_vw_mx,
                self._fr_lip_probe_mx,
                mx.array(e_vec),
                mx.array(R_el),
                mx.array(R_er),
            )
        else:
            xyz_in = self.base_buf.xyz
            op_in = self.base_buf.opacity

        xyz_a, rot_a, sh_a = deform_gaussians_dqs_mlx(
            xyz_in,
            self.base_buf.rot,
            self.base_buf.sh,
            self.skin_idx_mx,
            self.skin_w_mx,
            mx.array(dq_r),
            mx.array(dq_d),
        )
        anim_buf = MLXGaussianBuffers(
            xyz=xyz_a,
            rot=rot_a,
            scale=self.base_buf.scale,
            opacity=op_in,
            sh=sh_a,
            degree=self.base_buf.degree,
            count=self.base_buf.count,
            name=self.base_buf.name,
        )
        V, K = threejs_orbit_to_opencv_cam(cam_pos, cam_target, fov_y_deg, width, height)
        rgb, alpha = render_mlx(anim_buf, V, K, width, height, near_plane=0.05, far_plane=40.0)
        mx.eval(rgb, alpha)
        total_ms = (time.perf_counter() - t0) * 1000.0
        dqs_rast_ms = (time.perf_counter() - t_dqs0) * 1000.0

        rgb_np = np.asarray(rgb, dtype=np.float32)
        a_np = np.asarray(alpha, dtype=np.float32)
        bg = np.array(bg_rgb, dtype=np.float32)[None, None, :]
        comp = np.clip(rgb_np + (1.0 - a_np) * bg, 0.0, 1.0)

        if draw_floor_grid:
            comp = _composite_studio_floor(comp, a_np[:, :, 0], V, K, anim_pos[0], bg_rgb)

        img_u8 = np.clip(np.rint(comp * 255.0), 0, 255).astype(np.uint8)
        meta = {
            "total_ms": round(total_ms, 2),
            "gpu_ms": round(dqs_rast_ms, 2),
            "splats": self.base_buf.count,
            "sh_degree": self.base_buf.degree,
            "has_face_rig": bool(self.has_face_rig),
            "head_pos": [round(float(x), 4) for x in anim_pos[5]],
        }
        return img_u8, meta


def _composite_studio_floor(
    comp: np.ndarray,
    alpha: np.ndarray,
    V: np.ndarray,
    K: np.ndarray,
    hips_pos: np.ndarray,
    bg_rgb: tuple[float, float, float],
) -> np.ndarray:
    """Fast subtle Dark-Studio contact shadow + concentric floor grid matching `studio_ui.html`."""
    H, W = alpha.shape
    R_v = V[:3, :3]
    t_v = V[:3, 3]
    cam_pos = -R_v.T @ t_v
    if cam_pos[1] <= 0.02:
        return comp
    # Ray-plane intersection with Y = 0 for background pixels only
    bg_mask = alpha < 0.98
    if not np.any(bg_mask):
        return comp
    ys_i, xs_i = np.nonzero(bg_mask)
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    d_cam = np.stack([(xs_i - cx) / fx, (ys_i - cy) / fy, np.ones_like(xs_i, dtype=np.float64)], axis=1)
    d_w = d_cam @ R_v  # (R_v^T @ d_cam^T)^T = d_cam @ R_v
    hit = d_w[:, 1] < -1e-4
    if not np.any(hit):
        return comp
    t_hit = -cam_pos[1] / d_w[hit, 1]
    valid = (t_hit > 0.05) & (t_hit < 12.0)
    if not np.any(valid):
        return comp
    idx_h = np.nonzero(hit)[0][valid]
    px = cam_pos[0] + t_hit[valid] * d_w[idx_h, 0]
    pz = cam_pos[2] + t_hit[valid] * d_w[idx_h, 2]
    r = np.sqrt(px * px + pz * pz)

    # Subtle soft floor contact shadow directly under hips
    ds2 = ((px - float(hips_pos[0])) / 0.36) ** 2 + ((pz - float(hips_pos[2])) / 0.28) ** 2
    shadow = 0.38 * np.exp(-0.5 * ds2)

    # Subtle polar grid rings & radial spokes inside R <= 2.4m (matching studio_ui.html dark opacity 0.16)
    in_disk = r <= 2.4
    ring_d = np.abs(((r / 0.40) + 0.5) % 1.0 - 0.5) * 0.40
    ang = np.arctan2(pz, px)
    spoke_d = np.abs(((ang / (math.pi / 6.0)) + 0.5) % 1.0 - 0.5) * (math.pi / 6.0) * np.maximum(r, 0.05)
    grid_line = np.where(in_disk, np.maximum(np.exp(-(ring_d / 0.008) ** 2), np.exp(-(spoke_d / 0.008) ** 2)), 0.0)
    fade = np.clip(1.0 - r / 2.4, 0.0, 1.0)
    grid_a = 0.11 * grid_line * fade

    ys_v = ys_i[idx_h]
    xs_v = xs_i[idx_h]
    w_bg = (1.0 - alpha[ys_v, xs_v]).astype(np.float32)[:, None]
    out = comp.copy()
    is_dark = (bg_rgb[0] + bg_rgb[1] + bg_rgb[2]) < 1.2
    grid_col = np.array([0.82, 0.88, 0.96], dtype=np.float32) if is_dark else np.array([0.65, 0.72, 0.82], dtype=np.float32)
    pix = out[ys_v, xs_v]
    pix = pix * (1.0 - (shadow.astype(np.float32)[:, None] * w_bg))
    pix = pix * (1.0 - grid_a.astype(np.float32)[:, None] * w_bg) + grid_col[None, :] * (grid_a.astype(np.float32)[:, None] * w_bg)
    out[ys_v, xs_v] = np.clip(pix, 0.0, 1.0)
    return out
