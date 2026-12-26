"""Pure-MLX differentiable SO(3) Lie-group ops & GNM Body 64-joint anatomical ROM table.

Replaces fragile Euclidean axis-angle addition (`rots_base + d_rot`) and isotropic ball limits
with exact SO(3) local right-multiplication (`R_cur = R_base @ Exp(delta)`) in GNM's
`BONE_ALIGNED` frame, plus empirically verified asymmetric human range-of-motion bounds:
  - Clavicles (`8, 32`): unlocked for natural shoulder shrug & protraction when raising arms.
  - Elbows (`10, 34`): 1-DoF `+Y` flexion hinge (axial twist lives on `hand Z` so GNM's built-in
    `elbow_twist_1/2/3` rig bones deform the forearm smoothly without candy-wrapper pinching).
  - Wrists (`11, 35`): decoupled intrinsic `Z-Y-X` limits — free forearm pronation/supination
    (`Z: ±145°`), wrist flexion/extension (`Y: ±78°`), and strict radial/ulnar deviation
    (`X: ±30°`) so hands NEVER bend sideways like broken mannequins.
  - Knees (`57, 61`): strict 1-DoF `+Y` flexion hinge (`[+1°, +142°]`).
"""

from __future__ import annotations

import mlx.core as mx
import numpy as np

from mlx_gnm.shape.gnm_mlx import (
    GNMShapeMLX,
    axis_angle_to_rotation_matrix,
    rotation_matrix_to_axis_angles,
)

# Canonical GNM Body 64-joint indices
J_HIPS = 0
J_SPINE1, J_SPINE2, J_SPINE3 = 1, 2, 3
J_NECK, J_HEAD = 4, 5
J_L_EYE, J_R_EYE = 6, 7
J_R_COLLAR, J_R_ARM, J_R_ELB, J_R_HAND = 8, 9, 10, 11
J_L_COLLAR, J_L_ARM, J_L_ELB, J_L_HAND = 32, 33, 34, 35
J_R_LEG, J_R_KNEE, J_R_ANKLE, J_R_TOE = 56, 57, 58, 59
J_L_LEG, J_L_KNEE, J_L_ANKLE, J_L_TOE = 60, 61, 62, 63


def so3_exp_safe(aa: mx.array) -> mx.array:
    """C^inf NaN-free Rodrigues exponential map `Exp(aa)` with exact smooth derivatives at `aa = 0`."""
    theta2 = mx.sum(aa * aa, axis=-1, keepdims=True)
    theta = mx.sqrt(theta2 + 1e-12)
    # Exact Taylor coefficients near theta=0: sin(t)/t = 1 - t^2/6, (1-cos(t))/t^2 = 1/2 - t^2/24
    small = theta2 < 1e-4
    a = mx.where(small, 1.0 - theta2 / 6.0, mx.sin(theta) / theta)[..., None]
    b = mx.where(small, 0.5 - theta2 / 24.0, (1.0 - mx.cos(theta)) / (theta2 + 1e-12))[..., None]

    z = mx.zeros_like(aa[..., 0])
    wx, wy, wz = aa[..., 0], aa[..., 1], aa[..., 2]
    row0 = mx.stack([z, -wz, wy], axis=-1)
    row1 = mx.stack([wz, z, -wx], axis=-1)
    row2 = mx.stack([-wy, wx, z], axis=-1)
    K = mx.stack([row0, row1, row2], axis=-2)
    eye = mx.broadcast_to(mx.eye(3, dtype=aa.dtype), (*aa.shape[:-1], 3, 3))
    return eye + a * K + b * (K @ K)


def so3_log_safe(r_mat: mx.array) -> mx.array:
    """C^inf NaN-free SO(3) logarithm `Log(R)` safe for autodiff at `R = I` (handles `||r|| < 3.0 rad`)."""
    v = 0.5 * mx.stack(
        [
            r_mat[..., 2, 1] - r_mat[..., 1, 2],
            r_mat[..., 0, 2] - r_mat[..., 2, 0],
            r_mat[..., 1, 0] - r_mat[..., 0, 1],
        ],
        axis=-1,
    )
    c = 0.5 * (r_mat[..., 0, 0] + r_mat[..., 1, 1] + r_mat[..., 2, 2] - 1.0)[..., None]
    s2 = mx.sum(v * v, axis=-1, keepdims=True)
    s = mx.sqrt(s2 + 1e-12)
    theta = mx.arctan2(s, mx.clip(c, -0.9999, 1.0))
    scale = mx.where(s > 1e-3, theta / s, 1.0 + s2 / 6.0)
    return v * scale


def so3_compose_right(r_base_mat: mx.array, delta_aa: mx.array) -> mx.array:
    """Exact SO(3) local right-multiplication: `R_cur = R_base @ Exp(delta_aa)`."""
    return r_base_mat @ so3_exp_safe(delta_aa)


def bone_mats_to_world_mats(r_ba_mat: mx.array, orient_b2w: mx.array) -> mx.array:
    """Similarity-transform bone-aligned rotation matrices `(..., J, 3, 3)` to world-aligned space.

    Matches `GNMShapeMLX.bone_aligned_to_world_aligned_rotations`: `R_world = B @ R_ba @ B^T`.
    """
    b_t = mx.transpose(orient_b2w, (0, 2, 1))
    return (orient_b2w @ r_ba_mat) @ b_t


def world_aa_to_bone_mats(rots_world: mx.array, body: GNMShapeMLX) -> mx.array:
    """Convert `(..., 64, 3)` WORLD_ALIGNED axis-angles to `(..., 64, 3, 3)` BONE_ALIGNED matrices."""
    rots_ba = body.world_aligned_to_bone_aligned_rotations(rots_world)
    return axis_angle_to_rotation_matrix(rots_ba)


def bone_mats_to_world_aa(r_ba_mat: mx.array, body: GNMShapeMLX) -> mx.array:
    """Convert `(..., 64, 3, 3)` BONE_ALIGNED matrices back to canonical WORLD_ALIGNED axis-angles."""
    r_ba_aa = rotation_matrix_to_axis_angles(r_ba_mat)
    return body.bone_aligned_to_world_aligned_rotations(r_ba_aa)


def so3_geodesic_sq(r_a: mx.array, r_b: mx.array) -> mx.array:
    """Smooth SO(3) squared chordal/geodesic proxy `0.5 * ||R_a - R_b||_F^2 = 3 - trace(R_a^T R_b)`."""
    diff = r_a - r_b
    return 0.5 * mx.sum(diff * diff, axis=(-2, -1))


def extract_zyx_euler_from_rotmat(r_mat: mx.array) -> tuple[mx.array, mx.array, mx.array]:
    """Decompose `R = R_z(rz) @ R_y(ry) @ R_x(rx)` cleanly for anatomical pronation-flexion-deviation.

    Returns `(rx_dev, ry_flex, rz_pron)` in radians.
    Row 2 of `R_z @ R_y @ R_x` is `[-sin(ry), cos(ry)*sin(rx), cos(ry)*cos(rx)]`, so
    `rx` (radial/ulnar deviation) and `ry` (flexion) are 100% invariant to large forearm
    pronation/supination `rz`!
    """
    r20 = r_mat[..., 2, 0]
    r21 = r_mat[..., 2, 1]
    r22 = r_mat[..., 2, 2]
    r10 = r_mat[..., 1, 0]
    r00 = r_mat[..., 0, 0]
    c_y = mx.sqrt(r21 * r21 + r22 * r22 + 1e-8)
    ry = mx.arctan2(-r20, c_y)
    rx = mx.arctan2(r21, mx.where(mx.abs(r22) > 1e-6, r22, mx.array(1e-6, dtype=r_mat.dtype)))
    rz = mx.arctan2(r10, mx.where(mx.abs(r00) > 1e-6, r00, mx.array(1e-6, dtype=r_mat.dtype)))
    return rx, ry, rz


def build_gnm_rom_tables() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build `(64, 3)` `(lo_rad, hi_rad, weight)` BONE_ALIGNED anatomical box-limit tables.

    Verified empirically on `gnm_body.npz`:
      - Spine (1..3): X=lateral bend, Y=flexion/extension, Z=axial twist.
      - Collars (8, 32): -X=shrug up, +Y=protraction forward, Z=tight.
      - Elbows (10, 34): +Y=flexion [0, 2.55], X=0, Z=0 (pronation belongs on hand Z!).
      - Wrists (11, 35): handled separately via decoupled Z-Y-X in `anatomical_rom_loss`!
      - Knees (57, 61): +Y=flexion [0.02, 2.45], X=0, Z=0.
      - Fingers: +Y=curl, X=MCP spread only, Z=tight.
    """
    lo = np.full((64, 3), -2.20, dtype=np.float32)
    hi = np.full((64, 3), 2.20, dtype=np.float32)
    w = np.full((64, 3), 0.15, dtype=np.float32)

    # Root hips: free global orientation
    lo[J_HIPS] = [-3.2, -3.2, -3.2]
    hi[J_HIPS] = [3.2, 3.2, 3.2]
    w[J_HIPS] = [0.0, 0.0, 0.0]

    # Spine 1..3: natural dance S-curve & twist without corkscrew
    for j in (J_SPINE1, J_SPINE2, J_SPINE3):
        lo[j] = [-0.52, -0.48, -0.45]
        hi[j] = [0.52, 0.55, 0.45]
        w[j] = [1.2, 1.2, 1.4]

    # Neck & Head: allow natural tilt/turn, prevent backward ceiling-stare pitch!
    lo[J_NECK], hi[J_NECK], w[J_NECK] = [-0.45, -0.32, -0.55], [0.45, 0.45, 0.55], [1.8, 3.0, 1.5]
    lo[J_HEAD], hi[J_HEAD], w[J_HEAD] = [-0.45, -0.32, -0.60], [0.45, 0.45, 0.60], [1.8, 3.0, 1.5]

    # Eyes: kept frozen (driven strictly by GNM Face Fusion)
    for j in (J_L_EYE, J_R_EYE):
        lo[j], hi[j], w[j] = [-0.4, -0.4, -0.1], [0.4, 0.4, 0.1], [0.0, 0.0, 0.0]

    # Clavicles (8, 32): UNLOCKED for subtle natural shoulder shrug (-X up up to 15°) & protraction (+Y fwd)
    for j in (J_R_COLLAR, J_L_COLLAR):
        lo[j] = [-0.26, -0.22, -0.14]
        hi[j] = [0.16, 0.28, 0.14]
        w[j] = [5.5, 4.5, 6.0]

    # Shoulders / upper arms (9, 33): broad anatomical ball range
    for j in (J_R_ARM, J_L_ARM):
        lo[j] = [-2.25, -1.80, -1.85]
        hi[j] = [1.45, 2.25, 1.85]
        w[j] = [0.8, 0.8, 0.8]

    # Elbows (10, 34): strict 1-DoF +Y flexion hinge (pronation lives on hand Z -> elbow_twist!)
    for j in (J_R_ELB, J_L_ELB):
        lo[j] = [-0.05, 0.00, -0.08]
        hi[j] = [0.05, 2.55, 0.08]
        w[j] = [8.0, 4.5, 6.0]

    # Wrists (11, 35): zero out naive axis-angle box here; use exact decoupled Z-Y-X below!
    for j in (J_R_HAND, J_L_HAND):
        w[j] = [0.0, 0.0, 0.0]

    # Hips / thighs (56, 60)
    for j in (J_R_LEG, J_L_LEG):
        lo[j] = [-1.15, -2.15, -1.05]
        hi[j] = [1.15, 0.75, 1.05]
        w[j] = [1.2, 1.2, 1.5]

    # Knees (57, 61): strict 1-DoF +Y flexion hinge (zero backward hyperextension or sideways twist!)
    for j in (J_R_KNEE, J_L_KNEE):
        lo[j] = [-0.04, 0.02, -0.05]
        hi[j] = [0.04, 2.45, 0.05]
        w[j] = [10.0, 8.0, 10.0]

    # Ankles (58, 62) & Toes (59, 63)
    for j in (J_R_ANKLE, J_L_ANKLE):
        lo[j] = [-0.45, -0.65, -0.35]
        hi[j] = [0.45, 0.90, 0.35]
        w[j] = [2.5, 2.0, 3.5]
    for j in (J_R_TOE, J_L_TOE):
        lo[j] = [-0.15, -0.55, -0.15]
        hi[j] = [0.15, 0.55, 0.15]
        w[j] = [2.0, 2.0, 2.0]

    # All 40 finger joints: MCP allows small X spread; PIP/DIP strictly +Y curl hinge
    for base in (12, 16, 20, 24, 28, 36, 40, 44, 48, 52):
        is_thumb = base in (12, 36)
        lo[base] = [-0.65, -0.35, -0.35] if is_thumb else [-0.35, -0.22, -0.10]
        hi[base] = [0.65, 1.15, 0.35] if is_thumb else [0.35, 1.55, 0.10]
        w[base] = [1.5, 1.5, 2.5] if is_thumb else [2.5, 2.0, 5.0]
        for off in (1, 2):
            j = base + off
            lo[j] = [-0.06, -0.12, -0.06]
            hi[j] = [0.06, 1.75, 0.06]
            w[j] = [5.0, 2.5, 5.0]
        # Fingertip end joints (base + 3): zero rotation
        lo[base + 3], hi[base + 3], w[base + 3] = [-0.02, -0.02, -0.02], [0.02, 0.02, 0.02], [2.0, 2.0, 2.0]

    return lo, hi, w


class GNMAnatomicalROM:
    """Pre-allocated Pure-MLX evaluator for asymmetric 64-joint anatomical ROM + spine smoothness."""

    def __init__(self) -> None:
        lo, hi, w = build_gnm_rom_tables()
        self.lo_mx = mx.array(lo, dtype=mx.float32)  # (64, 3)
        self.hi_mx = mx.array(hi, dtype=mx.float32)
        self.w_mx = mx.array(w, dtype=mx.float32)
        self.wrist_ids_mx = mx.array([J_R_HAND, J_L_HAND], dtype=mx.int32)
        self.collar_ids_mx = mx.array([J_R_COLLAR, J_L_COLLAR], dtype=mx.int32)

    def loss(self, r_ba_mat: mx.array) -> mx.array:
        """Compute smooth anatomical ROM penalty on `(T, 64, 3, 3)` BONE_ALIGNED rotation matrices."""
        r_ba_aa = so3_log_safe(r_ba_mat)  # (T, 64, 3) NaN-free even at exact identity R=I!

        # 1. Per-joint asymmetric box bounds
        under = mx.maximum(self.lo_mx[None, :, :] - r_ba_aa, 0.0)
        over = mx.maximum(r_ba_aa - self.hi_mx[None, :, :], 0.0)
        l_box = mx.mean(self.w_mx[None, :, :] * (under * under + over * over))

        # 2. Decoupled Z-Y-X wrist anatomical limits (R = R_z(pron) @ R_y(flex) @ R_x(dev))
        #    Strictly forbids sideways X break (> ±30°) while allowing full forearm pronation Z (±145°)
        #    and natural wrist flexion/extension Y (±78°)!
        w_mats = mx.take(r_ba_mat, self.wrist_ids_mx, axis=-3)  # (T, 2, 3, 3)
        rx_dev, ry_flex, rz_pron = extract_zyx_euler_from_rotmat(w_mats)
        pen_dev = mx.maximum(mx.abs(rx_dev) - 0.52, 0.0) ** 2          # ±30 deg strict deviation cap!
        pen_flex = mx.maximum(mx.abs(ry_flex) - 1.36, 0.0) ** 2        # ±78 deg flexion/extension
        pen_pron = mx.maximum(mx.abs(rz_pron) - 2.50, 0.0) ** 2        # ±143 deg forearm pronation/supination
        # Mild preference for pronation+flexion over sideways ulnar/radial bending
        l_wrist = 12.0 * mx.mean(pen_dev) + 4.0 * mx.mean(pen_flex) + 2.0 * mx.mean(pen_pron) + 0.18 * mx.mean(rx_dev * rx_dev)

        # 3. Distributed smooth spine curvature (prevents lumbar kink / ribcage corkscrew)
        s1 = r_ba_aa[:, J_SPINE1, :]
        s2 = r_ba_aa[:, J_SPINE2, :]
        s3 = r_ba_aa[:, J_SPINE3, :]
        l_spine = 0.25 * mx.mean((s2 - s1) ** 2 + (s3 - s2) ** 2)

        # 4. Neutral bias on clavicles so shoulders stay sleek & relaxed when arms are down, yet shrug subtly when raised
        col = mx.take(r_ba_aa, self.collar_ids_mx, axis=-2)
        l_collar = 0.55 * mx.mean(col * col)

        return l_box + l_wrist + l_spine + l_collar
