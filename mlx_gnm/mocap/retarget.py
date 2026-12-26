"""Pure-MLX dense 3D-to-3D parametric fitting from MHR meshes -> GNM Body (5 decoupled layers).

Eliminates every failure mode of 2D-to-3D IK and blind Chamfer:
  - Uses exact 1-to-1 cross-topology dense barycentric correspondences (`30,584` exterior skin
    vertices across head, torso, arms, legs, and all 10 fingers) so belly/torso NEVER absorbs
    arms and occluded legs NEVER cross.
  - Stage A (5-keyframe global identity lock): jointly fits correlated `skeleton_pca_z (61)`
    -> `skeleton_scales (61)` AND `surface_identity (291)` (`body 100 | face 100 | hand 8`)
    to match the subject's exact 3D proportions.
  - Stage B (all frames): locks `identity (352)`, injects `GMR` 383-dim facial expressions,
    and tracks `rotations (64, 3)` (`WORLD_ALIGNED` -> 88-joint swing-twist) + `translation (3,)`
    using `mx.compile`-accelerated `mx.value_and_grad` + `Adam`.
  - Stage C: zero-phase 1-Euro temporal smoothing (body smooth, hands crisp!) + full 30K-vertex
    per-part 3D accuracy audit.
"""

from __future__ import annotations

import dataclasses
import time
from typing import Callable

import mlx.core as mx
import mlx.optimizers as optim
import numpy as np

from mlx_gnm.mocap.correspondence import (
    DEFAULT_CORRESPONDENCE_PATH,
    MHRToGNMCorrespondence,
    mhr_to_gnm_world,
)
from mlx_gnm.shape.gnm_mlx import (
    GNMShapeMLX,
    JointRotationFrame,
    apply_linear_blend_skinning_with_transforms,
    deformation_joint_transforms_world,
    joint_transforms_world,
)


def _one_euro_1d(x: np.ndarray, freq: float, min_cutoff: float, beta: float, d_cutoff: float = 1.0) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float32)
    if arr.shape[0] < 2:
        return arr.copy()
    dt = 1.0 / float(max(freq, 1e-3))
    two_pi = 2.0 * np.pi

    def alpha(fc: np.ndarray | float) -> np.ndarray:
        a = np.asarray(fc, dtype=np.float64)
        return (two_pi * a * dt) / (two_pi * a * dt + 1.0)

    out = np.empty_like(arr, dtype=np.float32)
    out[0] = arr[0]
    xp = arr[0].astype(np.float64)
    dxp = np.zeros_like(xp)
    ad = alpha(d_cutoff)
    for i in range(1, arr.shape[0]):
        cur = arr[i].astype(np.float64)
        dxp = ad * (cur - xp) * freq + (1.0 - ad) * dxp
        a = alpha(min_cutoff + beta * np.abs(dxp))
        xp = a * cur + (1.0 - a) * xp
        out[i] = xp.astype(np.float32)
    return out


def zero_phase_one_euro(
    x: np.ndarray,
    freq: float = 30.0,
    min_cutoff: float = 3.5,
    beta: float = 0.4,
) -> np.ndarray:
    """Lag-free forward-backward 1-Euro filter."""
    arr = np.asarray(x, dtype=np.float32)
    fwd = _one_euro_1d(arr, freq, min_cutoff, beta)
    bwd = _one_euro_1d(arr[::-1], freq, min_cutoff, beta)[::-1]
    return (0.5 * (fwd + bwd)).astype(np.float32)


def _axis_angle_to_quat(aa: np.ndarray) -> np.ndarray:
    """Convert `(..., 3)` axis-angle rotations to `(..., 4)` unit quaternions `(w, x, y, z)`."""
    ang = np.linalg.norm(aa, axis=-1, keepdims=True)
    half = 0.5 * ang
    # Safe sin(half)/ang via Taylor series near 0
    scale = np.where(ang > 1e-6, np.sin(half) / np.maximum(ang, 1e-6), 0.5 - (ang * ang) / 48.0)
    w = np.cos(half)
    xyz = aa * scale
    return np.concatenate([w, xyz], axis=-1).astype(np.float32)


def _quat_to_axis_angle(q: np.ndarray) -> np.ndarray:
    """Convert `(..., 4)` unit quaternions `(w, x, y, z)` back to canonical `(..., 3)` axis-angle (`||r|| <= pi`)."""
    qn = q / np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-8)
    # Keep w >= 0 for principal branch ||r|| <= pi
    sign = np.where(qn[..., :1] < 0.0, -1.0, 1.0)
    qn = qn * sign
    xyz = qn[..., 1:]
    sin_h = np.linalg.norm(xyz, axis=-1, keepdims=True)
    w = np.clip(qn[..., :1], -1.0, 1.0)
    ang = 2.0 * np.arctan2(sin_h, w)
    scale = np.where(sin_h > 1e-6, ang / np.maximum(sin_h, 1e-6), 2.0)
    return (xyz * scale).astype(np.float32)


def smooth_rotations_so3(
    rots: np.ndarray,
    freq: float = 30.0,
    min_cutoff: float = 4.0,
    beta: float = 0.45,
) -> np.ndarray:
    """Smooth `(T, J, 3)` axis-angle trajectories in continuous hemisphere-aligned quaternion space.

    Eliminates ±pi axis-angle wrap discontinuities during 180/360-degree spins.
    """
    arr = np.asarray(rots, dtype=np.float32)
    T, J, _ = arr.shape
    if T < 2:
        return arr.copy()
    q = _axis_angle_to_quat(arr)  # (T, J, 4)
    # Enforce temporal sign continuity per joint (q[t] . q[t-1] >= 0)
    for t in range(1, T):
        dot = np.sum(q[t] * q[t - 1], axis=-1, keepdims=True)
        q[t] = np.where(dot < 0.0, -q[t], q[t])
    q_s = zero_phase_one_euro(q.reshape(T, -1), freq=freq, min_cutoff=min_cutoff, beta=beta).reshape(T, J, 4)
    return _quat_to_axis_angle(q_s)


def _sanitize_inverted_mhr_frames(
    mhr_world: np.ndarray,
    corr: MHRToGNMCorrespondence,
    body: GNMShapeMLX,
) -> tuple[np.ndarray, np.ndarray]:
    """Detect & smoothly repair Stage 1 upside-down/inverted outlier bursts (e.g. fast motion-blur kicks).

    Returns `(repaired_mhr_world, valid_mask)`. Only triggers when the sequence is predominantly
    upright (`median(head_y - feet_y) > 0.65m`) and a minority burst flips upside-down (`< 0.25m`).
    """
    T = mhr_world.shape[0]
    if T < 5:
        return mhr_world, np.ones((T,), dtype=bool)
    skin_idx = corr.gnm_vertex_indices
    head_sel = np.where(body.vertex_group_mask("head")[skin_idx])[0][::4]
    foot_sel = np.where(body.vertex_group_mask("feet_bases")[skin_idx])[0][::2]
    if len(head_sel) == 0 or len(foot_sel) == 0:
        return mhr_world, np.ones((T,), dtype=bool)

    head_pts = np.sum(mhr_world[:, corr.mhr_face_v_indices[head_sel], :] * corr.bary_weights[None, head_sel, :, None], axis=-2)
    foot_pts = np.sum(mhr_world[:, corr.mhr_face_v_indices[foot_sel], :] * corr.bary_weights[None, foot_sel, :, None], axis=-2)
    upright_dy = head_pts[:, :, 1].mean(axis=1) - foot_pts[:, :, 1].mean(axis=1)
    if float(np.median(upright_dy)) < 0.65:
        return mhr_world, np.ones((T,), dtype=bool)

    invalid = upright_dy < 0.25
    # Only repair when glitches are a minority (< 35% of clip) so genuine handstand videos aren't altered
    if not np.any(invalid) or float(np.mean(invalid)) > 0.35:
        return mhr_world, np.ones((T,), dtype=bool)

    # Dilate by 1 frame on huge transition discontinuities (> 0.45m)
    vel = np.median(np.linalg.norm(mhr_world[1:] - mhr_world[:-1], axis=-1), axis=1)
    inv_dil = invalid.copy()
    for t in range(T):
        if invalid[t]:
            if t > 0 and vel[t - 1] > 0.45:
                inv_dil[t] = True
            if t + 1 < T and vel[t] > 0.45:
                inv_dil[t] = True
    valid = ~inv_dil
    if np.count_nonzero(valid) < 2:
        return mhr_world, np.ones((T,), dtype=bool)

    repaired = mhr_world.copy()
    v_idx = np.where(valid)[0].astype(np.float32)
    bad_idx = np.where(inv_dil)[0]
    for bi in bad_idx:
        pos = int(np.searchsorted(v_idx, bi))
        if pos == 0:
            repaired[bi] = mhr_world[int(v_idx[0])]
        elif pos >= len(v_idx):
            repaired[bi] = mhr_world[int(v_idx[-1])]
        else:
            i0, i1 = int(v_idx[pos - 1]), int(v_idx[pos])
            alpha = float(bi - i0) / float(max(i1 - i0, 1))
            repaired[bi] = (1.0 - alpha) * mhr_world[i0] + alpha * mhr_world[i1]
    return repaired, valid


@dataclasses.dataclass
class RetargetResult:
    skeleton_pca_z: np.ndarray       # (61,)
    skeleton_scales: np.ndarray      # (61,)
    surface_identity: np.ndarray     # (291,)
    identity: np.ndarray             # (352,)
    expression: np.ndarray           # (T, 383)
    rotations: np.ndarray            # (T, 64, 3) WORLD_ALIGNED
    translation: np.ndarray          # (T, 3)
    metrics: dict


def fit_mhr_sequence_to_gnm_body(
    mhr_vertices_opencv: np.ndarray,
    *,
    expressions: np.ndarray | None = None,
    fps: float = 30.0,
    correspondence_path: str | None = None,
    n_fit_verts: int = 3072,
    stage_a_steps_pose: int = 130,
    stage_a_steps_joint: int = 150,
    stage_b_init_steps: int = 100,
    stage_b_track_steps: int = 72,
    stage_b_chunk_size: int = 64,
    smooth_body_cutoff: float = 4.0,
    smooth_hand_cutoff: float = 8.5,
    progress_cb: Callable[[str], None] | None = None,
) -> RetargetResult:
    """Fits a full MHR 3D mesh sequence `(T, 18439, 3)` into 5-layer decoupled `GNM Body`."""
    mhr_world = mhr_to_gnm_world(mhr_vertices_opencv)
    T = int(mhr_world.shape[0])

    if expressions is None:
        exprs = np.zeros((T, 383), dtype=np.float32)
    else:
        exprs = np.asarray(expressions, dtype=np.float32)[:T]
        if exprs.shape[0] < T:
            pad = np.repeat(exprs[-1:], T - exprs.shape[0], axis=0)
            exprs = np.concatenate([exprs, pad], axis=0)

    corr = MHRToGNMCorrespondence.load(correspondence_path or DEFAULT_CORRESPONDENCE_PATH)
    body = GNMShapeMLX.from_default_body(rotation_frame=JointRotationFrame.WORLD_ALIGNED)
    mx.reset_peak_memory()

    mhr_world, valid_mhr = _sanitize_inverted_mhr_frames(mhr_world, corr, body)
    n_repaired = int(np.count_nonzero(~valid_mhr))
    if n_repaired > 0 and progress_cb:
        progress_cb(f"Repaired {n_repaired} inverted Stage 1 MHR outlier frame(s) before GNM fitting")

    # Stratified dense subsample with balanced boost on forearms, upper arms, and torso
    skin_idx_all = corr.gnm_vertex_indices
    v_w_boost = corr.vertex_weights.copy()
    forearm_mask = body.vertex_group_mask("left_forearm")[skin_idx_all] | body.vertex_group_mask("right_forearm")[skin_idx_all]
    tmpl_all = np.asarray(body.template_vertex_positions, dtype=np.float32)[skin_idx_all]
    is_hand = body.vertex_group_mask("left_hand")[skin_idx_all] | body.vertex_group_mask("right_hand")[skin_idx_all]
    is_head = body.vertex_group_mask("head")[skin_idx_all] & ~is_hand
    upper_arm_mask = (tmpl_all[:, 1] >= 1.05) & (np.abs(tmpl_all[:, 0]) >= 0.20) & ~is_hand
    torso_mask = (tmpl_all[:, 1] >= 0.85) & (np.abs(tmpl_all[:, 0]) < 0.22) & ~is_head & ~is_hand
    v_w_boost[forearm_mask] = np.maximum(v_w_boost[forearm_mask], 3.0)
    v_w_boost[upper_arm_mask] = np.maximum(v_w_boost[upper_arm_mask], 2.2)
    v_w_boost[torso_mask] = np.maximum(v_w_boost[torso_mask], 1.6)

    m_total = skin_idx_all.shape[0]
    if n_fit_verts >= m_total:
        sel = np.arange(m_total, dtype=np.int32)
    else:
        rng = np.random.default_rng(7)
        probs = v_w_boost / np.sum(v_w_boost)
        sel = np.sort(rng.choice(m_total, size=n_fit_verts, replace=False, p=probs)).astype(np.int32)
    g_sub_idx = skin_idx_all[sel]
    m_sub_fidx = corr.mhr_face_v_indices[sel]
    m_sub_bary = corr.bary_weights[sel]
    v_sub_w = v_w_boost[sel]

    g_sub_mx = mx.array(g_sub_idx, dtype=mx.int32)
    v_w_mx = mx.array(v_sub_w, dtype=mx.float32)
    v_w_sum = mx.sum(v_w_mx)

    # Pre-transfer ALL T frames on the dense fit subset in one vectorized NumPy op (instant!)
    t_xfer = time.perf_counter()
    tgt_sub_all = np.sum(
        mhr_world[:, m_sub_fidx, :] * m_sub_bary[None, :, :, None], axis=-2
    ).astype(np.float32)  # (T, N_fit, 3)
    xfer_s = time.perf_counter() - t_xfer

    skel_map = body.skeletal_pca_mapping
    k_skel = int(skel_map.shape[0])
    n_surf = body.identity_dim - k_skel

    # Build per-channel surface identity prior: allow body(100), face(100), hand(8); keep teeth(80) & eyes(3) tight
    slices = body.identity_region_slices()
    surf_reg_np = np.full((n_surf,), 0.001, dtype=np.float32)
    for k_name, penalty in (("body", 0.0012), ("face", 0.0010), ("hand", 0.0015), ("teeth", 0.5), ("eyes", 0.5)):
        if k_name in slices:
            surf_reg_np[slices[k_name] - k_skel] = penalty
    surf_reg_mx = mx.array(surf_reg_np)

    # Light anatomical pose regularization (dense 1-to-1 3D vertices already disambiguate every limb!)
    jreg_np = np.full((64, 3), 0.0008, dtype=np.float32)
    jreg_np[0] = 0.0001       # hips global root orientation free
    jreg_np[1:4] = 0.0025     # spine gentle smoothness
    jreg_np[6:8] = 0.5        # eyes fixed
    jreg_np[8] = 0.003        # clavicles gentle
    jreg_np[32] = 0.003
    jreg_np[12:32] = 0.002    # right fingers gentle
    jreg_np[36:56] = 0.002    # left fingers gentle
    jreg_mx = mx.array(jreg_np)

    # Anatomical bone-aligned hinge + joint-limit constraints:
    #   - Elbows (10, 34) & knees (57, 61): +Y flexion hinge, penalize non-hinge X & axial Z twist.
    #   - Ankles (58, 62) & toes (59, 63): cap magnitude & axial twist so ankles never break 120-175 deg.
    #   - Spine (1..3): smooth curvature & prevent ribcage/pelvis corkscrew.
    #   - All non-root joints (1..63): soft physiological cap at 2.10 rad (~120 deg).
    hinge_idx_mx = mx.array([10, 34, 57, 61], dtype=mx.int32)
    ankle_idx_mx = mx.array([58, 62], dtype=mx.int32)
    toe_idx_mx = mx.array([59, 63], dtype=mx.int32)

    def hinge_penalty(rot_world: mx.array) -> mx.array:
        rot_ba = body.world_aligned_to_bone_aligned_rotations(rot_world)
        h = mx.take(rot_ba, hinge_idx_mx, axis=-2)  # (..., 4, 3)
        non_hinge = mx.mean(h[..., 0] ** 2 + 1.5 * (h[..., 2] ** 2))
        hyperext = mx.mean(mx.maximum(-h[..., 1] - 0.08, 0.0) ** 2)

        # Ankle & toe physiological limits (prevents twisted/broken feet during fast spins)
        ank = mx.take(rot_ba, ankle_idx_mx, axis=-2)
        ank_mag = mx.sqrt(mx.sum(ank * ank, axis=-1) + 1e-8)
        ank_lim = mx.mean(mx.maximum(ank_mag - 0.85, 0.0) ** 2) + 0.35 * mx.mean(ank[..., 2] ** 2)
        toe = mx.take(rot_ba, toe_idx_mx, axis=-2)
        toe_mag = mx.sqrt(mx.sum(toe * toe, axis=-1) + 1e-8)
        toe_lim = mx.mean(mx.maximum(toe_mag - 0.60, 0.0) ** 2)

        # Distribute spine curvature smoothly across spine_1 -> spine_2 -> spine_3 (no S-kink / corkscrew)
        s1 = rot_world[..., 1, :]
        s2 = rot_world[..., 2, :]
        s3 = rot_world[..., 3, :]
        spine_kink = mx.mean((s2 - s1) ** 2) + mx.mean((s3 - s2) ** 2)
        spine_mag = mx.sqrt(mx.sum(rot_world[..., 1:4, :] ** 2, axis=-1) + 1e-8)
        spine_lim = mx.mean(mx.maximum(spine_mag - 0.60, 0.0) ** 2)

        # Soft physiological cap on all non-root child joints (prevents ±pi limb flips!)
        child_mag = mx.sqrt(mx.sum(rot_world[..., 1:, :] ** 2, axis=-1) + 1e-8)
        child_lim = mx.mean(mx.maximum(child_mag - 2.10, 0.0) ** 2)

        return (
            0.06 * non_hinge
            + 0.08 * hyperext
            + 0.14 * ank_lim
            + 0.10 * toe_lim
            + 0.03 * spine_kink
            + 0.10 * spine_lim
            + 0.12 * child_lim
        )

    def wrap_axis_angles_pi(rot: mx.array) -> mx.array:
        """Keep every joint rotation on its canonical principal branch ||r|| <= pi (prevents 340 deg wraps)."""
        ang = mx.sqrt(mx.sum(rot * rot, axis=-1, keepdims=True) + 1e-12)
        ang_mod = mx.remainder(ang + np.pi, 2.0 * np.pi) - np.pi
        scale = mx.where(ang > np.pi, ang_mod / ang, mx.ones_like(ang))
        return rot * scale

    # Helper to construct full 352-dim identity from (z_skel, surf_id)
    def build_identity(z_skel: mx.array, surf_id: mx.array) -> mx.array:
        return mx.concatenate([z_skel @ skel_map, surf_id], axis=-1)

    gnm_tmpl_mean = np.asarray(body.template_vertex_positions, dtype=np.float32)[g_sub_idx].mean(axis=0)

    # Pre-slice template, identity/expression bases & LBS weights to the N_fit subset ONCE!
    # GNM Body has no pose_correctives_regressor, so subset LBS is bit-exact with full 37,105-vert LBS
    # while running ~12x faster and eliminating 12,000+ redundant constant blendshape matmuls!
    tmpl_sub_mx = mx.take(body.template_vertex_positions, g_sub_mx, axis=0)          # (N_fit, 3)
    id_basis_sub_mx = mx.take(body.vertex_identity_basis, g_sub_mx, axis=1)          # (352, N_fit, 3)
    expr_basis_sub_mx = mx.take(body.expression_basis, g_sub_mx, axis=1)             # (383, N_fit, 3)
    rig = body.deformation_rig
    sub_sw_mx = mx.take(rig.skinning_weights if rig is not None else body.skinning_weights, g_sub_mx, axis=1)
    ctrl_idx_mx = (
        mx.array(rig.control_joint_indices, dtype=mx.int32)
        if (rig is not None and rig.has_helper_joints)
        else None
    )

    def skin_subset_batch(
        v_bind_sub: mx.array,   # (B, N_fit, 3)
        j_bind: mx.array,       # (B, 64, 3)
        rots: mx.array,         # (B, 64, 3)
        trs: mx.array,          # (B, 3)
    ) -> mx.array:
        ctrl_tfs = joint_transforms_world(
            joints=j_bind,
            rotations=rots,
            translation=trs,
            joint_parent_indices=body.joint_parent_indices,
        )
        if rig is None:
            return apply_linear_blend_skinning_with_transforms(
                local_vertices=v_bind_sub,
                joint_positions=j_bind,
                joint_transforms_world_local=ctrl_tfs,
                skinning_weights=sub_sw_mx,
            )
        deform_tfs = deformation_joint_transforms_world(
            joint_transforms=ctrl_tfs,
            rotations=rots,
            bone_aligned_template_joint_orientations=body.bone_aligned_template_joint_orientations,
            deformation_rig=rig,
        )
        deform_j = mx.take(j_bind, ctrl_idx_mx, axis=-2) if ctrl_idx_mx is not None else j_bind
        return apply_linear_blend_skinning_with_transforms(
            local_vertices=v_bind_sub,
            joint_positions=deform_j,
            joint_transforms_world_local=deform_tfs,
            skinning_weights=sub_sw_mx,
        )

    # --- Stage A: 5-Keyframe Global 352-Dim Identity Lock (subset-LBS compiled!) ---
    t_a0 = time.perf_counter()
    valid_ids = np.where(valid_mhr)[0]
    if len(valid_ids) >= 5:
        kf_ids = [int(valid_ids[i]) for i in np.linspace(0, len(valid_ids) - 1, 5, dtype=np.int32)]
    elif len(valid_ids) > 0:
        kf_ids = [int(i) for i in valid_ids]
    else:
        kf_ids = list(range(min(5, T)))
    K = len(kf_ids)
    kf_tgts = mx.array(tgt_sub_all[kf_ids])       # (K, N_fit, 3)
    kf_exprs = mx.array(exprs[kf_ids])            # (K, 383)
    kf_expr_delta = mx.tensordot(kf_exprs, expr_basis_sub_mx, axes=([1], [0]))  # (K, N_fit, 3)
    kf_tr_init = np.stack([tgt_sub_all[k].mean(axis=0) - gnm_tmpl_mean for k in kf_ids], axis=0).astype(np.float32)

    # Precompute exact per-frame 3D torso Procrustes root orientation (T, 3) in ~5 ms!
    # Eliminates 180/360-deg spin & jump-cut local minima completely during parallel chunk optimization.
    torso_sub_mask = torso_mask[sel]
    if int(torso_sub_mask.sum()) < 16:
        torso_sub_mask = np.ones((len(sel),), dtype=bool)
    tmpl_torso = np.asarray(body.template_vertex_positions, dtype=np.float32)[g_sub_idx][torso_sub_mask]
    tmpl_torso_c = (tmpl_torso - tmpl_torso.mean(axis=0, keepdims=True)).astype(np.float64)
    tgt_torso_all = tgt_sub_all[:, torso_sub_mask, :].astype(np.float64)
    tgt_torso_c = tgt_torso_all - tgt_torso_all.mean(axis=1, keepdims=True)
    # Batch 3x3 cross-covariance H[t] = tmpl_c.T @ tgt_c[t] -> SVD -> R[t] = V @ U.T
    H_batch = np.einsum("ni,tnj->tij", tmpl_torso_c, tgt_torso_c)
    U_b, _, Vt_b = np.linalg.svd(H_batch)
    R_root = np.matmul(np.swapaxes(Vt_b, -1, -2), np.swapaxes(U_b, -1, -2))
    det_neg = np.linalg.det(R_root) < 0.0
    if np.any(det_neg):
        Vt_fix = Vt_b[det_neg].copy()
        Vt_fix[:, -1, :] *= -1.0
        R_root[det_neg] = np.matmul(np.swapaxes(Vt_fix, -1, -2), np.swapaxes(U_b[det_neg], -1, -2))
    from scipy.spatial.transform import Rotation as _SciRot
    root_aa_all = _SciRot.from_matrix(R_root).as_rotvec().astype(np.float32)  # (T, 3)
    # Ensure Stage A keyframes also start at their exact 3D facing orientation!
    kf_rots_init = np.zeros((K, 64, 3), dtype=np.float32)
    kf_rots_init[:, 0, :] = root_aa_all[kf_ids]

    params_a = {
        "z_skel": mx.zeros((k_skel,), dtype=mx.float32),
        "surf_id": mx.zeros((n_surf,), dtype=mx.float32),
        "rots": mx.array(kf_rots_init),
        "trs": mx.array(kf_tr_init),
    }

    def loss_stage_a(p, allow_surf: bool):
        surf = p["surf_id"] if allow_surf else mx.stop_gradient(p["surf_id"])
        ident_1 = build_identity(p["z_skel"], surf)  # (352,)
        v_id_1 = tmpl_sub_mx + mx.tensordot(ident_1, id_basis_sub_mx, axes=([0], [0]))  # (N_fit, 3)
        v_bind_k = v_id_1[None, :, :] + kf_expr_delta
        j_bind_1 = body.joint_positions_bind_pose(ident_1)
        j_bind_k = mx.broadcast_to(j_bind_1[None, :, :], (K, body.num_joints, 3))
        pred_sub = skin_subset_batch(v_bind_k, j_bind_k, p["rots"], p["trs"])  # (K, N_fit, 3)
        diff = pred_sub - kf_tgts
        v_err = mx.sum(v_w_mx[None, :] * mx.sqrt(mx.sum(diff * diff, axis=-1) + 1e-8)) / (K * v_w_sum)
        reg_p = mx.mean(jreg_mx[None, :, :] * (p["rots"] ** 2)) + hinge_penalty(p["rots"])
        reg_sk = 0.0008 * mx.mean(p["z_skel"] ** 2)
        reg_sf = mx.mean(surf_reg_mx * (surf ** 2))
        return v_err + reg_p + reg_sk + reg_sf

    # Pass A1: Pose + 61-dim skeleton scale lock
    opt_a1 = optim.Adam(learning_rate=0.045)
    opt_a1.init(params_a)
    vg_a1 = mx.value_and_grad(lambda p: loss_stage_a(p, False))

    @mx.compile
    def _step_a1(p, opt_st):
        opt_a1.state = opt_st
        l_val, g_val = vg_a1(p)
        p = opt_a1.apply_gradients(g_val, p)
        p["rots"] = wrap_axis_angles_pi(p["rots"])
        p["z_skel"] = mx.clip(p["z_skel"], -2.2, 2.2)
        return p, opt_a1.state, l_val

    st_a1 = opt_a1.state
    l = mx.array(0.0, dtype=mx.float32)
    for _ in range(stage_a_steps_pose):
        params_a, st_a1, l = _step_a1(params_a, st_a1)
    mx.eval(params_a, st_a1, l)

    # Pass A2: Joint 61-dim skeleton + 291-dim surface + keyframe poses polish
    opt_a2 = optim.Adam(learning_rate=0.022)
    opt_a2.init(params_a)
    vg_a2 = mx.value_and_grad(lambda p: loss_stage_a(p, True))

    @mx.compile
    def _step_a2(p, opt_st):
        opt_a2.state = opt_st
        l_val, g_val = vg_a2(p)
        p = opt_a2.apply_gradients(g_val, p)
        p["rots"] = wrap_axis_angles_pi(p["rots"])
        p["z_skel"] = mx.clip(p["z_skel"], -2.2, 2.2)
        p["surf_id"] = mx.clip(p["surf_id"], -2.8, 2.8)
        return p, opt_a2.state, l_val

    st_a2 = opt_a2.state
    for _ in range(stage_a_steps_joint):
        params_a, st_a2, l = _step_a2(params_a, st_a2)
    mx.eval(params_a, st_a2, l)

    z_skel_locked = params_a["z_skel"]
    surf_locked = params_a["surf_id"]
    locked_id = build_identity(z_skel_locked, surf_locked)
    skel_scales_locked = z_skel_locked @ skel_map
    stage_a_s = time.perf_counter() - t_a0
    if progress_cb:
        progress_cb(f"Stage A complete in {stage_a_s:.2f}s (keyframe 3D loss={float(l)*1000:.1f} mm)")

    # --- Stage B: Chunk-Batched Parallel Metal GPU 3D Tracking (64 frames/batch + subset LBS!) ---
    t_b0 = time.perf_counter()
    v_bind_locked_1 = tmpl_sub_mx + mx.tensordot(locked_id, id_basis_sub_mx, axes=([0], [0]))  # (N_fit, 3)
    j_bind_locked_1 = body.joint_positions_bind_pose(locked_id)                               # (64, 3)
    mx.eval(v_bind_locked_1, j_bind_locked_1)
    has_expr = bool(np.any(np.abs(exprs) > 1e-6))

    # Precompute per-frame shot-cut mask so temporal smoothness never smears across camera cuts!
    tgt_means = tgt_sub_all.mean(axis=1)  # (T, 3)
    tr_init_all = (tgt_means - gnm_tmpl_mean[None, :]).astype(np.float32)
    step_jump = np.zeros((T,), dtype=np.float32)
    root_jump = np.zeros((T,), dtype=np.float32)
    if T > 1:
        step_jump[1:] = np.linalg.norm(tgt_means[1:] - tgt_means[:-1], axis=-1)
        root_jump[1:] = np.linalg.norm(root_aa_all[1:] - root_aa_all[:-1], axis=-1)
    cont_mask_all = ((step_jump < 0.35) & (root_jump < 0.85)).astype(np.float32)
    cont_mask_all[0] = 0.0

    def chunk_loss_and_per_frame(
        rots: mx.array,        # (B, 64, 3)
        trs: mx.array,         # (B, 3)
        tgts: mx.array,        # (B, N_fit, 3)
        v_bind_b: mx.array,    # (B, N_fit, 3)
        prev_rot_0: mx.array,  # (64, 3)
        prev_tr_0: mx.array,   # (3,)
        seam_w: mx.array,      # scalar float32
        pair_w: mx.array,      # (B-1,) float32
        frame_mask: mx.array,  # (B,) float32 (0 for padded tail frames)
    ) -> tuple[mx.array, mx.array]:
        B = rots.shape[0]
        j_bind_b = mx.broadcast_to(j_bind_locked_1[None, :, :], (B, body.num_joints, 3))
        pred_sub = skin_subset_batch(v_bind_b, j_bind_b, rots, trs)
        diff = pred_sub - tgts
        per_f_err = mx.sum(v_w_mx[None, :] * mx.sqrt(mx.sum(diff * diff, axis=-1) + 1e-8), axis=1) / v_w_sum
        denom = mx.maximum(mx.sum(frame_mask), 1.0)
        v_err = mx.sum(per_f_err * frame_mask) / denom
        reg_p = mx.sum(mx.mean(jreg_mx[None, :, :] * (rots ** 2), axis=(1, 2)) * frame_mask) / denom
        reg_h = hinge_penalty(rots)
        # Bidirectional temporal smoothness inside chunk + seam continuity from previous chunk
        temp_loss = mx.array(0.0, dtype=mx.float32)
        if B > 1:
            dr = mx.mean((rots[1:] - rots[:-1]) ** 2, axis=(1, 2))
            dt = mx.mean((trs[1:] - trs[:-1]) ** 2, axis=1)
            pw = pair_w * frame_mask[1:] * frame_mask[:-1]
            temp_loss = temp_loss + mx.sum(pw * (0.025 * dr + 0.08 * dt)) / denom
        seam_dr = mx.mean((rots[0] - prev_rot_0) ** 2)
        seam_dt = mx.mean((trs[0] - prev_tr_0) ** 2)
        temp_loss = temp_loss + (seam_w / denom) * (0.025 * seam_dr + 0.08 * seam_dt)
        return v_err + reg_p + reg_h + temp_loss, per_f_err

    def _chunk_loss_only(rots, trs, tgts, v_bind_b, prev_rot_0, prev_tr_0, seam_w, pair_w, frame_mask):
        tot, _ = chunk_loss_and_per_frame(rots, trs, tgts, v_bind_b, prev_rot_0, prev_tr_0, seam_w, pair_w, frame_mask)
        return tot

    vg_chunk = mx.value_and_grad(_chunk_loss_only, argnums=(0, 1))

    @mx.compile
    def compiled_chunk_step(
        rots, trs, m_r, v_r, m_t, v_t,
        tgts, v_bind_b, prev_rot_0, prev_tr_0, seam_w, pair_w, frame_mask,
        lr, b1t, b2t,
    ):
        loss, (gr, gt) = vg_chunk(rots, trs, tgts, v_bind_b, prev_rot_0, prev_tr_0, seam_w, pair_w, frame_mask)
        b1, b2, eps = 0.9, 0.999, 1e-8
        m_r = b1 * m_r + (1.0 - b1) * gr
        v_r = b2 * v_r + (1.0 - b2) * (gr * gr)
        rots = wrap_axis_angles_pi(rots - lr * (m_r / (1.0 - b1t)) / (mx.sqrt(v_r / (1.0 - b2t)) + eps))
        m_t = b1 * m_t + (1.0 - b1) * gt
        v_t = b2 * v_t + (1.0 - b2) * (gt * gt)
        trs = trs - lr * (m_t / (1.0 - b1t)) / (mx.sqrt(v_t / (1.0 - b2t)) + eps)
        return rots, trs, m_r, v_r, m_t, v_t, loss

    def _run_chunk_opt(
        init_rots: mx.array,
        init_trs: mx.array,
        tgts_b: mx.array,
        v_bind_b: mx.array,
        prev_r0: mx.array,
        prev_t0: mx.array,
        seam_val: float,
        pair_w_b: mx.array,
        fmask_b: mx.array,
        steps: int,
        lr_base: float,
    ) -> tuple[mx.array, mx.array, np.ndarray]:
        r_c, t_c = init_rots, init_trs
        m_r, v_r = mx.zeros_like(r_c), mx.zeros_like(r_c)
        m_t, v_t = mx.zeros_like(t_c), mx.zeros_like(t_c)
        sw = mx.array(seam_val, dtype=mx.float32)
        for s in range(1, steps + 1):
            b1t = mx.array(0.9 ** s, dtype=mx.float32)
            b2t = mx.array(0.999 ** s, dtype=mx.float32)
            lr_s = mx.array(lr_base * (0.12 + 0.88 * (0.5 + 0.5 * np.cos(np.pi * (s - 1) / max(steps, 1)))), dtype=mx.float32)
            r_c, t_c, m_r, v_r, m_t, v_t, _ = compiled_chunk_step(
                r_c, t_c, m_r, v_r, m_t, v_t,
                tgts_b, v_bind_b, prev_r0, prev_t0, sw, pair_w_b, fmask_b,
                lr_s, b1t, b2t,
            )
            if s % 16 == 0 or s == steps:
                mx.eval(r_c, t_c, m_r, v_r, m_t, v_t)
        _, per_f = chunk_loss_and_per_frame(r_c, t_c, tgts_b, v_bind_b, prev_r0, prev_t0, sw, pair_w_b, fmask_b)
        mx.eval(per_f)
        return r_c, t_c, np.asarray(per_f, dtype=np.float32)

    all_rots = np.zeros((T, 64, 3), dtype=np.float32)
    all_trs = np.zeros((T, 3), dtype=np.float32)
    all_err_mm = np.zeros((T,), dtype=np.float32)
    chunk_sz = max(1, min(int(stage_b_chunk_size), T))
    prev_rot = params_a["rots"][0]
    prev_tr = params_a["trs"][0]
    n_recovered = 0

    for s0 in range(0, T, chunk_sz):
        e0 = min(s0 + chunk_sz, T)
        real_b = e0 - s0
        pad_b = chunk_sz - real_b

        tgt_np = tgt_sub_all[s0:e0]
        tr_np = tr_init_all[s0:e0]
        pw_np = cont_mask_all[s0 + 1 : e0] if real_b > 1 else np.zeros((0,), dtype=np.float32)
        fmask_np = np.ones((real_b,), dtype=np.float32)
        if pad_b > 0:
            tgt_np = np.concatenate([tgt_np, np.repeat(tgt_np[-1:], pad_b, axis=0)], axis=0)
            tr_np = np.concatenate([tr_np, np.repeat(tr_np[-1:], pad_b, axis=0)], axis=0)
            pw_np = np.concatenate([pw_np, np.zeros((pad_b,), dtype=np.float32)], axis=0)
            fmask_np = np.concatenate([fmask_np, np.zeros((pad_b,), dtype=np.float32)], axis=0)

        tgts_b = mx.array(tgt_np, dtype=mx.float32)
        if has_expr:
            ex_np = exprs[s0:e0]
            if pad_b > 0:
                ex_np = np.concatenate([ex_np, np.repeat(ex_np[-1:], pad_b, axis=0)], axis=0)
            v_bind_b = v_bind_locked_1[None, :, :] + mx.tensordot(mx.array(ex_np), expr_basis_sub_mx, axes=([1], [0]))
        else:
            v_bind_b = mx.broadcast_to(v_bind_locked_1[None, :, :], (chunk_sz, n_fit_verts if n_fit_verts < m_total else m_total, 3))

        # Warm-start each frame at its exact Procrustes 3D root orientation (immune to 180/360° spins & cuts!)
        # while carrying smoothly over child joint poses only when facing matches prev chunk.
        root_np = root_aa_all[s0:e0]
        if pad_b > 0:
            root_np = np.concatenate([root_np, np.repeat(root_np[-1:], pad_b, axis=0)], axis=0)
        init_r_np = np.zeros((chunk_sz, 64, 3), dtype=np.float32)
        prev_r_np = np.asarray(prev_rot, dtype=np.float32)
        close_face = np.linalg.norm(root_np - prev_r_np[0:1], axis=-1) < 0.70
        init_r_np[close_face] = prev_r_np[None, :, :]
        init_r_np[:, 0, :] = root_np
        init_rots_b = mx.array(init_r_np, dtype=mx.float32)
        init_trs_b = mx.array(tr_np, dtype=mx.float32)
        seam_val = float(cont_mask_all[s0]) if s0 > 0 else 0.0
        n_steps = max(stage_b_init_steps, 88) if s0 == 0 else max(stage_b_track_steps, 64)
        lr_val = 0.044 if s0 == 0 else 0.040

        r_c, t_c, per_f = _run_chunk_opt(
            init_rots_b, init_trs_b, tgts_b, v_bind_b,
            prev_rot, prev_tr, seam_val,
            mx.array(pw_np, dtype=mx.float32), mx.array(fmask_np, dtype=mx.float32),
            n_steps, lr_val,
        )
        r_np = np.asarray(r_c[:real_b], dtype=np.float32)
        t_np = np.asarray(t_c[:real_b], dtype=np.float32)
        e_mm = per_f[:real_b] * 1000.0

        # Batched parallel outlier recovery initialized at exact Procrustes root + neutral limbs!
        child_max_b = np.max(np.linalg.norm(r_np[:, 1:, :], axis=-1), axis=1)
        bad_local = np.where((e_mm > 24.0) | (child_max_b > 2.25))[0]
        if len(bad_local) > 0:
            nb = len(bad_local)
            bad_tgts = mx.array(tgt_sub_all[s0 + bad_local], dtype=mx.float32)
            bad_tr0 = mx.array(tr_init_all[s0 + bad_local], dtype=mx.float32)
            bad_init_r = np.zeros((nb, 64, 3), dtype=np.float32)
            bad_init_r[:, 0, :] = root_aa_all[s0 + bad_local]
            if has_expr:
                bad_vbind = v_bind_locked_1[None, :, :] + mx.tensordot(
                    mx.array(exprs[s0 + bad_local]), expr_basis_sub_mx, axes=([1], [0])
                )
            else:
                bad_vbind = mx.broadcast_to(v_bind_locked_1[None, :, :], (nb, v_bind_locked_1.shape[0], 3))
            rec_r, rec_t, rec_e = _run_chunk_opt(
                mx.array(bad_init_r, dtype=mx.float32), bad_tr0, bad_tgts, bad_vbind,
                prev_rot, prev_tr, 0.0,
                mx.zeros((max(0, nb - 1),), dtype=mx.float32), mx.ones((nb,), dtype=mx.float32),
                max(90, stage_b_init_steps), 0.045,
            )
            rec_r_np = np.asarray(rec_r, dtype=np.float32)
            rec_t_np = np.asarray(rec_t, dtype=np.float32)
            rec_mm = rec_e * 1000.0
            for bi, li in enumerate(bad_local):
                if rec_mm[bi] < e_mm[li] - 1.0:
                    r_np[li] = rec_r_np[bi]
                    t_np[li] = rec_t_np[bi]
                    e_mm[li] = rec_mm[bi]
                    n_recovered += 1

        all_rots[s0:e0] = r_np
        all_trs[s0:e0] = t_np
        all_err_mm[s0:e0] = e_mm
        prev_rot = mx.array(r_np[-1], dtype=mx.float32)
        prev_tr = mx.array(t_np[-1], dtype=mx.float32)
        if progress_cb:
            progress_cb(f"Stage B frames {e0:3d}/{T}  median 3D loss={float(np.median(e_mm)):.1f} mm")

    stage_b_s = time.perf_counter() - t_b0

    # --- Stage C: True SO(3) Quaternion Zero-Phase 1-Euro Smoothing (immune to ±pi spin wraps!) ---
    hand_joint_ids = np.array(list(range(11, 32)) + list(range(35, 56)), dtype=np.int32)
    rots_smooth = smooth_rotations_so3(all_rots, freq=fps, min_cutoff=smooth_body_cutoff, beta=0.45)
    rots_hands = smooth_rotations_so3(all_rots[:, hand_joint_ids, :], freq=fps, min_cutoff=smooth_hand_cutoff, beta=1.0)
    rots_smooth[:, hand_joint_ids, :] = rots_hands
    trs_smooth = zero_phase_one_euro(all_trs, freq=fps, min_cutoff=smooth_body_cutoff, beta=0.35)

    # --- Stage D: Exact Full-Surface 30,584-Vertex Per-Part 3D Accuracy Evaluation ---
    skin_idx = corr.gnm_vertex_indices
    g_lh = body.vertex_group_mask("left_hand")[skin_idx]
    g_rh = body.vertex_group_mask("right_hand")[skin_idx]
    g_head = body.vertex_group_mask("head")[skin_idx] & ~(g_lh | g_rh)
    g_body = ~(g_lh | g_rh | g_head)

    eval_ids = np.linspace(0, T - 1, min(24, T), dtype=np.int32)
    all_e, lh_e, rh_e, hd_e, bd_e = [], [], [], [], []
    for fi in eval_ids:
        v_pred = np.asarray(body(locked_id, mx.array(exprs[fi]), mx.array(rots_smooth[fi]), mx.array(trs_smooth[fi])), dtype=np.float32)
        v_tgt = corr.transfer_numpy(mhr_world[fi])
        d_mm = np.linalg.norm(v_pred[skin_idx] - v_tgt, axis=-1) * 1000.0
        all_e.append(d_mm)
        lh_e.append(d_mm[g_lh])
        rh_e.append(d_mm[g_rh])
        hd_e.append(d_mm[g_head])
        bd_e.append(d_mm[g_body])
    all_e = np.concatenate(all_e)
    metrics = {
        "frames": T,
        "n_fit_verts": n_fit_verts,
        "transfer_seconds": round(xfer_s, 3),
        "stage_a_seconds": round(stage_a_s, 2),
        "stage_b_seconds": round(stage_b_s, 2),
        "tracking_fps": round(T / max(stage_b_s, 1e-3), 2),
        "peak_mlx_gb": round(mx.get_peak_memory() / (1024**3), 3),
        "vertex_err_all_median_mm": round(float(np.median(all_e)), 2),
        "vertex_err_all_mean_mm": round(float(np.mean(all_e)), 2),
        "vertex_err_all_p95_mm": round(float(np.percentile(all_e, 95)), 2),
        "vertex_err_body_median_mm": round(float(np.median(np.concatenate(bd_e))), 2),
        "vertex_err_head_median_mm": round(float(np.median(np.concatenate(hd_e))), 2),
        "vertex_err_left_hand_median_mm": round(float(np.median(np.concatenate(lh_e))), 2),
        "vertex_err_right_hand_median_mm": round(float(np.median(np.concatenate(rh_e))), 2),
    }

    return RetargetResult(
        skeleton_pca_z=np.asarray(z_skel_locked, dtype=np.float32),
        skeleton_scales=np.asarray(skel_scales_locked, dtype=np.float32),
        surface_identity=np.asarray(surf_locked, dtype=np.float32),
        identity=np.asarray(locked_id, dtype=np.float32),
        expression=exprs.astype(np.float32),
        rotations=rots_smooth.astype(np.float32),
        translation=trs_smooth.astype(np.float32),
        metrics=metrics,
    )
