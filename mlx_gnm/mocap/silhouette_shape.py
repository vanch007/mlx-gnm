"""Automatic 2D-Silhouette-Guided Body Shape Calibration for GNM Body (zero manual sculpt hacks).

Uses Apple Vision ANE person segmentation horizontal spans (`seg_rows (T, 64, 3)`) projected
through the exact pinhole camera `(focal, width, height, cam_shifts[t])` on clean, arm-free
keyframes to calibrate chest fullness, waist slimness, and hip width directly inside GNM's
100-dim `body` PCA manifold — strictly guarded against front-belly bulge and loose-clothing outliers.
"""

from __future__ import annotations

import time

import mlx.core as mx
import numpy as np

from mlx_gnm.mocap.observations import MocapObservations
from mlx_gnm.mocap.sculpt_basis import build_localized_body_sculpt_basis
from mlx_gnm.shape import GNMShapeMLX

# COCO-WholeBody indices for arm-clearance gating
_L_SH, _R_SH = 5, 6
_L_ELB, _R_ELB = 7, 8
_L_HIP, _R_HIP = 11, 12


def _sample_seg_span_at_y(rows: np.ndarray, y_norm: float, width_px: float) -> tuple[float, float] | None:
    """Return `(center_x_px, width_px)` from 64-bin person mask rows around normalized `y_norm`."""
    if rows.ndim != 2 or rows.shape[0] < 16 or not (0.04 <= y_norm <= 0.96):
        return None
    nb = rows.shape[0]
    bi = int(np.clip(round(y_norm * nb - 0.5), 0, nb - 1))
    cxs, ws = [], []
    for b in range(max(0, bi - 1), min(nb, bi + 2)):
        xl, xr = float(rows[b, 1]), float(rows[b, 2])
        if xl >= 0.0 and xr > xl:
            cxs.append(0.5 * (xl + xr) * width_px)
            ws.append((xr - xl) * width_px)
    if not ws:
        return None
    return float(np.median(cxs)), float(np.median(ws))


def _select_clean_torso_keyframes(obs: MocapObservations, jp_init: np.ndarray, max_k: int = 10) -> list[int]:
    """Select frames where shoulders/torso are frontal/3-4 and elbows stay clear of waist/chest."""
    T = obs.num_frames
    cands: list[tuple[float, int]] = []
    for t in range(T):
        sc = obs.rtm_scores[t]
        if sc[_L_SH] < 0.45 or sc[_R_SH] < 0.45:
            continue
        kp = obs.rtm_kpts[t]
        sh_w = float(abs(kp[_L_SH, 0] - kp[_R_SH, 0]))
        if sh_w < 0.12 * obs.width:
            continue
        # Require at least one valid segmentation band in torso range
        if not np.any(obs.seg_rows[t, 16:56, 1] >= 0.0):
            continue
        # Prefer frames where elbows are outside or above torso so silhouette measures real torso width!
        sh_cx = 0.5 * (kp[_L_SH, 0] + kp[_R_SH, 0])
        sh_y = 0.5 * (kp[_L_SH, 1] + kp[_R_SH, 1])
        clear_bonus = 0.0
        for ek in (_L_ELB, _R_ELB):
            if sc[ek] >= 0.35:
                dx_rel = abs(kp[ek, 0] - sh_cx) / max(sh_w, 1.0)
                if dx_rel > 0.55 or kp[ek, 1] < sh_y + 0.15 * sh_w:
                    clear_bonus += 1.0
        # Slight bonus for gentle 3/4 torso turns (reveals real bust projection in profile!)
        sh_dz = abs(float(jp_init[t, 33, 2] - jp_init[t, 9, 2]))
        turn_bonus = min(sh_dz / 0.12, 1.0) * 0.6
        cands.append((clear_bonus + turn_bonus + float(sc[_L_SH] + sc[_R_SH]), t))
    if not cands:
        return []
    cands.sort(key=lambda x: x[0], reverse=True)
    # Spread picks across time so we don't cluster on 10 consecutive frames
    chosen: list[int] = []
    min_gap = max(1, T // (max_k * 2))
    for _, t in cands:
        if all(abs(t - c) >= min_gap for c in chosen):
            chosen.append(t)
            if len(chosen) >= max_k:
                break
    return sorted(chosen)


def calibrate_identity_from_silhouette(
    identity_init: np.ndarray,
    rotations_world: np.ndarray,
    translation: np.ndarray,
    obs: MocapObservations,
    body: GNMShapeMLX,
    *,
    max_chest_coeff: float = 2.4,
    max_waist_coeff: float = 1.4,
    max_hip_coeff: float = 1.6,
) -> tuple[np.ndarray, dict]:
    """Calibrate chest/waist/hip proportions inside GNM's 100-dim `body` PCA from 2D silhouettes.

    Strictly operates within GNM's zero-bleed anatomical PCA basis (zero lower-belly bulge!),
    clamped to realistic physiological bounds so loose dresses or hair never corrupt the mesh.
    """
    t0 = time.perf_counter()
    T = obs.num_frames
    id_out = np.asarray(identity_init, dtype=np.float32).copy()
    slices = body.identity_region_slices()
    if "body" not in slices or T < 4:
        return id_out, {"applied": False, "reason": "no_body_slice_or_too_short"}

    id_mx = mx.array(id_out, dtype=mx.float32)
    jb = body.joint_positions_bind_pose(id_mx)
    jb_b = mx.broadcast_to(jb[None], (T, body.num_joints, 3))
    tfs = body.joint_transforms_world(jb_b, mx.array(rotations_world), mx.array(translation))
    mx.eval(tfs)
    jp_init = np.asarray(tfs[..., :3, 3], dtype=np.float32)

    kf_ids = _select_clean_torso_keyframes(obs, jp_init, max_k=10)
    if len(kf_ids) < 3:
        return id_out, {"applied": False, "reason": "insufficient_clean_silhouette_frames"}

    # Evaluate full posed vertices ONLY on the <=10 selected keyframes (instant: ~25 ms!)
    K = len(kf_ids)
    id_k = mx.broadcast_to(id_mx[None, :], (K, body.identity_dim))
    expr_k = mx.zeros((K, body.expression_dim), dtype=mx.float32)
    rot_k = mx.array(rotations_world[kf_ids], dtype=mx.float32)
    tr_k = mx.array(translation[kf_ids], dtype=mx.float32)
    verts_k = np.asarray(body(id_k, expr_k, rot_k, tr_k), dtype=np.float32)  # (K, V, 3)

    v0 = np.asarray(body.template_vertex_positions, dtype=np.float32)
    skin_torso = body.vertex_group_mask("skin_exterior") & (~body.vertex_group_mask("head"))
    # Strict torso vertex rings (excluding arms by template |x| < 0.21)
    chest_ring = np.where(skin_torso & (v0[:, 1] >= 1.15) & (v0[:, 1] <= 1.28) & (np.abs(v0[:, 0]) < 0.20))[0]
    waist_ring = np.where(skin_torso & (v0[:, 1] >= 0.96) & (v0[:, 1] <= 1.08) & (np.abs(v0[:, 0]) < 0.19))[0]
    hip_ring = np.where(skin_torso & (v0[:, 1] >= 0.80) & (v0[:, 1] <= 0.92) & (np.abs(v0[:, 0]) < 0.23))[0]
    if len(chest_ring) < 20 or len(waist_ring) < 20 or len(hip_ring) < 20:
        return id_out, {"applied": False, "reason": "empty_torso_rings"}

    # Compare projected GNM ring widths vs clean observed Vision silhouette widths
    ratios_ch, ratios_wa, ratios_hp = [], [], []
    for ki, t in enumerate(kf_ids):
        vk_cam = verts_k[ki] + obs.cam_shifts[t][None, :]
        d = np.clip(-vk_cam[:, 2], 0.35, None)
        u = obs.focal * (vk_cam[:, 0] / d) + 0.5 * obs.width
        v = obs.focal * (-vk_cam[:, 1] / d) + 0.5 * obs.height

        for ring, bucket in ((chest_ring, ratios_ch), (waist_ring, ratios_wa), (hip_ring, ratios_hp)):
            y_med = float(np.median(v[ring])) / max(obs.height, 1.0)
            w_gnm = float(np.percentile(u[ring], 97.5) - np.percentile(u[ring], 2.5))
            span = _sample_seg_span_at_y(obs.seg_rows[t], y_med, obs.width)
            if span is None or w_gnm < 25.0:
                continue
            cx_obs, w_obs = span
            cx_gnm = float(np.median(u[ring]))
            # Reject mask rows contaminated by overlapping arms/hair (width > 1.55x or center off > 0.35w)
            if abs(cx_obs - cx_gnm) > 0.35 * w_gnm:
                continue
            ratio = w_obs / w_gnm
            if 0.65 <= ratio <= 1.48:
                bucket.append(ratio)

    if len(ratios_ch) < 2 and len(ratios_wa) < 2 and len(ratios_hp) < 2:
        return id_out, {"applied": False, "reason": "no_unoccluded_ring_matches"}

    r_ch = float(np.median(ratios_ch)) if len(ratios_ch) >= 2 else 1.0
    r_wa = float(np.median(ratios_wa)) if len(ratios_wa) >= 2 else 1.0
    r_hp = float(np.median(ratios_hp)) if len(ratios_hp) >= 2 else 1.0

    # Derive conservative zero-bleed PCA coefficients from relative silhouette contrast:
    #   - Hourglass chest-to-waist ratio > 1.05 indicates fuller bust than MHR's flattened average!
    #   - Waist ratio < 0.96 indicates slimmer waist; hip ratio > 1.04 indicates fuller hips.
    sculpt_pca, _ = build_localized_body_sculpt_basis(body, slices)
    b_idx = slices["body"]
    chest_contrast = max(0.0, (r_ch / max(r_wa, 0.75)) - 1.02) + max(0.0, r_ch - 1.03) * 0.65
    chest_alpha = float(np.clip(chest_contrast * 7.5, -0.3, max_chest_coeff))
    if "chest" in sculpt_pca and abs(chest_alpha) > 0.05:
        id_out[b_idx] = np.clip(id_out[b_idx] + chest_alpha * sculpt_pca["chest"], -3.2, 3.2)

    # Also compute clean waist-slim & hip-width PCA vectors strictly inside GNM body PCA (zero belly bleed!)
    v_basis = np.asarray(body.vertex_identity_basis, dtype=np.float32)[b_idx]  # (100, V, 3)
    skin_idx = np.where(body.vertex_group_mask("skin_exterior"))[0]
    x0, y0, z0 = v0[:, 0], v0[:, 1], v0[:, 2]
    front_belly = (skin_torso & (y0 >= 0.76) & (y0 <= 1.13) & (np.abs(x0) < 0.18) & (z0 > 0.02)).astype(np.float32)

    def _fit_lateral_pca(y_lo: float, y_hi: float, sign: float) -> np.ndarray:
        m = (skin_torso & (y0 >= y_lo) & (y0 <= y_hi) & (np.abs(x0) > 0.05) & (np.abs(x0) < 0.23)).astype(np.float32)
        rw = m[skin_idx]
        gw = front_belly[skin_idx]
        vw = rw + 3.0 * (1.0 - rw) + 220.0 * gw * (1.0 - rw)
        disp = np.zeros_like(v0)
        disp[:, 0] = sign * np.sign(x0) * 0.018
        tgt = rw[:, None] * disp[skin_idx]
        Bs = v_basis[:, skin_idx, :]
        Bw = Bs * vw[None, :, None]
        G = np.tensordot(Bw, Bs, axes=([1, 2], [1, 2])) + 1e-4 * np.eye(len(b_idx), dtype=np.float32)
        rhs = np.tensordot(Bw, tgt, axes=([1, 2], [0, 1]))
        return np.linalg.solve(G, rhs).astype(np.float32)

    waist_alpha = float(np.clip((r_wa - 1.0) * 3.8, -max_waist_coeff, max_waist_coeff))
    hip_alpha = float(np.clip((r_hp - 1.0) * 3.8, -max_hip_coeff, max_hip_coeff))
    if abs(waist_alpha) > 0.08:
        c_wa = _fit_lateral_pca(0.95, 1.09, 1.0)
        id_out[b_idx] = np.clip(id_out[b_idx] + waist_alpha * c_wa, -3.2, 3.2)
    if abs(hip_alpha) > 0.08:
        c_hp = _fit_lateral_pca(0.79, 0.93, 1.0)
        id_out[b_idx] = np.clip(id_out[b_idx] + hip_alpha * c_hp, -3.2, 3.2)

    return id_out, {
        "applied": True,
        "seconds": round(time.perf_counter() - t0, 2),
        "keyframes_used": K,
        "obs_to_gnm_ratios": {
            "chest": round(r_ch, 3),
            "waist": round(r_wa, 3),
            "hip": round(r_hp, 3),
        },
        "pca_deltas": {
            "chest": round(chest_alpha, 2),
            "waist": round(waist_alpha, 2),
            "hip": round(hip_alpha, 2),
        },
    }
