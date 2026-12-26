"""Apple Vision ANE + Pure-MLX Differentiable 2D-to-3D Arm & Wrist IK Refiner.

In tight portrait dance videos where hands reach toward the camera lens (`f070 / f100 / f275`),
monocular 3D body estimators (`SAM 3D Body`) suffer severe foreshortening errors — occasionally
snapping wrists up to the head or tucking them too tightly against the chest.

This pure-MLX module refines ONLY the 4 arm joints (`right_arm=9`, `right_forearm=10`,
`left_arm=33`, `left_forearm=34`) using Apple Vision 2D elbow & wrist detections with:
  1. **Shoulder-relative metric `(dX, dY)` projection** (immune to FOV/zoom mismatch).
  2. **Foreshortening-aware forward depth hint** (pushes hands naturally forward toward `+Z`
     when 2D forearm is strongly foreshortened, unless original 3D pose was clearly behind back).
  3. **Confidence-gated $C^2$-smooth `@mx.compile` Adam IK** with strict `1-DoF` elbow hinge
     constraint — leaving low-confidence/occluded frames anchored smoothly to the original 3D rig.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Callable

import mlx.core as mx
import numpy as np
from scipy.signal import butter, sosfiltfilt

from mlx_gnm.mocap.editor import GNMBodyMotionAsset
from mlx_gnm.mocap.torso_refiner import extract_apple_vision_torso_data
from mlx_gnm.shape import GNMShapeMLX, JointRotationFrame

# GNM Body 64-joint indices for both arms
_R_SH, _R_ELB, _R_WRI = 9, 10, 11
_L_SH, _L_ELB, _L_WRI = 33, 34, 35


def _smooth_targets_with_mask(arr: np.ndarray, mask: np.ndarray, fps: float, cutoff_hz: float = 4.2) -> np.ndarray:
    """Zero-phase Butterworth smooth masked `(T, ...)` target arrays along axis 0."""
    T = arr.shape[0]
    if T < 15 or int((mask > 0.05).sum()) < 4:
        return arr.astype(np.float32)
    out = arr.astype(np.float64).copy()
    valid = mask > 0.05
    idx_v = np.where(valid)[0]
    idx_b = np.where(~valid)[0]
    flat = out.reshape(T, -1)
    for c in range(flat.shape[1]):
        if len(idx_b) > 0:
            flat[idx_b, c] = np.interp(idx_b, idx_v, flat[idx_v, c])
    nyq = 0.5 * max(float(fps), 1.0)
    wn = float(np.clip(cutoff_hz / max(nyq, 1e-3), 0.02, 0.85))
    sos = butter(2, wn, btype="low", output="sos")
    sm = sosfiltfilt(sos, flat, axis=0)
    return sm.reshape(arr.shape).astype(np.float32)


def refine_arms_with_vision(
    asset: GNMBodyMotionAsset,
    video_path: str | Path,
    body: GNMShapeMLX | None = None,
    *,
    vis_frames: list[dict] | None = None,
    pose_cache_path: str | Path | None = None,
    ik_steps: int = 120,
    ik_lr: float = 0.025,
    conf_thresh: float = 0.25,
    progress_cb: Callable[[str], None] | None = None,
) -> tuple[GNMBodyMotionAsset, dict]:
    """Refine `(R/L shoulder, R/L elbow)` rotations to match RTMPose-133 (fallback: Apple Vision) 2D elbows & wrists."""
    t0 = time.perf_counter()
    vp = Path(video_path)
    if vis_frames is None:
        if not vp.exists():
            return asset.copy(), {"applied": False, "reason": "no_video"}
        from mlx_gnm.mocap.rtmpose_tracker import load_or_extract_rtmpose_frames

        if progress_cb:
            progress_cb("RTMPose-133 正在读取/提取 2D 手肘与手腕关键点...")
        vis_frames = load_or_extract_rtmpose_frames(vp, cache_path=pose_cache_path, progress_cb=progress_cb)
        if not vis_frames or len(vis_frames) < 4:
            if progress_cb:
                progress_cb("RTMPose 不可用，回退至 Apple Vision ANE 提取...")
            vis_frames = extract_apple_vision_torso_data(vp)
            conf_thresh = min(conf_thresh, 0.16)
    if not vis_frames or len(vis_frames) < 4:
        return asset.copy(), {"applied": False, "reason": "pose_2d_unavailable"}

    if body is None:
        body = GNMShapeMLX.from_default_body(rotation_frame=JointRotationFrame(asset.rotation_frame))

    T = asset.num_frames
    n_vis = min(T, len(vis_frames))
    fps = float(asset.fps)
    meta = asset.camera_meta or {}
    mw = float(meta.get("width", 540))
    mh = float(meta.get("height", 960))

    id_1 = mx.array(asset.identity, dtype=mx.float32)
    j_bind = body.joint_positions_bind_pose(id_1)
    j_bind_b = mx.broadcast_to(j_bind[None, :, :], (T, body.num_joints, 3))
    rots_base_mx = mx.array(asset.rotations, dtype=mx.float32)
    trs_base_mx = mx.array(asset.translation, dtype=mx.float32)

    tfs_init = body.joint_transforms_world(j_bind_b, rots_base_mx, trs_base_mx)
    mx.eval(tfs_init, j_bind)
    j_init = np.asarray(tfs_init[..., :3, 3], dtype=np.float32)
    jb_np = np.asarray(j_bind, dtype=np.float32)

    sh_width_3d = float(np.linalg.norm(jb_np[_L_SH] - jb_np[_R_SH]))
    l_fore_3d = float(np.linalg.norm(jb_np[_L_WRI] - jb_np[_L_ELB]))
    r_fore_3d = float(np.linalg.norm(jb_np[_R_WRI] - jb_np[_R_ELB]))

    # Estimate robust median 2D shoulder width for scale (`m_per_px`)
    sh_ws = []
    for t in range(n_vis):
        p = vis_frames[t].get("pose") or {}
        if "l_sh" in p and "r_sh" in p and p["l_sh"][2] > 0.14 and p["r_sh"][2] > 0.14:
            dx = (p["l_sh"][0] - p["r_sh"][0]) * mw
            dy = (p["l_sh"][1] - p["r_sh"][1]) * mh
            sw = float(np.hypot(dx, dy))
            if sw > 40.0:
                sh_ws.append(sw)
    if len(sh_ws) < 4:
        return asset.copy(), {"applied": False, "reason": "insufficient_shoulder_refs"}
    med_sh_px = float(np.median(sh_ws))
    m_per_px_med = sh_width_3d / max(med_sh_px, 1.0)

    # Build shoulder-relative `(dX, dY)` metric targets + confidence weights for L/R elbows & wrists
    # Initialize to current 3D positions so low-confidence frames gently stay close to baseline!
    elb_xy_tgt = np.zeros((T, 2, 2), dtype=np.float32)  # [t, 0=R/1=L, x/y]
    wri_xy_tgt = np.zeros((T, 2, 2), dtype=np.float32)
    wri_z_hint = np.zeros((T, 2), dtype=np.float32)     # forward +Z hint when strongly foreshortened
    w_elb = np.zeros((T, 2), dtype=np.float32)
    w_wri = np.zeros((T, 2), dtype=np.float32)
    w_fwd = np.zeros((T, 2), dtype=np.float32)

    for s_idx, (sh_j, elb_j, wri_j) in enumerate(((_R_SH, _R_ELB, _R_WRI), (_L_SH, _L_ELB, _L_WRI))):
        elb_xy_tgt[:, s_idx, 0] = j_init[:, elb_j, 0] - j_init[:, sh_j, 0]
        elb_xy_tgt[:, s_idx, 1] = j_init[:, elb_j, 1] - j_init[:, sh_j, 1]
        wri_xy_tgt[:, s_idx, 0] = j_init[:, wri_j, 0] - j_init[:, sh_j, 0]
        wri_xy_tgt[:, s_idx, 1] = j_init[:, wri_j, 1] - j_init[:, sh_j, 1]
        wri_z_hint[:, s_idx] = j_init[:, wri_j, 2] - j_init[:, sh_j, 2]

    for t in range(n_vis):
        p = vis_frames[t].get("pose") or {}
        if "l_sh" in p and "r_sh" in p and p["l_sh"][2] > 0.14 and p["r_sh"][2] > 0.14:
            sw = float(np.hypot((p["l_sh"][0] - p["r_sh"][0]) * mw, (p["l_sh"][1] - p["r_sh"][1]) * mh))
            m_px = sh_width_3d / float(np.clip(sw, 0.72 * med_sh_px, 1.38 * med_sh_px))
        else:
            m_px = m_per_px_med

        for s_idx, (sh_k, elb_k, wri_k, sh_j, wri_j, f_len) in enumerate((
            ("r_sh", "r_elb", "r_wri", _R_SH, _R_WRI, r_fore_3d),
            ("l_sh", "l_elb", "l_wri", _L_SH, _L_WRI, l_fore_3d),
        )):
            if sh_k not in p or p[sh_k][2] < 0.12:
                continue
            sx, sy = p[sh_k][0] * mw, p[sh_k][1] * mh
            if elb_k in p and p[elb_k][2] >= conf_thresh:
                ex, ey = p[elb_k][0] * mw, p[elb_k][1] * mh
                elb_xy_tgt[t, s_idx, 0] = float(np.clip((ex - sx) * m_px, -0.45, 0.45))
                elb_xy_tgt[t, s_idx, 1] = float(np.clip(-(ey - sy) * m_px, -0.45, 0.40))
                w_elb[t, s_idx] = float(np.clip((p[elb_k][2] - conf_thresh) / 0.30, 0.35, 1.0))

            if wri_k in p and p[wri_k][2] >= conf_thresh:
                wx, wy = p[wri_k][0] * mw, p[wri_k][1] * mh
                dx_w = float(np.clip((wx - sx) * m_px, -0.68, 0.68))
                dy_w = float(np.clip(-(wy - sy) * m_px, -0.68, 0.62))
                wri_xy_tgt[t, s_idx, 0] = dx_w
                wri_xy_tgt[t, s_idx, 1] = dy_w
                w_wri[t, s_idx] = float(np.clip((p[wri_k][2] - conf_thresh) / 0.30, 0.45, 1.0))

                # Foreshortening detection: if 2D forearm is much shorter than 3D forearm and hand isn't clearly behind back
                if elb_k in p and p[elb_k][2] >= conf_thresh:
                    d2_fore = float(np.hypot((wx - p[elb_k][0] * mw) * m_px, (wy - p[elb_k][1] * mh) * m_px))
                    orig_dz = float(j_init[t, wri_j, 2] - j_init[t, sh_j, 2])
                    if d2_fore < 0.78 * f_len and orig_dz > -0.06:
                        dz_fore = float(np.sqrt(max(0.0, f_len * f_len - d2_fore * d2_fore)))
                        wri_z_hint[t, s_idx] = float(np.clip(dz_fore + 0.08, 0.14, 0.46))
                        w_fwd[t, s_idx] = 0.65 * w_wri[t, s_idx]

    # Smooth targets cleanly (zero phase) so wrists glide smoothly without detector jitter
    for s_idx in (0, 1):
        elb_xy_tgt[:, s_idx] = _smooth_targets_with_mask(elb_xy_tgt[:, s_idx], w_elb[:, s_idx], fps, cutoff_hz=4.0)
        wri_xy_tgt[:, s_idx] = _smooth_targets_with_mask(wri_xy_tgt[:, s_idx], w_wri[:, s_idx], fps, cutoff_hz=4.2)
        # Feather weights slightly so transitions into/out of occluded frames are silky!
        if T >= 7:
            ker = np.ones((7,), dtype=np.float32) / 7.0
            w_elb[:, s_idx] = np.convolve(np.pad(w_elb[:, s_idx], 3, mode="edge"), ker, mode="valid")[:T]
            w_wri[:, s_idx] = np.convolve(np.pad(w_wri[:, s_idx], 3, mode="edge"), ker, mode="valid")[:T]
            w_fwd[:, s_idx] = np.convolve(np.pad(w_fwd[:, s_idx], 3, mode="edge"), ker, mode="valid")[:T]

    elb_xy_mx = mx.array(elb_xy_tgt, dtype=mx.float32)
    wri_xy_mx = mx.array(wri_xy_tgt, dtype=mx.float32)
    wri_z_mx = mx.array(wri_z_hint, dtype=mx.float32)
    we_mx = mx.array(w_elb, dtype=mx.float32)
    ww_mx = mx.array(w_wri, dtype=mx.float32)
    wf_mx = mx.array(w_fwd, dtype=mx.float32)

    # Preserve original 3D Z depth relative to shoulder so 2D (X, Y) IK NEVER sucks arms back into the torso!
    orig_ez_mx = mx.array(
        np.stack([j_init[:, _R_ELB, 2] - j_init[:, _R_SH, 2], j_init[:, _L_ELB, 2] - j_init[:, _L_SH, 2]], axis=-1),
        dtype=mx.float32,
    )
    orig_wz_mx = mx.array(
        np.stack([j_init[:, _R_WRI, 2] - j_init[:, _R_SH, 2], j_init[:, _L_WRI, 2] - j_init[:, _L_SH, 2]], axis=-1),
        dtype=mx.float32,
    )

    arm_mask_np = np.zeros((1, body.num_joints, 1), dtype=np.float32)
    for j in (_R_SH, _R_ELB, _L_SH, _L_ELB):
        arm_mask_np[0, j, 0] = 1.0
    arm_mask_mx = mx.array(arm_mask_np)
    elbow_ids_mx = mx.array([_R_ELB, _L_ELB], dtype=mx.int32)

    def _loss(d_rot: mx.array) -> mx.array:
        d_eff = d_rot * arm_mask_mx
        rots_cur = rots_base_mx + d_eff
        tfs = body.joint_transforms_world(j_bind_b, rots_cur, trs_base_mx)
        jp = tfs[..., :3, 3]  # (T, 64, 3)

        # 1. Shoulder-relative 2D elbow & wrist reprojection match
        re_xy = jp[:, _R_ELB, :2] - jp[:, _R_SH, :2]
        rw_xy = jp[:, _R_WRI, :2] - jp[:, _R_SH, :2]
        le_xy = jp[:, _L_ELB, :2] - jp[:, _L_SH, :2]
        lw_xy = jp[:, _L_WRI, :2] - jp[:, _L_SH, :2]
        l_elb = 14.0 * mx.mean(we_mx[:, 0] * mx.sum((re_xy - elb_xy_mx[:, 0]) ** 2, axis=-1) + we_mx[:, 1] * mx.sum((le_xy - elb_xy_mx[:, 1]) ** 2, axis=-1))
        l_wri = 28.0 * mx.mean(ww_mx[:, 0] * mx.sum((rw_xy - wri_xy_mx[:, 0]) ** 2, axis=-1) + ww_mx[:, 1] * mx.sum((lw_xy - wri_xy_mx[:, 1]) ** 2, axis=-1))

        # 2. Foreshortening forward +Z push + Z-depth fidelity prior (never suck arms backward into chest!)
        re_z = jp[:, _R_ELB, 2] - jp[:, _R_SH, 2]
        le_z = jp[:, _L_ELB, 2] - jp[:, _L_SH, 2]
        rw_z = jp[:, _R_WRI, 2] - jp[:, _R_SH, 2]
        lw_z = jp[:, _L_WRI, 2] - jp[:, _L_SH, 2]
        l_fwd = 8.0 * mx.mean(wf_mx[:, 0] * ((rw_z - wri_z_mx[:, 0]) ** 2) + wf_mx[:, 1] * ((lw_z - wri_z_mx[:, 1]) ** 2))
        l_z_keep = 6.5 * mx.mean(
            (re_z - orig_ez_mx[:, 0]) ** 2 + (le_z - orig_ez_mx[:, 1]) ** 2
            + (rw_z - orig_wz_mx[:, 0]) ** 2 + (lw_z - orig_wz_mx[:, 1]) ** 2
        )

        # 2b. Ellipsoidal torso anti-clipping collision barrier (zero forearm/wrist penetration into chest/belly!)
        t_axis = 0.5 * (jp[:, 2, :] + jp[:, 3, :])  # mid-upper torso center
        y_lo = jp[:, 0, 1] - 0.04
        y_hi = jp[:, 3, 1] + 0.09
        l_collide = mx.array(0.0, dtype=mx.float32)
        for ej, wj in ((_R_ELB, _R_WRI), (_L_ELB, _L_WRI)):
            pe = jp[:, ej, :]
            pw = jp[:, wj, :]
            for alpha in (0.0, 0.33, 0.67, 1.0):
                p = pe * (1.0 - alpha) + pw * alpha
                in_y = (p[:, 1] > y_lo) & (p[:, 1] < y_hi)
                dx = (p[:, 0] - t_axis[:, 0]) / 0.165
                dz = p[:, 2] - t_axis[:, 2]
                # Asymmetric Z radius clears full bust (+Z=0.175m) cleanly as well as back (-Z=0.125m)
                rz = mx.where(dz >= 0.0, 0.175, 0.125)
                dist2 = dx * dx + (dz / rz) ** 2
                pen = mx.maximum(1.0 - mx.sqrt(dist2 + 1e-6), 0.0)
                l_collide = l_collide + mx.mean(mx.where(in_y, pen * pen, 0.0))
        l_collide = 120.0 * l_collide

        # 3. Mild fidelity prior + strict anatomical 1-DoF elbow hinge (no backward/twisted elbows!)
        l_reg = 0.045 * mx.mean(d_eff * d_eff)
        r_ba = body.world_aligned_to_bone_aligned_rotations(rots_cur)
        elbs = mx.take(r_ba, elbow_ids_mx, axis=-2)
        l_hinge = 0.9 * mx.mean(elbs[..., 0] ** 2 + 2.0 * (elbs[..., 2] ** 2) + 3.0 * (mx.maximum(-elbs[..., 1] + 0.02, 0.0) ** 2))

        # 4. C^2 temporal smoothness strictly on modified arm deltas
        if T > 2:
            d1 = d_eff[1:] - d_eff[:-1]
            d2 = d_eff[2:] - 2.0 * d_eff[1:-1] + d_eff[:-2]
            l_sm = 0.25 * mx.mean(d1 * d1) + 1.2 * mx.mean(d2 * d2)
        elif T > 1:
            l_sm = 0.25 * mx.mean((d_eff[1:] - d_eff[:-1]) ** 2)
        else:
            l_sm = mx.array(0.0, dtype=mx.float32)

        return l_elb + l_wri + l_fwd + l_z_keep + l_collide + l_reg + l_hinge + l_sm

    vg = mx.value_and_grad(_loss)

    @mx.compile
    def _step(dr, m, v, lr, b1t, b2t):
        loss, g = vg(dr)
        b1, b2, eps = 0.9, 0.999, 1e-8
        m = b1 * m + (1.0 - b1) * g
        v = b2 * v + (1.0 - b2) * (g * g)
        dr = dr - lr * (m / (1.0 - b1t)) / (mx.sqrt(v / (1.0 - b2t)) + eps)
        return dr, m, v, loss

    dr = mx.zeros_like(rots_base_mx)
    m = mx.zeros_like(dr)
    v = mx.zeros_like(dr)
    for s in range(1, ik_steps + 1):
        b1t = mx.array(0.9 ** s, dtype=mx.float32)
        b2t = mx.array(0.999 ** s, dtype=mx.float32)
        lr_s = mx.array(ik_lr * (0.5 + 0.5 * np.cos(np.pi * (s - 1) / max(ik_steps, 1))), dtype=mx.float32)
        dr, m, v, l_val = _step(dr, m, v, lr_s, b1t, b2t)
    mx.eval(dr, l_val)

    rots_out = np.asarray(rots_base_mx + dr * arm_mask_mx, dtype=np.float32)
    tfs_after = body.joint_transforms_world(j_bind_b, mx.array(rots_out), trs_base_mx)
    mx.eval(tfs_after)
    j_after = np.asarray(tfs_after[..., :3, 3], dtype=np.float32)

    # Measure mean 2D wrist error reduction on valid detected frames
    errs_b, errs_a = [], []
    for s_idx, (sh_j, wri_j) in enumerate(((_R_SH, _R_WRI), (_L_SH, _L_WRI))):
        ok = w_wri[:, s_idx] > 0.25
        if ok.any():
            eb = np.linalg.norm((j_init[ok, wri_j, :2] - j_init[ok, sh_j, :2]) - wri_xy_tgt[ok, s_idx], axis=-1) * 100.0
            ea = np.linalg.norm((j_after[ok, wri_j, :2] - j_after[ok, sh_j, :2]) - wri_xy_tgt[ok, s_idx], axis=-1) * 100.0
            errs_b.append(float(eb.mean()))
            errs_a.append(float(ea.mean()))

    out = asset.copy()
    out.rotations = rots_out
    report = {
        "applied": True,
        "seconds": round(time.perf_counter() - t0, 2),
        "r_wrist_valid_ratio": round(float((w_wri[:, 0] > 0.25).mean()), 3),
        "l_wrist_valid_ratio": round(float((w_wri[:, 1] > 0.25).mean()), 3),
        "wrist_err_before_cm": round(float(np.mean(errs_b)), 2) if errs_b else 0.0,
        "wrist_err_after_cm": round(float(np.mean(errs_a)), 2) if errs_a else 0.0,
        "foreshortened_frames_pushed_fwd": int((w_fwd > 0.15).any(axis=1).sum()),
    }
    out.metrics = {**out.metrics, "vision_arm_refiner": report}
    if progress_cb:
        progress_cb(
            f"手臂 2D->3D IK 校准完成 ({report['seconds']:.1f}s) | 手腕误差 "
            f"{report['wrist_err_before_cm']:.1f} -> {report['wrist_err_after_cm']:.1f} cm "
            f"(前伸透视修正 {report['foreshortened_frames_pushed_fwd']} 帧)"
        )
    return out, report
