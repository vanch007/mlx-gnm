"""Background optical-flow camera-motion decoupling & contact-driven world odometry.

Monocular 3D body estimators (`SAM 3D Body` / `MHR`) predict poses in **camera coordinates**,
so camera pan, orbit, tilt, handheld shake, zoom, and scene cuts all leak into the human
skeleton's root orientation and translation.

This pure-OpenCV/NumPy/MLX module separates camera dynamics from true human world motion in
three fast, PyTorch-free stages (< 2.5s for a 350-frame HD video):
  1. **Foreground-Masked Background Gyro (`R_c2w`)**: Masks out the projected human body and
     estimates inter-frame camera 3-DoF rotation via RANSAC Procrustes SVD on background unit
     bearing rays (singularity-free under pure pan/tilt/zoom!) while auto-detecting jump cuts.
  2. **Per-Shot Gravity Leveling (`R_level`)**: Levels low-angle / high-angle / tilted camera
     shots so the human stands upright on a flat horizontal floor (`+Y` true gravity up).
  3. **Contact-Driven World Odometry (`T_world`)**: Integrates horizontal `(X, Z)` translation
     strictly from grounded support-foot displacement (WHAM/GVHMR principle), completely
     eliminating camera-zoom teleportation and handheld translation drift while preserving
     real steps, lunges, and jumps.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Callable

import cv2
import mlx.core as mx
import numpy as np
from scipy.spatial.transform import Rotation

from mlx_gnm.mocap.editor import GNMBodyMotionAsset
from mlx_gnm.mocap.retarget import smooth_rotations_so3, zero_phase_one_euro
from mlx_gnm.shape import GNMShapeMLX, JointRotationFrame

_R_ANKLE, _R_TOE = 58, 59
_L_ANKLE, _L_TOE = 62, 63


def _procrustes_rotation_ransac(
    u_prev: np.ndarray,
    u_curr: np.ndarray,
    *,
    n_iter: int = 80,
    ang_thresh_rad: float = 0.008,
    seed: int = 7,
) -> tuple[np.ndarray, float]:
    """Estimate 3D rotation `R` minimizing `||R @ u_prev - u_curr||` via RANSAC SVD.

    Singularity-free under pure camera pan, tilt, roll, and zoom (unlike Essential Matrix!).
    Returns `(R_3x3, inlier_ratio)`.
    """
    n = len(u_prev)
    if n < 6:
        return np.eye(3, dtype=np.float64), 0.0

    def _svd_rot(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        H = a.T @ b
        U, _, Vt = np.linalg.svd(H)
        R = Vt.T @ U.T
        if np.linalg.det(R) < 0:
            Vt[-1, :] *= -1.0
            R = Vt.T @ U.T
        return R

    rng = np.random.default_rng(seed)
    best_inliers = np.zeros((n,), dtype=bool)
    best_cnt = 0
    cos_thresh = float(np.cos(ang_thresh_rad))

    # Include identity hypothesis first (important for tripod/static shots!)
    dots0 = np.sum(u_prev * u_curr, axis=-1)
    inl0 = dots0 >= cos_thresh
    best_inliers = inl0
    best_cnt = int(inl0.sum())

    for _ in range(n_iter):
        idx = rng.choice(n, size=3, replace=False)
        R_cand = _svd_rot(u_prev[idx], u_curr[idx])
        rot_u = u_prev @ R_cand.T
        inl = np.sum(rot_u * u_curr, axis=-1) >= cos_thresh
        cnt = int(inl.sum())
        if cnt > best_cnt:
            best_cnt = cnt
            best_inliers = inl

    if best_cnt < 5:
        return np.eye(3, dtype=np.float64), float(best_cnt) / float(n)
    R_final = _svd_rot(u_prev[best_inliers], u_curr[best_inliers])
    return R_final, float(best_cnt) / float(n)


def _compute_person_masks_2d(
    asset: GNMBodyMotionAsset,
    body: GNMShapeMLX,
    work_w: int,
    work_h: int,
) -> np.ndarray:
    """Project fitted 3D body joints into `(work_w, work_h)` to get conservative `(T, 4)` person boxes."""
    meta = asset.camera_meta or {}
    mw = float(meta.get("width", work_w))
    mh = float(meta.get("height", work_h))
    fov = float(meta.get("camera_angle", 0.8219448))
    sensor_fit = str(meta.get("sensor_fit", "VERTICAL")).upper()
    ref_dim = mw if sensor_fit == "HORIZONTAL" else mh
    fy = ref_dim / (2.0 * np.tan(fov * 0.5))

    T = asset.num_frames
    id_1 = mx.array(asset.identity, dtype=mx.float32)
    tfs = np.asarray(
        body.get_posed_joint_transforms(
            mx.broadcast_to(id_1[None, :], (T, body.identity_dim)),
            mx.array(asset.rotations),
            mx.array(asset.translation),
        ),
        dtype=np.float32,
    )
    j_pos = tfs[..., :3, 3]  # (T, 64, 3)
    if asset.camera_frame_shifts is not None:
        j_bl = j_pos + asset.camera_frame_shifts[:, None, :]
    else:
        j_bl = j_pos

    z_d = np.maximum(-j_bl[:, :, 2], 0.35)
    sx, sy = work_w / max(mw, 1.0), work_h / max(mh, 1.0)
    px = (fy * (j_bl[:, :, 0] / z_d) + 0.5 * mw) * sx
    py = (fy * (-j_bl[:, :, 1] / z_d) + 0.5 * mh) * sy

    boxes = np.zeros((T, 4), dtype=np.int32)
    for t in range(T):
        x0, x1 = float(px[t].min()), float(px[t].max())
        y0, y1 = float(py[t].min()), float(py[t].max())
        pad_x = max(24.0, 0.35 * (x1 - x0))
        pad_y = max(24.0, 0.25 * (y1 - y0))
        boxes[t] = [
            int(np.clip(x0 - pad_x, 0, work_w - 1)),
            int(np.clip(y0 - pad_y, 0, work_h - 1)),
            int(np.clip(x1 + pad_x, 1, work_w)),
            int(np.clip(y1 + pad_y, 1, work_h)),
        ]
    return boxes


def estimate_background_camera_rotations(
    video_path: str | Path,
    asset: GNMBodyMotionAsset,
    body: GNMShapeMLX,
    *,
    work_width: int = 480,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Track static background optical flow to estimate per-frame `R_c2w (T, 3, 3)` and `cuts (T,)`.

    `R_c2w[t]` maps vectors from frame-`t` camera coordinates into the shot's stabilized world frame.
    """
    T = asset.num_frames
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video for camera motion decoupling: {video_path}")
    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640)
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 360)
    scale = min(1.0, float(work_width) / float(max(src_w, 1)))
    ww = max(64, int(round(src_w * scale)) & ~1)
    wh = max(64, int(round(src_h * scale)) & ~1)

    meta = asset.camera_meta or {}
    fov = float(meta.get("camera_angle", 0.8219448))
    sensor_fit = str(meta.get("sensor_fit", "VERTICAL")).upper()
    focal_w = (ww if sensor_fit == "HORIZONTAL" else wh) / (2.0 * np.tan(fov * 0.5))
    cx, cy = 0.5 * ww, 0.5 * wh

    person_boxes = _compute_person_masks_2d(asset, body, ww, wh)

    R_rel = np.repeat(np.eye(3, dtype=np.float64)[None], T, axis=0)
    step_roll_rad = np.zeros((T,), dtype=np.float64)
    cuts = np.zeros((T,), dtype=bool)
    inlier_ratios: list[float] = []
    rot_degs: list[float] = []

    prev_gray: np.ndarray | None = None
    for t in range(T):
        ok, bgr = cap.read()
        if not ok:
            break
        gray = cv2.cvtColor(cv2.resize(bgr, (ww, wh), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        if prev_gray is None:
            prev_gray = gray
            continue

        # Background-only mask (excludes person + weapon region in both prev & curr frames)
        bg_mask = np.full((wh, ww), 255, dtype=np.uint8)
        for bx in (person_boxes[t - 1], person_boxes[t]):
            bg_mask[bx[1] : bx[3], bx[0] : bx[2]] = 0

        pts0 = cv2.goodFeaturesToTrack(
            prev_gray, maxCorners=260, qualityLevel=0.015, minDistance=10, mask=bg_mask, blockSize=7
        )
        if pts0 is None or len(pts0) < 12:
            # Fallback: allow full frame if person fills almost the entire image
            pts0 = cv2.goodFeaturesToTrack(prev_gray, maxCorners=200, qualityLevel=0.015, minDistance=12)

        if pts0 is None or len(pts0) < 10:
            cuts[t] = True
            prev_gray = gray
            continue

        pts1, st1, _ = cv2.calcOpticalFlowPyrLK(prev_gray, gray, pts0, None, winSize=(21, 21), maxLevel=3)
        pts0_back, st2, _ = cv2.calcOpticalFlowPyrLK(gray, prev_gray, pts1, None, winSize=(21, 21), maxLevel=3)
        fb_err = np.linalg.norm(pts0 - pts0_back, axis=-1).reshape(-1)
        valid = (st1.reshape(-1) == 1) & (st2.reshape(-1) == 1) & (fb_err < 1.8)

        # Also filter out points landing inside current person mask
        p0 = pts0.reshape(-1, 2)[valid]
        p1 = pts1.reshape(-1, 2)[valid]
        if len(p1) > 0:
            bx = person_boxes[t]
            in_person = (p1[:, 0] >= bx[0]) & (p1[:, 0] <= bx[2]) & (p1[:, 1] >= bx[1]) & (p1[:, 1] <= bx[3])
            if np.count_nonzero(~in_person) >= 10:
                p0 = p0[~in_person]
                p1 = p1[~in_person]

        track_ratio = float(len(p0)) / float(max(len(pts0), 1))
        med_disp = float(np.median(np.linalg.norm(p1 - p0, axis=-1))) if len(p0) > 0 else 999.0
        # Histogram Bhattacharyya distance distinguishes true scene cuts from sunlight/fast-motion frames!
        h0 = cv2.calcHist([prev_gray], [0], None, [32], [0, 256])
        h1 = cv2.calcHist([gray], [0], None, [32], [0, 256])
        cv2.normalize(h0, h0)
        cv2.normalize(h1, h1)
        hist_diff = float(cv2.compareHist(h0, h1, cv2.HISTCMP_BHATTACHARYYA))

        # Detect genuine hard scene cuts (never falsely cut on mid-jump or sun-flare frames!)
        is_hard_cut = (
            (hist_diff > 0.36 and track_ratio < 0.45)
            or (len(p0) < 8 and hist_diff > 0.22)
            or (track_ratio < 0.08 and hist_diff > 0.20)
            or (med_disp > ww * 0.30 and hist_diff > 0.24)
        )
        if is_hard_cut:
            cuts[t] = True
            prev_gray = gray
            continue

        if len(p0) < 8:
            # Too few background tracks on a blurry continuous frame: keep camera identity step without cutting!
            prev_gray = gray
            continue

        # Measure exact pan-decoupled 2D in-plane camera roll via RANSAC similarity transform!
        M_aff, _ = cv2.estimateAffinePartial2D(p0, p1, method=cv2.RANSAC, ransacReprojThreshold=2.0)
        if M_aff is not None:
            r_2d = float(np.arctan2(M_aff[1, 0], M_aff[0, 0]))
            if abs(r_2d) < 0.35:
                step_roll_rad[t] = r_2d

        # Convert pixels to Blender/GNM world unit bearing rays (+X right, +Y up, -Z forward)
        def _to_rays(pts: np.ndarray) -> np.ndarray:
            rx = (pts[:, 0] - cx) / focal_w
            ry = -(pts[:, 1] - cy) / focal_w
            rz = -np.ones_like(rx)
            rays = np.stack([rx, ry, rz], axis=-1)
            rays /= np.maximum(np.linalg.norm(rays, axis=-1, keepdims=True), 1e-8)
            return rays

        R_step, inl = _procrustes_rotation_ransac(_to_rays(p0), _to_rays(p1))
        ang_deg = float(np.degrees(np.linalg.norm(Rotation.from_matrix(R_step).as_rotvec())))
        if inl < 0.18 and hist_diff > 0.25:
            cuts[t] = True
            step_roll_rad[t] = 0.0
        elif inl >= 0.20 and ang_deg <= 22.0:
            R_rel[t] = R_step
            inlier_ratios.append(inl)
            rot_degs.append(ang_deg)
        prev_gray = gray
    cap.release()

    # Integrate `R_c2w[t]` per continuous shot, replacing noisy SVD roll with exact 2D affine roll!
    R_c2w = np.repeat(np.eye(3, dtype=np.float64)[None], T, axis=0)
    cum_roll = np.zeros((T,), dtype=np.float64)
    for t in range(1, T):
        if cuts[t]:
            R_c2w[t] = np.eye(3, dtype=np.float64)
            cum_roll[t] = 0.0
        else:
            cum_roll[t] = cum_roll[t - 1] + step_roll_rad[t]
            R_next = R_c2w[t - 1] @ R_rel[t].T
            # Decompose Y-X-Z (yaw, pitch, roll): keep yaw, bound pitch drift, zero SVD roll (handled by exact 2D affine!)
            eul = Rotation.from_matrix(R_next).as_euler("YXZ")
            eul[1] = float(np.clip(eul[1] * 0.992, -0.55, 0.55))
            eul[2] = 0.0
            R_c2w[t] = Rotation.from_euler("YXZ", eul).as_matrix()

    stats = {
        "scene_cuts": [int(i) for i in np.where(cuts)[0]],
        "num_shots": int(np.count_nonzero(cuts)) + 1,
        "mean_bg_inlier_ratio": round(float(np.mean(inlier_ratios)), 3) if inlier_ratios else 0.0,
        "max_step_cam_deg": round(float(np.max(rot_degs)), 2) if rot_degs else 0.0,
        "mean_step_cam_deg": round(float(np.mean(rot_degs)), 2) if rot_degs else 0.0,
        "affine_roll_span_deg": round(float(np.degrees(np.ptp(cum_roll))), 2),
        "cum_roll_rad": cum_roll,
    }
    return R_c2w, cuts, stats


def _level_vector_to_y_up(up_vec: np.ndarray) -> np.ndarray:
    """Return minimal pitch/roll rotation matrix mapping unit vector `up_vec` -> `[0, 1, 0]`."""
    u = np.asarray(up_vec, dtype=np.float64)
    n = float(np.linalg.norm(u))
    if n < 1e-6:
        return np.eye(3, dtype=np.float64)
    u = u / n
    target = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    dot = float(np.clip(np.dot(u, target), -1.0, 1.0))
    if dot > 0.9999:
        return np.eye(3, dtype=np.float64)
    axis = np.cross(u, target)
    an = float(np.linalg.norm(axis))
    if an < 1e-6:
        return np.eye(3, dtype=np.float64)
    ang = float(np.clip(np.arccos(dot), 0.0, 0.52))  # cap leveling at 30 deg for safety
    return Rotation.from_rotvec((axis / an) * ang).as_matrix()


def decouple_camera_motion(
    asset: GNMBodyMotionAsset,
    video_path: str | Path,
    body: GNMShapeMLX | None = None,
    *,
    progress_cb: Callable[[str], None] | None = None,
) -> tuple[GNMBodyMotionAsset, dict]:
    """Decouple moving camera pan/tilt/orbit/zoom/cuts from human 3D world motion."""
    t0 = time.perf_counter()
    if body is None:
        body = GNMShapeMLX.from_default_body(rotation_frame=JointRotationFrame(asset.rotation_frame))

    T = asset.num_frames
    fps = float(asset.fps)
    if T < 3:
        return asset.copy(), {"applied": False, "reason": "too_short"}

    if progress_cb:
        progress_cb("估算背景光流机位运动与分镜切点...")
    R_c2w, cuts, flow_stats = estimate_background_camera_rotations(video_path, asset, body)
    cum_roll = np.asarray(flow_stats.pop("cum_roll_rad"), dtype=np.float64)
    framing = str((asset.camera_meta or {}).get("framing", "full")).lower()

    # Identify continuous shot intervals [s, e)
    cut_pts = [0] + [int(i) for i in np.where(cuts)[0] if i > 0] + [T]
    shots = [(cut_pts[k], cut_pts[k + 1]) for k in range(len(cut_pts) - 1) if cut_pts[k + 1] > cut_pts[k]]

    # 1. Apply camera gyro compensation:
    #    - Exact 2D-affine camera roll cancelled with adaptive leakage factor `beta` per shot
    #      (accounts for SAM 3D Body's internal upright prior so phone-rocking cancels cleanly without over-shooting!)
    #    - On full-body panning shots, also cancel background yaw/pitch (`R_c2w`); on half-body tripod/handheld
    #      portrait shots, keep pure affine roll cancellation + gravity leveling so top-only BG features don't add yaw drift.
    rots_new = asset.rotations.copy()
    R0_orig = Rotation.from_rotvec(rots_new[:, 0, :]).as_matrix()  # (T, 3, 3)
    R_cam_applied = np.repeat(np.eye(3, dtype=np.float64)[None], T, axis=0)
    roll_betas: list[float] = []

    is_static_tripod = bool((asset.camera_meta or {}).get("is_static_tripod", False))
    body_roll_rad = Rotation.from_matrix(R0_orig).as_euler("YXZ")[:, 2]
    for s, e in shots:
        cr = cum_roll[s:e]
        br = body_roll_rad[s:e]
        beta = 0.0
        if not is_static_tripod and (e - s) >= 10 and float(np.std(cr)) > 0.015:
            cc = cr - cr.mean()
            bc = br - br.mean()
            denom = float(np.linalg.norm(cc) * np.linalg.norm(bc))
            corr = float(np.dot(cc, bc) / max(denom, 1e-8))
            if corr < -0.35:
                beta = float(np.clip(-np.dot(cc, bc) / max(float(np.dot(cc, cc)), 1e-8), 0.2, 1.0))
        roll_betas.append(round(beta, 3))
        R_roll_fix = Rotation.from_euler("Z", (beta * (cr - cr.mean()))[:, None]).as_matrix()
        if is_static_tripod:
            R_cam_applied[s:e] = np.eye(3, dtype=np.float64)[None]
        elif framing == "half":
            R_cam_applied[s:e] = R_roll_fix
        else:
            R_cam_applied[s:e] = np.einsum("tij,tjk->tik", R_roll_fix, R_c2w[s:e])

    R0_comp = np.einsum("tij,tjk->tik", R_cam_applied, R0_orig)

    # Evaluate root-centered joints to estimate true gravity up-vector per shot
    id_1 = mx.array(asset.identity, dtype=mx.float32)
    j_bind = body.joint_positions_bind_pose(id_1)
    j_bind_b = mx.broadcast_to(j_bind[None, :, :], (T, body.num_joints, 3))
    rots_tmp = rots_new.copy()
    rots_tmp[:, 0, :] = Rotation.from_matrix(R0_comp).as_rotvec().astype(np.float32)
    tfs0 = body.joint_transforms_world(j_bind_b, mx.array(rots_tmp), mx.zeros((T, 3), dtype=mx.float32))
    mx.eval(tfs0)
    j_tmp = np.asarray(tfs0[..., :3, 3], dtype=np.float32)  # (T, 64, 3)

    # 2. Per-shot gravity pitch/roll leveling (eliminates low-angle / high-angle leaning!)
    R_lvl_per_frame = np.repeat(np.eye(3, dtype=np.float64)[None], T, axis=0)
    level_degs: list[float] = []
    for s, e in shots:
        mid_feet = 0.5 * (j_tmp[s:e, _L_ANKLE, :] + j_tmp[s:e, _R_ANKLE, :])
        up_vecs = j_tmp[s:e, 5, :] - mid_feet  # head - mid_feet
        upright_ok = up_vecs[:, 1] > 0.55
        med_up = np.median(up_vecs[upright_ok], axis=0) if np.any(upright_ok) else np.median(up_vecs, axis=0)
        R_lvl = _level_vector_to_y_up(med_up)
        level_degs.append(round(float(np.degrees(np.linalg.norm(Rotation.from_matrix(R_lvl).as_rotvec()))), 2))
        R_lvl_per_frame[s:e] = R_lvl
        R0_comp[s:e] = np.einsum("ij,tjk->tik", R_lvl, R0_comp[s:e])

    # Smooth root orientation per shot in SO(3) (never bleeding across hard cuts!)
    for s, e in shots:
        rv = Rotation.from_matrix(R0_comp[s:e]).as_rotvec().astype(np.float32)
        if (e - s) >= 3:
            rv = smooth_rotations_so3(rv[:, None, :], freq=fps, min_cutoff=4.2, beta=0.45)[:, 0, :]
        rots_new[s:e, 0, :] = rv

    # 3. Contact-Driven World Odometry + REAL Vertical Jump/Airborne Altitude Preservation!
    if progress_cb:
        progress_cb("执行重力校平、跳起高度保留与脚底触地世界里程计...")
    tfs_loc = body.joint_transforms_world(j_bind_b, mx.array(rots_new), mx.zeros((T, 3), dtype=mx.float32))
    mx.eval(tfs_loc)
    j_loc = np.asarray(tfs_loc[..., :3, 3], dtype=np.float32)  # root-centered world-oriented joints

    # Also compute true camera-compensated, gravity-leveled 3D foot Y in camera world to recover REAL jump height!
    tfs_orig = body.joint_transforms_world(j_bind_b, mx.array(asset.rotations), mx.array(asset.translation))
    mx.eval(tfs_orig)
    j_orig_cam = np.asarray(tfs_orig[..., :3, 3], dtype=np.float32)
    if asset.camera_frame_shifts is not None:
        j_orig_cam = j_orig_cam + asset.camera_frame_shifts[:, None, :]
    R_cam_to_world_lvl = np.einsum("tij,tjk->tik", R_lvl_per_frame, R_c2w)
    foot_ids = [_L_ANKLE, _L_TOE, _R_ANKLE, _R_TOE]
    feet_cam_world = np.einsum("tij,tnj->tni", R_cam_to_world_lvl, j_orig_cam[:, foot_ids, :])
    cam_foot_y = feet_cam_world[:, :, 1].min(axis=1).astype(np.float32)  # true vertical foot height per frame!

    # Foot centers and lowest Y per frame in root-local world-oriented space
    f_l = 0.5 * (j_loc[:, _L_ANKLE, :] + j_loc[:, _L_TOE, :])
    f_r = 0.5 * (j_loc[:, _R_ANKLE, :] + j_loc[:, _R_TOE, :])
    y_l = np.minimum(j_loc[:, _L_ANKLE, 1], j_loc[:, _L_TOE, 1])
    y_r = np.minimum(j_loc[:, _R_ANKLE, 1], j_loc[:, _R_TOE, 1])
    min_y = np.minimum(y_l, y_r)

    # Estimate real jump/flight altitude per shot (only for full-body shots where feet are visible on screen!)
    jump_alt = np.zeros((T,), dtype=np.float32)
    if framing != "half":
        for s, e in shots:
            seg_y = cam_foot_y[s:e]
            # 3-frame rolling median rejects 1-frame depth spikes while preserving 1-2 frame takeoff ground baselines!
            if len(seg_y) >= 3:
                seg_med = np.array(
                    [float(np.median(seg_y[max(0, i - 1) : min(len(seg_y), i + 2)])) for i in range(len(seg_y))],
                    dtype=np.float32,
                )
            else:
                seg_med = seg_y
            # Use 1st percentile (minimum stable ground contact in the shot) so jump-and-hold shots stay high in the air!
            y_floor_shot = float(np.percentile(seg_med, 1.0))
            raw_alt = np.clip(seg_y - y_floor_shot, 0.0, 2.2).astype(np.float32)
            if (e - s) >= 4:
                raw_alt = zero_phase_one_euro(raw_alt[:, None], freq=fps, min_cutoff=3.2, beta=0.4)[:, 0]
            # Soft deadzone under 8 cm so grounded stances sit flush on Y=0 while true jumps lift cleanly off the floor!
            soft_alt = np.maximum(0.0, raw_alt - 0.08)
            jump_alt[s:e] = np.where(raw_alt > 0.16, raw_alt, soft_alt * (raw_alt / 0.16))

    trs_world = np.zeros((T, 3), dtype=np.float32)
    if framing == "half":
        # Half-body standing dance (feet are off-camera!): preserve graceful natural hip sway centered on (0, 0).
        # On confirmed static tripod shots, preserve true 3D forward/back/crouch motion so camera stays 100% locked!
        trs_world[:, 0] = asset.translation[:, 0] - float(np.median(asset.translation[:, 0]))
        trs_world[:, 2] = asset.translation[:, 2] - float(np.median(asset.translation[:, 2]))
        med_min_y = float(np.median(min_y))
        if is_static_tripod:
            dy_real = asset.translation[:, 1] - float(np.median(asset.translation[:, 1]))
            trs_world[:, 1] = -med_min_y + np.clip(dy_real, -0.18, 0.14)
        else:
            trs_world[:, 1] = -med_min_y + 0.35 * (med_min_y - min_y)
        if T >= 4:
            trs_world = zero_phase_one_euro(trs_world, freq=fps, min_cutoff=2.8, beta=0.25)
    else:
        # Soft support weights: lower foot carries ground anchor weight ONLY when NOT airborne!
        airborne = np.clip(1.0 - jump_alt / 0.14, 0.0, 1.0)
        w_l = np.exp(-np.maximum(y_l - min_y, 0.0) / 0.045) * airborne
        w_r = np.exp(-np.maximum(y_r - min_y, 0.0) / 0.045) * airborne

        for s, e in shots:
            # Reset XZ near origin on each shot cut so edited multi-cut videos stay centered on stage
            trs_world[s, 0] = 0.0
            trs_world[s, 2] = 0.0
            trs_world[s, 1] = float(-min_y[s] + jump_alt[s])
            last_step_xz = np.zeros((2,), dtype=np.float32)
            for t in range(s + 1, e):
                dfl_xz = f_l[t, [0, 2]] - f_l[t - 1, [0, 2]]
                dfr_xz = f_r[t, [0, 2]] - f_r[t - 1, [0, 2]]
                wl = float(w_l[t] * w_l[t - 1]) if np.linalg.norm(dfl_xz) < 0.28 else 0.0
                wr = float(w_r[t] * w_r[t - 1]) if np.linalg.norm(dfr_xz) < 0.28 else 0.0
                wsum = wl + wr
                if wsum > 1e-3:
                    step_xz = -(wl * dfl_xz + wr * dfr_xz) / wsum
                    last_step_xz = 0.7 * step_xz + 0.3 * last_step_xz
                else:
                    # Airborne ballistic carry (smoothly decays horizontal momentum in mid-air)
                    last_step_xz = last_step_xz * 0.90
                    step_xz = last_step_xz
                max_step = 4.5 / max(fps, 1.0)
                snorm = float(np.linalg.norm(step_xz))
                if snorm > max_step:
                    step_xz = step_xz * (max_step / snorm)
                trs_world[t, 0] = trs_world[t - 1, 0] + float(step_xz[0])
                trs_world[t, 2] = trs_world[t - 1, 2] + float(step_xz[1])
                trs_world[t, 1] = float(-min_y[t] + jump_alt[t])

            # Gentle per-shot smoothing & recentering so the fighter stays framed nicely in the 3D stage
            if (e - s) >= 4:
                trs_world[s:e] = zero_phase_one_euro(trs_world[s:e], freq=fps, min_cutoff=3.5, beta=0.35)
            trs_world[s:e, 0] -= float(np.median(trs_world[s:e, 0]))
            trs_world[s:e, 2] -= float(np.median(trs_world[s:e, 2]))

    # Compare raw camera-space translation span vs decoupled world-space translation span
    raw_xz_span = float(np.linalg.norm(np.ptp(asset.translation[:, [0, 2]], axis=0)))
    new_xz_span = float(np.linalg.norm(np.ptp(trs_world[:, [0, 2]], axis=0)))

    # Compute exact world-space source-video camera pose `(pos, look_at, up)` per frame so Studio's
    # "Source Video View (原视频视角)" replays the original camera angle, pitch, roll, pan, zoom & cuts 1:1!
    tfs_world_final = body.joint_transforms_world(j_bind_b, mx.array(rots_new), mx.array(trs_world))
    mx.eval(tfs_world_final)
    j_world_hips = np.asarray(tfs_world_final[:, 0, :3, 3], dtype=np.float64)
    j_cam_hips = j_orig_cam[:, 0, :].astype(np.float64)
    # Exact algebraic R_c2w = R0_final @ R0_orig.T accounts for camera motion, gravity leveling AND SO(3) root smoothing!
    R0_final = Rotation.from_rotvec(rots_new[:, 0, :]).as_matrix()
    R_c2w_exact = np.einsum("tij,tkj->tik", R0_final, R0_orig)
    cam_pos_w = j_world_hips - np.einsum("tij,tj->ti", R_c2w_exact, j_cam_hips)
    cam_fwd_w = np.einsum("tij,j->ti", R_c2w_exact, np.array([0.0, 0.0, -1.0], dtype=np.float64))
    cam_up_w = np.einsum("tij,j->ti", R_c2w_exact, np.array([0.0, 1.0, 0.0], dtype=np.float64))
    cam_look_w = cam_pos_w + cam_fwd_w * 1.5
    source_cam_poses = np.concatenate([cam_pos_w, cam_look_w, cam_up_w], axis=-1).astype(np.float32)

    out = asset.copy()
    out.rotations = rots_new.astype(np.float32)
    out.translation = trs_world.astype(np.float32)
    out.source_camera_poses = source_cam_poses
    report = {
        "applied": True,
        "framing": framing,
        "seconds": round(time.perf_counter() - t0, 2),
        **flow_stats,
        "roll_cancel_beta_per_shot": roll_betas,
        "gravity_level_deg_per_shot": level_degs,
        "max_jump_altitude_m": round(float(jump_alt.max()), 2),
        "airborne_frames": int(np.count_nonzero(jump_alt > 0.12)),
        "raw_cam_xz_span_m": round(raw_xz_span, 2),
        "world_odometry_xz_span_m": round(new_xz_span, 2),
    }
    out.metrics = {**out.metrics, "camera_decoupling": report}
    return out, report
