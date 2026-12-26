"""Preprocessing, 6DoF facial landmark anchors, 4-ring silhouette edges & tripod detection for V2 Solver.

Separates multimodal 2D/silhouette/camera observation preparation from the compiled MLX optimization
loop in `unified_solver.py` so every module remains focused, testable, and compact.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import mlx.core as mx
import numpy as np
from scipy.signal import butter, sosfiltfilt

from mlx_gnm.mocap.hand_refiner import _compute_finger_curls_fused, _HAND_SPECS
from mlx_gnm.mocap.observations import MocapObservations
from mlx_gnm.mocap.so3_mlx import J_HIPS, J_SPINE1, J_SPINE2, J_SPINE3
from mlx_gnm.shape import GNMShapeMLX

# Exact 1-to-1 body correspondences: (gnm_joint_idx, rtm133_idx, weight_mult, is_lower_leg, coco_dy_m)
# COCO shoulders sit at the acromion (+3.0cm above glenohumeral ball center) and COCO hips sit at
# the outer trochanter (-2.4cm below hip socket). Accounting for this anatomical offset prevents
# artificial shoulder hunching and backward head pitch!
BODY_KP_PAIRS: tuple[tuple[int, int, float, bool, float], ...] = (
    (33, 5, 1.20, False, 0.030),    # left_arm (shoulder -> acromion)
    (9, 6, 1.20, False, 0.030),     # right_arm (shoulder -> acromion)
    (34, 7, 1.45, False, 0.0),      # left_elbow
    (10, 8, 1.45, False, 0.0),      # right_elbow
    (35, 9, 1.90, False, 0.0),      # left_hand (wrist)
    (11, 10, 1.90, False, 0.0),     # right_hand (wrist)
    (60, 11, 1.40, False, -0.024),  # left_leg (hip -> outer trochanter)
    (56, 12, 1.40, False, -0.024),  # right_leg (hip -> outer trochanter)
    (61, 13, 1.00, True, 0.0),      # left_knee
    (57, 14, 1.00, True, 0.0),      # right_knee
    (62, 15, 1.00, True, 0.0),      # left_foot (ankle)
    (58, 16, 1.00, True, 0.0),      # right_foot (ankle)
    (63, 17, 0.70, True, 0.0),      # left_toe_base
    (59, 20, 0.70, True, 0.0),      # right_toe_base
)

# Exact 1-to-1 ALL 21 hand landmarks per side: (gnm_offset_from_wrist, hand21_idx, weight_mult)
# Supervises wrist + EVERY finger's MCP, PIP, DIP, and TIP (2 × 21 = 42 joints total)!
HAND_KP_REL: tuple[tuple[int, int, float], ...] = (
    (0, 0, 1.25),   # wrist
    (1, 1, 0.70),   # thumb_1 (CMC)
    (2, 2, 0.95),   # thumb_2 (MCP)
    (3, 3, 1.15),   # thumb_3 (IP)
    (4, 4, 1.60),   # thumb_tip
    (5, 5, 1.30),   # index_1 (MCP)
    (6, 6, 1.40),   # index_2 (PIP)
    (7, 7, 1.50),   # index_3 (DIP)
    (8, 8, 1.90),   # index_tip
    (9, 9, 1.35),   # middle_1 (MCP)
    (10, 10, 1.25), # middle_2 (PIP)
    (11, 11, 1.30), # middle_3 (DIP)
    (12, 12, 1.55), # middle_tip
    (13, 13, 1.00), # ring_1 (MCP)
    (14, 14, 1.05), # ring_2 (PIP)
    (15, 15, 1.10), # ring_3 (DIP)
    (16, 16, 1.30), # ring_tip
    (17, 17, 1.15), # pinky_1 (MCP)
    (18, 18, 1.10), # pinky_2 (PIP)
    (19, 19, 1.15), # pinky_3 (DIP)
    (20, 20, 1.40), # pinky_tip
)

# 7 rigid cranial/jaw COCO-WholeBody-133 face landmarks driving exact head 6DoF (yaw, pitch, roll + XYZ)
# (rtm133_idx, weight_mult): nose_tip, nose_bridge, chin, L_eye_out, L_eye_in, R_eye_out, R_eye_in
FACE_KP_SPECS: tuple[tuple[int, float], ...] = (
    (53, 1.45),  # nose tip (strongest yaw & pitch lever arm!)
    (50, 1.25),  # nose bridge
    (31, 1.10),  # chin tip (strongest pitch & vertical height anchor)
    (68, 1.20),  # left eye outer corner
    (65, 1.00),  # left eye inner corner
    (59, 1.20),  # right eye outer corner
    (62, 1.00),  # right eye inner corner
)

# 4 torso contour rings attached to GNM joints [0=hips, 1=spine_1(waist), 2=spine_2(ribcage), 3=spine_3(bust)]
# Tuple: (gnm_joint_idx, template_y_min, template_y_max, max_abs_x, weight_mult)
TORSO_RING_SPECS: tuple[tuple[int, float, float, float, float], ...] = (
    (J_HIPS, 0.80, 0.91, 0.23, 1.15),    # hips / pelvis contour
    (J_SPINE1, 0.96, 1.07, 0.20, 1.35),  # slender waist contour
    (J_SPINE2, 1.09, 1.19, 0.21, 1.05),  # lower ribcage contour
    (J_SPINE3, 1.20, 1.31, 0.22, 1.20),  # bust / upper chest contour
)


def smooth_2d_series(pts: np.ndarray, valid: np.ndarray, fps: float, cutoff_hz: float) -> np.ndarray:
    """Interpolate gaps & apply zero-phase Butterworth low-pass to `(T, D)` 2D observations."""
    T = pts.shape[0]
    if T < 15 or int(valid.sum()) < 6:
        return pts.astype(np.float32)
    out = pts.astype(np.float64).copy()
    flat = out.reshape(T, -1)
    iv = np.where(valid)[0]
    ib = np.where(~valid)[0]
    for c in range(flat.shape[1]):
        if len(ib) > 0:
            flat[ib, c] = np.interp(ib, iv, flat[iv, c])
    nyq = 0.5 * max(float(fps), 1.0)
    wn = float(np.clip(cutoff_hz / max(nyq, 1e-3), 0.02, 0.80))
    sos = butter(3, wn, btype="low", output="sos")
    sm = sosfiltfilt(sos, flat, axis=0)
    return sm.reshape(pts.shape).astype(np.float32)


def build_dct_basis(T: int, fps: float, cutoff_hz: float) -> tuple[np.ndarray, np.ndarray]:
    """Build orthonormal Type-II DCT temporal basis `B (T, K)` strictly band-limited to `<= cutoff_hz`."""
    if T <= 4:
        return np.eye(T, dtype=np.float32), np.zeros((T,), dtype=np.float32)
    k_max = int(np.ceil(2.0 * float(cutoff_hz) * float(T) / max(float(fps), 1.0)))
    K = int(np.clip(k_max, min(T, 6), T))
    t_idx = np.arange(T, dtype=np.float64)[:, None] + 0.5
    k_idx = np.arange(K, dtype=np.float64)[None, :]
    B = np.cos(np.pi * t_idx * k_idx / float(T)) * np.sqrt(2.0 / float(T))
    B[:, 0] = np.sqrt(1.0 / float(T))
    freq_hz = (k_idx[0] * float(fps) / (2.0 * float(T))).astype(np.float32)
    return B.astype(np.float32), freq_hz


def clean_camera_shifts_per_shot(cam_shifts: np.ndarray, fps: float) -> tuple[np.ndarray, bool]:
    """Despike single-frame MHR depth teleports (e.g. 22 cm glitches) & smooth per continuous shot.

    Returns `(cleaned_shifts (T, 3), has_hard_cuts)`.
    """
    T = int(cam_shifts.shape[0])
    if T < 7:
        return cam_shifts.astype(np.float32), False
    arr = np.asarray(cam_shifts, dtype=np.float64).copy()
    diffs = np.linalg.norm(np.diff(arr, axis=0), axis=-1)
    cuts = [0]
    for i in range(1, T - 1):
        if diffs[i - 1] > 0.65 and float(np.linalg.norm(arr[i] - arr[max(0, i - 2)])) > 0.65:
            if float(np.linalg.norm(arr[i + 1] - arr[i - 1])) > 0.45:
                cuts.append(i)
    cuts.append(T)

    out = arr.copy()
    nyq = 0.5 * max(float(fps), 1.0)
    wn = float(np.clip(3.2 / max(nyq, 1e-3), 0.02, 0.78))
    sos = butter(3, wn, btype="low", output="sos")
    for s, e in zip(cuts[:-1], cuts[1:]):
        seg = arr[s:e].copy()
        n = e - s
        if n >= 7:
            med = np.empty_like(seg)
            for i in range(n):
                lo, hi = max(0, i - 2), min(n, i + 3)
                med[i] = np.median(seg[lo:hi], axis=0)
            dev = np.linalg.norm(seg - med, axis=-1)
            mad = float(np.median(dev))
            thr = max(0.055, 3.8 * 1.4826 * mad)
            bad = dev > thr
            if np.any(bad) and int((~bad).sum()) >= 4:
                iv = np.where(~bad)[0]
                ib = np.where(bad)[0]
                for c in range(3):
                    seg[ib, c] = np.interp(ib, iv, seg[iv, c])
        if n >= 15:
            seg = sosfiltfilt(sos, seg, axis=0)
        out[s:e] = seg
    return out.astype(np.float32), len(cuts) > 2


def hampel_despike_2d(pts: np.ndarray, valid: np.ndarray, max_jump_px: float) -> np.ndarray:
    """5-frame rolling-median despiker strictly on valid 2D points (kills 1-2 frame detector glitches)."""
    T = pts.shape[0]
    out = pts.copy()
    if T < 7 or int(valid.sum()) < 5:
        return out
    for t in range(T):
        if not valid[t]:
            continue
        lo, hi = max(0, t - 2), min(T, t + 3)
        sub_v = valid[lo:hi]
        if int(sub_v.sum()) < 3:
            continue
        med = np.median(pts[lo:hi][sub_v], axis=0)
        if float(np.linalg.norm(pts[t] - med)) > max_jump_px:
            out[t] = med
    return out


def detect_static_tripod_camera(
    video_path: str | Path | None,
    rtm_kpts: np.ndarray,
    meta_w: float,
    meta_h: float,
) -> dict:
    """Fast (<0.15s) background Lucas-Kanade check to detect true stationary tripod shots."""
    if not video_path:
        return {"is_static": False, "reason": "no_video"}
    vp = Path(video_path)
    if not vp.exists():
        return {"is_static": False, "reason": "video_missing"}
    cap = cv2.VideoCapture(str(vp))
    if not cap.isOpened():
        return {"is_static": False, "reason": "open_failed"}
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    if n < 8 or w < 32 or h < 32:
        cap.release()
        return {"is_static": False, "reason": "too_short"}

    scale = min(1.0, 480.0 / float(max(w, 1)))
    ww, wh = int(round(w * scale)), int(round(h * scale))
    sx, sy = ww / max(float(meta_w), 1.0), wh / max(float(meta_h), 1.0)
    sample_starts = np.linspace(2, max(3, n - 4), min(24, max(2, n - 4)), dtype=int)
    meds: list[float] = []
    for f in sample_starts:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(f))
        ok0, im0 = cap.read()
        ok1, im1 = cap.read()
        if not (ok0 and ok1):
            continue
        g0 = cv2.cvtColor(cv2.resize(im0, (ww, wh)), cv2.COLOR_BGR2GRAY)
        g1 = cv2.cvtColor(cv2.resize(im1, (ww, wh)), cv2.COLOR_BGR2GRAY)
        mask = np.full((wh, ww), 255, dtype=np.uint8)
        if f < len(rtm_kpts):
            pts = rtm_kpts[f, :17]
            okp = (pts[:, 0] > 1.0) & (pts[:, 1] > 1.0)
            if np.any(okp):
                x0 = int(max(0, pts[okp, 0].min() * sx - 45))
                x1 = int(min(ww, pts[okp, 0].max() * sx + 45))
                y0 = int(max(0, pts[okp, 1].min() * sy - 55))
                y1 = int(min(wh, pts[okp, 1].max() * sy + 45))
                mask[y0:y1, x0:x1] = 0
        corners = cv2.goodFeaturesToTrack(g0, maxCorners=120, qualityLevel=0.01, minDistance=12, mask=mask)
        if corners is None or len(corners) < 8:
            continue
        nxt, st, _ = cv2.calcOpticalFlowPyrLK(g0, g1, corners, None)
        good = st[:, 0] == 1
        if int(good.sum()) >= 6:
            disp = np.linalg.norm(nxt[good, 0] - corners[good, 0], axis=-1)
            meds.append(float(np.median(disp)))
    cap.release()
    if len(meds) < 6:
        return {"is_static": False, "reason": "insufficient_bg_corners", "n_samples": len(meds)}
    med_all = float(np.median(meds))
    p90_all = float(np.percentile(meds, 90))
    return {
        "is_static": bool(med_all < 0.35 and p90_all < 0.90),
        "bg_med_px": round(med_all, 3),
        "bg_p90_px": round(p90_all, 3),
        "n_samples": len(meds),
    }


def extract_gnm_face_anchors_bind(
    v_bind: np.ndarray,
    j_bind: np.ndarray,
    body: GNMShapeMLX,
) -> np.ndarray:
    """Compute exact `(7, 3)` rigid cranial/jaw offsets relative to `j_bind[5]` on calibrated `v_bind`."""
    v0 = np.asarray(body.template_vertex_positions, dtype=np.float32)
    j0 = np.asarray(body.template_joint_positions, dtype=np.float32)
    hm = np.where(body.vertex_group_mask("hockey_mask"))[0]
    vh = v0[hm]
    eye_y = float(0.5 * (j0[6, 1] + j0[7, 1]))

    nose_c = hm[(np.abs(vh[:, 0]) < 0.01) & (vh[:, 1] > eye_y - 0.05) & (vh[:, 1] < eye_y)]
    nose_idx = int(nose_c[np.argmax(v0[nose_c, 2])])
    bridge_c = hm[(np.abs(vh[:, 0]) < 0.01) & (np.abs(vh[:, 1] - eye_y) < 0.008)]
    bridge_idx = int(bridge_c[np.argmax(v0[bridge_c, 2])])
    chin_c = hm[(np.abs(vh[:, 0]) < 0.012) & (vh[:, 2] > j0[5, 2] + 0.07)]
    chin_idx = int(chin_c[np.argmin(v0[chin_c, 1])])

    es = np.where(body.vertex_group_mask("eye_sockets"))[0]
    ve = v0[es]
    le_s = es[ve[:, 0] > 0.0]
    re_s = es[ve[:, 0] < 0.0]
    le_out = int(le_s[np.argmax(v0[le_s, 0])])
    le_in = int(le_s[np.argmin(v0[le_s, 0])])
    re_out = int(re_s[np.argmin(v0[re_s, 0])])
    re_in = int(re_s[np.argmax(v0[re_s, 0])])

    ids = [nose_idx, bridge_idx, chin_idx, le_out, le_in, re_out, re_in]
    return (v_bind[ids] - j_bind[5][None, :]).astype(np.float32)


def extract_torso_contour_rings_bind(
    v_bind: np.ndarray,
    j_bind: np.ndarray,
    body: GNMShapeMLX,
    n_angles: int = 12,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract `(4, n_angles, 3)` outer-skin ring offsets relative to joints `[0, 1, 2, 3]` on `v_bind`.

    Returns `(ring_offsets (4, n_angles, 3), ring_half_widths_m (4,))`.
    """
    v0 = np.asarray(body.template_vertex_positions, dtype=np.float32)
    skin_torso = body.vertex_group_mask("skin_exterior") & (~body.vertex_group_mask("head"))
    ang_edges = np.linspace(-np.pi, np.pi, n_angles + 1)
    offsets = np.zeros((len(TORSO_RING_SPECS), n_angles, 3), dtype=np.float32)
    half_w = np.zeros((len(TORSO_RING_SPECS),), dtype=np.float32)

    for ri, (j_idx, y_lo, y_hi, max_x, _) in enumerate(TORSO_RING_SPECS):
        cand = np.where(skin_torso & (v0[:, 1] >= y_lo) & (v0[:, 1] <= y_hi) & (np.abs(v0[:, 0]) < max_x))[0]
        vc = v_bind[cand]
        cx = float(np.median(vc[:, 0]))
        cz = float(np.median(vc[:, 2]))
        cy = float(np.median(vc[:, 1]))
        dx = vc[:, 0] - cx
        dz = vc[:, 2] - cz
        ang = np.arctan2(dz, dx)
        rad = np.hypot(dx, dz)
        half_w[ri] = float(0.5 * (np.percentile(vc[:, 0], 98.0) - np.percentile(vc[:, 0], 2.0)))
        for ai in range(n_angles):
            m = (ang >= ang_edges[ai]) & (ang < ang_edges[ai + 1])
            if np.any(m):
                sub = cand[m]
                best = sub[int(np.argmax(rad[m]))]
                offsets[ri, ai] = v_bind[best] - j_bind[j_idx]
            else:
                th = 0.5 * (ang_edges[ai] + ang_edges[ai + 1])
                offsets[ri, ai] = np.array(
                    [cx + half_w[ri] * np.cos(th), cy, cz + 0.72 * half_w[ri] * np.sin(th)],
                    dtype=np.float32,
                ) - j_bind[j_idx]
    return offsets, half_w


def _interp_seg_edges_at_y(rows: np.ndarray, y_norm: float, width_px: float) -> tuple[float, float] | None:
    """Linearly interpolate `(x_left_px, x_right_px)` from 64-bin Apple Vision silhouette at sub-row `y_norm`."""
    if rows.ndim != 2 or rows.shape[0] < 16 or not (0.04 <= y_norm <= 0.965):
        return None
    nb = rows.shape[0]
    f_idx = float(np.clip(y_norm * nb - 0.5, 0.0, nb - 1.001))
    i0 = int(np.floor(f_idx))
    i1 = min(nb - 1, i0 + 1)
    a = f_idx - i0
    xl0, xr0 = float(rows[i0, 1]), float(rows[i0, 2])
    xl1, xr1 = float(rows[i1, 1]), float(rows[i1, 2])
    v0 = xl0 >= 0.0 and xr0 > xl0
    v1 = xl1 >= 0.0 and xr1 > xl1
    if v0 and v1:
        xl = (1.0 - a) * xl0 + a * xl1
        xr = (1.0 - a) * xr0 + a * xr1
        return xl * width_px, xr * width_px
    if v0:
        return xl0 * width_px, xr0 * width_px
    if v1:
        return xl1 * width_px, xr1 * width_px
    return None


def extract_dense_silhouette_edges(
    obs: MocapObservations,
    jp_init: np.ndarray,
    cam_shifts_clean: np.ndarray,
    ring_offsets: np.ndarray,
    ring_half_widths_m: np.ndarray,
) -> dict[str, np.ndarray]:
    """Extract arm-cleared left & right 2D outer torso edge targets `(T, 4)` + centerline targets `(T,)`."""
    T = obs.num_frames
    n_r = len(TORSO_RING_SPECS)
    sil_l = np.zeros((T, n_r), dtype=np.float32)
    sil_r = np.zeros((T, n_r), dtype=np.float32)
    sil_wl = np.zeros((T, n_r), dtype=np.float32)
    sil_wr = np.zeros((T, n_r), dtype=np.float32)
    hip_cx = np.zeros((T,), dtype=np.float32)
    w_hip = np.zeros((T,), dtype=np.float32)
    waist_cx = np.zeros((T,), dtype=np.float32)
    w_waist = np.zeros((T,), dtype=np.float32)

    if not np.any(obs.seg_rows[..., 1] >= 0.0):
        return {
            "sil_l": sil_l, "sil_r": sil_r, "sil_wl": sil_wl, "sil_wr": sil_wr,
            "hip_cx": hip_cx, "w_hip_cx": w_hip, "waist_cx": waist_cx, "w_waist_cx": w_waist,
        }

    # Mean local Y of each ring relative to its parent joint
    ring_dy = ring_offsets[:, :, 1].mean(axis=1)  # (4,)
    for t in range(T):
        rows = obs.seg_rows[t]
        kp = obs.rtm_kpts[t]
        sc = obs.rtm_scores[t]
        # Gather visible arm points (elbows 7/8 + wrists 9/10) to gate contaminated silhouette edges!
        arm_pts = [kp[k] for k in (7, 8, 9, 10) if sc[k] >= 0.35]

        for ri, (j_idx, _, _, _, wmult) in enumerate(TORSO_RING_SPECS):
            p_cam = jp_init[t, j_idx] + cam_shifts_clean[t]
            p_cam_y = p_cam[1] + float(ring_dy[ri])
            depth = max(float(-p_cam[2]), 0.35)
            u_c = obs.focal * (float(p_cam[0]) / depth) + 0.5 * obs.width
            v_c = obs.focal * (-p_cam_y / depth) + 0.5 * obs.height
            y_norm = v_c / max(obs.height, 1.0)
            exp_hw_px = obs.focal * float(ring_half_widths_m[ri]) / depth
            edges = _interp_seg_edges_at_y(rows, y_norm, obs.width)
            if edges is None or exp_hw_px < 12.0:
                continue
            xl, xr = edges
            w_obs = xr - xl
            # Reject extreme full-band arm/hair contamination (width > 1.55x or < 0.62x expected)
            if w_obs < 0.62 * (2.0 * exp_hw_px) or w_obs > 1.55 * (2.0 * exp_hw_px):
                continue
            cx_obs = 0.5 * (xl + xr)
            # Independent arm-proximity clearance check for LEFT edge (xl) vs RIGHT edge (xr)!
            band_h = max(0.055 * obs.height, 0.75 * exp_hw_px)
            l_clear = True
            r_clear = True
            for ap in arm_pts:
                if abs(float(ap[1]) - v_c) < band_h:
                    if abs(float(ap[0]) - xl) < max(0.08 * obs.width, 0.55 * exp_hw_px) or float(ap[0]) < xl + 0.25 * exp_hw_px:
                        l_clear = False
                    if abs(float(ap[0]) - xr) < max(0.08 * obs.width, 0.55 * exp_hw_px) or float(ap[0]) > xr - 0.25 * exp_hw_px:
                        r_clear = False
            # Reject single-edge outlier > 0.55 * half_width from expected edge
            if l_clear and xl > 4.0 and abs(xl - (u_c - exp_hw_px)) < 0.60 * exp_hw_px:
                sil_l[t, ri] = xl
                sil_wl[t, ri] = wmult
            if r_clear and xr < obs.width - 4.0 and abs(xr - (u_c + exp_hw_px)) < 0.60 * exp_hw_px:
                sil_r[t, ri] = xr
                sil_wr[t, ri] = wmult
            if l_clear and r_clear and abs(cx_obs - u_c) < 0.65 * exp_hw_px:
                if ri == 0:
                    hip_cx[t] = cx_obs
                    w_hip[t] = 1.0
                elif ri == 1:
                    waist_cx[t] = cx_obs
                    w_waist[t] = 1.0

    # Smooth valid edge series cleanly (zero-phase 3.5 Hz) so 1-row segmentation quantization never buzzes!
    for ri in range(n_r):
        vl = sil_wl[:, ri] > 0.1
        vr = sil_wr[:, ri] > 0.1
        if int(vl.sum()) >= 6:
            sil_l[:, ri] = smooth_2d_series(sil_l[:, ri : ri + 1], vl, obs.fps, cutoff_hz=3.5)[:, 0]
        if int(vr.sum()) >= 6:
            sil_r[:, ri] = smooth_2d_series(sil_r[:, ri : ri + 1], vr, obs.fps, cutoff_hz=3.5)[:, 0]
    if int((w_hip > 0.1).sum()) >= 6:
        hip_cx = smooth_2d_series(hip_cx[:, None], w_hip > 0.1, obs.fps, cutoff_hz=3.5)[:, 0]
    if int((w_waist > 0.1).sum()) >= 6:
        waist_cx = smooth_2d_series(waist_cx[:, None], w_waist > 0.1, obs.fps, cutoff_hz=3.5)[:, 0]
    return {
        "sil_l": sil_l, "sil_r": sil_r, "sil_wl": sil_wl, "sil_wr": sil_wr,
        "hip_cx": hip_cx, "w_hip_cx": w_hip, "waist_cx": waist_cx, "w_waist_cx": w_waist,
    }


def apply_vision_finger_curl_init(
    rots_world: np.ndarray,
    obs: MocapObservations,
    body: GNMShapeMLX,
    blend_strength: float = 0.92,
) -> tuple[np.ndarray, dict]:
    """Initialize 40 finger joints cleanly from fused full-res Vision + RTMPose finger curls."""
    T = obs.num_frames
    curls, confs, _, _, _ = _compute_finger_curls_fused(
        obs.rtm_kpts[:T],
        obs.rtm_scores[:T],
        obs.hands_kpts[:T],
        obs.hands_scores[:T],
        fps=obs.fps,
    )
    r_ba = np.asarray(body.world_aligned_to_bone_aligned_rotations(mx.array(rots_world)), dtype=np.float32).copy()
    for side, _, chains in _HAND_SPECS:
        th_c = curls[f"{side}_thumb"]
        ix_c = curls[f"{side}_index"]
        md_c = curls[f"{side}_middle"]
        is_l_sign = (
            np.clip((0.35 - th_c) / 0.25, 0.0, 1.0)
            * np.clip((0.35 - ix_c) / 0.25, 0.0, 1.0)
            * np.clip((md_c - 0.35) / 0.30, 0.0, 1.0)
        )
        for fname, (j1, j2, j3), _, is_thumb in chains:
            key = f"{side}_{fname}"
            c = curls[key]
            w = (confs[key] * float(blend_strength))[:T]
            if float(w.mean()) < 0.05:
                continue
            if is_thumb:
                tgt_y1 = -0.15 + 0.58 * c
                tgt_y2 = -0.10 + 0.92 * c
                tgt_y3 = -0.06 + 0.72 * c
                tgt_x1 = (0.36 if side == "left" else -0.36) * is_l_sign
                r_ba[:T, j1, 0] = (1.0 - w) * r_ba[:T, j1, 0] + w * tgt_x1
            else:
                tgt_y1 = -0.04 + 1.28 * c
                tgt_y2 = -0.02 + 1.62 * c
                tgt_y3 = -0.01 + 1.02 * c
            r_ba[:T, j1, 1] = (1.0 - w) * r_ba[:T, j1, 1] + w * tgt_y1
            r_ba[:T, j2, 1] = (1.0 - w) * r_ba[:T, j2, 1] + w * tgt_y2
            r_ba[:T, j3, 1] = (1.0 - w) * r_ba[:T, j3, 1] + w * tgt_y3
            for jj in (j2, j3):
                r_ba[:T, jj, 0] = (1.0 - w) * r_ba[:T, jj, 0]
                r_ba[:T, jj, 2] = (1.0 - w) * r_ba[:T, jj, 2]
    r_out = np.asarray(body.bone_aligned_to_world_aligned_rotations(mx.array(r_ba)), dtype=np.float32)
    return r_out, {
        "l_index_open_ratio": round(float((curls["left_index"] < 0.25).mean()), 3),
        "r_index_open_ratio": round(float((curls["right_index"] < 0.25).mean()), 3),
        "l_middle_curl_ratio": round(float((curls["left_middle"] > 0.55).mean()), 3),
        "r_middle_curl_ratio": round(float((curls["right_middle"] > 0.55).mean()), 3),
    }


def build_reprojection_targets(
    obs: MocapObservations,
    jp_init: np.ndarray,
    cam_shifts_clean: np.ndarray,
    ring_offsets: np.ndarray,
    ring_half_widths_m: np.ndarray,
) -> dict[str, np.ndarray]:
    """Assemble clean, occlusion-gated 2D body, 6DoF face, hand, palm & silhouette edge targets."""
    T = obs.num_frames
    is_half = obs.framing == "half"
    diag = float(np.hypot(obs.width, obs.height))

    # 1. Body 14 keypoints (COCO acromion/trochanter Y-offset & border crop attenuation)
    nb = len(BODY_KP_PAIRS)
    body_j_ids = np.array([p[0] for p in BODY_KP_PAIRS], dtype=np.int32)
    body_dy = np.array([p[4] for p in BODY_KP_PAIRS], dtype=np.float32)
    body_xy = np.zeros((T, nb, 2), dtype=np.float32)
    body_w = np.zeros((T, nb), dtype=np.float32)
    for bi, (_, ridx, wmult, is_leg, _) in enumerate(BODY_KP_PAIRS):
        pts = obs.rtm_kpts[:, ridx, :].copy()
        sc = obs.rtm_scores[:, ridx]
        in_frame = (
            (pts[:, 0] >= 2.0) & (pts[:, 0] <= obs.width - 2.0)
            & (pts[:, 1] >= 2.0) & (pts[:, 1] <= obs.height * (0.95 if is_leg else 0.985))
        )
        valid = (sc >= 0.34) & in_frame
        if is_half and is_leg:
            valid[:] = False
        pts = hampel_despike_2d(pts, valid, max_jump_px=0.065 * diag)
        kp_cut = 5.2 if ridx in (7, 8, 9, 10) else 4.0
        pts = smooth_2d_series(pts, valid, obs.fps, cutoff_hz=kp_cut)
        body_xy[:, bi, :] = pts
        edge_x = np.minimum(pts[:, 0] / max(obs.width, 1.0), 1.0 - pts[:, 0] / max(obs.width, 1.0))
        edge_y = 1.0 - pts[:, 1] / max(obs.height, 1.0)
        edge_w = np.clip(edge_x / 0.045, 0.15, 1.0) * np.clip(edge_y / 0.05, 0.25, 1.0)
        w = np.where(valid, np.clip((sc - 0.30) / 0.35, 0.25, 1.0) * wmult * edge_w, 0.0)
        body_w[:, bi] = w.astype(np.float32)

    # 1b. 7-point rigid cranial/jaw 6DoF face landmarks (nose tip, bridge, chin, 4 eye corners)
    nf = len(FACE_KP_SPECS)
    face_xy = np.zeros((T, nf, 2), dtype=np.float32)
    face_w = np.zeros((T, nf), dtype=np.float32)
    face_vis = np.zeros((T,), dtype=np.float32)
    if obs.rtm_kpts.shape[1] >= 91:
        # Require sensible eye span (>= 14 px) so extreme back-of-head frames never pull face!
        eye_span = np.linalg.norm(obs.rtm_kpts[:, 68, :] - obs.rtm_kpts[:, 59, :], axis=-1)
        f_base_ok = (eye_span >= 14.0) & (obs.rtm_scores[:, 53] >= 0.48) & (obs.rtm_scores[:, 50] >= 0.48)
        for fi, (ridx, wmult) in enumerate(FACE_KP_SPECS):
            pts = obs.rtm_kpts[:, ridx, :].copy()
            sc = obs.rtm_scores[:, ridx]
            in_fr = (pts[:, 0] >= 3.0) & (pts[:, 0] <= obs.width - 3.0) & (pts[:, 1] >= 3.0) & (pts[:, 1] <= obs.height - 3.0)
            valid = f_base_ok & (sc >= 0.45) & in_fr
            pts = hampel_despike_2d(pts, valid, max_jump_px=0.040 * diag)
            pts = smooth_2d_series(pts, valid, obs.fps, cutoff_hz=3.8)
            face_xy[:, fi, :] = pts
            face_w[:, fi] = np.where(valid, np.clip((sc - 0.40) / 0.40, 0.30, 1.0) * wmult, 0.0)
        face_vis = np.clip((face_w > 0.2).mean(axis=-1), 0.0, 1.0).astype(np.float32)

    # Eye roll & horizontal center (fallback for synthetic inputs without 68 face landmarks!)
    eye_dir = np.zeros((T, 2), dtype=np.float32)
    eye_cx = np.zeros((T,), dtype=np.float32)
    eye_w = np.zeros((T,), dtype=np.float32)
    sc_e = np.minimum(obs.rtm_scores[:, 1], obs.rtm_scores[:, 2])
    ve = obs.rtm_kpts[:, 1, :] - obs.rtm_kpts[:, 2, :]
    le = np.linalg.norm(ve, axis=-1)
    e_ok = (sc_e >= 0.45) & (le >= 12.0)
    if np.any(e_ok):
        ve_up = np.stack([ve[:, 0], -ve[:, 1]], axis=-1)
        ve_sm = smooth_2d_series(ve_up, e_ok, obs.fps, cutoff_hz=3.4)
        eye_dir = ve_sm / np.maximum(np.linalg.norm(ve_sm, axis=-1, keepdims=True), 1e-4)
        cx_raw = 0.5 * (obs.rtm_kpts[:, 1, 0] + obs.rtm_kpts[:, 2, 0])
        eye_cx = smooth_2d_series(cx_raw[:, None], e_ok, obs.fps, cutoff_hz=3.4)[:, 0]
        eye_w[e_ok] = np.clip((sc_e[e_ok] - 0.40) / 0.35, 0.30, 1.0)

    # 2. Hands 2x10 keypoints + palm/knuckle unit directions
    nh = len(HAND_KP_REL)
    hand_j_ids = np.array(
        [35 + rel[0] for rel in HAND_KP_REL] + [11 + rel[0] for rel in HAND_KP_REL],
        dtype=np.int32,
    )
    hand_xy = np.zeros((T, 2 * nh, 2), dtype=np.float32)
    hand_w = np.zeros((T, 2 * nh), dtype=np.float32)
    hand_vis = np.zeros((T, 2), dtype=np.float32)
    palm_dir = np.zeros((T, 2, 2), dtype=np.float32)
    palm_w = np.zeros((T, 2), dtype=np.float32)
    knuck_dir = np.zeros((T, 2, 2), dtype=np.float32)
    knuck_w = np.zeros((T, 2), dtype=np.float32)

    for s_idx in (0, 1):
        hkp = obs.hands_kpts[:, s_idx]
        hsc = obs.hands_scores[:, s_idx]
        vp = hkp[:, 9, :] - hkp[:, 0, :]
        lp = np.linalg.norm(vp, axis=-1)
        sc_palm = np.mean(hsc[:, [0, 5, 9, 17]], axis=-1)
        hand_ok = (sc_palm >= 0.40) & (hsc[:, 0] >= 0.32) & (hsc[:, 9] >= 0.36) & (lp >= 6.0) & (lp <= 0.32 * diag)
        if int(hand_ok.sum()) >= 4:
            med_lp = float(np.median(lp[hand_ok]))
            hand_ok &= (lp >= 0.28 * med_lp) & (lp <= 2.35 * med_lp)
            hand_vis[:, s_idx] = np.where(hand_ok, np.clip((sc_palm - 0.36) / 0.34, 0.25, 1.0), 0.0)
            vp_up = np.stack([vp[:, 0], -vp[:, 1]], axis=-1)
            vp_sm = smooth_2d_series(vp_up, hand_ok, obs.fps, cutoff_hz=5.5)
            palm_dir[:, s_idx] = vp_sm / np.maximum(np.linalg.norm(vp_sm, axis=-1, keepdims=True), 1e-4)
            len_w = np.clip(lp / max(0.55 * med_lp, 1.0), 0.35, 1.0)
            palm_w[hand_ok, s_idx] = (hand_vis[hand_ok, s_idx] * len_w[hand_ok]).astype(np.float32)

            vk = hkp[:, 5, :] - hkp[:, 17, :]
            lk = np.linalg.norm(vk, axis=-1)
            sc_k = np.minimum(hsc[:, 5], hsc[:, 17])
            k_ok = hand_ok & (sc_k >= 0.38) & (lk >= 4.0)
            if int(k_ok.sum()) >= 4:
                vk_up = np.stack([vk[:, 0], -vk[:, 1]], axis=-1)
                vk_sm = smooth_2d_series(vk_up, k_ok, obs.fps, cutoff_hz=5.5)
                knuck_dir[:, s_idx] = vk_sm / np.maximum(np.linalg.norm(vk_sm, axis=-1, keepdims=True), 1e-4)
                k_ratio = np.clip(lk[k_ok] / np.maximum(0.45 * lp[k_ok], 1.0), 0.20, 1.0)
                knuck_w[k_ok, s_idx] = (np.clip((sc_k[k_ok] - 0.34) / 0.34, 0.20, 1.0) * k_ratio).astype(np.float32)

        for hi, (_, hidx, wmult) in enumerate(HAND_KP_REL):
            slot = s_idx * nh + hi
            pts = hkp[:, hidx, :].copy()
            sc_i = hsc[:, hidx]
            valid = hand_ok & (sc_i >= 0.36)
            pts = hampel_despike_2d(pts, valid, max_jump_px=0.055 * diag)
            pts = smooth_2d_series(pts, valid, obs.fps, cutoff_hz=4.8)
            hand_xy[:, slot, :] = pts
            hand_w[:, slot] = np.where(valid, np.clip((sc_i - 0.32) / 0.34, 0.25, 1.0) * wmult, 0.0)

    # 5-frame smooth feathering on visibility weights (responsive without snapping!)
    if T >= 5:
        ker = np.ones((5,), dtype=np.float32) / 5.0
        for arr in (body_w, face_w, hand_w, hand_vis, palm_w, knuck_w):
            for c in range(arr.shape[1]):
                arr[:, c] = np.convolve(np.pad(arr[:, c], 2, mode="edge"), ker, mode="valid")[:T]
        eye_w = np.convolve(np.pad(eye_w, 2, mode="edge"), ker, mode="valid")[:T]
        face_vis = np.convolve(np.pad(face_vis, 2, mode="edge"), ker, mode="valid")[:T]

    # Occlusion-adaptive 3D prior weights (relax neck/head when 7-pt face 6DoF is clearly visible!)
    prior_w = np.full((T, 64), 0.10, dtype=np.float32)
    prior_w[:, 4:6] = (0.85 - 0.58 * face_vis)[:, None]
    l_occ = 1.0 - np.clip(hand_vis[:, 0], 0.0, 1.0)
    r_occ = 1.0 - np.clip(hand_vis[:, 1], 0.0, 1.0)
    prior_w[:, 35] = 0.04 + 1.80 * l_occ
    prior_w[:, 11] = 0.04 + 1.80 * r_occ
    prior_w[:, 36:56] = 0.08 + 1.80 * l_occ[:, None]
    prior_w[:, 12:32] = 0.08 + 1.80 * r_occ[:, None]
    l_arm_vis = np.clip(0.5 * (body_w[:, 2] / 1.45 + body_w[:, 4] / 1.90), 0.0, 1.0)
    r_arm_vis = np.clip(0.5 * (body_w[:, 3] / 1.45 + body_w[:, 5] / 1.90), 0.0, 1.0)
    prior_w[:, 33:35] = 0.04 + 1.15 * (1.0 - l_arm_vis)[:, None]
    prior_w[:, 9:11] = 0.04 + 1.15 * (1.0 - r_arm_vis)[:, None]
    if is_half:
        prior_w[:, 57:60] = 0.85
        prior_w[:, 61:64] = 0.85

    sil = extract_dense_silhouette_edges(obs, jp_init, cam_shifts_clean, ring_offsets, ring_half_widths_m)
    return {
        "body_j_ids": body_j_ids,
        "body_dy": body_dy,
        "body_xy": body_xy,
        "body_w": body_w,
        "face_xy": face_xy,
        "face_w": face_w,
        "eye_dir": eye_dir,
        "eye_cx": eye_cx,
        "eye_w": eye_w,
        "hand_j_ids": hand_j_ids,
        "hand_xy": hand_xy,
        "hand_w": hand_w,
        "palm_dir": palm_dir,
        "palm_w": palm_w,
        "knuck_dir": knuck_dir,
        "knuck_w": knuck_w,
        "prior_w": prior_w,
        **sil,
    }
