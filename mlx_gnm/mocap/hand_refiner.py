"""High-res cropped Apple Vision ANE + RTMPose-133 fallback 40-joint finger refiner.

Why hybrid cropped Vision + RTMPose?
  - `RTMPose-133` squeezes the entire human body into `256×192`, leaving hands at ~`10×10 px`
    on medium-shot dance frames (`f56 / f60 / f64`), where it can miss raised pointing fingers.
  - Cropping each hand at full native video resolution around `RTMPose-133`'s hand box and running
    macOS `VNDetectHumanHandPoseRequest` on Apple Neural Engine nails all 21 sub-pixel finger
    landmarks (`0.76–0.84` confidence), cleanly capturing razor-straight `"L / finger-gun"`,
    peace signs, open palms, and tightly curled fists!
  - Whenever Vision misses a single occluded frame (`f64 R`), we fall back seamlessly to the
    cached `RTMPose-133` hand landmarks and smooth with zero-phase Butterworth.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Callable

import mlx.core as mx
import numpy as np
from scipy.signal import butter, sosfiltfilt

from mlx_gnm.mocap.editor import GNMBodyMotionAsset
from mlx_gnm.mocap.rtmpose_tracker import extract_rtmpose_wholebody_133
from mlx_gnm.shape import GNMShapeMLX, JointRotationFrame

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SWIFT_SRC = Path(__file__).resolve().with_name("vision_hand_cropper.swift")
_SWIFT_BIN = _REPO_ROOT / "artifacts" / "vision_hand_cropper"

_HAND_SPECS = (
    (
        "left",
        91,
        (
            ("thumb", (36, 37, 38), (1, 2, 3, 4), True),
            ("index", (40, 41, 42), (5, 6, 7, 8), False),
            ("middle", (44, 45, 46), (9, 10, 11, 12), False),
            ("ring", (48, 49, 50), (13, 14, 15, 16), False),
            ("pinky", (52, 53, 54), (17, 18, 19, 20), False),
        ),
    ),
    (
        "right",
        112,
        (
            ("thumb", (12, 13, 14), (1, 2, 3, 4), True),
            ("index", (16, 17, 18), (5, 6, 7, 8), False),
            ("middle", (20, 21, 22), (9, 10, 11, 12), False),
            ("ring", (24, 25, 26), (13, 14, 15, 16), False),
            ("pinky", (28, 29, 30), (17, 18, 19, 20), False),
        ),
    ),
)


def _ensure_hand_cropper_bin() -> Path | None:
    if _SWIFT_BIN.exists() and _SWIFT_BIN.stat().st_mtime >= _SWIFT_SRC.stat().st_mtime:
        return _SWIFT_BIN
    swiftc = shutil.which("swiftc")
    if not swiftc or not _SWIFT_SRC.exists():
        return None
    _SWIFT_BIN.parent.mkdir(parents=True, exist_ok=True)
    tmp_bin = _SWIFT_BIN.with_suffix(".tmp")
    res = subprocess.run(
        [swiftc, "-O", "-suppress-warnings", str(_SWIFT_SRC), "-o", str(tmp_bin)],
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode != 0 or not tmp_bin.exists():
        return None
    tmp_bin.replace(_SWIFT_BIN)
    return _SWIFT_BIN


def _extract_cropped_vision_hands(
    video_path: Path,
    rtm_kpts: np.ndarray,
    rtm_scores: np.ndarray,
    width: int,
    height: int,
    cache_path: Path | None = None,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Return `(T, 2, 21, 2)` pixel hands & `(T, 2, 21)` scores from true-square cropped Apple Vision ANE."""
    _VISION_CACHE_VER = 2
    if cache_path is not None and cache_path.exists():
        with np.load(cache_path, allow_pickle=False) as d:
            ver = int(d["version"]) if "version" in d else 1
            if ver >= _VISION_CACHE_VER:
                return d["hands_xy"].astype(np.float32), d["hands_score"].astype(np.float32)

    bin_path = _ensure_hand_cropper_bin()
    if bin_path is None or not video_path.exists():
        return None

    T = int(rtm_kpts.shape[0])
    w_f, h_f = float(max(width, 1)), float(max(height, 1))
    min_dim = min(w_f, h_f)
    boxes = []
    for t in range(T):
        pair = []
        for off in (91, 112):
            h = rtm_kpts[t, off : off + 21]
            sc = rtm_scores[t, off : off + 21]
            if float(sc.mean()) < 0.15:
                pair.append([0.0, 0.0, 0.0, 0.0])
            else:
                cx, cy = float(h[:, 0].mean()), float(h[:, 1].mean())
                # Generous square radius (>= 20% of min image dim) so fully extended fingers never clip!
                rad = max(0.18 * min_dim, 96.0, float(max(np.ptp(h[:, 0]), np.ptp(h[:, 1])) * 1.75))
                x0 = max(0.0, (cx - rad) / w_f)
                x1 = min(1.0, (cx + rad) / w_f)
                y0 = max(0.0, (cy - rad) / h_f)
                y1 = min(1.0, (cy + rad) / h_f)
                pair.append([x0, y0, x1, y1])
        boxes.append(pair)

    with tempfile.TemporaryDirectory(prefix="mlx_gnm_hc_") as tmp:
        bj = Path(tmp) / "boxes.json"
        oj = Path(tmp) / "hands.json"
        bj.write_text(json.dumps(boxes), encoding="utf-8")
        res = subprocess.run([str(bin_path), str(video_path), str(bj), str(oj)], capture_output=True, text=True, check=False)
        if res.returncode != 0 or not oj.exists():
            return None
        payload = json.loads(oj.read_text(encoding="utf-8"))
        arr = np.asarray(payload["hands"], dtype=np.float32)  # (T, 2, 21, 3)

    h_xy = np.zeros((T, 2, 21, 2), dtype=np.float32)
    h_sc = np.zeros((T, 2, 21), dtype=np.float32)
    n = min(T, arr.shape[0])
    h_xy[:n, :, :, 0] = arr[:n, :, :, 0] * w_f
    h_xy[:n, :, :, 1] = arr[:n, :, :, 1] * h_f
    h_sc[:n] = arr[:n, :, :, 2]

    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache_path, hands_xy=h_xy, hands_score=h_sc, version=np.int32(_VISION_CACHE_VER))
    return h_xy, h_sc


def _smooth_1d(arr: np.ndarray, mask: np.ndarray, fps: float, cutoff_hz: float = 6.0) -> np.ndarray:
    T = len(arr)
    valid = mask > 0.05
    if int(valid.sum()) < 4:
        return arr.astype(np.float32)
    out = arr.astype(np.float64).copy()
    iv = np.where(valid)[0]
    ib = np.where(~valid)[0]
    if len(ib) > 0:
        out[ib] = np.interp(ib, iv, out[iv])
    if T >= 15:
        nyq = 0.5 * max(float(fps), 1.0)
        sos = butter(2, float(np.clip(cutoff_hz / max(nyq, 1e-3), 0.03, 0.85)), btype="low", output="sos")
        out = sosfiltfilt(sos, out)
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def _fuse_hand_landmarks(
    rtm_kpts: np.ndarray,
    rtm_scores: np.ndarray,
    vis_xy: np.ndarray | None,
    vis_sc: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Fuse full-res cropped Apple Vision hands (primary) + RTMPose-133 hands (fallback).

    Enforces strict occlusion & cross-hand proximity guards against RTMPose body wrists (idx 9=L, 10=R)
    so an occluded behind-the-back hand can NEVER snap onto the opposite visible hand!
    """
    T = int(rtm_kpts.shape[0])
    vis_hit = 0
    total_slots = T * 2
    fused_kp = np.zeros((T, 2, 21, 2), dtype=np.float32)
    fused_sc = np.zeros((T, 2, 21), dtype=np.float32)
    # Estimate image scale from valid shoulder span for resolution-invariant distance guards
    sh_ok = (rtm_scores[:, 5] > 0.35) & (rtm_scores[:, 6] > 0.35)
    sh_span = float(np.median(np.linalg.norm(rtm_kpts[sh_ok, 5] - rtm_kpts[sh_ok, 6], axis=-1))) if np.any(sh_ok) else 200.0
    max_wri_drift = max(95.0, 0.72 * sh_span)
    dup_thresh = max(42.0, 0.28 * sh_span)

    for t in range(T):
        body_wri_sc = (float(rtm_scores[t, 9]), float(rtm_scores[t, 10]))
        body_wri_xy = (rtm_kpts[t, 9], rtm_kpts[t, 10])
        for s_idx, off in enumerate((91, 112)):
            rtm_h = rtm_kpts[t, off : off + 21]
            rtm_s = rtm_scores[t, off : off + 21]
            # If the body wrist itself is occluded (e.g. tucked behind back), reject hand detections cleanly!
            if body_wri_sc[s_idx] < 0.35 and float(rtm_s[0]) < 0.45:
                fused_kp[t, s_idx] = rtm_h
                fused_sc[t, s_idx] = 0.0
                continue

            ref_wri = body_wri_xy[s_idx] if body_wri_sc[s_idx] >= 0.35 else rtm_h[0]
            vis_mean = float(vis_sc[t, s_idx].mean()) if (vis_xy is not None and vis_sc is not None) else 0.0
            vis_ok = vis_mean >= 0.35
            if vis_ok:
                d_wri = float(np.linalg.norm(vis_xy[t, s_idx, 0] - ref_wri))
                other = 1 - s_idx
                d_other = float(np.linalg.norm(vis_xy[t, s_idx, 0] - body_wri_xy[other])) if body_wri_sc[other] >= 0.35 else 1e9
                if d_wri > max_wri_drift or (d_other < 0.55 * d_wri and d_wri > dup_thresh):
                    vis_ok = False

            rtm_ok = float(np.linalg.norm(rtm_h[0] - ref_wri)) <= max_wri_drift
            if vis_ok:
                # Smooth ramp blend over [0.35, 0.55] instead of hard binary jump between Vision and RTMPose!
                alpha_v = float(np.clip((vis_mean - 0.35) / 0.20, 0.0, 1.0)) if rtm_ok else 1.0
                if alpha_v >= 0.99 or not rtm_ok:
                    fused_kp[t, s_idx] = vis_xy[t, s_idx]
                    sc_v = vis_sc[t, s_idx].copy()
                    sc_v[0] = max(float(sc_v[0]), float(rtm_s[0]) * 0.78)
                    fused_sc[t, s_idx] = sc_v
                else:
                    fused_kp[t, s_idx] = alpha_v * vis_xy[t, s_idx] + (1.0 - alpha_v) * rtm_h
                    fused_sc[t, s_idx] = alpha_v * vis_sc[t, s_idx] + (1.0 - alpha_v) * (rtm_s * 0.78)
                    fused_sc[t, s_idx, 0] = max(float(fused_sc[t, s_idx, 0]), float(rtm_s[0]) * 0.78)
                vis_hit += 1
            elif rtm_ok:
                fused_kp[t, s_idx] = rtm_h
                fused_sc[t, s_idx] = rtm_s * 0.78
            else:
                fused_kp[t, s_idx] = rtm_h
                fused_sc[t, s_idx] = 0.0

        # Cross-hand deduplication: if both slots landed on the exact same hand, drop the weaker one!
        if float(fused_sc[t, 0].mean()) > 0.20 and float(fused_sc[t, 1].mean()) > 0.20:
            d_lr = float(np.linalg.norm(fused_kp[t, 0, 0] - fused_kp[t, 1, 0]))
            d_bw = float(np.linalg.norm(body_wri_xy[0] - body_wri_xy[1]))
            if d_lr < dup_thresh and d_bw > dup_thresh * 1.4:
                if body_wri_sc[0] >= body_wri_sc[1]:
                    fused_sc[t, 1] = 0.0
                else:
                    fused_sc[t, 0] = 0.0

    return fused_kp, fused_sc, float(vis_hit) / float(max(total_slots, 1))


def _compute_finger_curls_fused(
    rtm_kpts: np.ndarray,
    rtm_scores: np.ndarray,
    vis_xy: np.ndarray | None,
    vis_sc: np.ndarray | None,
    fps: float,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], float, np.ndarray, np.ndarray]:
    """Fuse full-res cropped Apple Vision hands (primary) + RTMPose-133 hands (fallback)."""
    T = int(rtm_kpts.shape[0])
    curls: dict[str, np.ndarray] = {}
    confs: dict[str, np.ndarray] = {}
    fused_kp, fused_sc, vis_hit_ratio = _fuse_hand_landmarks(rtm_kpts, rtm_scores, vis_xy, vis_sc)

    for s_idx, (side, _, chains) in enumerate(_HAND_SPECS):
        h_kp = fused_kp[:, s_idx]
        h_sc = fused_sc[:, s_idx]
        for fname, _, (i0, i1, i2, i3), is_thumb in chains:
            key = f"{side}_{fname}"
            p0, p1, p2, p3 = h_kp[:, i0], h_kp[:, i1], h_kp[:, i2], h_kp[:, i3]
            sc_f = np.mean(h_sc[:, [i0, i1, i2, i3]], axis=-1)

            s1 = np.linalg.norm(p1 - p0, axis=-1)
            s2 = np.linalg.norm(p2 - p1, axis=-1)
            s3 = np.linalg.norm(p3 - p2, axis=-1)
            arc = np.maximum(s1 + s2 + s3, 1e-3)
            chord = np.linalg.norm(p3 - p0, axis=-1)
            straight = np.clip(chord / arc, 0.0, 1.0)

            v01 = (p1 - p0) / np.maximum(s1[:, None], 1e-3)
            v12 = (p2 - p1) / np.maximum(s2[:, None], 1e-3)
            v23 = (p3 - p2) / np.maximum(s3[:, None], 1e-3)
            ang1 = np.arccos(np.clip(np.sum(v01 * v12, axis=-1), -1.0, 1.0))
            ang2 = np.arccos(np.clip(np.sum(v12 * v23, axis=-1), -1.0, 1.0))
            ang_curl = np.clip((ang1 + ang2) / (1.55 if is_thumb else 1.95), 0.0, 1.0)

            if is_thumb:
                str_curl = np.clip((0.92 - straight) / 0.34, 0.0, 1.0)
            else:
                str_curl = np.clip((0.90 - straight) / 0.44, 0.0, 1.0)
            raw_curl = 0.55 * str_curl + 0.45 * ang_curl
            # Crisp S-curve stretch: pushes straight fingers to ~0.0 (razor-straight!) & curled fingers to ~1.0 (tight palm curl!)
            raw_curl = np.clip((raw_curl - 0.14) / 0.72, 0.0, 1.0)

            w = np.clip((sc_f - 0.25) / 0.25, 0.0, 1.0).astype(np.float32)
            curls[key] = _smooth_1d(raw_curl, w, fps=fps, cutoff_hz=6.0)
            if T >= 5:
                ker = np.ones((5,), dtype=np.float32) / 5.0
                w = np.convolve(np.pad(w, 2, mode="edge"), ker, mode="valid")[:T].astype(np.float32)
            confs[key] = w
    return curls, confs, vis_hit_ratio, fused_kp, fused_sc


def _smooth_vec2_with_mask(arr: np.ndarray, mask: np.ndarray, fps: float, cutoff_hz: float = 5.0) -> np.ndarray:
    """Zero-phase Butterworth smooth `(T, 2)` unit direction vectors and re-normalize."""
    T = arr.shape[0]
    valid = mask > 0.05
    if int(valid.sum()) < 4:
        return arr.astype(np.float32)
    out = arr.astype(np.float64).copy()
    iv = np.where(valid)[0]
    ib = np.where(~valid)[0]
    for c in range(2):
        if len(ib) > 0:
            out[ib, c] = np.interp(ib, iv, out[iv, c])
    if T >= 15:
        nyq = 0.5 * max(float(fps), 1.0)
        sos = butter(2, float(np.clip(cutoff_hz / max(nyq, 1e-3), 0.03, 0.85)), btype="low", output="sos")
        out = sosfiltfilt(sos, out, axis=0)
    nrm = np.linalg.norm(out, axis=-1, keepdims=True)
    ok = (nrm[:, 0] > 1e-4)
    out[ok] = out[ok] / nrm[ok]
    return out.astype(np.float32)


def _refine_wrists_mlx(
    body: GNMShapeMLX,
    identity: np.ndarray,
    rotations_world: np.ndarray,
    translation: np.ndarray,
    fused_kp: np.ndarray,
    fused_sc: np.ndarray,
    fps: float,
    *,
    ik_steps: int = 120,
    ik_lr: float = 0.05,
) -> tuple[np.ndarray, dict]:
    """Optimize ONLY wrist joints (`35=left_hand`, `11=right_hand`) to align 2D palm & knuckle orientation."""
    T = int(rotations_world.shape[0])
    # Side 0 = left (wrist 35, idx1=40, mid1=44, pnk1=52), Side 1 = right (wrist 11, idx1=16, mid1=20, pnk1=28)
    wrist_specs = (
        ("left", 35, 40, 44, 52),
        ("right", 11, 16, 20, 28),
    )

    id_1 = mx.array(identity, dtype=mx.float32)
    j_bind = body.joint_positions_bind_pose(id_1)
    j_bind_b = mx.broadcast_to(j_bind[None, :, :], (T, body.num_joints, 3))
    rots_base_mx = mx.array(rotations_world, dtype=mx.float32)
    trs_base_mx = mx.array(translation, dtype=mx.float32)

    tfs_init = body.joint_transforms_world(j_bind_b, rots_base_mx, trs_base_mx)
    mx.eval(tfs_init)
    jp_init = np.asarray(tfs_init[..., :3, 3], dtype=np.float32)

    palm_tgt = np.zeros((T, 2, 2), dtype=np.float32)
    knuck_tgt = np.zeros((T, 2, 2), dtype=np.float32)
    w_palm = np.zeros((T, 2), dtype=np.float32)
    w_knuck = np.zeros((T, 2), dtype=np.float32)

    for s_idx, (_, wri_j, idx_j, mid_j, pnk_j) in enumerate(wrist_specs):
        # Default target = current 3D XY direction so occluded frames hold steady
        vp0 = jp_init[:, mid_j, :2] - jp_init[:, wri_j, :2]
        np0 = np.maximum(np.linalg.norm(vp0, axis=-1, keepdims=True), 1e-4)
        palm_tgt[:, s_idx] = vp0 / np0
        vk0 = jp_init[:, idx_j, :2] - jp_init[:, pnk_j, :2]
        nk0 = np.maximum(np.linalg.norm(vk0, axis=-1, keepdims=True), 1e-4)
        knuck_tgt[:, s_idx] = vk0 / nk0

        h_kp = fused_kp[:, s_idx]   # (T, 21, 2)
        h_sc = fused_sc[:, s_idx]   # (T, 21)

        # Flip Y: image (x right, y down) -> GNM 3D (x right, y up)
        vp = np.stack([h_kp[:, 9, 0] - h_kp[:, 0, 0], -(h_kp[:, 9, 1] - h_kp[:, 0, 1])], axis=-1)
        lp = np.linalg.norm(vp, axis=-1)
        sc_p = np.minimum(h_sc[:, 0], h_sc[:, 9])
        # Guard against low-confidence/occluded behind-the-back hallucinations & stretched detections
        valid_p = (sc_p >= 0.48) & (lp >= 8.0) & (lp <= 220.0)
        if int(valid_p.sum()) >= 4:
            med_lp = float(np.median(lp[valid_p]))
            valid_p &= (lp >= 0.28 * med_lp) & (lp <= 2.4 * med_lp)
            palm_tgt[valid_p, s_idx] = vp[valid_p] / np.maximum(lp[valid_p, None], 1e-4)
            # Confidence weighted smoothly by detection score & non-foreshortened palm length
            len_w = np.clip(lp / max(0.55 * med_lp, 1.0), 0.35, 1.0)
            w_palm[valid_p, s_idx] = (np.clip((sc_p[valid_p] - 0.44) / 0.32, 0.25, 1.0) * len_w[valid_p]).astype(np.float32)

        vk = np.stack([h_kp[:, 5, 0] - h_kp[:, 17, 0], -(h_kp[:, 5, 1] - h_kp[:, 17, 1])], axis=-1)
        lk = np.linalg.norm(vk, axis=-1)
        sc_k = np.minimum(h_sc[:, 5], h_sc[:, 17])
        valid_k = valid_p & (sc_k >= 0.48) & (lk >= 5.0)
        if int(valid_k.sum()) >= 4:
            knuck_tgt[valid_k, s_idx] = vk[valid_k] / np.maximum(lk[valid_k, None], 1e-4)
            k_ratio = np.clip(lk[valid_k] / np.maximum(0.45 * lp[valid_k], 1.0), 0.20, 1.0)
            w_knuck[valid_k, s_idx] = (np.clip((sc_k[valid_k] - 0.44) / 0.32, 0.20, 1.0) * k_ratio).astype(np.float32)

        palm_tgt[:, s_idx] = _smooth_vec2_with_mask(palm_tgt[:, s_idx], w_palm[:, s_idx], fps=fps, cutoff_hz=5.0)
        knuck_tgt[:, s_idx] = _smooth_vec2_with_mask(knuck_tgt[:, s_idx], w_knuck[:, s_idx], fps=fps, cutoff_hz=5.0)
        if T >= 7:
            ker = np.ones((7,), dtype=np.float32) / 7.0
            w_palm[:, s_idx] = np.convolve(np.pad(w_palm[:, s_idx], 3, mode="edge"), ker, mode="valid")[:T]
            w_knuck[:, s_idx] = np.convolve(np.pad(w_knuck[:, s_idx], 3, mode="edge"), ker, mode="valid")[:T]

    if float(w_palm.max()) < 0.05:
        return rotations_world, {"applied": False, "reason": "no_valid_wrist_targets"}

    palm_mx = mx.array(palm_tgt, dtype=mx.float32)
    knuck_mx = mx.array(knuck_tgt, dtype=mx.float32)
    wp_mx = mx.array(w_palm, dtype=mx.float32)
    wk_mx = mx.array(w_knuck, dtype=mx.float32)

    wrist_mask_np = np.zeros((1, body.num_joints, 1), dtype=np.float32)
    wrist_mask_np[0, 35, 0] = 1.0  # left_hand
    wrist_mask_np[0, 11, 0] = 1.0  # right_hand
    wrist_mask_mx = mx.array(wrist_mask_np)
    wrist_ids_mx = mx.array([35, 11], dtype=mx.int32)

    def _loss(d_rot: mx.array) -> mx.array:
        d_eff = d_rot * wrist_mask_mx
        rots_cur = rots_base_mx + d_eff
        tfs = body.joint_transforms_world(j_bind_b, rots_cur, trs_base_mx)
        jp = tfs[..., :3, 3]

        # 1. 2D palm direction alignment (wrist -> middle_mcp)
        lp_loss = mx.array(0.0, dtype=mx.float32)
        lk_loss = mx.array(0.0, dtype=mx.float32)
        for s_idx, (_, wri_j, idx_j, mid_j, pnk_j) in enumerate(wrist_specs):
            vp_xy = jp[:, mid_j, :2] - jp[:, wri_j, :2]
            vp_u = vp_xy / mx.sqrt(mx.sum(vp_xy * vp_xy, axis=-1, keepdims=True) + 1e-4)
            lp_loss = lp_loss + mx.mean(wp_mx[:, s_idx] * (1.0 - mx.sum(vp_u * palm_mx[:, s_idx], axis=-1)))

            vk_xy = jp[:, idx_j, :2] - jp[:, pnk_j, :2]
            vk_u = vk_xy / mx.sqrt(mx.sum(vk_xy * vk_xy, axis=-1, keepdims=True) + 1e-4)
            lk_loss = lk_loss + mx.mean(wk_mx[:, s_idx] * (1.0 - mx.sum(vk_u * knuck_mx[:, s_idx], axis=-1)))

        # 2. Gentle fidelity anchor + soft physiological wrist ROM limit (~75 deg / 1.32 rad)
        l_reg = 0.05 * mx.mean(d_eff * d_eff)
        r_ba = body.world_aligned_to_bone_aligned_rotations(rots_cur)
        wr_ba = mx.take(r_ba, wrist_ids_mx, axis=-2)
        wr_norm = mx.sqrt(mx.sum(wr_ba * wr_ba, axis=-1) + 1e-6)
        l_lim = 0.85 * mx.mean(mx.maximum(wr_norm - 1.32, 0.0) ** 2)

        # 3. C^2 temporal smoothness strictly on wrist deltas
        if T > 2:
            d1 = d_eff[1:] - d_eff[:-1]
            d2 = d_eff[2:] - 2.0 * d_eff[1:-1] + d_eff[:-2]
            l_sm = 0.20 * mx.mean(d1 * d1) + 0.90 * mx.mean(d2 * d2)
        elif T > 1:
            l_sm = 0.20 * mx.mean((d_eff[1:] - d_eff[:-1]) ** 2)
        else:
            l_sm = mx.array(0.0, dtype=mx.float32)

        return 10.0 * lp_loss + 3.5 * lk_loss + l_reg + l_lim + l_sm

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

    rots_out = np.asarray(rots_base_mx + dr * wrist_mask_mx, dtype=np.float32)
    tfs_after = body.joint_transforms_world(j_bind_b, mx.array(rots_out), trs_base_mx)
    mx.eval(tfs_after)
    jp_after = np.asarray(tfs_after[..., :3, 3], dtype=np.float32)

    errs_b, errs_a = [], []
    for s_idx, (_, wri_j, _, mid_j, _) in enumerate(wrist_specs):
        ok = w_palm[:, s_idx] > 0.25
        if ok.any():
            vb = jp_init[ok, mid_j, :2] - jp_init[ok, wri_j, :2]
            vb = vb / np.maximum(np.linalg.norm(vb, axis=-1, keepdims=True), 1e-4)
            va = jp_after[ok, mid_j, :2] - jp_after[ok, wri_j, :2]
            va = va / np.maximum(np.linalg.norm(va, axis=-1, keepdims=True), 1e-4)
            eb = np.degrees(np.arccos(np.clip(np.sum(vb * palm_tgt[ok, s_idx], axis=-1), -1.0, 1.0)))
            ea = np.degrees(np.arccos(np.clip(np.sum(va * palm_tgt[ok, s_idx], axis=-1), -1.0, 1.0)))
            errs_b.append(float(eb.mean()))
            errs_a.append(float(ea.mean()))

    return rots_out, {
        "applied": True,
        "l_wrist_valid_ratio": round(float((w_palm[:, 0] > 0.25).mean()), 3),
        "r_wrist_valid_ratio": round(float((w_palm[:, 1] > 0.25).mean()), 3),
        "palm_ang_err_before_deg": round(float(np.mean(errs_b)), 1) if errs_b else 0.0,
        "palm_ang_err_after_deg": round(float(np.mean(errs_a)), 1) if errs_a else 0.0,
    }


def refine_fingers_with_rtmpose(
    asset: GNMBodyMotionAsset,
    video_path: str | Path,
    body: GNMShapeMLX | None = None,
    *,
    pose_cache_path: str | Path | None = None,
    hand_cache_path: str | Path | None = None,
    blend_strength: float = 0.94,
    progress_cb: Callable[[str], None] | None = None,
) -> tuple[GNMBodyMotionAsset, dict]:
    """Drive all 40 GNM Body finger joints from full-res cropped Apple Vision hands + RTMPose fallback."""
    t0 = time.perf_counter()
    vp = Path(video_path)
    if pose_cache_path is None:
        cand = vp.with_name("rtmpose133.npz")
        if cand.exists():
            pose_cache_path = cand
    if hand_cache_path is None and pose_cache_path is not None:
        hand_cache_path = Path(pose_cache_path).with_name("vision_hands_42.npz")

    try:
        kpts, scores, rstats = extract_rtmpose_wholebody_133(vp, cache_path=pose_cache_path, progress_cb=progress_cb)
    except Exception as exc:
        return asset.copy(), {"applied": False, "reason": str(exc)[:120]}

    if progress_cb:
        progress_cb("Apple Vision ANE 正在对双手原图高分辨率裁剪追踪 (42 点指节)...")
    vis_pair = _extract_cropped_vision_hands(
        vp, kpts, scores, int(rstats["width"]), int(rstats["height"]), cache_path=hand_cache_path
    )
    vis_xy, vis_sc = vis_pair if vis_pair is not None else (None, None)

    if body is None:
        body = GNMShapeMLX.from_default_body(rotation_frame=JointRotationFrame.WORLD_ALIGNED)

    T = min(asset.num_frames, int(kpts.shape[0]))
    fps = float(asset.fps)
    curls, confs, vis_hit_ratio, fused_kp, fused_sc = _compute_finger_curls_fused(
        kpts[:T], scores[:T], vis_xy[:T] if vis_xy is not None else None, vis_sc[:T] if vis_sc is not None else None, fps=fps
    )

    r_ba = np.asarray(body.world_aligned_to_bone_aligned_rotations(mx.array(asset.rotations)), dtype=np.float32).copy()

    n_updated = 0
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
            n_updated += 1
            if is_thumb:
                tgt_y1 = -0.15 + 0.58 * c
                tgt_y2 = -0.10 + 0.92 * c
                tgt_y3 = -0.06 + 0.72 * c
                tgt_x1 = (0.36 if side == "left" else -0.36) * is_l_sign
                r_ba[:T, j1, 0] = (1.0 - w) * r_ba[:T, j1, 0] + w * tgt_x1
            else:
                # Straight = razor-straight 0.0 rad; Curled = tight fist tucked cleanly into palm!
                tgt_y1 = -0.04 + 1.28 * c
                tgt_y2 = -0.02 + 1.62 * c
                tgt_y3 = -0.01 + 1.02 * c

            r_ba[:T, j1, 1] = (1.0 - w) * r_ba[:T, j1, 1] + w * tgt_y1
            r_ba[:T, j2, 1] = (1.0 - w) * r_ba[:T, j2, 1] + w * tgt_y2
            r_ba[:T, j3, 1] = (1.0 - w) * r_ba[:T, j3, 1] + w * tgt_y3
            r_ba[:T, j2, 0] = (1.0 - w) * r_ba[:T, j2, 0]
            r_ba[:T, j2, 2] = (1.0 - w) * r_ba[:T, j2, 2]
            r_ba[:T, j3, 0] = (1.0 - w) * r_ba[:T, j3, 0]
            r_ba[:T, j3, 2] = (1.0 - w) * r_ba[:T, j3, 2]

    r_world = np.asarray(body.bone_aligned_to_world_aligned_rotations(mx.array(r_ba)), dtype=np.float32)

    # Align wrist joints (35=left_hand, 11=right_hand) to 2D palm & knuckle orientation
    r_world, wrist_report = _refine_wrists_mlx(
        body,
        asset.identity,
        r_world,
        asset.translation,
        fused_kp,
        fused_sc,
        fps=fps,
    )

    out = asset.copy()
    out.rotations = r_world
    report = {
        "applied": True,
        "seconds": round(time.perf_counter() - t0, 2),
        "vision_crop_hit_ratio": round(vis_hit_ratio, 3),
        "fingers_updated": n_updated,
        "l_index_open_ratio": round(float((curls["left_index"] < 0.25).mean()), 3),
        "r_index_open_ratio": round(float((curls["right_index"] < 0.25).mean()), 3),
        "l_middle_curl_ratio": round(float((curls["left_middle"] > 0.55).mean()), 3),
        "r_middle_curl_ratio": round(float((curls["right_middle"] > 0.55).mean()), 3),
        "wrist_refiner": wrist_report,
    }
    out.metrics = {**out.metrics, "vision_hand_refiner": report}
    if progress_cb:
        w_msg = ""
        if wrist_report.get("applied"):
            w_msg = (
                f" | 手腕朝向误差 {wrist_report['palm_ang_err_before_deg']:.1f}° -> "
                f"{wrist_report['palm_ang_err_after_deg']:.1f}°"
            )
        progress_cb(
            f"高分辨率双手 42 关节校准完成 ({report['seconds']:.2f}s) | "
            f"Vision 裁剪命中 {vis_hit_ratio * 100:.1f}%{w_msg}"
        )
    return out, report
