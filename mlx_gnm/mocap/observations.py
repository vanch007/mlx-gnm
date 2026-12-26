"""Unified multimodal observation container & cached extractor for V2 Whole-Body Mocap.

Consolidates every per-frame observation into ONE resolution-normalized camera-space bundle:
  - Exact pinhole camera intrinsics (`width`, `height`, `focal`) + per-frame `cam_shifts (T, 3)`
    so `p_cam = p_gnm + cam_shifts[t]` projects pixel-accurately into the source video.
  - Dense 133-point Wholebody 2D keypoints (`RTMPose-Wholebody ONNX`, cached `rtmpose133.npz`).
  - High-resolution cropped Apple Vision ANE 42-point hand landmarks (`vision_hands_42.npz`)
    fused cleanly with RTMPose-133 using a cross-hand proximity guard.
  - 64-row Apple Vision ANE person segmentation silhouette spans (`vision_seg_rows.npz`)
    for automatic chest/waist/hip shape calibration & close-up torso centerline alignment.
  - Optional 3D MHR surface prior (`stage1_mhr.npz`) and future-ready `hand_3d_prior` slot
    (Route B plug-in point for GVHMR / WiLoR without changing `unified_solver.py`).
"""

from __future__ import annotations

import dataclasses
import json
import time
from pathlib import Path
from typing import Callable

import numpy as np

from mlx_gnm.mocap.correspondence import mhr_to_gnm_world
from mlx_gnm.mocap.hand_refiner import _extract_cropped_vision_hands, _fuse_hand_landmarks
from mlx_gnm.mocap.rtmpose_tracker import extract_rtmpose_wholebody_133
from mlx_gnm.mocap.torso_refiner import extract_apple_vision_torso_data


@dataclasses.dataclass
class MocapObservations:
    """Resolution-consistent multimodal observations aligned to exact pinhole camera space."""

    num_frames: int
    width: float
    height: float
    focal: float
    fps: float
    framing: str
    camera_meta: dict
    cam_shifts: np.ndarray                    # (T, 3) p_cam = p_gnm + cam_shifts[t]
    rtm_kpts: np.ndarray                      # (T, 133, 2) pixels in (width, height)
    rtm_scores: np.ndarray                    # (T, 133)
    hands_kpts: np.ndarray                    # (T, 2, 21, 2) [0=L, 1=R] pixels in (width, height)
    hands_scores: np.ndarray                  # (T, 2, 21)
    seg_rows: np.ndarray                      # (T, 64, 3) normalized [yn, x_left, x_right]
    mhr_vertices_opencv: np.ndarray | None = None
    hand_3d_prior: np.ndarray | None = None   # Future Route B slot (e.g. WiLoR)
    stats: dict = dataclasses.field(default_factory=dict)


def compute_focal_from_camera_meta(meta: dict) -> tuple[float, float, float]:
    """Extract exact `(width, height, focal_px)` matching `mannequin_mlx/camera.py`."""
    mw = float(meta.get("width", 540.0))
    mh = float(meta.get("height", 960.0))
    if "focal" in meta and float(meta["focal"]) > 10.0:
        return mw, mh, float(meta["focal"])
    fov = float(meta.get("camera_angle", 0.8219448))
    fit = str(meta.get("sensor_fit", "VERTICAL")).upper()
    ref_dim = mw if fit == "HORIZONTAL" else mh
    focal = ref_dim / max(2.0 * float(np.tan(0.5 * fov)), 1e-6)
    return mw, mh, float(focal)


def _load_or_extract_vision_seg_rows(
    video_path: Path,
    T: int,
    cache_path: Path | None,
    progress_cb: Callable[[str], None] | None = None,
) -> tuple[np.ndarray, bool]:
    """Extract or load cached `(T, 64, 3)` Apple Vision ANE person segmentation horizontal spans."""
    if cache_path is not None and cache_path.exists():
        with np.load(cache_path, allow_pickle=False) as d:
            rows = d["seg_rows"].astype(np.float32)
            if rows.shape[0] >= T:
                return rows[:T], True
            out = np.full((T, 64, 3), -1.0, dtype=np.float32)
            out[: rows.shape[0]] = rows
            return out, True

    out = np.full((T, 64, 3), -1.0, dtype=np.float32)
    if not video_path.exists():
        return out, False
    if progress_cb:
        progress_cb("Apple Vision ANE 正在提取逐帧人物精准剪影轮廓 (64 水平切片)...")
    vis_frames = extract_apple_vision_torso_data(video_path)
    if not vis_frames:
        return out, False
    n = min(T, len(vis_frames))
    for t in range(n):
        r = np.asarray(vis_frames[t].get("rows") or [], dtype=np.float32)
        if r.ndim == 2 and r.shape[0] == 64 and r.shape[1] == 3:
            out[t] = r
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache_path, seg_rows=out)
    return out, False


def _align_sequence_length(arr: np.ndarray, T: int) -> np.ndarray:
    """Trim or edge-pad an array along axis 0 to match exact frame count `T`."""
    if arr.shape[0] == T:
        return arr
    if arr.shape[0] > T:
        return arr[:T]
    pad = np.repeat(arr[-1:], T - arr.shape[0], axis=0)
    return np.concatenate([arr, pad], axis=0)


def _project_person_bboxes_from_mhr(
    mhr_vertices_opencv: np.ndarray,
    cam_shifts: np.ndarray,
    camera_meta: dict,
    *,
    pad_frac: float = 0.14,
) -> np.ndarray:
    """Project `(T, 18439, 3)` Stage 1 MHR mesh into `(T, 4)` `[x1, y1, x2, y2]` person bboxes."""
    mw, mh, focal = compute_focal_from_camera_meta(camera_meta)
    # Subsample 256 vertices for ~1 ms vectorized projection across all T frames
    sub = mhr_to_gnm_world(mhr_vertices_opencv[:, ::72, :]) + np.asarray(cam_shifts, dtype=np.float32)[:, None, :]
    z = np.maximum(-sub[:, :, 2], 0.25)
    px = focal * (sub[:, :, 0] / z) + 0.5 * mw
    py = focal * (-sub[:, :, 1] / z) + 0.5 * mh
    x1, x2 = px.min(axis=1), px.max(axis=1)
    y1, y2 = py.min(axis=1), py.max(axis=1)
    bw = np.maximum(x2 - x1, 20.0)
    bh = np.maximum(y2 - y1, 20.0)
    mx_pad = bw * pad_frac
    my_pad = bh * pad_frac
    return np.stack(
        [
            np.clip(x1 - mx_pad, 0.0, mw - 1.0),
            np.clip(y1 - my_pad, 0.0, mh - 1.0),
            np.clip(x2 + mx_pad, 0.0, mw - 1.0),
            np.clip(y2 + my_pad, 0.0, mh - 1.0),
        ],
        axis=-1,
    ).astype(np.float32)


def extract_or_load_observations(
    video_path: str | Path,
    *,
    camera_meta: dict,
    cam_shifts: np.ndarray,
    num_frames: int,
    fps: float,
    cache_dir: str | Path | None = None,
    mhr_vertices_opencv: np.ndarray | None = None,
    person_bboxes: np.ndarray | None = None,
    stage1_npz: str | Path | None = None,
    progress_cb: Callable[[str], None] | None = None,
) -> MocapObservations:
    """Gather & cache ALL 2D/silhouette/hand observations normalized to `(camera_meta.width, height)`."""
    t0 = time.perf_counter()
    vp = Path(video_path)
    cdir = Path(cache_dir) if cache_dir is not None else vp.parent
    rtm_cache = cdir / "rtmpose133.npz"
    hand_cache = cdir / "vision_hands_42.npz"
    seg_cache = cdir / "vision_seg_rows.npz"

    mw, mh, focal = compute_focal_from_camera_meta(camera_meta)
    framing = str(camera_meta.get("framing", "full")).lower()

    # Reuse Stage 1 person bboxes (directly from `track0_bboxes` or projected from MHR) to skip YOLOX!
    rtm_bboxes = person_bboxes
    if rtm_bboxes is None and stage1_npz is not None and Path(stage1_npz).exists():
        try:
            with np.load(stage1_npz, allow_pickle=False) as sd:
                if "track0_bboxes" in sd:
                    rtm_bboxes = sd["track0_bboxes"].astype(np.float32)
        except Exception:
            pass
    if rtm_bboxes is None and mhr_vertices_opencv is not None:
        rtm_bboxes = _project_person_bboxes_from_mhr(mhr_vertices_opencv, cam_shifts, camera_meta)

    # 1. RTMPose-Wholebody 133 2D keypoints (cached; YOLOX skipped when Stage 1 bboxes exist!)
    if progress_cb:
        progress_cb("观测层: 读取/提取 RTMPose-Wholebody 133 点全身关键点...")
    rtm_kpts_raw, rtm_sc_raw, rtm_stats = extract_rtmpose_wholebody_133(
        vp,
        cache_path=rtm_cache,
        person_bboxes=rtm_bboxes,
        bbox_src_size=(mw, mh),
        progress_cb=progress_cb,
    )
    rtm_w = float(max(rtm_stats.get("width", mw), 1))
    rtm_h = float(max(rtm_stats.get("height", mh), 1))

    # 2. High-res cropped Apple Vision ANE 42-pt hands (cached)
    if progress_cb:
        progress_cb("观测层: 读取/提取 Apple Vision 高分辨率裁剪 42 点手部关键点...")
    vis_pair = _extract_cropped_vision_hands(
        vp, rtm_kpts_raw, rtm_sc_raw, int(round(rtm_w)), int(round(rtm_h)), cache_path=hand_cache
    )
    vis_xy, vis_sc = vis_pair if vis_pair is not None else (None, None)

    T_src = int(rtm_kpts_raw.shape[0])
    fused_h_kp, fused_h_sc, vis_hit = _fuse_hand_landmarks(
        rtm_kpts_raw, rtm_sc_raw, vis_xy[:T_src] if vis_xy is not None else None, vis_sc[:T_src] if vis_sc is not None else None
    )

    # Rescale 2D pixel coords strictly from video native (rtm_w, rtm_h) -> pinhole (mw, mh)!
    sx = mw / rtm_w
    sy = mh / rtm_h
    rtm_kpts = rtm_kpts_raw.copy()
    rtm_kpts[..., 0] *= sx
    rtm_kpts[..., 1] *= sy
    fused_h_kp = fused_h_kp.copy()
    fused_h_kp[..., 0] *= sx
    fused_h_kp[..., 1] *= sy

    # Align exact frame count T
    T = int(num_frames)
    rtm_kpts = _align_sequence_length(rtm_kpts, T).astype(np.float32)
    rtm_scores = _align_sequence_length(rtm_sc_raw, T).astype(np.float32)
    hands_kpts = _align_sequence_length(fused_h_kp, T).astype(np.float32)
    hands_scores = _align_sequence_length(fused_h_sc, T).astype(np.float32)
    shifts = _align_sequence_length(np.asarray(cam_shifts, dtype=np.float32), T)

    # 3. Apple Vision ANE 64-row person silhouette mask (cached)
    seg_rows, seg_cached = _load_or_extract_vision_seg_rows(vp, T, seg_cache, progress_cb=progress_cb)

    stats = {
        "seconds": round(time.perf_counter() - t0, 2),
        "rtm_cached": bool(rtm_stats.get("cached", False)),
        "seg_cached": bool(seg_cached),
        "vision_hand_hit_ratio": round(float(vis_hit), 3),
        "scale_xy": [round(sx, 4), round(sy, 4)],
        "focal_px": round(focal, 2),
    }
    return MocapObservations(
        num_frames=T,
        width=mw,
        height=mh,
        focal=focal,
        fps=float(fps),
        framing=framing,
        camera_meta=dict(camera_meta),
        cam_shifts=shifts,
        rtm_kpts=rtm_kpts,
        rtm_scores=rtm_scores,
        hands_kpts=hands_kpts,
        hands_scores=hands_scores,
        seg_rows=seg_rows,
        mhr_vertices_opencv=mhr_vertices_opencv,
        stats=stats,
    )


def load_stage1_mhr_bundle(stage1_npz: str | Path) -> tuple[np.ndarray, np.ndarray, dict]:
    """Load `(mhr_vertices_opencv, cam_shifts, camera_meta)` cleanly from `stage1_mhr.npz`.

    Supports both legacy (`track0_vertices` + `blender_mean`) and V2 (`cam_t` + `focal`) archives!
    """
    with np.load(stage1_npz, allow_pickle=False) as sd:
        mhr_v = sd["track0_vertices"].astype(np.float32)
        cam_meta = json.loads(str(sd["camera_meta_json"].item()))
        if "cam_shifts" in sd:
            cam_shifts = sd["cam_shifts"].astype(np.float32)
        elif "cam_t" in sd:
            ct = sd["cam_t"].astype(np.float32)
            cam_shifts = np.stack([ct[:, 0], -ct[:, 1], -ct[:, 2]], axis=-1).astype(np.float32)
        else:
            bmean = sd["blender_mean"].astype(np.float32)
            mhr_world_mean = mhr_to_gnm_world(mhr_v).mean(axis=1)
            cam_shifts = (bmean - mhr_world_mean).astype(np.float32)
    return mhr_v, cam_shifts, cam_meta
