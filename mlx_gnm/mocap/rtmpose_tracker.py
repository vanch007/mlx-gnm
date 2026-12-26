"""Dense 133-keypoint Wholebody 2D pose tracker via `rtmlib` (RTMPose-Wholebody ONNX).

Replaces brittle 12-keypoint Apple Vision pose with full COCO-WholeBody 133 keypoints:
  - Body: 17 (`0..16`: nose, eyes, ears, L/R sh, L/R elb, L/R wri, L/R hip, L/R knee, L/R ankle)
  - Feet: 6 (`17..22`: L/R big toe, small toe, heel)
  - Face: 68 (`23..90`)
  - Hands: 42 (`91..111` left hand, `112..132` right hand)

Runs completely PyTorch-free via `onnxruntime` (CoreML / CPU) and caches per-project
`rtmpose133.npz` so iterative fitting is instant.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
import onnxruntime as ort
from rtmlib import Wholebody

# COCO-WholeBody 133 indices
IDX_NOSE = 0
IDX_L_SH, IDX_R_SH = 5, 6
IDX_L_ELB, IDX_R_ELB = 7, 8
IDX_L_WRI, IDX_R_WRI = 9, 10
IDX_L_HIP, IDX_R_HIP = 11, 12
IDX_L_KNEE, IDX_R_KNEE = 13, 14
IDX_L_ANK, IDX_R_ANK = 15, 16


def _select_primary_person(
    kpts: np.ndarray,
    scores: np.ndarray,
    prev_center: np.ndarray | None,
    width: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Select the single primary dancer/fighter closest to previous torso center."""
    if len(kpts) == 1:
        idx = 0
    else:
        best_i = 0
        best_score = -1e9
        for i in range(len(kpts)):
            kp = kpts[i]
            sc = scores[i]
            # Prefer larger confident body + continuity with previous frame center
            vis = sc[:17] > 0.25
            if int(vis.sum()) < 3:
                continue
            pts = kp[:17][vis]
            spread = float(np.ptp(pts[:, 0]) + np.ptp(pts[:, 1]))
            cx = float(pts[:, 0].mean())
            dist_pen = 0.0 if prev_center is None else abs(cx - float(prev_center[0])) / max(width, 1) * 400.0
            total = spread + 150.0 * float(sc[:17].mean()) - dist_pen
            if total > best_score:
                best_score = total
                best_i = i
        idx = best_i
    kp_sel = kpts[idx].astype(np.float32)
    sc_sel = scores[idx].astype(np.float32)
    vis = sc_sel[:17] > 0.2
    center = kp_sel[:17][vis].mean(axis=0) if vis.any() else (
        prev_center if prev_center is not None else np.array([width * 0.5, 0.0], dtype=np.float32)
    )
    return kp_sel, sc_sel, center


def extract_rtmpose_wholebody_133(
    video_path: str | Path,
    *,
    mode: str = "balanced",
    cache_path: str | Path | None = None,
    person_bboxes: np.ndarray | None = None,
    bbox_src_size: tuple[float, float] | None = None,
    progress_cb: Callable[[str], None] | None = None,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Extract `(T, 133, 2)` pixel keypoints & `(T, 133)` confidence scores from `video_path`.

    When `person_bboxes` `(T, 4)` `[x1, y1, x2, y2]` from Stage 1 is provided, invokes
    `wb.pose_model(bgr, bboxes=[bbox])` directly — skipping per-frame YOLOX detection (2–3x faster!)
    and locking strictly onto the exact primary dancer tracked in Stage 1.
    """
    vp = Path(video_path)
    if cache_path is not None and Path(cache_path).exists():
        with np.load(cache_path, allow_pickle=False) as d:
            kpts = d["keypoints"].astype(np.float32)
            scores = d["scores"].astype(np.float32)
            return kpts, scores, {
                "cached": True,
                "num_frames": int(kpts.shape[0]),
                "width": int(d["width"]),
                "height": int(d["height"]),
            }

    t0 = time.perf_counter()
    providers = ort.get_available_providers()
    # CPUExecutionProvider on M3 Max is consistently fast & avoids CoreML dynamic-shape stalls on RTMPose
    device = "cpu"
    backend = "onnxruntime"
    wb = Wholebody(
        to_openpose=False,
        mode=mode,
        backend=backend,
        device=device,
    )

    cap = cv2.VideoCapture(str(vp))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {vp}")
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    n_est = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    # Prepare optional Stage-1 person bboxes rescaled to native video (width, height) to skip YOLOX!
    use_boxes: np.ndarray | None = None
    if person_bboxes is not None and len(person_bboxes) > 0:
        b_arr = np.asarray(person_bboxes, dtype=np.float32).reshape(-1, 4).copy()
        if bbox_src_size is not None and bbox_src_size[0] > 1.0 and bbox_src_size[1] > 1.0 and width > 0 and height > 0:
            sx_b = float(width) / float(bbox_src_size[0])
            sy_b = float(height) / float(bbox_src_size[1])
            b_arr[:, [0, 2]] *= sx_b
            b_arr[:, [1, 3]] *= sy_b
        b_arr[:, [0, 2]] = np.clip(b_arr[:, [0, 2]], 0.0, float(max(width - 1, 1)))
        b_arr[:, [1, 3]] = np.clip(b_arr[:, [1, 3]], 0.0, float(max(height - 1, 1)))
        use_boxes = b_arr

    kpts_all: list[np.ndarray] = []
    scores_all: list[np.ndarray] = []
    prev_c: np.ndarray | None = None
    yolox_skipped = 0
    f_idx = 0
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        kpts = scores = None
        if use_boxes is not None and hasattr(wb, "pose_model"):
            bi = min(f_idx, len(use_boxes) - 1)
            bx = use_boxes[bi]
            if (bx[2] - bx[0]) >= 24.0 and (bx[3] - bx[1]) >= 24.0:
                kpts, scores = wb.pose_model(bgr, bboxes=[bx.tolist()])
                yolox_skipped += 1
        if kpts is None:
            kpts, scores = wb(bgr)
        if kpts is None or len(kpts) == 0:
            kp_sel = np.zeros((133, 2), dtype=np.float32)
            sc_sel = np.zeros((133,), dtype=np.float32)
        else:
            kp_sel, sc_sel, prev_c = _select_primary_person(kpts, scores, prev_c, width)
        kpts_all.append(kp_sel)
        scores_all.append(sc_sel)
        f_idx += 1
        if progress_cb and (f_idx == 1 or f_idx % 60 == 0 or f_idx == n_est):
            tag = " [免YOLOX]" if yolox_skipped > 0 else ""
            progress_cb(f"RTMPose-133{tag} 推理 {f_idx}/{n_est} 帧 ({f_idx / max(time.perf_counter() - t0, 1e-3):.1f} fps)")
    cap.release()

    k_arr = np.stack(kpts_all, axis=0).astype(np.float32)
    s_arr = np.stack(scores_all, axis=0).astype(np.float32)
    elapsed = time.perf_counter() - t0

    if cache_path is not None:
        cp = Path(cache_path)
        cp.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cp, keypoints=k_arr, scores=s_arr, width=np.int32(width), height=np.int32(height))

    stats = {
        "cached": False,
        "mode": mode,
        "ort_providers": providers,
        "yolox_skipped_frames": int(yolox_skipped),
        "num_frames": int(k_arr.shape[0]),
        "width": width,
        "height": height,
        "seconds": round(elapsed, 2),
        "fps": round(k_arr.shape[0] / max(elapsed, 1e-3), 1),
    }
    return k_arr, s_arr, stats


def rtmpose133_to_pose_frames(
    kpts: np.ndarray,
    scores: np.ndarray,
    width: int,
    height: int,
) -> list[dict]:
    """Convert `(T, 133, 2)` pixel keypoints & `(T, 133)` scores into normalized pose frame dicts."""
    w = float(max(width, 1))
    h = float(max(height, 1))
    T = int(kpts.shape[0])
    frames: list[dict] = []
    mapping = (
        ("l_sh", IDX_L_SH),
        ("r_sh", IDX_R_SH),
        ("l_elb", IDX_L_ELB),
        ("r_elb", IDX_R_ELB),
        ("l_wri", IDX_L_WRI),
        ("r_wri", IDX_R_WRI),
        ("l_hip", IDX_L_HIP),
        ("r_hip", IDX_R_HIP),
        ("l_knee", IDX_L_KNEE),
        ("r_knee", IDX_R_KNEE),
    )
    for t in range(T):
        kp = kpts[t]
        sc = scores[t]
        p: dict[str, list[float]] = {}
        for name, idx in mapping:
            if float(sc[idx]) > 0.05:
                p[name] = [float(kp[idx, 0] / w), float(kp[idx, 1] / h), float(sc[idx])]
        if "l_sh" in p and "r_sh" in p:
            p["neck"] = [
                0.5 * (p["l_sh"][0] + p["r_sh"][0]),
                0.5 * (p["l_sh"][1] + p["r_sh"][1]),
                min(p["l_sh"][2], p["r_sh"][2]),
            ]
        if "l_hip" in p and "r_hip" in p:
            p["root"] = [
                0.5 * (p["l_hip"][0] + p["r_hip"][0]),
                0.5 * (p["l_hip"][1] + p["r_hip"][1]),
                min(p["l_hip"][2], p["r_hip"][2]),
            ]
        frames.append({"f": t, "pose": p, "rows": []})
    return frames


def load_or_extract_rtmpose_frames(
    video_path: str | Path,
    *,
    cache_path: str | Path | None = None,
    mode: str = "balanced",
    progress_cb: Callable[[str], None] | None = None,
) -> list[dict] | None:
    """Return normalized pose dicts from cached `rtmpose133.npz` (instant) or run RTMPose-133."""
    vp = Path(video_path)
    if cache_path is None:
        cand = vp.with_name("rtmpose133.npz")
        if cand.exists():
            cache_path = cand
    if cache_path is None and not vp.exists():
        return None
    try:
        kpts, scores, stats = extract_rtmpose_wholebody_133(
            vp, mode=mode, cache_path=cache_path, progress_cb=progress_cb
        )
        return rtmpose133_to_pose_frames(kpts, scores, stats["width"], stats["height"])
    except Exception:
        return None
