#!/usr/bin/env python3
"""Pure-MLX Elon Musk GNM v4 video demo renderer.

Runs 100% inside `.venv-mlx` with ZERO jax / tensorflow / litert / torch / mitsuba imports:
  - Face ROI tracking from initial center box -> GLR 729 landmarks bounding box EMA
  - GLR vit_large (729 dense 2D landmarks)
  - GMR vit_large (initial 3D pose/expression/identity)
  - GNMShapeMLX (forward parametric head model)
  - Warm-started MLXFitter (frame 0: 400 steps; frames 1+: warm-started 50 steps)
  - OpenXRMapperMLX (68 blendshapes)
  - Dark-Studio 3-panel H.264 MP4 renderer + live HUD + original audio muxing via ffmpeg
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import cv2
import mlx.core as mx
import numpy as np

from mlx_gnm.fitter.losses import build_face_loss, project_pinhole
from mlx_gnm.fitter.mlx_fitter import MLXFitter, StageConfig, warmup_cosine_schedule
from mlx_gnm.models.glr_mlx import GLRMLX, compute_roi_from_box
from mlx_gnm.models.gmr_mlx import GMRMLX
from mlx_gnm.models.openxr_mlx import OpenXRMapperMLX
from mlx_gnm.pipeline import _crop_intrinsics, _default_pinhole_intrinsics, _load_landmark_indices
from mlx_gnm.shape.gnm_mlx import GNMShapeMLX

# Dark-Studio palette (BGR for OpenCV)
BG_COLOR = (22, 17, 13)          # #0D1116 deep charcoal
PANEL_HEADER_BG = (31, 24, 18)   # #12181F
ACCENT_CYAN = (235, 200, 70)     # #46C8EB
ACCENT_GREEN = (145, 235, 95)    # #5FEB91
ACCENT_AMBER = (80, 195, 250)    # #FAC350
TEXT_PRIMARY = (242, 240, 236)
TEXT_MUTED = (165, 158, 148)
BORDER_COLOR = (55, 46, 38)


def _box_from_landmarks(
    landmarks_2d: np.ndarray,
    img_w: int,
    img_h: int,
    pad: float = 1.25,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute square-ish face ROI box from 729 2D landmarks."""
    valid = np.isfinite(landmarks_2d).all(axis=1)
    pts = landmarks_2d[valid]
    if len(pts) < 10:
        return (
            np.array([img_w * 0.5, img_h * 0.45], dtype=np.float32),
            np.array([img_w * 0.65, img_h * 0.65], dtype=np.float32),
        )
    # Use tight percentile bounds to resist outlier boundary landmarks
    xmin, ymin = np.percentile(pts, 1.5, axis=0)
    xmax, ymax = np.percentile(pts, 98.5, axis=0)
    cx = float(0.5 * (xmin + xmax))
    cy = float(0.5 * (ymin + ymax))
    bw = float(max(xmax - xmin, 32.0) * pad)
    bh = float(max(ymax - ymin, 32.0) * pad)
    side = max(bw, bh)
    side = min(side, float(max(img_w, img_h)) * 1.15)
    cx = float(np.clip(cx, side * 0.15, img_w - side * 0.15))
    cy = float(np.clip(cy, side * 0.15, img_h - side * 0.15))
    return (
        np.array([cx, cy], dtype=np.float32),
        np.array([side, side], dtype=np.float32),
    )


def _draw_corner_box(
    img: np.ndarray,
    center: np.ndarray,
    size: np.ndarray,
    color: tuple[int, int, int] = ACCENT_CYAN,
    thickness: int = 2,
) -> None:
    cx, cy = float(center[0]), float(center[1])
    hw, hh = float(size[0]) * 0.5, float(size[1]) * 0.5
    x0, y0 = int(round(cx - hw)), int(round(cy - hh))
    x1, y1 = int(round(cx + hw)), int(round(cy + hh))
    h, w = img.shape[:2]
    x0, y0 = max(2, x0), max(2, y0)
    x1, y1 = min(w - 3, x1), min(h - 3, y1)
    arm = max(12, int(min(x1 - x0, y1 - y0) * 0.10))
    for p1, p2 in (
        ((x0, y0), (x0 + arm, y0)),
        ((x0, y0), (x0, y0 + arm)),
        ((x1, y0), (x1 - arm, y0)),
        ((x1, y0), (x1, y0 + arm)),
        ((x0, y1), (x0 + arm, y1)),
        ((x0, y1), (x0, y1 - arm)),
        ((x1, y1), (x1 - arm, y1)),
        ((x1, y1), (x1, y1 - arm)),
    ):
        cv2.line(img, p1, p2, color, thickness, cv2.LINE_AA)


def _render_mesh_overlay(
    panel_bgr: np.ndarray,
    vertices: np.ndarray,
    triangles: np.ndarray,
    k_full: np.ndarray,
    alpha: float = 0.74,
    wireframe_alpha: float = 0.16,
) -> np.ndarray:
    """Painter-sorted shaded 3D mesh with subtle wireframe overlay (pure OpenCV/NumPy)."""
    h, w = panel_bgr.shape[:2]
    fx, fy, cx, cy = float(k_full[0, 0]), float(k_full[1, 1]), float(k_full[0, 2]), float(k_full[1, 2])

    z = np.maximum(vertices[:, 2], 1e-4)
    u = vertices[:, 0] / z * fx + cx
    vv = vertices[:, 1] / z * fy + cy
    pts_2d = np.stack([u, vv], axis=-1)

    v0 = vertices[triangles[:, 0]]
    v1 = vertices[triangles[:, 1]]
    v2 = vertices[triangles[:, 2]]
    normals = np.cross(v1 - v0, v2 - v0)
    n_norm = np.maximum(np.linalg.norm(normals, axis=-1, keepdims=True), 1e-8)
    normals = normals / n_norm

    # Two-point studio lighting (key + subtle cool rim)
    key = np.array([0.28, -0.32, -0.90], dtype=np.float32)
    key /= np.linalg.norm(key)
    rim = np.array([-0.55, -0.15, -0.82], dtype=np.float32)
    rim /= np.linalg.norm(rim)

    # Backface cull via 2D signed area (keeps front-facing tris; fast!)
    p0 = pts_2d[triangles[:, 0]]
    p1 = pts_2d[triangles[:, 1]]
    p2 = pts_2d[triangles[:, 2]]
    area2 = (p1[:, 0] - p0[:, 0]) * (p2[:, 1] - p0[:, 1]) - (p2[:, 0] - p0[:, 0]) * (p1[:, 1] - p0[:, 1])

    # Determine dominant orientation once so culling works regardless of winding sign
    front_mask = (area2 < 0) if np.sum(area2 < 0) > np.sum(area2 > 0) else (area2 > 0)
    in_bounds = ~(
        (np.maximum(np.maximum(p0[:, 0], p1[:, 0]), p2[:, 0]) < 0)
        | (np.minimum(np.minimum(p0[:, 0], p1[:, 0]), p2[:, 0]) >= w)
        | (np.maximum(np.maximum(p0[:, 1], p1[:, 1]), p2[:, 1]) < 0)
        | (np.minimum(np.minimum(p0[:, 1], p1[:, 1]), p2[:, 1]) >= h)
    )
    keep_idx = np.nonzero(front_mask & in_bounds)[0]

    tri_z = (v0[keep_idx, 2] + v1[keep_idx, 2] + v2[keep_idx, 2]) * (1.0 / 3.0)
    order = keep_idx[np.argsort(-tri_z)]

    ndotl_key = np.clip(np.abs(np.sum(normals * key[None, :], axis=-1)), 0.0, 1.0)
    ndotl_rim = np.clip(np.abs(np.sum(normals * rim[None, :], axis=-1)), 0.0, 1.0)
    pts_i = np.round(pts_2d).astype(np.int32)

    overlay = np.zeros_like(panel_bgr)
    mask = np.zeros((h, w), dtype=np.uint8)
    for idx in order:
        t_pts = pts_i[triangles[idx]]
        k_val = float(ndotl_key[idx])
        r_val = float(ndotl_rim[idx])
        shade = min(1.0, 0.22 + 0.68 * k_val + 0.14 * r_val)
        # Warm studio clay / pearl tint (BGR)
        b = int(min(255, 198 * shade + 18 * r_val))
        g = int(min(255, 190 * shade + 10 * r_val))
        r = int(min(255, 178 * shade))
        cv2.fillConvexPoly(overlay, t_pts, (b, g, r))
        cv2.fillConvexPoly(mask, t_pts, 255)

    # Subtle wireframe contour on every 4th front-facing triangle for geometric polish
    if wireframe_alpha > 0:
        wire = overlay.copy()
        for idx in order[::4]:
            t_pts = pts_i[triangles[idx]]
            cv2.polylines(wire, [t_pts], True, (225, 210, 175), 1, cv2.LINE_AA)
        cv2.addWeighted(wire, wireframe_alpha, overlay, 1.0 - wireframe_alpha, 0, overlay)

    m = (mask > 0)[..., None].astype(np.float32)
    out = panel_bgr.astype(np.float32) * (1.0 - m * alpha) + overlay.astype(np.float32) * (m * alpha)
    return np.clip(out, 0, 255).astype(np.uint8)


def _compose_studio_frame(
    frame_bgr: np.ndarray,
    landmarks_2d: np.ndarray,
    box_center: np.ndarray,
    box_size: np.ndarray,
    vertices: np.ndarray,
    triangles: np.ndarray,
    k_full: np.ndarray,
    openxr_bs: np.ndarray,
    openxr_names: tuple[str, ...],
    *,
    frame_idx: int,
    total_frames: int,
    rmse_px: float,
    frame_ms: float,
    peak_mb: float,
    glr_preset: str,
) -> np.ndarray:
    """Compose Dark-Studio 3-panel canvas with top HUD & bottom OpenXR blendshape bars."""
    h, w = frame_bgr.shape[:2]
    gap = 8
    top_h = 56
    label_h = 28
    bot_h = 104

    canvas_w = w * 3 + gap * 4
    canvas_h = top_h + label_h + h + bot_h + gap * 2
    canvas = np.full((canvas_h, canvas_w, 3), BG_COLOR, dtype=np.uint8)

    # Top HUD bar
    cv2.rectangle(canvas, (0, 0), (canvas_w, top_h), PANEL_HEADER_BG, -1)
    cv2.rectangle(canvas, (0, top_h - 2), (canvas_w, top_h), ACCENT_CYAN, -1)

    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(
        canvas,
        f"GNM v4  |  M3 Max Pure MLX  (GLR {glr_preset} + GMR vit_large + Warm-Start Fitter)",
        (18, 35),
        font,
        0.64,
        TEXT_PRIMARY,
        1,
        cv2.LINE_AA,
    )
    fps = 1000.0 / max(frame_ms, 1e-3)
    hud_right = (
        f"FRAME {frame_idx + 1:03d}/{total_frames:03d}   |   "
        f"RMSE {rmse_px:.2f}px   |   "
        f"{frame_ms:.0f} ms ({fps:.2f} FPS)   |   "
        f"PEAK {peak_mb / 1024.0:.2f} GB"
    )
    tw, _ = cv2.getTextSize(hud_right, font, 0.50, 1)[0]
    cv2.putText(canvas, hud_right, (canvas_w - tw - 18, 34), font, 0.50, ACCENT_GREEN, 1, cv2.LINE_AA)

    # Panel 1: Input + tracked ROI corner brackets
    p_input = frame_bgr.copy()
    _draw_corner_box(p_input, box_center, box_size, color=ACCENT_CYAN, thickness=2)

    # Panel 2: GLR 729 Dense Landmarks
    p_lm = frame_bgr.copy()
    for x, y in landmarks_2d:
        ix, iy = int(round(float(x))), int(round(float(y)))
        if 0 <= ix < w and 0 <= iy < h:
            cv2.circle(p_lm, (ix, iy), 1, ACCENT_GREEN, -1, lineType=cv2.LINE_AA)

    # Panel 3: Shaded + subtle wireframe 3D GNM head mesh overlay
    p_mesh = _render_mesh_overlay(frame_bgr, vertices, triangles, k_full, alpha=0.74, wireframe_alpha=0.14)

    panel_titles = (
        ("INPUT + TRACKED FACE ROI", ACCENT_CYAN),
        ("GLR 729 DENSE LANDMARKS", ACCENT_GREEN),
        (f"GNM 3D MESH OVERLAY (RMSE {rmse_px:.2f}px)", ACCENT_AMBER),
    )
    y_label = top_h + gap
    y_img = y_label + label_h
    for i, (panel, (title, accent)) in enumerate(zip((p_input, p_lm, p_mesh), panel_titles)):
        x0 = gap + i * (w + gap)
        cv2.rectangle(canvas, (x0, y_label), (x0 + w, y_img), PANEL_HEADER_BG, -1)
        cv2.rectangle(canvas, (x0, y_label), (x0 + 4, y_img), accent, -1)
        cv2.putText(canvas, title, (x0 + 12, y_label + 19), font, 0.46, TEXT_PRIMARY, 1, cv2.LINE_AA)
        canvas[y_img : y_img + h, x0 : x0 + w] = panel
        cv2.rectangle(canvas, (x0, y_label), (x0 + w - 1, y_img + h - 1), BORDER_COLOR, 1)

    # Bottom bar: Top 6 OpenXR Blendshapes (2 rows x 3 cols)
    y_bot = y_img + h + gap
    cv2.rectangle(canvas, (gap, y_bot), (canvas_w - gap, canvas_h - gap), PANEL_HEADER_BG, -1)
    cv2.rectangle(canvas, (gap, y_bot), (canvas_w - gap, canvas_h - gap), BORDER_COLOR, 1)
    cv2.putText(
        canvas,
        "OPENXR 68 BLENDSHAPES (TOP ACTIVE)",
        (gap + 14, y_bot + 21),
        font,
        0.44,
        TEXT_MUTED,
        1,
        cv2.LINE_AA,
    )

    if len(openxr_bs) > 0:
        bs_vals = np.clip(openxr_bs, 0.0, 1.0)
        names = openxr_names if len(openxr_names) == len(bs_vals) else tuple(f"BS_{i}" for i in range(len(bs_vals)))
        top_idx = np.argsort(-bs_vals)[:6]
        col_w = (canvas_w - gap * 4) // 3
        for rank, idx in enumerate(top_idx):
            col = rank % 3
            row = rank // 3
            bx = gap + 14 + col * col_w
            by = y_bot + 42 + row * 28
            bar_w = col_w - 230
            bar_x = bx + 188
            val = float(bs_vals[idx])
            label = names[idx][:22]
            cv2.putText(canvas, label, (bx, by + 6), font, 0.42, TEXT_PRIMARY, 1, cv2.LINE_AA)
            cv2.rectangle(canvas, (bar_x, by - 6), (bar_x + bar_w, by + 7), (40, 34, 28), -1)
            fill_w = max(2, int(round(bar_w * val))) if val > 0.01 else 0
            if fill_w > 0:
                cv2.rectangle(canvas, (bar_x, by - 6), (bar_x + fill_w, by + 7), ACCENT_CYAN, -1)
            cv2.putText(canvas, f"{val:.2f}", (bar_x + bar_w + 8, by + 6), font, 0.40, TEXT_MUTED, 1, cv2.LINE_AA)

    return canvas


def main() -> int:
    repo_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Run pure-MLX GNM v4 video demo.")
    parser.add_argument("--input", type=Path, default=repo_root / "benchmarks" / "musk_input.mp4")
    parser.add_argument("--output", type=Path, default=repo_root / "benchmarks" / "musk_mlx_gnm_demo.mp4")
    parser.add_argument("--stats", type=Path, default=repo_root / "benchmarks" / "musk_demo_stats.json")
    parser.add_argument("--glr-preset", default="vit_large", choices=["vit_large", "edge_xxs"])
    parser.add_argument("--init-steps", type=int, default=400)
    parser.add_argument("--track-steps", type=int, default=50)
    parser.add_argument("--max-frames", type=int, default=0, help="0 = process all frames")
    parser.add_argument("--save-checks", action="store_true", default=True)
    args = parser.parse_args()

    root_dir = repo_root
    artifacts_dir = root_dir / "artifacts"
    glr_dir = artifacts_dir / f"glr_{args.glr_preset}"
    gmr_dir = artifacts_dir / "gmr_vit_large"
    openxr_dir = artifacts_dir / "openxr_expression_mapper"
    shape_npz = Path.home() / ".cache" / "gnm" / "models" / "v4_0" / "gnm_head.npz"

    cap = cv2.VideoCapture(str(args.input))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open input video: {args.input}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_available = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    total_frames = min(total_available, args.max_frames) if args.max_frames > 0 else total_available
    print(f"[video-demo] Input: {args.input} ({w}x{h}, {fps:.2f} fps, {total_frames}/{total_available} frames)")

    # Load pure-MLX models
    t_load = time.perf_counter()
    glr = GLRMLX.from_path(glr_dir, accelerator="gpu")
    gmr = GMRMLX.from_path(gmr_dir, accelerator="gpu")
    openxr = OpenXRMapperMLX.from_path(openxr_dir, accelerator="gpu")
    shape = GNMShapeMLX.from_npz(shape_npz)
    lm_idx_np = _load_landmark_indices(glr_dir)
    lm_idx = mx.array(lm_idx_np, dtype=mx.int32)
    losses = build_face_loss(shape_npz, include_anatomical_terms=True)
    triangles = np.asarray(np.load(shape_npz, allow_pickle=False)["triangles"], dtype=np.int32)
    print(f"[video-demo] Loaded pure-MLX models in {(time.perf_counter() - t_load):.2f}s")

    # Reusable compiled fitters
    init_fitter = MLXFitter(
        forward_fn=shape,
        landmark_indices=lm_idx,
        losses=losses,
        stages=(
            StageConfig(
                name="full_init",
                num_steps=args.init_steps,
                learning_rate=warmup_cosine_schedule(args.init_steps),
                b1=0.95,
                b2=0.99,
            ),
        ),
        compile_step=True,
    )
    track_fitter = MLXFitter(
        forward_fn=shape,
        landmark_indices=lm_idx,
        losses=losses,
        stages=(
            StageConfig(
                name="warm_track",
                num_steps=args.track_steps,
                learning_rate=warmup_cosine_schedule(
                    args.track_steps,
                    init_value=2e-3,
                    peak_value=1.2e-2,
                    end_value=5e-4,
                    warmup_fraction=0.08,
                ),
                b1=0.95,
                b2=0.99,
            ),
        ),
        compile_step=True,
    )
    recover_fitter = MLXFitter(
        forward_fn=shape,
        landmark_indices=lm_idx,
        losses=losses,
        stages=(
            StageConfig(
                name="recover_fit",
                num_steps=160,
                learning_rate=warmup_cosine_schedule(160),
                b1=0.95,
                b2=0.99,
            ),
        ),
        compile_step=True,
    )

    k_full = _default_pinhole_intrinsics(w, h)
    fl = mx.array([float(k_full[0, 0]), float(k_full[1, 1])], dtype=mx.float32)
    pp = mx.array([float(k_full[0, 2]), float(k_full[1, 2])], dtype=mx.float32)
    lm_w = mx.ones((len(lm_idx_np),), dtype=mx.float32)

    # Check if input has audio stream
    probe = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "a:0",
            "-show_entries",
            "stream=codec_name",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(args.input),
        ],
        capture_output=True,
        text=True,
    )
    has_audio = bool(probe.stdout.strip())

    # Prepare raw frames temp MP4 (then mux audio + faststart)
    tmp_video = args.output.with_name(f"_{args.output.stem}_raw.mp4")
    writer: cv2.VideoWriter | None = None
    out_w = out_h = 0

    mx.reset_peak_memory()
    stage_ms: dict[str, list[float]] = {
        "glr_ms": [],
        "gmr_ms": [],
        "fitter_ms": [],
        "openxr_ms": [],
        "render_ms": [],
        "total_frame_ms": [],
    }
    rmses: list[float] = []

    box_center = np.array([w * 0.48, h * 0.46], dtype=np.float32)
    box_size = np.array([w * 0.72, h * 0.72], dtype=np.float32)
    prev_id: mx.array | None = None
    prev_exp: mx.array | None = None
    prev_rot: mx.array | None = None
    prev_tr: mx.array | None = None
    prev_bs: np.ndarray | None = None
    prev_lm: np.ndarray | None = None
    check_indices = {0, total_frames // 2, total_frames - 1}

    t_wall_start = time.perf_counter()
    processed = 0
    try:
        while processed < total_frames:
            ok, frame_bgr = cap.read()
            if not ok:
                break
            t_f0 = time.perf_counter()
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

            # Frame 0: two-pass tight ROI lock from initial coarse box
            if processed == 0:
                lm_coarse, _ = glr.predict_from_box(frame_rgb, box_center, box_size)
                box_center, box_size = _box_from_landmarks(lm_coarse[0], w, h, pad=1.22)

            # 1. GLR 729 landmarks
            t0 = time.perf_counter()
            lm_coords, _lm_sigmas = glr.predict_from_box(frame_rgb, box_center, box_size)
            glr_ms = (time.perf_counter() - t0) * 1000.0
            cur_lm = lm_coords[0]
            if prev_lm is not None:
                lm_smooth = 0.72 * cur_lm + 0.28 * prev_lm
            else:
                lm_smooth = cur_lm
            prev_lm = lm_smooth.copy()

            # 2. GMR vit_large
            t0 = time.perf_counter()
            gmr_tl, gmr_sz = compute_roi_from_box(
                box_center, box_size, roi_size=gmr.roi_size, expansion_factor=gmr.expansion_factor
            )
            k_crop = _crop_intrinsics(k_full, gmr_tl, gmr_sz, gmr.roi_size)
            gmr_out = gmr.predict_from_box(frame_rgb, box_center, box_size, camera_to_image_crop=k_crop)
            gmr_ms = (time.perf_counter() - t0) * 1000.0

            # 3. Warm-started MLXFitter + GNMShapeMLX
            target_2d = mx.array(lm_smooth, dtype=mx.float32)
            t0 = time.perf_counter()
            if processed == 0 or prev_id is None:
                fit_res = init_fitter.fit(
                    identity=mx.array(gmr_out["identity"][0]),
                    expression=mx.array(gmr_out["expression"][0]),
                    rotations=mx.array(gmr_out["rotations"][0]),
                    translation=mx.array(gmr_out["translation"][0]),
                    target_landmarks_2d=target_2d,
                    focal_length=fl,
                    principal_point=pp,
                    landmark_weights=lm_w,
                )
            else:
                fit_res = track_fitter.fit(
                    identity=prev_id,
                    expression=prev_exp,
                    rotations=prev_rot,
                    translation=prev_tr,
                    target_landmarks_2d=target_2d,
                    focal_length=fl,
                    principal_point=pp,
                    landmark_weights=lm_w,
                )

            verts_mx = shape(fit_res.identity, fit_res.expression, fit_res.rotations, fit_res.translation)
            proj_2d = project_pinhole(mx.take(verts_mx, lm_idx, axis=0), fl, pp)
            mx.eval(verts_mx, proj_2d)
            rmse_px = float(np.sqrt(np.mean(np.sum((np.asarray(proj_2d) - lm_smooth) ** 2, axis=-1))))

            # Auto-recovery if tracking drifts badly
            if processed > 0 and rmse_px > 6.5:
                fit_res = recover_fitter.fit(
                    identity=mx.array(gmr_out["identity"][0]),
                    expression=mx.array(gmr_out["expression"][0]),
                    rotations=mx.array(gmr_out["rotations"][0]),
                    translation=mx.array(gmr_out["translation"][0]),
                    target_landmarks_2d=target_2d,
                    focal_length=fl,
                    principal_point=pp,
                    landmark_weights=lm_w,
                )
                verts_mx = shape(fit_res.identity, fit_res.expression, fit_res.rotations, fit_res.translation)
                proj_2d = project_pinhole(mx.take(verts_mx, lm_idx, axis=0), fl, pp)
                mx.eval(verts_mx, proj_2d)
                rmse_px = float(np.sqrt(np.mean(np.sum((np.asarray(proj_2d) - lm_smooth) ** 2, axis=-1))))

            fitter_ms = (time.perf_counter() - t0) * 1000.0

            # Light temporal smoothing on params for buttery video stability
            if prev_id is None:
                prev_id = fit_res.identity
                prev_exp = fit_res.expression
                prev_rot = fit_res.rotations
                prev_tr = fit_res.translation
            else:
                # Keep face identity rock-solid across frames
                prev_id = 0.90 * prev_id + 0.10 * fit_res.identity
                prev_exp = 0.25 * prev_exp + 0.75 * fit_res.expression
                prev_rot = 0.25 * prev_rot + 0.75 * fit_res.rotations
                prev_tr = 0.25 * prev_tr + 0.75 * fit_res.translation

            f_verts = np.asarray(verts_mx, dtype=np.float32)
            f_exp = np.asarray(prev_exp, dtype=np.float32)

            # 4. OpenXR 68 blendshapes
            t0 = time.perf_counter()
            raw_bs = openxr.pca_to_openxr(f_exp)
            openxr_ms = (time.perf_counter() - t0) * 1000.0
            if prev_bs is None:
                bs_smooth = raw_bs.copy()
            else:
                bs_smooth = 0.35 * prev_bs + 0.65 * raw_bs
            prev_bs = bs_smooth.copy()

            # Smoothly track ROI box from current landmarks for next frame
            next_c, next_s = _box_from_landmarks(lm_smooth, w, h, pad=1.22)
            box_center = 0.65 * box_center + 0.35 * next_c
            box_size = 0.65 * box_size + 0.35 * next_s

            peak_mb = mx.get_peak_memory() / (1024.0 * 1024.0)

            # 5. Render Dark-Studio 3-panel frame
            t0 = time.perf_counter()
            est_frame_ms = glr_ms + gmr_ms + fitter_ms + openxr_ms
            canvas = _compose_studio_frame(
                frame_bgr,
                lm_smooth,
                box_center,
                box_size,
                f_verts,
                triangles,
                k_full,
                bs_smooth,
                openxr.output_expression_names or (),
                frame_idx=processed,
                total_frames=total_frames,
                rmse_px=rmse_px,
                frame_ms=est_frame_ms,
                peak_mb=peak_mb,
                glr_preset=args.glr_preset,
            )
            render_ms = (time.perf_counter() - t0) * 1000.0
            total_frame_ms = (time.perf_counter() - t_f0) * 1000.0

            if writer is None:
                out_h, out_w = canvas.shape[:2]
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                writer = cv2.VideoWriter(str(tmp_video), fourcc, fps, (out_w, out_h))
                if not writer.isOpened():
                    raise RuntimeError("Failed to open OpenCV VideoWriter")
            writer.write(canvas)

            if args.save_checks and processed in check_indices:
                check_name = (
                    "musk_check_f0.png"
                    if processed == 0
                    else ("musk_check_mid.png" if processed == total_frames // 2 else "musk_check_end.png")
                )
                cv2.imwrite(str(args.output.parent / check_name), canvas)

            stage_ms["glr_ms"].append(glr_ms)
            stage_ms["gmr_ms"].append(gmr_ms)
            stage_ms["fitter_ms"].append(fitter_ms)
            stage_ms["openxr_ms"].append(openxr_ms)
            stage_ms["render_ms"].append(render_ms)
            stage_ms["total_frame_ms"].append(total_frame_ms)
            rmses.append(rmse_px)

            processed += 1
            if processed == 1 or processed % 20 == 0 or processed == total_frames:
                print(
                    f"[video-demo] Frame {processed:03d}/{total_frames:03d} | "
                    f"RMSE={rmse_px:.2f}px | glr={glr_ms:.0f} gmr={gmr_ms:.0f} "
                    f"fit={fitter_ms:.0f} oxr={openxr_ms:.1f} rnd={render_ms:.0f} ms | "
                    f"peak={peak_mb:.0f}MB",
                    flush=True,
                )
    finally:
        cap.release()
        if writer is not None:
            writer.release()

    wall_s = time.perf_counter() - t_wall_start
    peak_mb = mx.get_peak_memory() / (1024.0 * 1024.0)

    # Encode final H.264 yuv420p MP4 with ffmpeg (mux original audio if available)
    ffmpeg_cmd = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-i",
        str(tmp_video),
    ]
    if has_audio:
        ffmpeg_cmd += ["-i", str(args.input), "-map", "0:v:0", "-map", "1:a:0", "-c:a", "aac", "-b:a", "128k", "-shortest"]
    ffmpeg_cmd += [
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        "20",
        "-preset",
        "medium",
        "-movflags",
        "+faststart",
        str(args.output),
    ]
    subprocess.run(ffmpeg_cmd, check=True)
    tmp_video.unlink(missing_ok=True)

    # Save exact stats JSON
    def _summary(vals: list[float]) -> dict[str, float]:
        arr = np.asarray(vals, dtype=np.float64)
        return {
            "median_ms": round(float(np.median(arr)), 2),
            "mean_ms": round(float(np.mean(arr)), 2),
            "total_ms": round(float(np.sum(arr)), 1),
        }

    track_slice = slice(1, None) if len(stage_ms["fitter_ms"]) > 1 else slice(None)
    stats = {
        "input_video": str(args.input),
        "output_video": str(args.output),
        "source_attribution": "Wikimedia Commons - File:Leading Voices - Elon Musk.webm (WEF Davos 2026)",
        "glr_preset": args.glr_preset,
        "gmr_preset": "vit_large",
        "init_steps": args.init_steps,
        "track_steps": args.track_steps,
        "has_audio": has_audio,
        "frame_count": processed,
        "input_resolution": f"{w}x{h}",
        "output_resolution": f"{out_w}x{out_h}",
        "fps": round(fps, 3),
        "duration_s": round(processed / fps, 3),
        "wall_seconds": round(wall_s, 2),
        "effective_throughput_fps": round(processed / max(wall_s, 1e-6), 3),
        "peak_mlx_mb": round(peak_mb, 1),
        "rmse_px": {
            "frame0": round(rmses[0], 3),
            "median": round(float(np.median(rmses)), 3),
            "mean": round(float(np.mean(rmses)), 3),
            "max": round(float(np.max(rmses)), 3),
        },
        "stages": {k: _summary(v) for k, v in stage_ms.items()},
        "fitter_track_only_median_ms": round(float(np.median(stage_ms["fitter_ms"][track_slice])), 2),
        "pipeline_compute_median_ms": round(
            float(
                np.median(
                    [
                        stage_ms["glr_ms"][i]
                        + stage_ms["gmr_ms"][i]
                        + stage_ms["fitter_ms"][i]
                        + stage_ms["openxr_ms"][i]
                        for i in range(len(rmses))
                    ]
                )
            ),
            2,
        ),
    }
    args.stats.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"[video-demo] DONE! Output: {args.output} ({out_w}x{out_h}, {processed} frames, {wall_s:.1f}s)")
    print(f"[video-demo] Stats saved to: {args.stats}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
