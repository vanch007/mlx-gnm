#!/usr/bin/env python3
"""Pure-MLX GNM Body (Preview) animated showcase demo renderer.

Zero JAX / TensorFlow / PyTorch / LiteRT / Mitsuba dependencies.
Demonstrates:
  - 37,105-vertex / 74,000-triangle unified body + head + hands rig
  - Correlated skeletal proportion sampling via skeletal_pca_mapping (61x61)
  - Body shape variation (291 surface modes)
  - 64-joint bone-aligned articulation with 88-joint swing-twist deformation rig
  - Smooth turntable + HUD showing M3 Max Pure MLX latency & peak RAM
"""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import time

import cv2
import mlx.core as mx
import numpy as np

from mlx_gnm.shape.gnm_mlx import GNMShapeMLX

BG_COLOR = (22, 17, 13)
HEADER_BG = (31, 24, 18)
ACCENT_CYAN = (235, 200, 70)
ACCENT_GREEN = (145, 235, 95)
TEXT_PRIMARY = (242, 240, 236)
TEXT_MUTED = (165, 158, 148)


def _find_joint(joint_names: tuple[str, ...], keywords: tuple[str, ...]) -> int | None:
    for i, name in enumerate(joint_names):
        low = name.lower()
        if all(k in low for k in keywords):
            return i
    return None


def _render_body_frame(
    vertices: np.ndarray,
    triangles: np.ndarray,
    yaw: float,
    *,
    width: int,
    height: int,
    phase_label: str,
    frame_idx: int,
    total_frames: int,
    fwd_ms: float,
    peak_mb: float,
) -> np.ndarray:
    canvas = np.full((height, width, 3), BG_COLOR, dtype=np.uint8)

    # Rotate around Y axis centered on model bbox
    center = np.array([0.0, 0.90, 0.0], dtype=np.float32)
    v = vertices - center
    c, s = float(np.cos(yaw)), float(np.sin(yaw))
    r_y = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float32)
    vr = v @ r_y.T

    # Check whether model is Y-up or Z-up by height span
    spans = np.ptp(vertices, axis=0)
    if spans[2] > spans[1]:
        # Z-up -> rotate to Y-up for rendering
        center = np.array([0.0, 0.0, float(np.mean(vertices[:, 2]))], dtype=np.float32)
        v = vertices - center
        v = np.stack([v[:, 0], v[:, 2], -v[:, 1]], axis=-1)
        vr = v @ r_y.T

    # Perspective camera
    cam_z = 3.25
    fx = fy = min(width, height) * 1.18
    cx, cy = width * 0.5, height * 0.54
    z = np.maximum(cam_z - vr[:, 2], 0.5)
    u = vr[:, 0] / z * fx + cx
    vv = -vr[:, 1] / z * fy + cy
    pts_2d = np.stack([u, vv], axis=-1)

    v0 = vr[triangles[:, 0]]
    v1 = vr[triangles[:, 1]]
    v2 = vr[triangles[:, 2]]
    normals = np.cross(v1 - v0, v2 - v0)
    normals /= np.maximum(np.linalg.norm(normals, axis=-1, keepdims=True), 1e-8)

    p0 = pts_2d[triangles[:, 0]]
    p1 = pts_2d[triangles[:, 1]]
    p2 = pts_2d[triangles[:, 2]]
    area2 = (p1[:, 0] - p0[:, 0]) * (p2[:, 1] - p0[:, 1]) - (p2[:, 0] - p0[:, 0]) * (p1[:, 1] - p0[:, 1])
    front_mask = (area2 < 0) if np.sum(area2 < 0) > np.sum(area2 > 0) else (area2 > 0)
    keep = np.nonzero(front_mask)[0]

    tri_z = (v0[keep, 2] + v1[keep, 2] + v2[keep, 2]) * (1.0 / 3.0)
    order = keep[np.argsort(tri_z)]  # back to front (+z closer to camera)

    key = np.array([0.35, 0.45, 0.82], dtype=np.float32)
    key /= np.linalg.norm(key)
    rim = np.array([-0.65, 0.25, 0.72], dtype=np.float32)
    rim /= np.linalg.norm(rim)
    ndotl_k = np.clip(np.abs(normals @ key), 0.0, 1.0)
    ndotl_r = np.clip(np.abs(normals @ rim), 0.0, 1.0)

    pts_i = np.round(pts_2d).astype(np.int32)
    for idx in order:
        t_pts = pts_i[triangles[idx]]
        k_val = float(ndotl_k[idx])
        r_val = float(ndotl_r[idx])
        shade = min(1.0, 0.16 + 0.72 * k_val + 0.16 * r_val)
        b = int(min(255, 212 * shade + 24 * r_val))
        g = int(min(255, 200 * shade + 12 * r_val))
        r = int(min(255, 184 * shade))
        cv2.fillConvexPoly(canvas, t_pts, (b, g, r))

    # Top HUD bar
    cv2.rectangle(canvas, (0, 0), (width, 58), HEADER_BG, -1)
    cv2.rectangle(canvas, (0, 56), (width, 58), ACCENT_CYAN, -1)
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(
        canvas,
        "GNM Body (Preview)  |  M3 Max Pure MLX  |  37,105 verts  64 ctrl + 24 twist joints",
        (20, 36),
        font,
        0.58,
        TEXT_PRIMARY,
        1,
        cv2.LINE_AA,
    )
    hud_r = f"{fwd_ms:.2f} ms ({1000.0/max(fwd_ms, 1e-3):.0f} FPS fwd)  |  PEAK {peak_mb:.0f} MB"
    tw, _ = cv2.getTextSize(hud_r, font, 0.50, 1)[0]
    cv2.putText(canvas, hud_r, (width - tw - 20, 35), font, 0.50, ACCENT_GREEN, 1, cv2.LINE_AA)

    # Bottom phase label
    cv2.putText(canvas, phase_label, (20, height - 24), font, 0.62, ACCENT_CYAN, 1, cv2.LINE_AA)
    prog = f"FRAME {frame_idx+1:03d}/{total_frames:03d}"
    pw, _ = cv2.getTextSize(prog, font, 0.48, 1)[0]
    cv2.putText(canvas, prog, (width - pw - 20, height - 24), font, 0.48, TEXT_MUTED, 1, cv2.LINE_AA)
    return canvas


def main() -> None:
    out_dir = Path(__file__).resolve().parents[1] / "benchmarks"
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_mp4 = out_dir / "_body_raw.mp4"
    final_mp4 = out_dir / "gnm_body_mlx_demo.mp4"
    check_png = out_dir / "gnm_body_check.png"

    model = GNMShapeMLX.from_default_body()
    mx.reset_peak_memory()
    fwd = mx.compile(lambda i, e, r, t: model(i, e, r, t))
    tris = np.asarray(model.triangles)
    skel_map = np.asarray(model.skeletal_pca_mapping)
    k_skel = skel_map.shape[0]
    names = model.joint_names

    # Print sample joints so articulation hits real bones
    l_shoulder = _find_joint(names, ("l", "shoulder")) or _find_joint(names, ("left", "shoulder")) or _find_joint(names, ("arm", "l"))
    r_shoulder = _find_joint(names, ("r", "shoulder")) or _find_joint(names, ("right", "shoulder")) or _find_joint(names, ("arm", "r"))
    l_elbow = _find_joint(names, ("l", "elbow")) or _find_joint(names, ("left", "elbow")) or _find_joint(names, ("forearm", "l"))
    r_elbow = _find_joint(names, ("r", "elbow")) or _find_joint(names, ("right", "elbow")) or _find_joint(names, ("forearm", "r"))
    neck = _find_joint(names, ("neck",))
    spine = _find_joint(names, ("spine",))

    # Fixed random directions for smooth showcase
    rng = np.random.default_rng(123)
    z_skel_dir = rng.normal(0.0, 1.0, size=(k_skel,)).astype(np.float32)
    z_skel_dir /= np.linalg.norm(z_skel_dir) * 0.45
    surf_dir = rng.normal(0.0, 1.0, size=(model.identity_dim - k_skel,)).astype(np.float32)
    surf_dir /= np.linalg.norm(surf_dir) * 0.25

    width, height, fps, total_frames = 1024, 720, 24, 144  # 6.0s smooth showcase
    writer = cv2.VideoWriter(str(raw_mp4), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))

    # Warmup
    z0 = mx.zeros((model.identity_dim,), dtype=mx.float32)
    e0 = mx.zeros((model.expression_dim,), dtype=mx.float32)
    r0 = mx.zeros((model.num_joints, 3), dtype=mx.float32)
    t0 = mx.zeros((3,), dtype=mx.float32)
    mx.eval(fwd(z0, e0, r0, t0))

    fwd_times = []
    check_frames = []
    for f in range(total_frames):
        u = f / max(total_frames - 1, 1)
        angle = 2.0 * np.pi * u  # full 360 turntable
        identity = np.zeros((model.identity_dim,), dtype=np.float32)
        expression = np.zeros((model.expression_dim,), dtype=np.float32)
        rotations = np.zeros((model.num_joints, 3), dtype=np.float32)

        if f < 48:
            phase = "SKELETAL PROPORTIONS  (61x61 PCA mapping)"
            w = np.sin(np.pi * f / 47.0) * 1.4
            identity[:k_skel] = (w * z_skel_dir) @ skel_map
        elif f < 96:
            phase = "BODY SHAPE + SURFACE IDENTITY  (291 modes)"
            w = np.sin(np.pi * (f - 48) / 47.0) * 2.2
            identity[k_skel:] = w * surf_dir
        else:
            phase = "ARTICULATED POSE  (64 ctrl + 24 swing-twist helpers)"
            w = np.sin(np.pi * (f - 96) / 47.0)
            if l_shoulder is not None:
                rotations[l_shoulder, 2] = 0.55 * w
            if r_shoulder is not None:
                rotations[r_shoulder, 2] = -0.55 * w
            if l_elbow is not None:
                rotations[l_elbow, 0] = -0.65 * w
            if r_elbow is not None:
                rotations[r_elbow, 0] = -0.65 * w
            if neck is not None:
                rotations[neck, 1] = 0.35 * w
            if spine is not None:
                rotations[spine, 1] = 0.18 * w

        ts = time.perf_counter()
        verts_mx = fwd(mx.array(identity), mx.array(expression), mx.array(rotations), t0)
        mx.eval(verts_mx)
        fwd_ms = (time.perf_counter() - ts) * 1000.0
        fwd_times.append(fwd_ms)
        verts = np.asarray(verts_mx)
        peak_mb = mx.get_peak_memory() / (1024**2)

        frame = _render_body_frame(
            verts,
            tris,
            yaw=angle * 0.55 - 0.35,
            width=width,
            height=height,
            phase_label=phase,
            frame_idx=f,
            total_frames=total_frames,
            fwd_ms=fwd_ms,
            peak_mb=peak_mb,
        )
        writer.write(frame)
        if f in (24, 72, 120):
            check_frames.append(frame)

    writer.release()
    if check_frames:
        strip = np.concatenate([cv2.resize(im, (512, 360)) for im in check_frames], axis=1)
        cv2.imwrite(str(check_png), strip)

    subprocess.run(
        [
            "ffmpeg", "-y", "-i", str(raw_mp4),
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-movflags", "+faststart",
            str(final_mp4),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    raw_mp4.unlink(missing_ok=True)

    stats = {
        "output_video": str(final_mp4),
        "check_image": str(check_png),
        "frames": total_frames,
        "fps": fps,
        "resolution": f"{width}x{height}",
        "median_fwd_ms": round(float(np.median(fwd_times)), 3),
        "peak_mlx_mb": round(mx.get_peak_memory() / (1024**2), 2),
        "matched_joints": {
            "l_shoulder": l_shoulder,
            "r_shoulder": r_shoulder,
            "l_elbow": l_elbow,
            "r_elbow": r_elbow,
            "neck": neck,
            "spine": spine,
        },
        "total_joints": len(names),
    }
    (out_dir / "gnm_body_demo_stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
