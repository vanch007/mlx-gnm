"""Pure-Python orchestrator for headless Blender Cycles Metal GPU rendering of GNM Body."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from mlx_gnm.mocap.editor import GNMBodyMotionAsset
from mlx_gnm.shape.gnm_mlx import GNMShapeMLX, JointRotationFrame

BLENDER_SCRIPT_PATH = Path(__file__).resolve().parent / "blender_gnm_render.py"

# Curated linear-space studio plaster albedos (render crisp under AgX High Contrast)
PLASTER_IVORY = (0.54, 0.52, 0.49)
PLASTER_CORAL = (0.60, 0.39, 0.33)
PLASTER_SLATE = (0.38, 0.48, 0.58)


def find_blender_executable(explicit: str | None = None) -> str:
    if explicit:
        return explicit
    for cand in ("blender", "/Applications/Blender.app/Contents/MacOS/Blender"):
        found = shutil.which(cand) if not cand.startswith("/") else (cand if Path(cand).exists() else None)
        if found:
            return found
    raise FileNotFoundError("Blender executable not found on PATH or /Applications/Blender.app.")


def _studio_backdrop(height: int, width: int) -> np.ndarray:
    """Subtle radial studio charcoal gradient (BGR uint8) matching cinema plaster aesthetics."""
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    cy, cx = height * 0.44, width * 0.50
    r = np.sqrt(((xx - cx) / max(width * 0.68, 1.0)) ** 2 + ((yy - cy) / max(height * 0.68, 1.0)) ** 2)
    lum = np.clip(54.0 - 28.0 * (r ** 1.35), 18.0, 56.0)
    bgr = np.stack([lum * 1.04, lum * 1.00, lum * 0.98], axis=-1)
    return np.clip(bgr, 0, 255).astype(np.uint8)


def composite_rgba_on_studio(rgba_path: Path, bg_bgr: np.ndarray) -> np.ndarray:
    rgba = cv2.imread(str(rgba_path), cv2.IMREAD_UNCHANGED)
    if rgba is None:
        raise FileNotFoundError(f"Missing rendered frame: {rgba_path}")
    if rgba.shape[:2] != bg_bgr.shape[:2]:
        rgba = cv2.resize(rgba, (bg_bgr.shape[1], bg_bgr.shape[0]), interpolation=cv2.INTER_AREA)
    alpha = rgba[:, :, 3:4].astype(np.float32) / 255.0
    fg = rgba[:, :, :3].astype(np.float32)
    comp = fg * alpha + bg_bgr.astype(np.float32) * (1.0 - alpha)
    return np.clip(comp, 0, 255).astype(np.uint8)


def _draw_label_bar(img_bgr: np.ndarray, text: str, *, top: bool = True, bar_h: int | None = None) -> np.ndarray:
    out = img_bgr.copy()
    h, w = out.shape[:2]
    bh = int(bar_h) if bar_h is not None else int(np.clip(h * 0.042, 28, 44))
    y0 = 0 if top else h - bh
    overlay = out[y0 : y0 + bh].astype(np.float32) * 0.35
    out[y0 : y0 + bh] = overlay.astype(np.uint8)
    pil = Image.fromarray(cv2.cvtColor(out, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil)
    font_size = max(13, min(22, int(bh * 0.52)))
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", font_size)
    except Exception:
        font = ImageFont.load_default()
    draw.text((12, y0 + max(4, (bh - font_size) // 2 - 1)), text, fill=(242, 240, 236), font=font)
    return cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)


def _run_blender_job(job: dict, work_dir: Path, blender_bin: str | None = None) -> None:
    work_dir.mkdir(parents=True, exist_ok=True)
    job_path = work_dir / "render_job.json"
    job_path.write_text(json.dumps(job))
    exe = find_blender_executable(blender_bin)
    cmd = [exe, "--background", "--python", str(BLENDER_SCRIPT_PATH), "--", "--job", str(job_path)]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(
            f"Blender render failed (code {res.returncode}):\nSTDOUT:\n{res.stdout[-1500:]}\nSTDERR:\n{res.stderr[-1500:]}"
        )


def _save_gnm_quads(body: GNMShapeMLX, work_dir: Path) -> Path:
    work_dir.mkdir(parents=True, exist_ok=True)
    faces_path = work_dir / "gnm_quads.npy"
    np.save(faces_path, np.asarray(body.quads, dtype=np.int32))
    return faces_path


def render_gnm_qa_sheet(
    asset: GNMBodyMotionAsset,
    out_dir: str | Path,
    *,
    frame_indices: Sequence[int] | None = None,
    angles: Sequence[tuple[str, float]] = (("Front 0°", 0.0), ("3/4 +38°", 38.0), ("Side +82°", 82.0)),
    width: int = 432,
    height: int = 768,
    samples: int = 8,
    body: GNMShapeMLX | None = None,
    blender_bin: str | None = None,
) -> Path:
    """Render a 3×3 multi-angle full-body Blender Cycles QA contact sheet (`gnm_qa_9angle.png`)."""
    out = Path(out_dir)
    work = out / "_work_qa"
    if body is None:
        body = GNMShapeMLX.from_default_body(rotation_frame=JointRotationFrame(asset.rotation_frame))

    T = asset.num_frames
    f_ids = list(frame_indices) if frame_indices is not None else [0, T // 2, T - 1]
    paths, _ = asset.export_blender_vertices(
        work / "verts", body=body, frame_indices=f_ids, match_camera=False, ground_y=0.0
    )
    faces_path = _save_gnm_quads(body, work)
    rgba_dir = work / "rgba"

    frames_spec = []
    for row_i, (fi, vpath) in enumerate(zip(f_ids, paths)):
        for col_i, (_, deg) in enumerate(angles):
            frames_spec.append(
                {
                    "index": row_i * len(angles) + col_i,
                    "orbit_degrees": float(deg),
                    "orbit_elevation": 0.04,
                    "orbit_margin": 1.25,
                    "output_name": f"qa_f{fi:04d}_a{col_i}.png",
                    "meshes": [{"track_id": 0, "vertices_path": str(vpath), "color": list(PLASTER_IVORY)}],
                }
            )

    job = {
        "width": int(width),
        "height": int(height),
        "sensor_fit": "VERTICAL",
        "camera_angle": 0.68,
        "faces_path": str(faces_path),
        "samples": int(samples),
        "pass_mode": "clay",
        "subsurf_levels": 1,
        "output_dir": str(rgba_dir),
        "frames": frames_spec,
    }
    _run_blender_job(job, work, blender_bin=blender_bin)

    bg = _studio_backdrop(height, width)
    rows = []
    for fi in f_ids:
        cols = []
        for col_i, (ang_label, _) in enumerate(angles):
            tile = composite_rgba_on_studio(rgba_dir / f"qa_f{fi:04d}_a{col_i}.png", bg)
            tile = _draw_label_bar(tile, f"Frame {fi:03d}  |  {ang_label}", top=True)
            cols.append(tile)
        rows.append(np.concatenate(cols, axis=1))
    sheet = np.concatenate(rows, axis=0)

    # Metrics banner along bottom
    m = asset.metrics or {}
    footer = (
        f"Pure-MLX GNM Body (37K Quads + SUBSURF L1)  |  "
        f"Median 3D err: {m.get('vertex_err_all_median_mm', '?')} mm  "
        f"(Body {m.get('vertex_err_body_median_mm', '?')} / Head {m.get('vertex_err_head_median_mm', '?')} / "
        f"LH {m.get('vertex_err_left_hand_median_mm', '?')} / RH {m.get('vertex_err_right_hand_median_mm', '?')} mm)"
    )
    sheet = _draw_label_bar(sheet, footer, top=False)
    sheet_path = out / "gnm_qa_9angle.png"
    cv2.imwrite(str(sheet_path), sheet)
    return sheet_path


def render_gnm_compare_video(
    asset: GNMBodyMotionAsset,
    source_video: str | Path,
    out_dir: str | Path,
    *,
    samples: int = 10,
    body: GNMShapeMLX | None = None,
    blender_bin: str | None = None,
    frame_indices: Sequence[int] | None = None,
) -> tuple[Path, Path, Path]:
    """Render full camera-matched GNM Body clay MP4 + side-by-side compare MP4 (with AAC audio)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    work = out / "_work_compare"
    if body is None:
        body = GNMShapeMLX.from_default_body(rotation_frame=JointRotationFrame(asset.rotation_frame))

    meta = asset.camera_meta or {}
    width = int(meta.get("width", 576))
    height = int(meta.get("height", 1024))
    fps = float(asset.fps)

    f_ids = list(frame_indices) if frame_indices is not None else list(range(asset.num_frames))
    v_paths, _ = asset.export_blender_vertices(
        work / "verts", body=body, frame_indices=f_ids, match_camera=True, ground_y=None
    )
    faces_path = _save_gnm_quads(body, work)
    rgba_dir = work / "rgba"

    job = {
        "width": width,
        "height": height,
        "sensor_fit": str(meta.get("sensor_fit", "VERTICAL")),
        "camera_angle": float(meta.get("camera_angle", 0.8219448)),
        "camera_location": list(meta.get("camera_location", [0.0, 0.0, 1.0])),
        "camera_look_at": list(meta.get("camera_look_at", [0.0, 0.0, -1.0])),
        "faces_path": str(faces_path),
        "samples": int(samples),
        "pass_mode": "clay",
        "subsurf_levels": 1,
        "output_dir": str(rgba_dir),
        "frames": [
            {
                "index": int(fi),
                "output_name": f"clay_{int(fi):06d}.png",
                "meshes": [{"track_id": 0, "vertices_path": str(vp), "color": list(PLASTER_IVORY)}],
            }
            for fi, vp in zip(f_ids, v_paths)
        ],
    }
    _run_blender_job(job, work, blender_bin=blender_bin)

    # Read matching source frames and composite clay + side-by-side PNG sequences
    cap = cv2.VideoCapture(str(source_video))
    src_frames: dict[int, np.ndarray] = {}
    need = set(f_ids)
    max_f = max(f_ids)
    idx = 0
    while idx <= max_f:
        ok, frame = cap.read()
        if not ok:
            break
        if idx in need:
            if frame.shape[1] != width or frame.shape[0] != height:
                frame = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
            src_frames[idx] = frame
        idx += 1
    cap.release()

    bg = _studio_backdrop(height, width)
    clay_seq = work / "clay_seq"
    cmp_seq = work / "compare_seq"
    clay_seq.mkdir(parents=True, exist_ok=True)
    cmp_seq.mkdir(parents=True, exist_ok=True)

    preview_tiles = []
    preview_pick = {f_ids[0], f_ids[len(f_ids) // 2], f_ids[-1]}
    for seq_i, fi in enumerate(f_ids):
        clay_bgr = composite_rgba_on_studio(rgba_dir / f"clay_{fi:06d}.png", bg)
        cv2.imwrite(str(clay_seq / f"{seq_i:06d}.png"), clay_bgr)

        src_bgr = src_frames.get(fi, bg)
        left = _draw_label_bar(src_bgr, f"Input Video  |  Frame {fi + 1:03d}/{asset.num_frames}", top=True)
        right = _draw_label_bar(clay_bgr, "Pure-MLX GNM Body  (37K Quads, 5-Layer Rig)", top=True)
        pair = np.concatenate([left, right], axis=1)
        cv2.imwrite(str(cmp_seq / f"{seq_i:06d}.png"), pair)
        if fi in preview_pick:
            preview_tiles.append(pair)

    preview_path = out / "gnm_compare_preview.png"
    if preview_tiles:
        cv2.imwrite(str(preview_path), np.concatenate(preview_tiles, axis=0))

    n_frames = len(f_ids)
    clay_mp4 = out / "gnm_body_clay.mp4"
    cmp_mp4 = out / "gnm_body_cinema_compare.mp4"
    _encode_mp4(clay_seq / "%06d.png", clay_mp4, fps=fps, num_frames=n_frames, audio_source=source_video)
    _encode_mp4(cmp_seq / "%06d.png", cmp_mp4, fps=fps, num_frames=n_frames, audio_source=source_video)
    return cmp_mp4, clay_mp4, preview_path


def render_gnm_post_edit_showcase(
    variants: Sequence[tuple[str, GNMBodyMotionAsset, tuple[float, float, float]]],
    out_dir: str | Path,
    *,
    frame_indices: Sequence[int] | None = None,
    width: int = 448,
    height: int = 768,
    samples: int = 8,
    fps: float = 30.0,
    audio_source: str | Path | None = None,
    body: GNMShapeMLX | None = None,
    blender_bin: str | None = None,
) -> tuple[Path, Path]:
    """Render a side-by-side full-body showcase proving live decoupled 5-layer editing."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    work = out / "_work_post_edit"
    if body is None:
        body = GNMShapeMLX.from_default_body(rotation_frame=JointRotationFrame(variants[0][1].rotation_frame))

    base_asset = variants[0][1]
    f_ids = list(frame_indices) if frame_indices is not None else list(range(base_asset.num_frames))
    faces_path = _save_gnm_quads(body, work)
    rgba_dir = work / "rgba"

    # Evaluate all variants grounded at Y=0 and compute ONE shared fixed studio camera so height deltas are crystal clear!
    all_vpaths: list[list[Path]] = []
    all_min_y, all_max_y, all_cx, all_cz = [], [], [], []
    for vi, (_, v_asset, _) in enumerate(variants):
        vpaths, v_arr = v_asset.export_blender_vertices(
            work / f"verts_v{vi}", body=body, frame_indices=f_ids, match_camera=False, ground_y=0.0
        )
        all_vpaths.append(vpaths)
        all_min_y.append(float(np.percentile(v_arr[:, :, 1], 0.5)))
        all_max_y.append(float(np.percentile(v_arr[:, :, 1], 99.8)))
        all_cx.append(float(np.median(v_arr[:, :, 0])))
        all_cz.append(float(np.median(v_arr[:, :, 2])))

    y_mid = 0.5 * (min(all_min_y) + max(all_max_y))
    half_h = max(0.55 * (max(all_max_y) - min(all_min_y)), 0.85)
    cam_fov = 0.62
    cam_dist = (half_h / np.tan(cam_fov / 2.0)) * 1.30
    cx_m, cz_m = float(np.mean(all_cx)), float(np.mean(all_cz))
    # Gentle 14-degree 3/4 studio angle reveals both silhouette, proportions, and facial expression!
    yaw = np.deg2rad(14.0)
    cam_loc = [cx_m + cam_dist * float(np.sin(yaw)), y_mid + 0.08, cz_m + cam_dist * float(np.cos(yaw))]
    cam_look = [cx_m, y_mid, cz_m]

    frames_spec = []
    for vi, (_, _, color) in enumerate(variants):
        for seq_i, (fi, vp) in enumerate(zip(f_ids, all_vpaths[vi])):
            frames_spec.append(
                {
                    "index": vi * len(f_ids) + seq_i,
                    "camera_location": cam_loc,
                    "camera_look_at": cam_look,
                    "output_name": f"v{vi}_{seq_i:06d}.png",
                    "meshes": [{"track_id": vi, "vertices_path": str(vp), "color": list(color)}],
                }
            )

    job = {
        "width": int(width),
        "height": int(height),
        "sensor_fit": "VERTICAL",
        "camera_angle": cam_fov,
        "camera_location": cam_loc,
        "camera_look_at": cam_look,
        "faces_path": str(faces_path),
        "samples": int(samples),
        "pass_mode": "clay",
        "subsurf_levels": 1,
        "output_dir": str(rgba_dir),
        "frames": frames_spec,
    }
    _run_blender_job(job, work, blender_bin=blender_bin)

    bg = _studio_backdrop(height, width)
    seq_dir = work / "panel_seq"
    seq_dir.mkdir(parents=True, exist_ok=True)
    sheet_picks = [0, len(f_ids) // 2, len(f_ids) - 1]
    sheet_rows = []
    for seq_i, fi in enumerate(f_ids):
        panels = []
        for vi, (label, _, _) in enumerate(variants):
            tile = composite_rgba_on_studio(rgba_dir / f"v{vi}_{seq_i:06d}.png", bg)
            tile = _draw_label_bar(tile, label, top=True)
            panels.append(tile)
        strip = np.concatenate(panels, axis=1)
        cv2.imwrite(str(seq_dir / f"{seq_i:06d}.png"), strip)
        if seq_i in sheet_picks:
            sheet_rows.append(strip)

    sheet_path = out / "gnm_post_edit_sheet.png"
    if sheet_rows:
        sheet = np.concatenate(sheet_rows, axis=0)
        sheet = _draw_label_bar(
            sheet,
            "GNM Body Live 5-Layer Post-Editing  |  Same Motion (64->88 Swing-Twist), Zero Re-Fitting",
            top=False,
        )
        cv2.imwrite(str(sheet_path), sheet)

    mp4_path = out / "gnm_post_edit_showcase.mp4"
    _encode_mp4(seq_dir / "%06d.png", mp4_path, fps=fps, num_frames=len(f_ids), audio_source=audio_source)
    return mp4_path, sheet_path


def render_gnm_control_passes(
    asset: GNMBodyMotionAsset,
    out_dir: str | Path,
    *,
    frame_indices: Sequence[int] = (0, 224, 447),
    samples: int = 8,
    body: GNMShapeMLX | None = None,
    blender_bin: str | None = None,
) -> Path:
    """Export camera-matched Clay + Camera-Space Normal + Normalized Depth passes (ControlNet ready)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    work = out / "_work_control"
    if body is None:
        body = GNMShapeMLX.from_default_body(rotation_frame=JointRotationFrame(asset.rotation_frame))

    meta = asset.camera_meta or {}
    width = int(meta.get("width", 576))
    height = int(meta.get("height", 1024))
    f_ids = [int(i) for i in frame_indices if 0 <= int(i) < asset.num_frames]
    v_paths, v_arr = asset.export_blender_vertices(
        work / "verts", body=body, frame_indices=f_ids, match_camera=True, ground_y=None
    )
    faces_path = _save_gnm_quads(body, work)
    cam_loc = list(meta.get("camera_location", [0.0, 0.0, 1.0]))
    # Compute tight near/far depth range around the body for crisp high-contrast 8-bit ControlNet depth
    z_dists = float(cam_loc[2]) - v_arr[:, :, 2]
    z_near = max(0.3, float(np.percentile(z_dists, 1.0)) - 0.06)
    z_far = float(np.percentile(z_dists, 99.0)) + 0.14

    for mode in ("clay", "normal", "depth"):
        pass_dir = out / f"control_{mode}"
        job = {
            "width": width,
            "height": height,
            "sensor_fit": str(meta.get("sensor_fit", "VERTICAL")),
            "camera_angle": float(meta.get("camera_angle", 0.8219448)),
            "camera_location": cam_loc,
            "camera_look_at": list(meta.get("camera_look_at", [0.0, 0.0, -1.0])),
            "faces_path": str(faces_path),
            "samples": int(samples),
            "pass_mode": mode,
            "depth_near": z_near,
            "depth_far": z_far,
            "subsurf_levels": 1,
            "output_dir": str(pass_dir),
            "frames": [
                {
                    "index": int(fi),
                    "output_name": f"{mode}_{fi:06d}.png",
                    "meshes": [{"track_id": 0, "vertices_path": str(vp), "color": list(PLASTER_IVORY)}],
                }
                for fi, vp in zip(f_ids, v_paths)
            ],
        }
        _run_blender_job(job, work / mode, blender_bin=blender_bin)

    bg = _studio_backdrop(height, width)
    black = np.zeros((height, width, 3), dtype=np.uint8)
    rows = []
    for fi in f_ids:
        c_img = _draw_label_bar(
            composite_rgba_on_studio(out / "control_clay" / f"clay_{fi:06d}.png", bg),
            f"Clay Plaster  |  F{fi:03d}",
        )
        n_img = _draw_label_bar(
            composite_rgba_on_studio(out / "control_normal" / f"normal_{fi:06d}.png", black),
            f"Camera Normal (ControlNet)  |  F{fi:03d}",
        )
        d_img = _draw_label_bar(
            composite_rgba_on_studio(out / "control_depth" / f"depth_{fi:06d}.png", black),
            f"Normalized Depth (ControlNet)  |  F{fi:03d}",
        )
        rows.append(np.concatenate([c_img, n_img, d_img], axis=1))
    strip_path = out / "gnm_control_passes.png"
    cv2.imwrite(str(strip_path), np.concatenate(rows, axis=0))
    return strip_path


def _encode_mp4(
    pattern: Path,
    out_mp4: Path,
    *,
    fps: float,
    num_frames: int,
    audio_source: str | Path | None = None,
) -> None:
    cmd = ["ffmpeg", "-y", "-framerate", f"{fps:.6f}", "-i", str(pattern)]
    has_audio = False
    if audio_source and Path(audio_source).exists():
        probe = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries", "stream=index", "-of", "csv=p=0", str(audio_source)],
            capture_output=True,
            text=True,
        )
        has_audio = bool(probe.stdout.strip())
    if has_audio and audio_source is not None:
        dur = num_frames / max(fps, 1e-3)
        cmd += ["-i", str(audio_source), "-map", "0:v:0", "-map", "1:a:0", "-t", f"{dur:.6f}"]
    cmd += [
        "-frames:v",
        str(int(num_frames)),
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        "17",
        "-preset",
        "medium",
    ]
    if has_audio:
        cmd += ["-c:a", "aac", "-b:a", "192k"]
    cmd += ["-movflags", "+faststart", str(out_mp4)]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {res.stderr[-1000:]}")
