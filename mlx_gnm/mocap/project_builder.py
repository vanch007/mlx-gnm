"""End-to-end isolated subprocess builder: raw video -> 5-layer GNM Body + Face studio project.

Executed by `ProjectManager` in a child process (`python -m mlx_gnm.mocap.project_builder`)
so heavy SAM 3D Body + MLX fitting never contends with the live 60 FPS studio server and
supports instant clean cancellation (`SIGTERM`).

Emits structured `PROGRESS {...}` JSON lines to stdout across 5 stages:
  - Stage 0 ( 0% ->  8%): FFmpeg CFR H.264 + AAC normalization & thumbnail extraction
  - Stage 1 ( 8% -> 58%): SAM 3D Body (MHR) + Hand Refiner via `stage1_mhr_worker.py`
  - Stage 2 (58% -> 82%): Pure-MLX GNM Body 5-layer dense 3D parametric fitting
  - Stage 3 (82% -> 95%): Optional Pure-MLX GNM Head -> Body facial & eye-gaze fusion
  - Stage 4 (95% -> 100%): Anti-foot-skate ground locking & atomic `project.json` commit
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from mlx_gnm.mocap.camera_motion import decouple_camera_motion
from mlx_gnm.mocap.editor import GNMBodyMotionAsset
from mlx_gnm.mocap.face_fusion import fuse_gnm_face_into_motion_asset
from mlx_gnm.mocap.foot_contact import lock_foot_contacts
from mlx_gnm.mocap.observations import extract_or_load_observations, load_stage1_mhr_bundle
from mlx_gnm.mocap.retarget import fit_mhr_sequence_to_gnm_body
from mlx_gnm.mocap.unified_solver import solve_whole_body_unified
from mlx_gnm.shape import GNMShapeMLX, JointRotationFrame

STAGE1_WORKER_PATH = Path(__file__).resolve().parent / "stage1_mhr_worker.py"
DEFAULT_MANNEQUIN_ROOT = Path(os.environ.get("MLX_MANNEQUIN_ROOT", str(Path.home() / "mlx-mannequin")))


def _emit(stage: str, pct: float, msg: str, **extra) -> None:
    payload = {"stage": stage, "pct": round(max(0.0, min(100.0, float(pct))), 1), "msg": msg, **extra}
    print(f"PROGRESS {json.dumps(payload, ensure_ascii=False)}", flush=True)


def _probe_video(path: Path) -> dict:
    cmd = [
        "ffprobe", "-v", "error",
        "-show_entries", "format=duration:stream=codec_type,width,height,r_frame_rate,avg_frame_rate",
        "-of", "json",
        str(path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    data = json.loads(res.stdout or "{}")
    streams = data.get("streams") or []
    v_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    if v_stream is None:
        raise RuntimeError("上传的文件不包含有效视频流。")
    has_audio = any(s.get("codec_type") == "audio" for s in streams)

    def _parse_fps(s: str | None) -> float:
        if not s or s == "0/0":
            return 0.0
        if "/" in s:
            num, den = s.split("/", 1)
            return float(num) / max(float(den), 1e-6)
        return float(s)

    fps = _parse_fps(v_stream.get("avg_frame_rate")) or _parse_fps(v_stream.get("r_frame_rate")) or 30.0
    if fps < 5.0 or fps > 240.0:
        fps = 30.0
    duration = float((data.get("format") or {}).get("duration") or 0.0)
    return {
        "width": int(v_stream.get("width") or 0),
        "height": int(v_stream.get("height") or 0),
        "fps": fps,
        "duration": duration,
        "has_audio": has_audio,
    }


def _normalize_video(
    raw_video: Path,
    out_mp4: Path,
    thumb_jpg: Path,
    *,
    target_fps: float | None,
    start_sec: float,
    max_seconds: float | None,
) -> dict:
    info = _probe_video(raw_video)
    use_fps = float(target_fps) if (target_fps and target_fps > 0) else min(float(info["fps"]), 30.0)
    use_fps = max(10.0, min(60.0, round(use_fps, 2)))

    vf_parts = [f"fps={use_fps:.4f}"]
    # Cap ultra-high 4K uploads to 1080p max-side for crisp browser playback + fast Stage 1/Face reads
    if max(info["width"], info["height"]) > 1280:
        vf_parts.append("scale='if(gte(iw,ih),1280,-2)':'if(gte(iw,ih),-2,1280)'")
    else:
        vf_parts.append("scale=trunc(iw/2)*2:trunc(ih/2)*2")

    cmd = ["ffmpeg", "-y", "-v", "error"]
    if start_sec > 0.01:
        cmd += ["-ss", f"{start_sec:.3f}"]
    cmd += ["-i", str(raw_video)]
    if max_seconds is not None and max_seconds > 0.2:
        cmd += ["-t", f"{max_seconds:.3f}"]
    cmd += [
        "-vf", ",".join(vf_parts),
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-preset", "fast",
    ]
    if info["has_audio"]:
        cmd += ["-c:a", "aac", "-b:a", "192k"]
    else:
        cmd += ["-an"]
    cmd += ["-movflags", "+faststart", str(out_mp4)]

    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0 or not out_mp4.exists():
        raise RuntimeError(f"FFmpeg 视频标准化失败: {res.stderr[-500:]}")

    norm_info = _probe_video(out_mp4)
    # Extract crisp thumbnail at ~15% into the clip
    t_thumb = min(max(0.15, norm_info["duration"] * 0.15), max(0.0, norm_info["duration"] - 0.1))
    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error",
            "-ss", f"{t_thumb:.3f}", "-i", str(out_mp4),
            "-vframes", "1", "-vf", "scale=360:-2", "-q:v", "4",
            str(thumb_jpg),
        ],
        capture_output=True,
    )
    return norm_info


def _run_stage1_worker(
    source_mp4: Path,
    out_npz: Path,
    *,
    mannequin_root: Path,
    hand_refine: bool,
    max_side: int = 960,
) -> None:
    py_exe = mannequin_root / ".venv" / "bin" / "python"
    if not py_exe.exists():
        raise FileNotFoundError(f"未找到 mlx-mannequin 虚拟环境: {py_exe}")

    cmd = [
        str(py_exe),
        str(STAGE1_WORKER_PATH),
        "--video", str(source_mp4),
        "--out-npz", str(out_npz),
        "--mannequin-root", str(mannequin_root),
        "--max-side", str(max_side),
    ]
    if not hand_refine:
        cmd.append("--no-hand-refine")

    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        env=env,
    )
    tail_lines: list[str] = []
    assert proc.stdout is not None
    for raw_line in proc.stdout:
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("PROGRESS "):
            try:
                p_obj = json.loads(line[len("PROGRESS "):])
                frac = float(p_obj.get("pct", 0.0))
                # Map Stage 1 [0..1] -> global [8..58]
                _emit("stage1", 8.0 + 50.0 * frac, str(p_obj.get("msg", "Stage 1...")))
                continue
            except Exception:
                pass
        tail_lines.append(line)
        if len(tail_lines) > 25:
            tail_lines.pop(0)
    rc = proc.wait()
    if rc != 0 or not out_npz.exists():
        err_tail = "\n".join(tail_lines[-8:])
        raise RuntimeError(f"Stage 1 (SAM 3D Body) 失败 (exit {rc}): {err_tail}")


def build_project(
    *,
    raw_video: Path,
    project_dir: Path,
    project_id: str,
    name: str,
    source_filename: str,
    target_fps: float | None = 30.0,
    start_sec: float = 0.0,
    max_seconds: float | None = None,
    fuse_face: bool = True,
    foot_lock: bool = True,
    hand_refine: bool = False,
    quality: str = "standard",
    mannequin_root: Path = DEFAULT_MANNEQUIN_ROOT,
) -> dict:
    t0 = time.perf_counter()
    project_dir.mkdir(parents=True, exist_ok=True)
    source_mp4 = project_dir / "source.mp4"
    thumb_jpg = project_dir / "thumb.jpg"
    stage1_npz = project_dir / "stage1_mhr.npz"
    unlocked_npz = project_dir / "motion_gnm_body_unlocked.npz"
    final_npz = project_dir / "motion_gnm_body.npz"
    meta_json = project_dir / "project.json"

    # --- Stage 0: Normalize video ---
    _emit("normalize", 2.0, "正在用 FFmpeg 标准化视频格式、帧率与音轨...")
    norm_info = _normalize_video(
        raw_video,
        source_mp4,
        thumb_jpg,
        target_fps=target_fps,
        start_sec=start_sec,
        max_seconds=max_seconds,
    )
    fps = float(norm_info["fps"])
    _emit(
        "normalize",
        8.0,
        f"视频标准化完成 ({norm_info['width']}×{norm_info['height']} @ {fps:.1f} fps, {norm_info['duration']:.1f}s)",
    )

    # --- Stage 1: SAM 3D Body (MHR) ---
    _run_stage1_worker(
        source_mp4,
        stage1_npz,
        mannequin_root=mannequin_root,
        hand_refine=hand_refine,
    )
    mhr_v, cam_shifts, cam_meta = load_stage1_mhr_bundle(stage1_npz)
    cam_meta["source_video"] = str(source_mp4)
    T = int(mhr_v.shape[0])

    # --- Stage 2: Pure-MLX GNM Body 5-layer parametric fit (subset-LBS 64-frame batched!) ---
    fast_mode = str(quality).lower() == "fast"
    _emit("fit_body", 59.0, f"纯 MLX GNM Body 5 层参数拟合 ({T} 帧, {'快速' if fast_mode else '标准'}精度)...")
    fit_kw = (
        dict(n_fit_verts=2048, stage_a_steps_pose=100, stage_a_steps_joint=110, stage_b_init_steps=80, stage_b_track_steps=48)
        if fast_mode
        else dict(n_fit_verts=3072, stage_a_steps_pose=130, stage_a_steps_joint=150, stage_b_init_steps=100, stage_b_track_steps=72)
    )
    fit_step_counter = {"n": 0}

    def _fit_cb(msg: str) -> None:
        fit_step_counter["n"] += 1
        pct = min(81.5, 60.0 + fit_step_counter["n"] * 2.2)
        _emit("fit_body", pct, f"GNM Body 拟合: {msg}")

    res = fit_mhr_sequence_to_gnm_body(mhr_v, fps=fps, progress_cb=_fit_cb, **fit_kw)
    asset = GNMBodyMotionAsset(
        skeleton_pca_z=res.skeleton_pca_z,
        skeleton_scales=res.skeleton_scales,
        surface_identity=res.surface_identity,
        expression=res.expression,
        rotations=res.rotations,
        translation=res.translation,
        fps=fps,
        rotation_frame="world_aligned",
        camera_meta=cam_meta,
        camera_frame_shifts=cam_shifts,
        metrics=res.metrics,
    )
    _emit("fit_body", 78.0, f"GNM Body 3D 先验拟合完成 (中位误差 {res.metrics.get('vertex_err_all_median_mm', 0):.2f} mm)")

    # --- Stage 2b: V2 Unified Pure-MLX Whole-Body SO(3) + True Pinhole Reprojection Solver ---
    body = GNMShapeMLX.from_default_body(rotation_frame=JointRotationFrame.WORLD_ALIGNED)
    try:
        _emit("fit_body", 79.0, "正在提取多模态观测 (133点2D + 高分裁手 + 剪影) 并执行 V2 全身联合时空求解...")
        obs = extract_or_load_observations(
            source_mp4,
            camera_meta=cam_meta,
            cam_shifts=cam_shifts,
            num_frames=T,
            fps=fps,
            cache_dir=project_dir,
            mhr_vertices_opencv=mhr_v,
            stage1_npz=stage1_npz,
            progress_cb=lambda m: _emit("fit_body", 80.0, m),
        )
        asset, _ = solve_whole_body_unified(
            asset,
            obs,
            body=body,
            calibrate_silhouette_shape=True,
            steps=180 if fast_mode else 240,
            progress_cb=lambda m: _emit("fit_body", 82.0, m),
        )
    except Exception as exc:
        _emit("fit_body", 82.0, f"V2 统一联合求解跳过（回退纯 MHR 先验）: {str(exc)[:80]}")

    # --- Stage 3: Pure-MLX GNM Face fusion (runs in exact camera space before world odometry!) ---
    face_applied = False
    face_warn: str | None = None
    if fuse_face:
        _emit("face_fusion", 83.0, "正在叠加纯 MLX GNM Head 183 维面部塑形 + 383 维微表情 + 眼神...")
        try:
            ff_kw = (
                dict(num_identity_keyframes=min(3, max(1, T)), fitter_steps=200, gaze_stride=4)
                if fast_mode
                else dict(num_identity_keyframes=min(5, max(1, T)), fitter_steps=300, gaze_stride=2)
            )
            ff_steps = {"n": 0}

            def _ff_cb(msg: str) -> None:
                ff_steps["n"] += 1
                _emit("face_fusion", min(94.0, 83.5 + ff_steps["n"] * 1.4), f"GNM 面部融合: {msg}")

            asset, _ = fuse_gnm_face_into_motion_asset(asset, source_mp4, progress_cb=_ff_cb, **ff_kw)
            face_applied = True
            _emit("face_fusion", 94.5, "GNM 面部、微表情与眼神融合完成")
        except Exception as exc:
            face_warn = str(exc)
            _emit("face_fusion", 94.5, f"面部融合跳过（回退纯全身）: {face_warn[:80]}")

    # --- Stage 4a: Moving-Camera Optical-Flow Decoupling + Contact-Driven World Odometry ---
    cam_decoupled = False
    try:
        _emit("foot_lock", 95.0, "正在解耦镜头运动（背景光流机位陀螺 + 重力校平 + 世界里程计）...")
        asset, cam_rep = decouple_camera_motion(
            asset, source_mp4, body=body, progress_cb=lambda m: _emit("foot_lock", 96.2, m)
        )
        cam_decoupled = bool(cam_rep.get("applied"))
    except Exception as exc:
        _emit("foot_lock", 96.2, f"机位解耦跳过（回退相机系）: {str(exc)[:80]}")

    # --- Stage 4b: Save unlocked variant + Anti-Foot-Skate ground lock ---
    asset.save(unlocked_npz)
    foot_applied = False
    if foot_lock:
        _emit("foot_lock", 97.5, "正在执行脚底锁地抗滑步优化...")
        asset, _ = lock_foot_contacts(asset, body=body)
        foot_applied = True
    asset.save(final_npz)

    # Remove uploaded raw temp copy if stored inside project_dir as `_upload_raw.*`
    if raw_video.parent == project_dir and raw_video.name.startswith("_upload_raw"):
        try:
            raw_video.unlink(missing_ok=True)
        except Exception:
            pass

    elapsed_s = round(time.perf_counter() - t0, 1)
    project_meta = {
        "id": project_id,
        "name": name,
        "builtin": False,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source_filename": source_filename,
        "asset_path": str(final_npz),
        "unlocked_asset_path": str(unlocked_npz),
        "source_video": str(source_mp4),
        "thumb_path": str(thumb_jpg) if thumb_jpg.exists() else None,
        "num_frames": int(asset.num_frames),
        "fps": round(float(asset.fps), 2),
        "duration_s": round(float(asset.num_frames / max(asset.fps, 1e-3)), 2),
        "width": int(norm_info["width"]),
        "height": int(norm_info["height"]),
        "has_audio": bool(norm_info["has_audio"]),
        "has_face_fusion": face_applied,
        "face_warning": face_warn,
        "has_camera_decoupling": cam_decoupled,
        "has_foot_lock": foot_applied,
        "quality": quality,
        "build_seconds": elapsed_s,
        "metrics": asset.metrics,
    }
    tmp_meta = project_dir / "project.json.tmp"
    tmp_meta.write_text(json.dumps(project_meta, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp_meta.replace(meta_json)
    _emit("done", 100.0, f"项目「{name}」创建完成！共 {asset.num_frames} 帧，耗时 {elapsed_s:.1f}s")
    return project_meta


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Build a GNM Body Studio project from an uploaded video")
    p.add_argument("--raw-video", type=Path, required=True)
    p.add_argument("--project-dir", type=Path, required=True)
    p.add_argument("--project-id", type=str, required=True)
    p.add_argument("--name", type=str, required=True)
    p.add_argument("--source-filename", type=str, default="video.mp4")
    p.add_argument("--fps", type=float, default=30.0)
    p.add_argument("--start-sec", type=float, default=0.0)
    p.add_argument("--max-seconds", type=float, default=0.0)
    p.add_argument("--no-face", action="store_true")
    p.add_argument("--no-foot-lock", action="store_true")
    p.add_argument("--no-hand-refine", action="store_true")
    p.add_argument("--stage1-hand-refine", action="store_true", help="Enable legacy Stage 1 SAM3DHandRefiner (default off; superseded by V2.2 Apple Vision 42-joint hands)")
    p.add_argument("--quality", type=str, default="standard", choices=["standard", "fast"])
    p.add_argument("--mannequin-root", type=Path, default=DEFAULT_MANNEQUIN_ROOT)
    args = p.parse_args(argv)

    build_project(
        raw_video=args.raw_video,
        project_dir=args.project_dir,
        project_id=args.project_id,
        name=args.name,
        source_filename=args.source_filename,
        target_fps=args.fps if args.fps > 0 else None,
        start_sec=max(0.0, args.start_sec),
        max_seconds=args.max_seconds if args.max_seconds > 0 else None,
        fuse_face=not args.no_face,
        foot_lock=not args.no_foot_lock,
        hand_refine=bool(args.stage1_hand_refine and not args.no_hand_refine),
        quality=args.quality,
        mannequin_root=args.mannequin_root,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
