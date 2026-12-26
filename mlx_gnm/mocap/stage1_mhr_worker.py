#!/usr/bin/env python3
"""Lean Stage 1 MHR 3D Body + Hand extraction worker (runs inside mlx-mannequin venv).

Produces a compact `stage1_mhr.npz` containing:
  - `track0_vertices`: (T, 18439, 3) stabilized MHR mesh vertices in OpenCV camera coords
  - `track0_bboxes`:   (T, 4) stabilized primary person bounding boxes in OpenCV pixels
  - `blender_mean`:    (T, 3) per-frame mean of Blender-space vertices (for exact camera shifts)
  - `camera_meta_json`: JSON string with `width`, `height`, `sensor_fit`, `camera_angle`,
                        `camera_location`, `camera_look_at`, `framing`, `fps`

Uses `FastSAM3DBodyEngine` (fused FP16 DINOv3-H+ backbone + compiled mini-batch decoder +
zero-CPU-sync BFS depth-batched FK & dense 4-weight GPU LBS + 462-vertex keypoint subset)
with zero-disk `cv2.VideoCapture` streaming and background-threaded Vision person detection
so Stage 1 runs ~5x faster (~180 ms/f vs ~915 ms/f) with < 0.1 mm 3D parity.
"""

from __future__ import annotations

import argparse
import json
import os
import queue
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np


def _emit(stage: str, pct: float, msg: str, **extra) -> None:
    payload = {"stage": stage, "pct": round(float(pct), 2), "msg": msg, **extra}
    print(f"PROGRESS {json.dumps(payload, ensure_ascii=False)}", flush=True)


def _box_iou(a: list[float], b: list[float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    area_a = max(1.0, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1.0, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / (area_a + area_b - inter)


def _pick_primary_box(dets: list[list[float]], prev_box: list[float] | None) -> list[float] | None:
    if not dets:
        return None
    if prev_box is not None:
        best_iou, best_d = max(((_box_iou(prev_box, d), d) for d in dets), key=lambda t: t[0])
        if best_iou >= 0.12:
            return [float(v) for v in best_d]
    # On camera jump-cuts (IoU < 0.12) or frame 0, immediately pick the largest prominent person.
    best_d = max(dets, key=lambda d: max(1.0, (d[2] - d[0]) * (d[3] - d[1])))
    return [float(v) for v in best_d]


def _compute_stream_dims(src_w: int, src_h: int, max_side: int | None) -> tuple[int, int, float]:
    if not max_side:
        return src_w, src_h, 1.0
    scale = min(1.0, float(max_side) / float(max(src_h, src_w)))
    if scale < 0.999:
        return int(round(src_w * scale)), int(round(src_h * scale)), scale
    return src_w, src_h, 1.0


def _iter_video_rgb_frames(
    video_path: Path,
    *,
    fps: float | None,
    max_frames: int | None,
    max_side: int | None,
    meta_fps: float,
):
    """Yield `(frame_idx, rgb_uint8)` matching `mannequin_mlx.preprocess.extract_frames` bit-for-bit."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    try:
        src_fps = cap.get(cv2.CAP_PROP_FPS) or meta_fps or 25.0
        target_fps = float(fps) if fps and fps > 0 else float(src_fps)
        step = max(src_fps / target_fps, 1.0)
        next_keep = 0.0
        kept = 0
        src_index = 0
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            if src_index + 1e-6 >= next_keep:
                if max_side:
                    fh, fw = bgr.shape[:2]
                    scale = min(1.0, float(max_side) / float(max(fh, fw)))
                    if scale < 0.999:
                        bgr = cv2.resize(
                            bgr,
                            (int(round(fw * scale)), int(round(fh * scale))),
                            interpolation=cv2.INTER_AREA,
                        )
                yield kept, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                kept += 1
                next_keep += step
                if max_frames and kept >= max_frames:
                    break
            src_index += 1
    finally:
        cap.release()


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Stage 1 SAM 3D Body (MHR) extraction worker for mlx-gnm studio")
    p.add_argument("--video", type=Path, required=True, help="Normalized CFR input video (.mp4)")
    p.add_argument("--out-npz", type=Path, required=True, help="Output stage1_mhr.npz path")
    p.add_argument("--mannequin-root", type=Path, default=Path(os.environ.get("MLX_MANNEQUIN_ROOT", str(Path.home() / "mlx-mannequin"))))
    p.add_argument("--fps", type=float, default=None, help="Inference FPS (default: match source CFR video)")
    p.add_argument("--max-frames", type=int, default=None)
    p.add_argument("--max-side", type=int, default=960)
    p.add_argument("--detector", type=str, default="auto")
    p.add_argument("--no-hand-refine", action="store_true")
    p.add_argument("--batch-size", type=int, default=4, help="Mini-batch size for compiled MLX inference")
    p.add_argument("--backbone-dtype", type=str, default="fp16", choices=["fp16", "bf16"])
    p.add_argument("--legacy-uncompiled", action="store_true", help="Disable FastSAM3DBodyEngine fallback")
    args = p.parse_args(argv)

    root = args.mannequin_root.resolve()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    worker_dir = Path(__file__).resolve().parent
    gnm_repo_root = worker_dir.parent.parent
    if str(gnm_repo_root) not in sys.path:
        sys.path.insert(0, str(gnm_repo_root))

    from mannequin_mlx.camera import (
        adaptive_camera_offset,
        blender_camera_angle,
        default_intrinsics,
        opencv_cam_to_blender,
        project_points,
        weak_perspective_to_cam_t,
    )
    from mannequin_mlx.detect import PersonDetector
    from mannequin_mlx.hand_refiner import SAM3DHandRefiner
    from mannequin_mlx.infer import SAM3DBodyMLX, resolve_model_dir
    from mannequin_mlx.pipeline import _stabilize_track
    from mannequin_mlx.preprocess import probe_video
    from mannequin_mlx.stabilize import (
        apply_locked_params,
        detect_framing_mode,
        framing_from_bboxes,
        resample_sequence_pchip,
        zero_phase_one_euro,
    )
    from mlx_vlm.models.sam3d_body.batch_prep import get_cliff_condition, prepare_image

    t0 = time.perf_counter()
    source = probe_video(args.video)
    src_w, src_h = int(source["width"]), int(source["height"])
    width, height, _ = _compute_stream_dims(src_w, src_h, args.max_side)
    src_fps = float(source["fps"] or 30.0)
    infer_fps = float(args.fps) if args.fps and args.fps > 0 else src_fps
    target_fps = src_fps if args.fps is None else max(infer_fps, src_fps)

    # Estimate total frames from probed stream for accurate live progress bars
    nb_est = int(source.get("nb_frames") or 0)
    if nb_est <= 0 and float(source.get("duration") or 0.0) > 0:
        nb_est = int(round(float(source["duration"]) * src_fps))
    step_est = max(src_fps / infer_fps, 1.0)
    n_frames_est = max(1, int(round(nb_est / step_est))) if nb_est > 0 else 1
    if args.max_frames:
        n_frames_est = min(n_frames_est, int(args.max_frames))

    cam_int = default_intrinsics(height, width)
    focal = float(cam_int[0, 0])

    _emit("stage1_load", 0.04, f"加载 SAM 3D Body MLX 模型 ({width}×{height}, 预计 {n_frames_est} 帧)...")
    model_dir = resolve_model_dir(None)
    engine = SAM3DBodyMLX(model_dir)
    hand_refiner = None if args.no_hand_refine else SAM3DHandRefiner(engine.model, model_dir)

    use_fast = (hand_refiner is None) and (not args.legacy_uncompiled)
    fast_engine = None
    if use_fast:
        from mlx_gnm.mocap.fast_sam3d_mlx import FastSAM3DBodyEngine

        fast_engine = FastSAM3DBodyEngine(
            engine.model,
            batch_size=max(1, int(args.batch_size)),
            backbone_dtype=args.backbone_dtype,
        )

    records: list[dict] = []
    infer_times: list[float] = []
    hands_refined_total = 0
    n_frames = 0

    if use_fast and fast_engine is not None:
        # Overlap CPU video decode + Apple Vision person detection + warpAffine with MLX GPU batches!
        img_size_cfg = engine.predictor.config.image_size
        img_mean_cfg = engine.predictor.config.image_mean
        img_std_cfg = engine.predictor.config.image_std
        bsz = fast_engine.batch_size
        batch_q: queue.Queue = queue.Queue(maxsize=3)
        prod_err: list[BaseException] = []
        total_seen = {"n": 0}

        def _producer() -> None:
            try:
                try:
                    import objc  # noqa: F401
                except Exception:
                    objc = None  # type: ignore[assignment]

                person_detector = PersonDetector(args.detector)
                prev_bbox: list[float] | None = None
                buf_idxs: list[int] = []
                buf_imgs: list[np.ndarray] = []
                buf_boxes: list[list[float]] = []
                buf_cliffs: list[np.ndarray] = []

                for idx, rgb in _iter_video_rgb_frames(
                    args.video,
                    fps=args.fps,
                    max_frames=args.max_frames,
                    max_side=args.max_side,
                    meta_fps=src_fps,
                ):
                    total_seen["n"] = idx + 1
                    if objc is not None:
                        with objc.autorelease_pool():
                            detections = person_detector.detect(rgb)
                    else:
                        detections = person_detector.detect(rgb)
                    bbox = _pick_primary_box(detections, prev_bbox)
                    if bbox is None:
                        continue
                    prev_bbox = bbox
                    proc = prepare_image(
                        rgb, bbox, image_size=img_size_cfg, mean=img_mean_cfg, std=img_std_cfg
                    )
                    cliff = get_cliff_condition(bbox, (height, width), focal_length=focal)
                    buf_idxs.append(idx)
                    buf_imgs.append(proc[0])
                    buf_boxes.append(bbox)
                    buf_cliffs.append(cliff)
                    if len(buf_idxs) >= bsz:
                        batch_q.put(
                            (
                                buf_idxs,
                                np.stack(buf_imgs, axis=0),
                                np.asarray(buf_boxes, dtype=np.float32),
                                np.stack(buf_cliffs, axis=0),
                            )
                        )
                        buf_idxs, buf_imgs, buf_boxes, buf_cliffs = [], [], [], []
                if buf_idxs:
                    batch_q.put(
                        (
                            buf_idxs,
                            np.stack(buf_imgs, axis=0),
                            np.asarray(buf_boxes, dtype=np.float32),
                            np.stack(buf_cliffs, axis=0),
                        )
                    )
            except BaseException as exc:
                prod_err.append(exc)
            finally:
                batch_q.put(None)

        t_prod = threading.Thread(target=_producer, daemon=True)
        t_prod.start()

        processed_frames = 0
        while True:
            item = batch_q.get()
            if item is None:
                break
            b_idxs, b_imgs, b_boxes, b_cliffs = item
            ts = time.perf_counter()
            out = fast_engine.predict_batch(b_imgs, b_boxes, b_cliffs, (height, width), cam_int)
            dt_per_f = (time.perf_counter() - ts) / max(1, len(b_idxs))
            infer_times.extend([dt_per_f] * len(b_idxs))

            for k, f_idx in enumerate(b_idxs):
                mp_k = out["pred_model_params"][k].reshape(204)
                records.append(
                    {
                        "frame": f_idx,
                        "bbox": b_boxes[k].astype(np.float32),
                        "camera": out["pred_camera"][k].reshape(3),
                        "shape": out["pred_shape"][k].reshape(45),
                        "scales": mp_k[136:204].copy(),
                        "model_params": mp_k,
                        "joints": out["pred_joint_coords"][k],
                    }
                )
            processed_frames = b_idxs[-1] + 1
            denom = max(n_frames_est, processed_frames)
            avg_ms = float(np.mean(infer_times[-16:]) * 1000.0) if infer_times else 0.0
            frac = 0.08 + 0.80 * (processed_frames / max(1, denom))
            _emit(
                "stage1_infer",
                frac,
                f"SAM 3D Body MLX [{args.backbone_dtype.upper()} B={bsz}] {processed_frames}/{denom} 帧 ({avg_ms:.0f} ms/帧)",
                frame=processed_frames,
                total=denom,
            )

        t_prod.join()
        if prod_err:
            raise prod_err[0]
        n_frames = total_seen["n"]
    else:
        person_detector = PersonDetector(args.detector)
        prev_bbox = None
        for idx, rgb in _iter_video_rgb_frames(
            args.video,
            fps=args.fps,
            max_frames=args.max_frames,
            max_side=args.max_side,
            meta_fps=src_fps,
        ):
            n_frames = idx + 1
            detections = person_detector.detect(rgb)
            bbox = _pick_primary_box(detections, prev_bbox)
            if bbox is not None:
                prev_bbox = bbox
                ts = time.perf_counter()
                pred = engine.predict(rgb, bbox, cam_int=cam_int)
                model_params = pred["pred_model_params"]
                if hand_refiner is not None:
                    cam_t, _ = weak_perspective_to_cam_t(pred["pred_camera"], pred["bbox"], width, height, focal)
                    kps2d = project_points(pred["pred_keypoints_3d"], cam_t, focal, width, height)
                    model_params, n_ref = hand_refiner.refine_frame(
                        rgb,
                        model_params,
                        kps2d[62],
                        kps2d[41],
                        cam_int,
                        shape_params=pred["pred_shape"],
                        base_kps2d=kps2d,
                        cam_t=cam_t,
                        engine=engine,
                    )
                    hands_refined_total += n_ref
                infer_times.append(time.perf_counter() - ts)
                records.append(
                    {
                        "frame": idx,
                        "bbox": np.asarray(pred["bbox"], dtype=np.float32),
                        "camera": pred["pred_camera"],
                        "shape": pred["pred_shape"],
                        "scales": pred["pred_scales"],
                        "model_params": model_params,
                        "joints": pred["pred_joint_coords"],
                    }
                )
            if (idx + 1) % 3 == 0 or idx == 0:
                denom = max(n_frames_est, n_frames)
                avg_ms = float(np.mean(infer_times[-10:]) * 1000.0) if infer_times else 0.0
                frac = 0.08 + 0.80 * (n_frames / max(1, denom))
                _emit(
                    "stage1_infer",
                    frac,
                    f"SAM 3D Body 推理 {n_frames}/{denom} 帧 ({avg_ms:.0f} ms/帧)",
                    frame=n_frames,
                    total=denom,
                )

    if n_frames == 0 or not records:
        raise RuntimeError("视频中未检测到有效人体目标，请确认画面中人物清晰可见。")

    _emit("stage1_stabilize", 0.91, f"时序稳定化与 GPU 批量重蒙皮 (命中 {len(records)}/{n_frames} 帧)...")
    records = sorted(records, key=lambda item: item["frame"])
    hand_idxs = (
        np.concatenate([hand_refiner.hand_joint_idxs_left, hand_refiner.hand_joint_idxs_right])
        if hand_refiner is not None
        else None
    )
    packed = _stabilize_track(records, infer_fps, hand_idxs=hand_idxs)

    # Interpolate any missing frames so T matches full video frame count cleanly!
    rec_ids = np.array([r["frame"] for r in records], dtype=np.float32)
    all_ids = np.arange(n_frames, dtype=np.float32)
    mp = packed["model_params"]
    cams = packed["cameras"]
    bxs = packed["bboxes"]
    if len(rec_ids) < n_frames:
        mp = np.stack([np.interp(all_ids, rec_ids, mp[:, c]) for c in range(mp.shape[1])], axis=-1).astype(np.float32)
        mp = apply_locked_params(mp, packed["locked_scales"])
        cams = np.stack([np.interp(all_ids, rec_ids, cams[:, c]) for c in range(cams.shape[1])], axis=-1).astype(np.float32)
        bxs = np.stack([np.interp(all_ids, rec_ids, bxs[:, c]) for c in range(bxs.shape[1])], axis=-1).astype(np.float32)

    out_fps = infer_fps
    if args.fps is not None and abs(target_fps - infer_fps) > 0.25 and mp.shape[0] >= 2:
        mp = resample_sequence_pchip(mp, infer_fps, target_fps)
        mp = apply_locked_params(mp, packed["locked_scales"])
        cams = resample_sequence_pchip(cams, infer_fps, target_fps)
        bxs = resample_sequence_pchip(bxs, infer_fps, target_fps)
        out_fps = target_fps

    T_out = mp.shape[0]
    if fast_engine is not None:
        verts_raw, kps_raw = fast_engine.reskin_sequence(packed["locked_shape"], mp, chunk_size=64)
    else:
        zero_expr = np.zeros((72,), dtype=np.float32)
        verts_list, kps_list = [], []
        for i in range(T_out):
            rebuilt = engine.reskin(packed["locked_shape"], mp[i], expr_params=zero_expr)
            verts_list.append(rebuilt["pred_vertices"])
            kps_list.append(rebuilt["pred_keypoints_3d"])
        verts_raw = np.stack(verts_list)
        kps_raw = np.stack(kps_list)

    verts = zero_phase_one_euro(verts_raw, freq=out_fps, min_cutoff=6.5, beta=0.85).astype(np.float32)
    kps = zero_phase_one_euro(kps_raw, freq=out_fps, min_cutoff=6.5, beta=0.85).astype(np.float32)

    projected = []
    blender_means = np.zeros((T_out, 3), dtype=np.float32)
    cam_t_all = np.zeros((T_out, 3), dtype=np.float32)
    blender_verts_all = np.empty_like(verts)
    for i in range(T_out):
        cam_t, _ = weak_perspective_to_cam_t(cams[i], bxs[i], width, height, focal)
        cam_t_all[i] = cam_t
        projected.append(project_points(kps[i], cam_t, focal, width, height))
        bv = opencv_cam_to_blender(verts[i], cam_t)
        blender_verts_all[i] = bv
        blender_means[i] = bv.mean(axis=0)
    projected = np.stack(projected)
    cam_shifts_all = np.stack([cam_t_all[:, 0], -cam_t_all[:, 1], -cam_t_all[:, 2]], axis=-1).astype(np.float32)

    framing = framing_from_bboxes(bxs, height)
    if framing == "full":
        framing = detect_framing_mode(projected, width, height)
    sensor_fit, angle = blender_camera_angle(focal, width, height)
    camera_z = float(adaptive_camera_offset(blender_verts_all, focal, width, height, framing))

    camera_meta = {
        "width": width,
        "height": height,
        "focal": float(focal),
        "sensor_fit": sensor_fit,
        "camera_angle": float(angle),
        "camera_location": [0.0, 0.0, camera_z],
        "camera_look_at": [0.0, 0.0, -1.0],
        "framing": str(framing),
        "fps": float(out_fps),
        "stage1_seconds": round(time.perf_counter() - t0, 2),
        "stage1_engine": f"fast_sam3d_{args.backbone_dtype}_b{args.batch_size}" if use_fast else "legacy",
        "hands_refined": int(hands_refined_total),
    }

    args.out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out_npz,
        track0_vertices=verts,
        track0_bboxes=bxs.astype(np.float32),
        blender_mean=blender_means,
        cam_t=cam_t_all,
        cam_shifts=cam_shifts_all,
        pred_keypoints_3d=kps,
        camera_meta_json=np.array(json.dumps(camera_meta)),
    )
    _emit(
        "stage1_done",
        1.0,
        f"Stage 1 完成 ({T_out} 帧 @ {out_fps:.1f} fps, 用时 {time.perf_counter() - t0:.1f}s)",
        frames=T_out,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
