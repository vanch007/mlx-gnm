"""Unified Pure-MLX GNM Ecosystem 3D Motion Capture, Post-Editing & Blender Cycles CLI.

Examples:
  # 1. Fit cached MHR 3D meshes + GMR expressions -> 5-layer GNM Body asset + QA sheet + compare MP4
  mlx-gnm-mocap --mhr-npz meshes.npz --gmr-npz gmr.npz --video input.mp4 --out-dir outputs/demo

  # 2. Live 5-layer post-editing on an existing motion asset (zero re-fitting!)
  mlx-gnm-mocap --asset outputs/demo/motion_gnm_body.npz \\
      --edit-bones "legs=+0.18,spine=+0.06,shoulders=-0.10" \\
      --semantic-expr "HAPPY:0.5" --out-dir outputs/demo_edited --qa-only

  # 3. Export ControlNet-ready Clay + Camera-Space Normal + Depth passes
  mlx-gnm-mocap --asset outputs/demo/motion_gnm_body.npz --control-passes --out-dir outputs/demo
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np

from mlx_gnm.mocap import (
    GNMBodyMotionAsset,
    PLASTER_CORAL,
    PLASTER_IVORY,
    PLASTER_SLATE,
    export_bvh,
    export_fbx,
    export_glb,
    fit_mhr_sequence_to_gnm_body,
    fuse_gnm_face_into_motion_asset,
    lock_foot_contacts,
    mhr_to_gnm_world,
    render_gnm_compare_video,
    render_gnm_control_passes,
    render_gnm_post_edit_showcase,
    render_gnm_qa_sheet,
)
from mlx_gnm.shape import ExpressionSampler, GNMShapeMLX, JointRotationFrame


def _parse_kv_floats(spec: str | None) -> dict[str, float]:
    if not spec:
        return {}
    out: dict[str, float] = {}
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        sep = "=" if "=" in item else ":"
        if sep not in item:
            raise ValueError(f"Expected key=value or key:value pair, got {item!r}")
        k, v = item.split(sep, 1)
        out[k.strip()] = float(v.strip())
    return out


def _extract_camera_shifts_and_meta(
    mhr_verts: np.ndarray,
    mannequin_out_dir: Path | None,
    video_path: Path | None,
) -> tuple[dict, np.ndarray | None]:
    meta: dict = {}
    shifts: np.ndarray | None = None
    if mannequin_out_dir is not None:
        rj_path = mannequin_out_dir / "work" / "render_job.json"
        vdir = mannequin_out_dir / "work" / "verts"
        if rj_path.exists():
            rj = json.loads(rj_path.read_text())
            meta = {
                "width": int(rj["width"]),
                "height": int(rj["height"]),
                "sensor_fit": str(rj.get("sensor_fit", "VERTICAL")),
                "camera_angle": float(rj["camera_angle"]),
                "camera_location": list(rj["camera_location"]),
                "camera_look_at": list(rj["camera_look_at"]),
                "framing": str(rj.get("framing", "half")),
            }
        if vdir.exists():
            mhr_w = mhr_to_gnm_world(mhr_verts)
            T = mhr_verts.shape[0]
            arr = np.zeros((T, 3), dtype=np.float32)
            ok = True
            for i in range(T):
                vp = vdir / f"t0_{i:06d}.npy"
                if not vp.exists():
                    ok = False
                    break
                arr[i] = (np.load(vp) - mhr_w[i]).mean(axis=0)
            if ok:
                shifts = arr
    if video_path is not None:
        meta["source_video"] = str(video_path)
    return meta, shifts


def _run_mannequin_stage1(video_path: Path, stage_dir: Path, mannequin_root: Path) -> Path:
    py_exe = mannequin_root / ".venv" / "bin" / "python"
    script = mannequin_root / "run_mannequin.py"
    if not py_exe.exists() or not script.exists():
        raise FileNotFoundError(
            f"mlx-mannequin not found at {mannequin_root}. Pass --mhr-npz directly or set --mannequin-root."
        )
    cmd = [
        str(py_exe),
        str(script),
        "--input",
        str(video_path),
        "--output-dir",
        str(stage_dir),
        "--save-meshes",
        "--preview-only",
    ]
    print("[Stage 1] Running SAM 3D Body (MHR) via mlx-mannequin...", flush=True)
    res = subprocess.run(cmd)
    if res.returncode != 0:
        raise RuntimeError(f"mlx-mannequin failed with exit code {res.returncode}")
    matches = sorted((stage_dir / "meshes").glob("*_meshes.npz"))
    if not matches:
        raise FileNotFoundError(f"No *_meshes.npz produced under {stage_dir / 'meshes'}")
    return matches[0]


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Pure-MLX GNM Ecosystem 3D Mocap, Live 5-Layer Editor & Blender Cycles CLI")
    p.add_argument("--video", type=Path, default=None, help="Input RGB video (.mp4/.mov)")
    p.add_argument("--mhr-npz", type=Path, default=None, help="Pre-extracted MHR *_meshes.npz (skips Stage 1)")
    p.add_argument("--gmr-npz", type=Path, default=None, help="Optional GMR 383-dim facial expression cache (.npz)")
    p.add_argument("--asset", type=Path, default=None, help="Existing motion_gnm_body.npz (skips fitting)")
    p.add_argument("--mannequin-root", type=Path, default=Path(os.environ.get("MLX_MANNEQUIN_ROOT", str(Path.home() / "mlx-mannequin"))), help="Local mlx-mannequin root")
    p.add_argument("--out-dir", type=Path, required=True, help="Output directory")
    p.add_argument("--fps", type=float, default=30.0, help="Motion/output framerate")
    p.add_argument("--n-fit-verts", type=int, default=6144, help="Stratified 1-to-1 dense vertices used in MLX fitting")
    p.add_argument("--edit-bones", type=str, default=None, help='Analytical 61-dim bone deltas, e.g. "legs=+0.18,spine=+0.06"')
    p.add_argument("--body-scale", type=float, default=1.0, help="Multiplier on 100-dim surface body identity")
    p.add_argument("--expr-scale", type=float, default=1.0, help="Multiplier on 383-dim facial expressions")
    p.add_argument("--semantic-expr", type=str, default=None, help='Semantic CVAE expression blend, e.g. "HAPPY:0.5,SQUINT:0.2"')
    p.add_argument("--samples", type=int, default=10, help="Blender Cycles samples per frame")
    p.add_argument("--qa-only", action="store_true", help="Render 9-angle QA contact sheet only (skip full video)")
    p.add_argument("--fuse-gnm-face", action="store_true", help="Fuse high-precision GNM Head face identity (183) + eye gaze + expressions")
    p.add_argument("--foot-lock", action="store_true", help="Apply anti-foot-skate physical ground contact locking")
    p.add_argument("--export-bvh", action="store_true", help="Export 64-joint animated skeleton as .bvh (bakes 61-dim bone edits)")
    p.add_argument("--export-glb", action="store_true", help="Export rigged, skinned, animated glTF 2.0 .glb")
    p.add_argument("--export-fbx", action="store_true", help="Export Blender/UE5/Maya Binary .fbx (64 bones + 37K quads)")
    p.add_argument("--control-passes", action="store_true", help="Also export ControlNet Clay/Normal/Depth passes")
    p.add_argument("--post-edit-showcase", action="store_true", help="Also render 3-way 5-layer live post-edit showcase")
    p.add_argument("--no-render", action="store_true", help="Save edited/fitted .npz asset only without Blender")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    t0 = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    body = GNMShapeMLX.from_default_body(rotation_frame=JointRotationFrame.WORLD_ALIGNED)

    if args.asset is not None:
        asset = GNMBodyMotionAsset.load(args.asset)
        print(f"[Load] Loaded {asset.num_frames}-frame GNM Body asset from {args.asset}", flush=True)
    else:
        mhr_npz = args.mhr_npz
        mannequin_dir: Path | None = None
        if mhr_npz is None:
            if args.video is None:
                raise SystemExit("Provide one of --asset, --mhr-npz, or --video.")
            mannequin_dir = args.out_dir / "_stage1_mannequin"
            mhr_npz = _run_mannequin_stage1(args.video, mannequin_dir, args.mannequin_root)
        else:
            cand = mhr_npz.parent.parent
            if (cand / "work" / "render_job.json").exists():
                mannequin_dir = cand

        with np.load(mhr_npz) as md:
            mhr_v = md["track0_vertices"].astype(np.float32)

        expressions = None
        if args.gmr_npz is not None and args.gmr_npz.exists():
            with np.load(args.gmr_npz) as gd:
                key = "expression" if "expression" in gd.files else "expressions"
                expressions = gd[key].astype(np.float32)

        cam_meta, cam_shifts = _extract_camera_shifts_and_meta(mhr_v, mannequin_dir, args.video)
        res = fit_mhr_sequence_to_gnm_body(
            mhr_v,
            expressions=expressions,
            fps=args.fps,
            n_fit_verts=args.n_fit_verts,
            progress_cb=lambda msg: print(f"[Fit] {msg}", flush=True),
        )
        asset = GNMBodyMotionAsset(
            skeleton_pca_z=res.skeleton_pca_z,
            skeleton_scales=res.skeleton_scales,
            surface_identity=res.surface_identity,
            expression=res.expression,
            rotations=res.rotations,
            translation=res.translation,
            fps=args.fps,
            rotation_frame="world_aligned",
            camera_meta=cam_meta,
            camera_frame_shifts=cam_shifts,
            metrics=res.metrics,
        )

    if args.fuse_gnm_face:
        src_vid_f = args.video or (Path(asset.camera_meta["source_video"]) if asset.camera_meta.get("source_video") else None)
        if src_vid_f is None or not src_vid_f.exists():
            raise SystemExit("--fuse-gnm-face requires --video or an asset with a valid camera_meta.source_video.")
        asset, ff_report = fuse_gnm_face_into_motion_asset(
            asset, src_vid_f, progress_cb=lambda msg: print(f"[FaceFusion] {msg}", flush=True)
        )
        print(f"[FaceFusion] Done: {json.dumps(ff_report)}", flush=True)

    bone_deltas = _parse_kv_floats(args.edit_bones)
    if bone_deltas:
        asset = asset.with_bone_scales(body, bone_deltas)
        print(f"[Edit] Applied 61-dim bone scales: {bone_deltas}", flush=True)
    if abs(args.body_scale - 1.0) > 1e-6:
        asset = asset.with_surface_edit(body, body_scale=args.body_scale)
        print(f"[Edit] Scaled surface body identity by {args.body_scale:.2f}x", flush=True)
    sem_weights = _parse_kv_floats(args.semantic_expr)
    sem_add = None
    if sem_weights:
        sampler = ExpressionSampler()
        sem_add = sampler.blend(sem_weights)[0]
        print(f"[Edit] Blended semantic CVAE expression: {sem_weights}", flush=True)
    if abs(args.expr_scale - 1.0) > 1e-6 or sem_add is not None:
        asset = asset.with_expression_edit(scale=args.expr_scale, additive=sem_add)

    if args.foot_lock:
        asset, fc_rep = lock_foot_contacts(asset, body=body, progress_cb=lambda msg: print(f"[FootLock] {msg}", flush=True))

    asset_path = asset.save(args.out_dir / "motion_gnm_body.npz")
    print(f"[Save] {asset_path} ({asset_path.stat().st_size / (1024**2):.2f} MB)", flush=True)

    exp_dir = args.out_dir / "exports"
    if args.export_bvh:
        bp = export_bvh(asset, exp_dir / "gnm_body_dance.bvh", body=body)
        print(f"[Export] BVH: {bp} ({bp.stat().st_size / 1024:.1f} KB)", flush=True)
    if args.export_glb:
        gp = export_glb(asset, exp_dir / "gnm_body_dance.glb", body=body)
        print(f"[Export] GLB: {gp} ({gp.stat().st_size / (1024**2):.2f} MB)", flush=True)
    if args.export_fbx:
        fp = export_fbx(asset, exp_dir / "gnm_body_dance.fbx", body=body)
        print(f"[Export] FBX: {fp} ({fp.stat().st_size / (1024**2):.2f} MB)", flush=True)

    if args.no_render:
        print(f"Done in {time.perf_counter() - t0:.1f}s.")
        return 0

    T = asset.num_frames
    qa_frames = (0, T // 2, T - 1) if T >= 3 else tuple(range(T))
    qa_path = render_gnm_qa_sheet(asset, args.out_dir, frame_indices=qa_frames, samples=min(args.samples, 8), body=body)
    print(f"[Render] QA 9-angle sheet: {qa_path}", flush=True)

    if args.control_passes:
        ctrl_path = render_gnm_control_passes(
            asset, args.out_dir, frame_indices=qa_frames, samples=min(args.samples, 8), body=body
        )
        print(f"[Render] ControlNet passes: {ctrl_path}", flush=True)

    src_vid = args.video or (Path(asset.camera_meta["source_video"]) if asset.camera_meta.get("source_video") else None)
    if not args.qa_only and src_vid is not None and src_vid.exists():
        cmp_mp4, clay_mp4, prev_png = render_gnm_compare_video(
            asset, src_vid, args.out_dir, samples=args.samples, body=body
        )
        print(f"[Render] Compare MP4: {cmp_mp4}\n[Render] Clay MP4: {clay_mp4}\n[Render] Preview: {prev_png}", flush=True)

    if args.post_edit_showcase:
        sampler = ExpressionSampler()
        happy_add = 0.55 * sampler.blend({"HAPPY": 0.7, "SMILE_WIDE": 0.3})[0]
        v_tall = asset.with_bone_scales(body, {"legs": 0.20, "spine": 0.08, "shoulders": -0.12})
        b_delta = np.zeros((100,), dtype=np.float32)
        b_delta[0] = 2.4
        b_delta[1] = -1.2
        v_build = asset.with_surface_edit(body, body_scale=1.0, body_delta=b_delta)
        v_build = v_build.with_expression_edit(scale=1.35, additive=happy_add)
        variants = [
            ("1. Fitted GNM Body (Original)", asset, PLASTER_IVORY),
            ("2. 61-dim Bones (+20% Legs, +8% Spine, -12% Shldr)", v_tall, PLASTER_CORAL),
            ("3. 291-dim Surface Build + 383-dim Semantic Smile", v_build, PLASTER_SLATE),
        ]
        show_mp4, show_png = render_gnm_post_edit_showcase(
            variants,
            args.out_dir,
            samples=min(args.samples, 6),
            fps=asset.fps,
            audio_source=src_vid,
            body=body,
        )
        print(f"[Render] Post-edit showcase: {show_mp4} & {show_png}", flush=True)

    print(f"All complete in {time.perf_counter() - t0:.1f}s.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
