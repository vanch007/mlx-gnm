"""Pure-MLX parametric GNM Body character library & single-photo avatar creator.

Stores reusable 3D driven characters under `outputs/studio_avatars/<avatar_id>/`:
  - `identity.npz`: `skeleton_pca_z (61,)`, `skeleton_scales (61,)`, `surface_identity (291,)`
  - `avatar.json`:  metadata (`id`, `name`, `category`, `height_cm`, `gender`, `face_rmse_px`, ...)
  - `thumb.jpg`:    `360×360` portrait thumbnail

Also lists cross-project personas (`proj:<project_id>`) directly from `StudioProjectManager`
so any imported video's fitted body & face can drive any other dance in real time.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import mlx.core as mx
import numpy as np

from mlx_gnm.fitter import MLXFitter, StageConfig, project_pinhole, warmup_cosine_schedule
from mlx_gnm.mocap.editor import GNMBodyMotionAsset
from mlx_gnm.mocap.face_fusion import project_gnm_head_identity_to_body
from mlx_gnm.mocap.retarget import fit_mhr_sequence_to_gnm_body
from mlx_gnm.mocap.sculpt_basis import build_localized_body_sculpt_basis
from mlx_gnm.models.glr_mlx import compute_roi_from_box, extract_roi_image
from mlx_gnm.pipeline import GNMPipeline, _crop_intrinsics, _default_pinhole_intrinsics
from mlx_gnm.shape import GNMShapeMLX, IdentitySampler, JointRotationFrame

DEFAULT_AVATARS_DIR = Path(__file__).resolve().parents[2] / "outputs" / "studio_avatars"
DEFAULT_MANNEQUIN_ROOT = Path(os.environ.get("MLX_MANNEQUIN_ROOT", str(Path.home() / "mlx-mannequin")))
DEFAULT_MUSK_PHOTO = DEFAULT_AVATARS_DIR / "_sources" / "elon_musk_standing_crop.jpg"
DEFAULT_MUSK_VIDEO = Path(__file__).resolve().parents[2] / "benchmarks" / "musk_input.mp4"
_SAFE_ID_RE = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")
ALLOWED_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def _clean_name(raw: str | None, fallback: str = "自定义角色") -> str:
    txt = re.sub(r"[\r\n\t]+", " ", (raw or "").strip())[:48].strip()
    return txt or fallback


def _slug_id(prefix: str = "av") -> str:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    return f"{prefix}_{ts}_{uuid.uuid4().hex[:4]}"


def _detect_face_box_rgb(img_rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, bool]:
    """Return `(center_xy, size_xy, detected)` using OpenCV Haar cascade in upper image region."""
    h, w = img_rgb.shape[:2]
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    casc_dir = Path(cv2.data.haarcascades)
    best: tuple[int, int, int, int] | None = None
    best_score = -1.0
    for cname in ("haarcascade_frontalface_default.xml", "haarcascade_frontalface_alt2.xml"):
        cpath = casc_dir / cname
        if not cpath.exists():
            continue
        det = cv2.CascadeClassifier(str(cpath))
        faces = det.detectMultiScale(
            gray,
            scaleFactor=1.08,
            minNeighbors=4,
            minSize=(max(28, int(min(w, h) * 0.05)), max(28, int(min(w, h) * 0.05))),
        )
        for (fx, fy, fw, fh) in faces:
            cy = fy + 0.5 * fh
            cx = fx + 0.5 * fw
            # Prefer larger faces located in upper 70% and near horizontal center
            center_pen = 1.0 - 0.35 * abs(cx / max(w, 1) - 0.5) * 2.0
            top_bonus = 1.15 if cy < h * 0.65 else 0.75
            score = float(fw * fh) * center_pen * top_bonus
            if score > best_score:
                best_score = score
                best = (int(fx), int(fy), int(fw), int(fh))
        if best is not None:
            break
    if best is None:
        side = float(min(w, h) * 0.42)
        return (
            np.array([w * 0.5, h * 0.28], dtype=np.float32),
            np.array([side, side], dtype=np.float32),
            False,
        )
    fx, fy, fw, fh = best
    side = float(max(fw, fh) * 1.38)
    cx = float(fx + 0.5 * fw)
    cy = float(fy + 0.52 * fh)
    return (
        np.array([cx, cy], dtype=np.float32),
        np.array([side, side], dtype=np.float32),
        True,
    )


def _box_from_landmarks(lm2d: np.ndarray, img_w: int, img_h: int, pad: float = 1.28) -> tuple[np.ndarray, np.ndarray]:
    valid = np.isfinite(lm2d).all(axis=1)
    pts = lm2d[valid]
    if len(pts) < 10:
        s = float(min(img_w, img_h) * 0.5)
        return np.array([img_w * 0.5, img_h * 0.42], np.float32), np.array([s, s], np.float32)
    x0, y0 = np.percentile(pts, 1.5, axis=0)
    x1, y1 = np.percentile(pts, 98.5, axis=0)
    side = float(max(x1 - x0, y1 - y0, 32.0) * pad)
    cx = float(np.clip(0.5 * (x0 + x1), 0.1 * side, img_w - 0.1 * side))
    cy = float(np.clip(0.5 * (y0 + y1), 0.1 * side, img_h - 0.1 * side))
    return np.array([cx, cy], np.float32), np.array([side, side], np.float32)


def _save_face_thumbnail(img_rgb: np.ndarray, center: np.ndarray, size: np.ndarray, out_jpg: Path) -> None:
    h, w = img_rgb.shape[:2]
    side = float(max(size[0], size[1]) * 1.55)
    cx, cy = float(center[0]), float(center[1])
    x0 = int(max(0, round(cx - side * 0.5)))
    y0 = int(max(0, round(cy - side * 0.48)))
    x1 = int(min(w, round(cx + side * 0.5)))
    y1 = int(min(h, round(cy + side * 0.58)))
    crop = img_rgb[y0:y1, x0:x1]
    if crop.size == 0:
        crop = img_rgb
    ch, cw = crop.shape[:2]
    sq = max(ch, cw)
    canvas = np.full((sq, sq, 3), 240, dtype=np.uint8)
    oy, ox = (sq - ch) // 2, (sq - cw) // 2
    canvas[oy : oy + ch, ox : ox + cw] = crop
    thumb = cv2.resize(canvas, (360, 360), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(out_jpg), cv2.cvtColor(thumb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])


def _render_mesh_bust_thumbnail(
    body: GNMShapeMLX,
    ident_352: np.ndarray,
    out_jpg: Path,
    *,
    tint_rgb: tuple[int, int, int] = (56, 178, 232),
    bg_rgb: tuple[int, int, int] = (238, 244, 250),
) -> None:
    """Fast vectorized bust-portrait thumbnail directly from the parametric 3D GNM mesh."""
    v_mx = body.vertex_positions_bind_pose(mx.array(ident_352, mx.float32), mx.zeros((383,), mx.float32))
    v = np.asarray(v_mx, dtype=np.float32)
    n = np.asarray(body.compute_vertex_normals(v_mx), dtype=np.float32)
    vh = v[body.vertex_group_mask("head")]
    y_top = float(vh[:, 1].max()) + 0.03
    y_bot = float(vh[:, 1].min()) - 0.14
    y_mid = 0.5 * (y_top + y_bot)
    half_h = max(0.20, 0.55 * (y_top - y_bot))

    l1 = np.array([0.38, 0.45, 0.81], dtype=np.float32)
    l2 = np.array([-0.55, 0.25, 0.79], dtype=np.float32)
    diff = 0.36 + 0.50 * np.clip(n @ l1, 0.0, 1.0) + 0.22 * np.clip(n @ l2, 0.0, 1.0)
    spec = (np.clip(n @ l1, 0.0, 1.0) ** 18) * 0.16
    shade = np.clip(diff + spec, 0.0, 1.15)[:, None]

    base_col = np.repeat(np.array(tint_rgb, dtype=np.float32)[None, :], len(v), axis=0)
    base_col[body.vertex_group_mask("scleras")] = np.array([245.0, 247.0, 250.0], dtype=np.float32)
    base_col[body.vertex_group_mask("irises") | body.vertex_group_mask("pupils")] = np.array([28.0, 36.0, 48.0], dtype=np.float32)
    v_cols = np.clip(base_col * shade, 0, 255).astype(np.float32)

    ext_mask = body.vertex_group_mask("skin_exterior") | body.vertex_group_mask("eye_interiors") | body.vertex_group_mask("teeth")
    tris = np.asarray(body.triangles, dtype=np.int32)
    keep_tri = ext_mask[tris].all(axis=1)
    tris = tris[keep_tri]
    t_pts = v[tris]  # (T, 3, 3)
    in_view = (t_pts[:, :, 1].max(axis=1) >= y_bot - 0.12) & (t_pts[:, :, 1].min(axis=1) <= y_top + 0.08)
    tris = tris[in_view]
    t_pts = t_pts[in_view]
    # Backface cull via screen-space signed area / average Z normal
    e1 = t_pts[:, 1] - t_pts[:, 0]
    e2 = t_pts[:, 2] - t_pts[:, 0]
    fn = np.cross(e1, e2)
    front = fn[:, 2] > -1e-7
    tris = tris[front]
    t_pts = t_pts[front]
    t_z = t_pts[:, :, 2].mean(axis=1)
    t_col = v_cols[tris].mean(axis=1).astype(np.uint8)

    size = 360
    canvas = np.full((size, size, 3), bg_rgb, dtype=np.uint8)
    order = np.argsort(t_z)
    px = np.round(((t_pts[:, :, 0] / half_h) * 0.5 + 0.5) * size).astype(np.int32)
    py = np.round((0.5 - ((t_pts[:, :, 1] - y_mid) / half_h) * 0.5) * size).astype(np.int32)
    for ti in order.tolist():
        poly = np.stack([px[ti], py[ti]], axis=-1)
        c = t_col[ti]
        cv2.fillConvexPoly(canvas, poly, (int(c[2]), int(c[1]), int(c[0])), lineType=cv2.LINE_AA)
    cv2.imwrite(str(out_jpg), canvas, [cv2.IMWRITE_JPEG_QUALITY, 92])


def _base_body_for_gender(
    body: GNMShapeMLX,
    sculpt_pca: dict[str, np.ndarray],
    gender: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return anatomical `(z_skel, skel_scales, surf_291)` base for gender fallback or presets."""
    k_skel = len(body.identity_region_slices()["skel"])
    b_sl = body.identity_region_slices()
    z_skel = np.zeros((k_skel,), dtype=np.float32)
    surf = np.zeros((body.identity_dim - k_skel,), dtype=np.float32)
    b_idx = b_sl["body"] - k_skel
    g = str(gender or "auto").lower()
    if g == "male":
        z_skel[0] = 1.45
        z_skel[2] = 1.35
        surf[b_idx[0]] = 0.55
        if "chest" in sculpt_pca:
            surf[b_idx] += -1.05 * sculpt_pca["chest"]
    elif g == "female":
        z_skel[0] = -0.35
        z_skel[2] = -0.85
        surf[b_idx[0]] = -0.35
    skel_scales = np.asarray(body.sample_skeletal_identity(mx.array(z_skel)), dtype=np.float32)
    return z_skel, skel_scales, surf


def _fit_single_photo_body_mhr(
    photo_path: Path,
    mannequin_root: Path = DEFAULT_MANNEQUIN_ROOT,
) -> tuple[np.ndarray | None, float]:
    """Run SAM 3D Body MLX on 1 photo inside mlx-mannequin venv; returns `(mhr_verts_1f, box_h_ratio)`."""
    py_exe = mannequin_root / ".venv" / "bin" / "python"
    if not py_exe.exists():
        return None, 0.0
    code = (
        "import json, sys, cv2, numpy as np\n"
        f"sys.path.insert(0, {str(mannequin_root)!r})\n"
        "from mannequin_mlx.camera import default_intrinsics\n"
        "from mannequin_mlx.detect import PersonDetector\n"
        "from mannequin_mlx.infer import SAM3DBodyMLX, resolve_model_dir\n"
        f"bgr = cv2.imread({str(photo_path)!r})\n"
        "assert bgr is not None\n"
        "h, w = bgr.shape[:2]\n"
        "sc = min(1.0, 960.0 / max(h, w))\n"
        "if sc < 0.999: bgr = cv2.resize(bgr, (int(round(w*sc)), int(round(h*sc))), interpolation=cv2.INTER_AREA)\n"
        "rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)\n"
        "hh, ww = rgb.shape[:2]\n"
        "dets = PersonDetector('auto').detect(rgb)\n"
        "box = max(dets, key=lambda d: max(1.0, (d[2]-d[0])*(d[3]-d[1])))\n"
        "eng = SAM3DBodyMLX(resolve_model_dir(None))\n"
        "pred = eng.predict(rgb, box, cam_int=default_intrinsics(hh, ww))\n"
        f"np.save({str(photo_path.with_suffix('.mhr.npy'))!r}, pred['pred_vertices'][None].astype(np.float32))\n"
        "print('MHR_META ' + json.dumps({'h_ratio': float((box[3]-box[1])/max(hh,1)), 'w': ww, 'h': hh}))\n"
    )
    res = subprocess.run([str(py_exe), "-c", code], capture_output=True, text=True, timeout=90)
    npy_p = photo_path.with_suffix(".mhr.npy")
    if res.returncode != 0 or not npy_p.exists():
        return None, 0.0
    try:
        verts = np.load(npy_p).astype(np.float32)
        h_ratio = 0.0
        for line in res.stdout.splitlines():
            if line.startswith("MHR_META "):
                h_ratio = float(json.loads(line[9:])["h_ratio"])
        return verts, h_ratio
    finally:
        npy_p.unlink(missing_ok=True)


def _fit_face_identity_from_images(
    images_rgb: list[np.ndarray],
    body: GNMShapeMLX,
    base_identity_352: np.ndarray,
    *,
    fitter_steps: int = 240,
    boxes_override: list[tuple[np.ndarray, np.ndarray]] | None = None,
) -> tuple[np.ndarray, dict[str, Any], tuple[np.ndarray, np.ndarray]]:
    """Run pure-MLX `GNMPipeline` (`GLR vit_large` + `GMR vit_large` + `MLXFitter`) on 1..K images."""
    pipe = GNMPipeline(glr_preset="vit_large")
    k_frames = len(images_rgb)
    h0, w0 = images_rgb[0].shape[:2]
    k_full = _default_pinhole_intrinsics(w0, h0)

    t2d_list, crops, kcrops = [], [], []
    first_box: tuple[np.ndarray, np.ndarray] = (np.array([w0 * 0.5, h0 * 0.3], np.float32), np.array([w0 * 0.4, w0 * 0.4], np.float32))
    face_detected = False
    for i, img in enumerate(images_rgb):
        ih, iw = img.shape[:2]
        if boxes_override and i < len(boxes_override):
            ctr, sz = boxes_override[i]
            det_ok = True
        else:
            ctr, sz, det_ok = _detect_face_box_rgb(img)
        if i == 0:
            face_detected = det_ok
        # 2-pass tight GLR box refinement
        lm_c, _ = pipe.glr.predict_from_box(img, ctr, sz)
        lm_c = lm_c[0] if lm_c.ndim == 3 else lm_c
        ctr2, sz2 = _box_from_landmarks(lm_c, iw, ih, pad=1.28)
        lm_c2, _ = pipe.glr.predict_from_box(img, ctr2, sz2)
        lm_c2 = lm_c2[0] if lm_c2.ndim == 3 else lm_c2
        if i == 0:
            first_box = (ctr2, sz2)
        t2d_list.append(lm_c2.astype(np.float32))
        tl, gsz = compute_roi_from_box(ctr2, sz2, roi_size=pipe.gmr.roi_size, expansion_factor=pipe.gmr.expansion_factor)
        crop, _ = extract_roi_image(img, tl, gsz, dst_size=pipe.gmr.roi_size, border_mode=pipe.gmr.border_mode)
        crops.append(crop)
        kcrops.append(_crop_intrinsics(_default_pinhole_intrinsics(iw, ih), tl, gsz, pipe.gmr.roi_size))

    gmr_out = pipe.gmr.predict_crops_batch(np.stack(crops, 0), cameras_to_image=np.stack(kcrops, 0), batch_size=min(8, k_frames))
    t2d_arr = np.stack(t2d_list, 0)
    fl_mx = mx.broadcast_to(mx.array([float(k_full[0, 0]), float(k_full[1, 1])], mx.float32)[None, :], (k_frames, 2))
    pp_mx = mx.broadcast_to(mx.array([float(k_full[0, 2]), float(k_full[1, 2])], mx.float32)[None, :], (k_frames, 2))
    id_init = np.median(gmr_out["identity"], axis=0).astype(np.float32).reshape(1, -1)

    fitter = MLXFitter(
        forward_fn=pipe.shape,
        landmark_indices=pipe.landmark_indices,
        losses=pipe.losses,
        stages=(
            StageConfig(
                name="avatar_face_fit",
                num_steps=fitter_steps,
                learning_rate=warmup_cosine_schedule(fitter_steps, peak_value=0.05),
                b1=0.9,
                b2=0.999,
                early_stopping=True,
                convergence_atol=5e-5,
                convergence_rtol=1e-4,
            ),
        ),
    )
    res_f = fitter.fit(
        identity=mx.array(id_init, mx.float32),
        expression=mx.array(gmr_out["expression"], mx.float32),
        rotations=mx.array(gmr_out["rotations"], mx.float32),
        translation=mx.array(gmr_out["translation"], mx.float32),
        target_landmarks_2d=mx.array(t2d_arr, mx.float32),
        focal_length=fl_mx,
        principal_point=pp_mx,
        landmark_weights=mx.ones((k_frames, t2d_arr.shape[1]), mx.float32),
    )
    id_b = mx.broadcast_to(res_f.identity, (k_frames, res_f.identity.shape[-1]))
    verts_f = pipe.shape(id_b, res_f.expression, res_f.rotations, res_f.translation)
    pred_2d = project_pinhole(mx.take(verts_f, pipe.landmark_indices, axis=-2), fl_mx, pp_mx)
    mx.eval(pred_2d, res_f.identity)
    rmse_px = float(np.mean(np.sqrt(np.mean(np.sum((np.asarray(pred_2d, np.float32) - t2d_arr) ** 2, axis=-1), axis=-1))))

    new_id352, pstats = project_gnm_head_identity_to_body(
        np.asarray(res_f.identity[0], np.float32),
        pipe.shape,
        body,
        base_body_identity=base_identity_352,
    )
    stats = {"face_rmse_px": round(rmse_px, 2), "face_detected": face_detected, "face_keyframes": k_frames, **pstats}
    return new_id352, stats, first_box


def _sample_video_keyframes(video_path: Path, count: int = 5) -> list[np.ndarray]:
    cap = cv2.VideoCapture(str(video_path))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    idxs = np.linspace(0, max(0, n - 1), num=min(count, n), dtype=int).tolist()
    imgs = []
    for fi in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(fi))
        ok, bgr = cap.read()
        if ok:
            imgs.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    cap.release()
    return imgs


def _measure_bind_height_cm(body: GNMShapeMLX, ident_352: np.ndarray) -> float:
    v = np.asarray(
        body.vertex_positions_bind_pose(mx.array(ident_352, mx.float32), mx.zeros((383,), mx.float32)),
        dtype=np.float32,
    )
    return round(float(v[:, 1].max() - v[:, 1].min()) * 100.0, 1)


def _commit_avatar(
    av_dir: Path,
    meta: dict[str, Any],
    z_skel: np.ndarray,
    skel_scales: np.ndarray,
    surf_291: np.ndarray,
) -> dict[str, Any]:
    av_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        av_dir / "identity.npz",
        skeleton_pca_z=np.asarray(z_skel, dtype=np.float32),
        skeleton_scales=np.asarray(skel_scales, dtype=np.float32),
        surface_identity=np.asarray(surf_291, dtype=np.float32),
    )
    tmp = av_dir / "avatar.json.tmp"
    tmp.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(av_dir / "avatar.json")
    return meta


def create_avatar_from_photo(
    photo_path: Path,
    name: str,
    *,
    avatar_id: str | None = None,
    gender: str = "auto",
    fit_body: bool = True,
    face_ref_video: Path | None = None,
    category: str = "photo",
    clamp_height_z0: tuple[float, float] | None = None,
    avatars_dir: Path = DEFAULT_AVATARS_DIR,
    mannequin_root: Path = DEFAULT_MANNEQUIN_ROOT,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    photo_path = Path(photo_path).expanduser().resolve()
    bgr = cv2.imread(str(photo_path))
    if bgr is None:
        raise ValueError(f"无法读取图片: {photo_path}")
    h, w = bgr.shape[:2]
    sc = min(1.0, 1600.0 / max(h, w))
    if sc < 0.999:
        bgr = cv2.resize(bgr, (int(round(w * sc)), int(round(h * sc))), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    body = GNMShapeMLX.from_default_body(rotation_frame=JointRotationFrame.WORLD_ALIGNED)
    b_sl = body.identity_region_slices()
    k_skel = len(b_sl["skel"])
    sculpt_pca, _ = build_localized_body_sculpt_basis(body, b_sl)
    b_idx = b_sl["body"] - k_skel

    # 1. Body & skeleton extraction (full-body photo -> SAM 3D Body MHR -> GNM Body!)
    z_skel, skel_scales, surf_291 = _base_body_for_gender(body, sculpt_pca, gender)
    body_fitted = False
    if fit_body:
        with tempfile.TemporaryDirectory(prefix="gnm_av_mhr_") as td:
            tmp_img = Path(td) / "photo.jpg"
            cv2.imwrite(str(tmp_img), bgr, [cv2.IMWRITE_JPEG_QUALITY, 94])
            mhr_v, h_ratio = _fit_single_photo_body_mhr(tmp_img, mannequin_root=mannequin_root)
        if mhr_v is not None and h_ratio >= 0.35:
            res = fit_mhr_sequence_to_gnm_body(
                mhr_v,
                fps=30.0,
                n_fit_verts=2048,
                stage_a_steps_pose=100,
                stage_a_steps_joint=110,
                stage_b_init_steps=40,
                stage_b_track_steps=20,
            )
            z_skel = res.skeleton_pca_z.astype(np.float32)
            skel_scales = res.skeleton_scales.astype(np.float32)
            surf_291 = res.surface_identity.astype(np.float32)
            # Keep male avatars free of accidental soft-tissue bust from loose shirts
            if str(gender).lower() == "male" and "chest" in sculpt_pca:
                surf_291[b_idx] += -0.95 * sculpt_pca["chest"]
            body_fitted = True

    if clamp_height_z0 is not None:
        lo, hi = clamp_height_z0
        old_z0 = float(z_skel[0])
        new_z0 = float(np.clip(old_z0, lo, hi))
        if abs(new_z0 - old_z0) > 1e-4:
            old_sc = np.asarray(body.sample_skeletal_identity(mx.array(z_skel)), dtype=np.float32)
            z_skel[0] = new_z0
            new_sc = np.asarray(body.sample_skeletal_identity(mx.array(z_skel)), dtype=np.float32)
            skel_scales = (skel_scales + (new_sc - old_sc)).astype(np.float32)

    # 2. Face identity extraction (use high-res face_ref_video if photo face is small < 160 px!)
    base_id352 = np.concatenate([skel_scales, surf_291], axis=0).astype(np.float32)
    _, det_sz, _ = _detect_face_box_rgb(rgb)
    face_imgs = [rgb]
    boxes_ov = None
    if face_ref_video is not None and Path(face_ref_video).exists() and float(det_sz[0]) < 190.0:
        kf = _sample_video_keyframes(Path(face_ref_video), count=5)
        if kf:
            face_imgs = kf
            kh, kw = kf[0].shape[:2]
            boxes_ov = [(np.array([kw * 0.5, kh * 0.45], np.float32), np.array([kw * 0.65, kh * 0.65], np.float32))] * len(kf)

    new_id352, fstats, thumb_box = _fit_face_identity_from_images(
        face_imgs, body, base_id352, fitter_steps=260 if len(face_imgs) > 1 else 240, boxes_override=boxes_ov
    )
    surf_291 = new_id352[k_skel:].astype(np.float32)

    aid = avatar_id or _slug_id("av")
    av_dir = Path(avatars_dir) / aid
    av_dir.mkdir(parents=True, exist_ok=True)
    # Thumbnail always uses the user's crisp uploaded photo cropped around their face
    _, t_sz, t_ok = _detect_face_box_rgb(rgb)
    t_ctr = _detect_face_box_rgb(rgb)[0] if t_ok else thumb_box[0]
    _save_face_thumbnail(rgb, t_ctr, t_sz if t_ok else thumb_box[1], av_dir / "thumb.jpg")

    height_cm = _measure_bind_height_cm(body, np.concatenate([skel_scales, surf_291], axis=0))
    meta = {
        "id": aid,
        "name": _clean_name(name),
        "category": category,
        "gender": gender,
        "height_cm": height_cm,
        "body_fitted": body_fitted,
        "face_rmse_px": fstats["face_rmse_px"],
        "face_keyframes": fstats["face_keyframes"],
        "build_seconds": round(time.perf_counter() - t0, 2),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "has_thumb": True,
    }
    return _commit_avatar(av_dir, meta, z_skel, skel_scales, surf_291)


def build_default_avatars(avatars_dir: Path = DEFAULT_AVATARS_DIR) -> list[dict[str, Any]]:
    """Idempotently build Elon Musk (from standing full-body photo + high-res face) & 4 archetype presets."""
    avatars_dir = Path(avatars_dir)
    avatars_dir.mkdir(parents=True, exist_ok=True)
    body = GNMShapeMLX.from_default_body(rotation_frame=JointRotationFrame.WORLD_ALIGNED)
    head = GNMShapeMLX.from_npz(Path.home() / ".cache" / "gnm" / "models" / "v4_0" / "gnm_head.npz")
    sampler = IdentitySampler()
    b_sl = body.identity_region_slices()
    k_skel = len(b_sl["skel"])
    b_idx = b_sl["body"] - k_skel
    sculpt_pca, _ = build_localized_body_sculpt_basis(body, b_sl)
    built: list[dict[str, Any]] = []

    # 1. Flagship Elon Musk built from full-body standing photo + high-res WEF face keyframes
    musk_dir = avatars_dir / "elon_musk"
    if not (musk_dir / "identity.npz").exists() and DEFAULT_MUSK_PHOTO.exists():
        built.append(
            create_avatar_from_photo(
                DEFAULT_MUSK_PHOTO,
                "马斯克 · Elon Musk",
                avatar_id="elon_musk",
                gender="male",
                fit_body=True,
                face_ref_video=DEFAULT_MUSK_VIDEO if DEFAULT_MUSK_VIDEO.exists() else None,
                category="builtin",
                clamp_height_z0=(1.45, 2.05),
                avatars_dir=avatars_dir,
            )
        )

    # 2. 4 deterministic CVAE archetype presets
    presets = [
        ("preset_athletic_male", "健身猛男", "MALE", "WHITE", 11, {0: 1.55, 1: 0.55, 2: 1.85}, {}, 0.55, -1.10, (52, 138, 224)),
        ("preset_supermodel_female", "高挑超模", "FEMALE", "ASIAN", 22, {0: 0.75, 2: -1.15}, {"legs": 0.12, "shoulders": -0.06}, -0.75, 0.75, (236, 112, 152)),
        ("preset_petite_cute", "娇小萌妹", "FEMALE", "ASIAN", 33, {0: -1.85, 2: -0.95}, {"head": 0.06}, -0.65, 0.25, (164, 128, 240)),
        ("preset_giant_hero", "重装猛将", "MALE", "BLACK", 44, {0: 2.45, 1: 1.10, 2: 2.10}, {}, 1.45, -1.00, (218, 148, 56)),
    ]
    for aid, name, gender, eth, seed, z_map, bone_d, b0, chest_sc, tint in presets:
        pdir = avatars_dir / aid
        if (pdir / "identity.npz").exists():
            continue
        rng = np.random.default_rng(seed)
        h_id = sampler.sample(gender=gender, ethnicity=eth, num_samples=1, rng=rng)[0]
        z_skel = np.zeros((k_skel,), dtype=np.float32)
        for zi, zv in z_map.items():
            z_skel[zi] = float(zv)
        skel_scales = np.asarray(body.sample_skeletal_identity(mx.array(z_skel)), dtype=np.float32)
        surf = np.zeros((body.identity_dim - k_skel,), dtype=np.float32)
        surf[b_idx[0]] = float(b0)
        if "chest" in sculpt_pca:
            surf[b_idx] += float(chest_sc) * sculpt_pca["chest"]
        id352 = np.concatenate([skel_scales, surf], axis=0).astype(np.float32)
        if bone_d:
            id352 = body.edit_bone_scales(id352, bone_d)
        id352, fstats = project_gnm_head_identity_to_body(h_id, head, body, base_body_identity=id352)
        pdir.mkdir(parents=True, exist_ok=True)
        _render_mesh_bust_thumbnail(body, id352, pdir / "thumb.jpg", tint_rgb=tint)
        meta = {
            "id": aid,
            "name": name,
            "category": "builtin",
            "gender": gender.lower(),
            "height_cm": _measure_bind_height_cm(body, id352),
            "body_fitted": False,
            "face_rmse_px": None,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "has_thumb": True,
            **fstats,
        }
        built.append(_commit_avatar(pdir, meta, z_skel, id352[:k_skel], id352[k_skel:]))
    return built


class AvatarLibrary:
    """Thread-safe registry for built-in, photo-created, and cross-project GNM characters."""

    def __init__(self, avatars_dir: Path | None = None) -> None:
        self.avatars_dir = Path(avatars_dir or DEFAULT_AVATARS_DIR)
        self.avatars_dir.mkdir(parents=True, exist_ok=True)
        self._cache: dict[str, tuple[float, tuple[np.ndarray, np.ndarray, np.ndarray]]] = {}

    def list_avatars(self, projects: Any = None) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = [
            {
                "id": "source",
                "name": "原视频人物",
                "category": "source",
                "has_thumb": False,
                "height_cm": None,
            }
        ]
        disk: list[dict[str, Any]] = []
        for child in self.avatars_dir.iterdir():
            if not child.is_dir() or child.name.startswith("_"):
                continue
            mf = child / "avatar.json"
            if not mf.exists() or not (child / "identity.npz").exists():
                continue
            try:
                m = json.loads(mf.read_text(encoding="utf-8"))
                m["id"] = str(m.get("id") or child.name)
                m["has_thumb"] = (child / "thumb.jpg").exists()
                disk.append(m)
            except Exception:
                continue
        # Put elon_musk first, then built-ins, then user photo avatars newest-first
        def _sort_key(m: dict[str, Any]) -> tuple[int, int, str]:
            if m["id"] == "elon_musk":
                return (0, 0, "")
            if m.get("category") == "builtin":
                return (1, 0, m["id"])
            return (2, 0, str(m.get("created_at", "")))
        disk.sort(key=_sort_key)
        out.extend(disk)

        if projects is not None:
            for p in projects.list_projects():
                out.append(
                    {
                        "id": f"proj:{p['id']}",
                        "name": p["name"],
                        "category": "project",
                        "project_id": p["id"],
                        "has_thumb": bool(p.get("has_thumb")),
                        "height_cm": None,
                    }
                )
        return out

    def get_thumb_path(self, avatar_id: str) -> Path | None:
        if not _SAFE_ID_RE.match(avatar_id):
            return None
        tp = self.avatars_dir / avatar_id / "thumb.jpg"
        return tp if tp.exists() else None

    def load_identity(
        self, avatar_id: str, projects: Any = None
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        aid = str(avatar_id or "source").strip()
        if aid == "source":
            return None
        if aid.startswith("proj:") and projects is not None:
            pid = aid[5:]
            proj = projects.get_project(pid)
            if not proj:
                return None
            ap = Path(proj["asset_path"])
            if not ap.exists():
                return None
            mt = ap.stat().st_mtime
            if aid in self._cache and self._cache[aid][0] == mt:
                return self._cache[aid][1]
            a = GNMBodyMotionAsset.load(ap)
            tup = (a.skeleton_pca_z.astype(np.float32), a.skeleton_scales.astype(np.float32), a.surface_identity.astype(np.float32))
            self._cache[aid] = (mt, tup)
            return tup
        if not _SAFE_ID_RE.match(aid):
            return None
        ip = self.avatars_dir / aid / "identity.npz"
        if not ip.exists():
            return None
        mt = ip.stat().st_mtime
        if aid in self._cache and self._cache[aid][0] == mt:
            return self._cache[aid][1]
        with np.load(ip, allow_pickle=False) as d:
            tup = (
                np.asarray(d["skeleton_pca_z"], dtype=np.float32),
                np.asarray(d["skeleton_scales"], dtype=np.float32),
                np.asarray(d["surface_identity"], dtype=np.float32),
            )
        self._cache[aid] = (mt, tup)
        return tup

    def delete_avatar(self, avatar_id: str) -> None:
        if not _SAFE_ID_RE.match(avatar_id):
            raise ValueError("无效的角色 ID。")
        pdir = (self.avatars_dir / avatar_id).resolve()
        if pdir.parent != self.avatars_dir.resolve() or not (pdir / "avatar.json").exists():
            raise FileNotFoundError(f"未找到角色: {avatar_id}")
        meta = json.loads((pdir / "avatar.json").read_text(encoding="utf-8"))
        if meta.get("category") != "photo":
            raise ValueError("内置默认角色不可删除。")
        self._cache.pop(avatar_id, None)
        shutil.rmtree(pdir)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="GNM Body parametric avatar library & single-photo creator")
    p.add_argument("--avatars-dir", type=Path, default=DEFAULT_AVATARS_DIR)
    p.add_argument("--build-defaults", action="store_true")
    p.add_argument("--from-photo", type=Path, default=None)
    p.add_argument("--name", type=str, default="自定义角色")
    p.add_argument("--gender", type=str, default="auto", choices=["auto", "male", "female"])
    p.add_argument("--no-fit-body", action="store_true")
    args = p.parse_args(argv)

    if args.build_defaults:
        res = build_default_avatars(args.avatars_dir)
        print("BUILT_DEFAULTS " + json.dumps(res, ensure_ascii=False))
        return 0
    if args.from_photo is not None:
        meta = create_avatar_from_photo(
            args.from_photo,
            args.name,
            gender=args.gender,
            fit_body=not args.no_fit_body,
            avatars_dir=args.avatars_dir,
        )
        print("AVATAR_JSON " + json.dumps(meta, ensure_ascii=False))
        return 0
    p.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
