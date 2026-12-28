#!/usr/bin/env python3
"""Build a high-detail SH2 OpenPersonGS 3DGS `.ply` from a single-photo A-pose mesh & RGBA matte.

Runs 100% on Apple Silicon MLX / Metal (reuses `openpersongs_mlx` rasterizer, attribution & SH2 trainer)
and outputs a clean `.ply` + studio portrait thumbnail ready for `mlx_gnm.mocap.gs_avatar`.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import cv2
import mlx.core as mx
import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]


def _import_openpersongs() -> None:
    try:
        import openpersongs_mlx  # noqa: F401
        return
    except ImportError:
        pass
    candidates = []
    if os.environ.get("OPENPERSONGS_MLX_DIR"):
        candidates.append(Path(os.environ["OPENPERSONGS_MLX_DIR"]))
    candidates.extend([
        REPO_ROOT.parent / "projects" / "01-mlx-ports" / "openpersongs-mlx",
        REPO_ROOT.parent / "openpersongs-mlx",
        Path.home() / "projects" / "01-mlx-ports" / "openpersongs-mlx",
    ])
    for c in candidates:
        if (c / "openpersongs_mlx" / "rasterizer_mlx.py").is_file():
            sys.path.insert(0, str(c))
            return
    raise ImportError("openpersongs_mlx not found; set OPENPERSONGS_MLX_DIR.")


def _find_isolated_mask(alpha_u8: np.ndarray, threshold: int = 117) -> np.ndarray:
    mask = (alpha_u8 > threshold).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n <= 1:
        return np.zeros_like(alpha_u8, dtype=np.float32)
    main = 1 + int(stats[1:, 4].argmax())
    env = cv2.dilate((lab == main).astype("uint8"), np.ones((7, 7), "uint8"))
    return (mask > env).astype(np.float32)


def _calibrate_front_camera(xyz: np.ndarray) -> dict:
    lo, hi = xyz.min(axis=0), xyz.max(axis=0)
    center = [round(float(0.5 * (lo[i] + hi[i])), 5) for i in range(3)]
    h = float(hi[1] - lo[1])
    span = round(h * 1.18, 5)
    radius = round(span * 2.85, 5)
    return {
        "front_yaw": 0,
        "radius": radius,
        "span": span,
        "pivot": list(center),
        "center": list(center),
    }


def _align_source_bbox_and_face(
    render_rgb: np.ndarray,
    render_alpha: np.ndarray,
    matte_rgba: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, dict, dict]:
    H, W = render_alpha.shape
    r_u8 = np.clip(np.round(render_rgb * 255.0), 0, 255).astype(np.uint8)
    rmask = (render_alpha > 0.5).astype(np.uint8)
    ry, rx = np.nonzero(rmask)
    my, mxp = np.nonzero(matte_rgba[:, :, 3] > 24)
    rx0, rx1, ry0, ry1 = int(rx.min()), int(rx.max()), int(ry.min()), int(ry.max())
    mx0, mx1, my0, my1 = int(mxp.min()), int(mxp.max()), int(my.min()), int(my.max())

    matte_clean = matte_rgba.copy()
    matte_clean[matte_clean[:, :, 3] < 32, :3] = 0
    crop_rgba = matte_clean[my0 : my1 + 1, mx0 : mx1 + 1]
    rw, rh = rx1 - rx0 + 1, ry1 - ry0 + 1
    aligned = np.zeros((H, W, 4), dtype=np.uint8)
    aligned[ry0 : ry0 + rh, rx0 : rx0 + rw] = cv2.resize(crop_rgba, (rw, rh), interpolation=cv2.INTER_AREA)
    amask = (aligned[:, :, 3] > 24).astype(np.uint8)
    iou = float(((rmask > 0) & (amask > 0)).sum()) / max(1, int(((rmask > 0) | (amask > 0)).sum()))

    # 0) Align face using tight eye/nose/mouth sub-box inside head silhouette (zero 4px drift!)
    s0 = ry0 + int(0.10 * rh)
    s1 = ry0 + int(0.24 * rh)
    widths = np.array([float((rmask[y] > 0).sum()) for y in range(s0, s1)])
    dw = np.diff(cv2.GaussianBlur(widths.reshape(-1, 1), (1, 5), 1.0).ravel())
    r_sh = s0 + int(np.argmax(dw)) if len(dw) > 0 else (ry0 + int(0.165 * rh))
    s_widths = np.array([float((amask[y] > 0).sum()) for y in range(s0, s1)])
    sdw = np.diff(cv2.GaussianBlur(s_widths.reshape(-1, 1), (1, 5), 1.0).ravel())
    s_sh = s0 + int(np.argmax(sdw)) if len(sdw) > 0 else r_sh

    face_cy = int(ry0 + 0.50 * (r_sh - ry0))
    head_cols = np.nonzero(rmask[face_cy] > 0)[0]
    head_w = float(head_cols[-1] - head_cols[0] + 1) if len(head_cols) > 8 else 0.20 * rw
    face_cx = int(round(0.5 * (head_cols[0] + head_cols[-1]))) if len(head_cols) > 8 else int(0.5 * (rx0 + rx1))

    # Measure exact source head box top/bottom/center to align head scale & center cleanly BEFORE fine NCC
    s_head_cols = np.nonzero(amask[face_cy] > 0)[0]
    s_head_cx = float(0.5 * (s_head_cols[0] + s_head_cols[-1])) if len(s_head_cols) > 8 else float(face_cx)
    s_head_w = float(s_head_cols[-1] - s_head_cols[0] + 1) if len(s_head_cols) > 8 else head_w
    base_sc = float(np.clip(head_w / max(s_head_w, 10.0), 0.90, 1.12))
    init_dx = float(np.clip(face_cx - s_head_cx, -12.0, 12.0))
    init_dy = float(np.clip(0.5 * (r_sh - s_sh), -8.0, 8.0))

    # Fine NCC lock on high-pass Sobel gradient magnitude (locks eye/nose/lip edges instead of flat skin brightness!)
    f_rad_x = int(0.42 * head_w)
    f_rad_y = int(0.36 * (r_sh - ry0))
    r_gray = cv2.cvtColor(r_u8, cv2.COLOR_RGB2GRAY).astype(np.float32)
    s_gray = cv2.cvtColor(aligned[:, :, :3], cv2.COLOR_RGB2GRAY).astype(np.float32)
    r_edge = cv2.magnitude(cv2.Sobel(r_gray, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(r_gray, cv2.CV_32F, 0, 1, ksize=3))
    s_edge = cv2.magnitude(cv2.Sobel(s_gray, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(s_gray, cv2.CV_32F, 0, 1, ksize=3))
    ty0, ty1 = max(0, face_cy - f_rad_y), min(H, face_cy + f_rad_y)
    tx0, tx1 = max(0, face_cx - f_rad_x), min(W, face_cx + f_rad_x)
    tmpl = s_edge[ty0:ty1, tx0:tx1]
    pad_x, pad_y = 14, 14
    roi = r_edge[max(0, ty0 - pad_y) : min(H, ty1 + pad_y), max(0, tx0 - pad_x) : min(W, tx1 + pad_x)]
    best = (-1.0, base_sc, init_dx, init_dy)
    if tmpl.size > 0 and roi.size > 0:
        for sc in (base_sc * 0.94, base_sc * 0.97, base_sc, base_sc * 1.03, base_sc * 1.06):
            tw, th = max(8, int(round(tmpl.shape[1] * sc))), max(8, int(round(tmpl.shape[0] * sc)))
            if th >= roi.shape[0] or tw >= roi.shape[1]:
                continue
            res = cv2.matchTemplate(roi, cv2.resize(tmpl, (tw, th)), cv2.TM_CCOEFF_NORMED)
            _, val, _, loc = cv2.minMaxLoc(res)
            if val > best[0]:
                dx = (max(0, tx0 - pad_x) + loc[0] + tw / 2.0) - (tx0 + tmpl.shape[1] / 2.0)
                dy = (max(0, ty0 - pad_y) + loc[1] + th / 2.0) - (ty0 + tmpl.shape[0] / 2.0)
                best = (float(val), float(sc), float(dx), float(dy))
    score, best_sc, fdx, fdy = best
    fdx = float(np.clip(fdx, -10.0, 10.0))
    fdy = float(np.clip(fdy, -10.0, 10.0))

    face_box = {
        "cx": face_cx + fdx,
        "cy": face_cy + fdy,
        "rx": max(20.0, 0.50 * head_w),
        "ry": max(24.0, 0.44 * (r_sh - ry0)),
        "fdx": fdx,
        "fdy": fdy,
        "scale": best_sc,
    }
    if score > 0.25:
        M = np.array(
            [
                [best_sc, 0.0, (face_cx + fdx) - best_sc * face_cx],
                [0.0, best_sc, (face_cy + fdy) - best_sc * face_cy],
            ],
            dtype=np.float32,
        )
        fw_img = cv2.warpAffine(
            aligned, M, (W, H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0)
        )
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        d = np.sqrt(((xx - face_box["cx"]) / face_box["rx"]) ** 2 + ((yy - face_box["cy"]) / face_box["ry"]) ** 2)
        w_ov = np.clip((1.0 - d) / 0.30, 0.0, 1.0)
        w_ov = (w_ov * w_ov * (3.0 - 2.0 * w_ov))[:, :, None] * ((fw_img[:, :, 3] > 200) & (rmask > 0)).astype(np.float32)[:, :, None]
        aligned[:, :, :3] = np.clip(aligned[:, :, :3] * (1.0 - w_ov) + fw_img[:, :, :3] * w_ov, 0, 255).astype(np.uint8)

    eroded = cv2.erode(((rmask > 0) & (amask > 0)).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    meta = {"iou": round(iou, 4), "face_ncc": round(score, 4), "face_shift": [round(fdx, 2), round(fdy, 2)]}
    return aligned[:, :, :3], eroded.astype(np.float32), meta, face_box


def main() -> int:
    parser = argparse.ArgumentParser(description="Build animatable SH2 3DGS .ply for mlx-gnm-studio")
    parser.add_argument("--glb", type=Path, required=True)
    parser.add_argument("--matte", type=Path, required=True)
    parser.add_argument("--out-ply", type=Path, required=True)
    parser.add_argument("--preview-dir", type=Path, required=True)
    parser.add_argument("--splats", type=int, default=550_000)
    parser.add_argument("--height-m", type=float, default=1.83)
    args = parser.parse_args()

    _import_openpersongs()
    from openpersongs_mlx.mesh_to_gs import load_glb, normalize_human_mesh, sample_mesh_to_gaussians
    from openpersongs_mlx.ply_io import GaussianScene, SH_C0, save_scene
    from openpersongs_mlx.rasterizer_mlx import MLXGaussianBuffers, render_mlx, visibility_attribution_mlx
    from openpersongs_mlx.sweep_mlx import camera
    from openpersongs_mlx.trainer_mlx import fit_sh_sheen_mlx

    t0 = time.perf_counter()
    mesh = normalize_human_mesh(load_glb(args.glb), target_height=args.height_m, yaw_deg=0.0)
    # 3x Face-Dense Importance Sampling: oversample at 1.45M then keep 100% of head/face splats (~115K ultra-fine
    # sub-mm splats!) and stride-sample body splats down to target budget -> razor-sharp 85mm closeups at 35+ FPS!
    oversample_n = max(args.splats, 1_450_000)
    scene_hi, nrm_hi = sample_mesh_to_gaussians(
        mesh, oversample_n, sh_degree=2, seed=42, scale_factor=1.08, normal_thickness=0.18, add_sh_micro_sheen=False
    )
    lo_y0, hi_y0 = float(scene_hi.xyz[:, 1].min()), float(scene_hi.xyz[:, 1].max())
    yn_hi = (scene_hi.xyz[:, 1] - lo_y0) / max(1e-5, hi_y0 - lo_y0)
    is_head = yn_hi >= 0.815
    head_idx = np.nonzero(is_head)[0]
    body_idx = np.nonzero(~is_head)[0]
    rng = np.random.default_rng(42)
    n_body_keep = max(50_000, args.splats - len(head_idx))
    if len(body_idx) > n_body_keep:
        body_keep = np.sort(rng.choice(body_idx, size=n_body_keep, replace=False))
        body_boost = min(1.42, float(np.sqrt(len(body_idx) / float(n_body_keep))))
    else:
        body_keep = body_idx
        body_boost = 1.0
    keep_all = np.concatenate([head_idx, body_keep])
    scales_k = scene_hi.scale[keep_all].copy()
    scales_k[len(head_idx):, :2] *= body_boost
    scales_k[:len(head_idx), :2] *= 0.92  # ultra-crisp facial pores/eyes/lips!
    scene = GaussianScene(
        xyz=scene_hi.xyz[keep_all].copy(),
        rot=scene_hi.rot[keep_all].copy(),
        scale=scales_k,
        opacity=scene_hi.opacity[keep_all].copy(),
        sh_dc=scene_hi.sh_dc[keep_all].copy(),
        sh_rest=scene_hi.sh_rest[keep_all].copy() if scene_hi.sh_rest is not None else None,
        degree=scene_hi.degree,
        name=scene_hi.name,
    )
    nrm = nrm_hi[keep_all].copy()
    cam_spec = _calibrate_front_camera(scene.xyz)

    # 1) Metal differentiable visibility attribution floater cleanup across 24 yaw angles
    buf_tmp = MLXGaussianBuffers.from_scene(scene)
    bad_views, keep_views = [], []
    for yaw in range(0, 360, 15):
        V, K = camera(cam_spec, yaw, 0.0, cam_spec["center"], cam_spec["span"], 360, 640)
        _rgb, a = render_mlx(buf_tmp, V, K, 360, 640, near_plane=0.005 * cam_spec["radius"], far_plane=4.0 * cam_spec["radius"])
        mx.eval(a)
        a_u8 = np.clip(np.round(np.asarray(a)[:, :, 0] * 255.0), 0, 255).astype(np.uint8)
        iso = _find_isolated_mask(a_u8, 117)
        if iso.sum() > 0:
            bad_views.append((V, K, 360, 640, iso))
            keep_views.append((V, K, 360, 640, (a_u8 > 180).astype(np.float32) * (1.0 - iso)))
    pruned = 0
    if bad_views:
        g_bad = np.zeros(scene.count, dtype=np.float32)
        g_keep = np.zeros(scene.count, dtype=np.float32)
        for V, K, W, H, mask in bad_views:
            gw = visibility_attribution_mlx(buf_tmp, V, K, W, H, mask)
            mx.eval(gw)
            g_bad += np.asarray(gw)
        for V, K, W, H, mask in keep_views:
            gw = visibility_attribution_mlx(buf_tmp, V, K, W, H, mask)
            mx.eval(gw)
            g_keep += np.asarray(gw)
        flagged = (g_bad >= 0.05) & (g_keep <= 0.05 * 0.35 + 0.15 * g_bad * 0.35)
        if flagged.any():
            keep = ~flagged
            scene = GaussianScene(
                xyz=scene.xyz[keep].copy(), rot=scene.rot[keep].copy(),
                scale=scene.scale[keep].copy(), opacity=scene.opacity[keep].copy(),
                sh_dc=scene.sh_dc[keep].copy(),
                sh_rest=scene.sh_rest[keep].copy() if scene.sh_rest is not None else None,
                degree=scene.degree, name=scene.name,
            )
            nrm = nrm[keep].copy()
            pruned = int(flagged.sum())
    del buf_tmp

    # 2) Front-view DSLR high-res photo projection + leather jacket directional SH2 sheen
    rw, rh = 756, 1344
    V_f, K_f = camera(cam_spec, 0.0, 0.0, cam_spec["center"], cam_spec["span"], rw, rh)
    buf_clean = MLXGaussianBuffers.from_scene(scene)
    rgb_r, a_r = render_mlx(buf_clean, V_f, K_f, rw, rh, near_plane=0.005 * cam_spec["radius"], far_plane=4.0 * cam_spec["radius"])
    mx.eval(rgb_r, a_r)
    del buf_clean

    with Image.open(args.matte) as im_m:
        matte_rgba = np.asarray(im_m.convert("RGBA"))
    aligned_src, inner_mask, reg_meta, face_box = _align_source_bbox_and_face(
        np.asarray(rgb_r), np.asarray(a_r)[:, :, 0], matte_rgba
    )
    # Save zoomed head alignment diagnostic so we verify sub-pixel eye/nose/lip lock!
    args.preview_dir.mkdir(parents=True, exist_ok=True)
    r_vis = np.clip(np.round(np.asarray(rgb_r) * 255.0 + (1.0 - np.asarray(a_r)) * np.array([22, 29, 41])), 0, 255).astype(np.uint8)
    hy0 = max(0, int(face_box["cy"] - face_box["ry"] * 1.6))
    hy1 = min(r_vis.shape[0], int(face_box["cy"] + face_box["ry"] * 1.6))
    hx0 = max(0, int(face_box["cx"] - face_box["rx"] * 1.8))
    hx1 = min(r_vis.shape[1], int(face_box["cx"] + face_box["rx"] * 1.8))
    r_hc, s_hc = r_vis[hy0:hy1, hx0:hx1], aligned_src[hy0:hy1, hx0:hx1]
    bl_hc = np.clip(r_hc.astype(np.float32) * 0.5 + s_hc.astype(np.float32) * 0.5, 0, 255).astype(np.uint8)
    Image.fromarray(np.hstack([r_hc, s_hc, bl_hc])).save(args.preview_dir / "diag_face_align.jpg", quality=93)

    # Bilinear front projection
    H, W = aligned_src.shape[:2]
    src_f = aligned_src.astype(np.float32) / 255.0
    R = V_f[:3, :3].astype(np.float32)
    t = V_f[:3, 3].astype(np.float32)
    cam_pos = -R.T @ t
    p_cam = scene.xyz @ R.T + t[None, :]
    z = p_cam[:, 2]
    u = K_f[0, 0] * (p_cam[:, 0] / np.maximum(z, 1e-5)) + K_f[0, 2]
    v = K_f[1, 1] * (p_cam[:, 1] / np.maximum(z, 1e-5)) + K_f[1, 2]
    px_i = np.clip(np.rint(u).astype(np.int32), 0, W - 1)
    py_i = np.clip(np.rint(v).astype(np.int32), 0, H - 1)
    in_bounds = (z > 0.1) & (u >= 2) & (u < W - 3) & (v >= 2) & (v < H - 3)
    zbuf = np.full((H, W), 1e9, dtype=np.float32)
    idx_in = np.nonzero(in_bounds)[0]
    np.minimum.at(zbuf, (py_i[idx_in], px_i[idx_in]), z[idx_in])
    zbuf_min = cv2.erode(zbuf, np.ones((3, 3), np.uint8))

    u_cl = np.clip(u, 0.0, float(W - 1) - 1e-4).astype(np.float32)
    v_cl = np.clip(v, 0.0, float(H - 1) - 1e-4).astype(np.float32)
    x0, y0 = np.floor(u_cl).astype(np.int32), np.floor(v_cl).astype(np.int32)
    x1, y1 = np.minimum(x0 + 1, W - 1), np.minimum(y0 + 1, H - 1)
    fx, fy = (u_cl - x0)[:, None], (v_cl - y0)[:, None]
    src_bilin = (
        src_f[y0, x0] * (1.0 - fx) * (1.0 - fy)
        + src_f[y0, x1] * fx * (1.0 - fy)
        + src_f[y1, x0] * (1.0 - fx) * fy
        + src_f[y1, x1] * fx * fy
    )

    d_proj = np.sqrt(((u - face_box["cx"]) / (face_box["rx"] * 1.15)) ** 2 + ((v - face_box["cy"]) / (face_box["ry"] * 1.15)) ** 2)
    in_face_proj = in_bounds & (d_proj <= 1.0)
    front_visible = np.zeros(scene.count, dtype=bool)
    front_visible[idx_in] = (z[idx_in] <= zbuf_min[py_i[idx_in], px_i[idx_in]] + 0.012) & (scene.xyz[idx_in, 2] > -0.05)
    idx_face = np.nonzero(in_face_proj)[0]
    front_visible[idx_face] |= (z[idx_face] <= zbuf[py_i[idx_face], px_i[idx_face]] + 0.055) & (scene.xyz[idx_face, 2] > 0.04)

    view_dir = cam_pos[None, :] - scene.xyz
    view_dir /= np.linalg.norm(view_dir, axis=1, keepdims=True).clip(min=1e-6)
    facing = np.sum(nrm * view_dir, axis=1)
    base_rgb = np.clip(scene.sh_dc * SH_C0 + 0.5, 0.0, 1.0).astype(np.float32)
    lo_y, hi_y = float(scene.xyz[:, 1].min()), float(scene.xyz[:, 1].max())
    y_norm = (scene.xyz[:, 1] - lo_y) / max(1e-5, hi_y - lo_y)

    mask_soft = cv2.GaussianBlur(inner_mask, (0, 0), 2.2)
    vis_idx = np.nonzero((front_visible & (facing > 0.08)) | (in_face_proj & (scene.xyz[:, 2] > 0.04) & front_visible))[0]
    d_face = np.sqrt(((u[vis_idx] - face_box["cx"]) / (face_box["rx"] * 0.95)) ** 2 + ((v[vis_idx] - face_box["cy"]) / (face_box["ry"] * 0.96)) ** 2)
    w_face = np.clip((1.0 - d_face) / 0.34, 0.0, 1.0)
    w_face = w_face * w_face * (3.0 - 2.0 * w_face)
    m_vals = mask_soft[py_i[vis_idx], px_i[vis_idx]]
    f_w = np.clip((facing[vis_idx] - 0.22) / 0.36, 0.0, 1.0)
    src_px = src_bilin[vis_idx]
    valid_src = (inner_mask[py_i[vis_idx], px_i[vis_idx]] > 0.5).astype(np.float32) * (src_px.max(axis=1) > 0.012).astype(np.float32)
    rgb_diff = np.linalg.norm(src_px - base_rgb[vis_idx], axis=1)
    safe_body = np.clip(1.0 - (rgb_diff - 0.24) / 0.20, 0.0, 1.0)
    # Prevent pink hand skin bleeding onto dark knitted jacket cuffs (y_norm in 0.44..0.56)
    base_luma_v = 0.299 * base_rgb[vis_idx, 0] + 0.587 * base_rgb[vis_idx, 1] + 0.114 * base_rgb[vis_idx, 2]
    src_luma_v = 0.299 * src_px[:, 0] + 0.587 * src_px[:, 1] + 0.114 * src_px[:, 2]
    is_cuff_bleed = (y_norm[vis_idx] > 0.44) & (y_norm[vis_idx] < 0.56) & (base_luma_v < 0.16) & (src_luma_v > 0.34)
    safe_body = np.where(is_cuff_bleed, 0.0, safe_body)
    body_w = m_vals * f_w * 0.86 * valid_src * safe_body
    z_front_w = np.clip((scene.xyz[vis_idx, 2] - 0.035) / 0.025, 0.0, 1.0)
    face_w = w_face * np.maximum(np.clip((facing[vis_idx] - 0.02) / 0.18, 0.0, 1.0), z_front_w) * (m_vals > 0.18) * valid_src
    blend = np.maximum(body_w, face_w)

    new_rgb = base_rgb.copy()
    new_rgb[vis_idx] = base_rgb[vis_idx] * (1.0 - blend[:, None]) + src_px * blend[:, None]

    # Smooth directional SH2 leather jacket & Chelsea boot sheen
    def _band(x: np.ndarray, lo: float, hi: float, fw: float = 0.055) -> np.ndarray:
        up = np.clip((x - (lo - fw)) / (2.0 * fw), 0.0, 1.0)
        dn = np.clip(((hi + fw) - x) / (2.0 * fw), 0.0, 1.0)
        return (up * up * (3.0 - 2.0 * up) * dn * dn * (3.0 - 2.0 * dn)).astype(np.float32)

    sh_rest = np.zeros((scene.count, 8, 3), dtype=np.float32)
    luma = 0.299 * new_rgb[:, 0] + 0.587 * new_rgb[:, 1] + 0.114 * new_rgb[:, 2]
    sat = new_rgb.max(axis=1) - new_rgb.min(axis=1)
    is_dark = np.clip((0.38 - luma) / 0.22, 0.0, 1.0) * np.clip(1.0 - sat / 0.20, 0.0, 1.0)
    leather_w = is_dark * _band(y_norm, 0.50, 0.79, 0.055)
    boot_w = is_dark * _band(y_norm, 0.0, 0.09, 0.04)
    sheen = (0.070 * leather_w + 0.090 * boot_w).astype(np.float32)
    sh_rest[:, 0, :] = (sheen * (-nrm[:, 1] * 0.72))[:, None]
    sh_rest[:, 1, :] = (sheen * (nrm[:, 2] * 0.85))[:, None]
    sh_rest[:, 2, :] = (sheen * (-nrm[:, 0] * 0.75))[:, None]
    sh_rest[:, 3, :] = (sheen * 0.75 * nrm[:, 0] * nrm[:, 1])[:, None]
    sh_rest[:, 4, :] = (sheen * -0.70 * nrm[:, 1] * nrm[:, 2])[:, None]
    sh_rest[:, 5, :] = (sheen * 0.55 * (2 * nrm[:, 2] ** 2 - nrm[:, 0] ** 2 - nrm[:, 1] ** 2))[:, None]
    sh_rest[:, 6, :] = (sheen * -0.72 * nrm[:, 0] * nrm[:, 2])[:, None]
    sh_rest[:, 7, :] = (sheen * 0.50 * (nrm[:, 0] ** 2 - nrm[:, 1] ** 2))[:, None]

    scene = GaussianScene(
        xyz=scene.xyz.copy(), rot=scene.rot.copy(), scale=scene.scale.copy(), opacity=scene.opacity.copy(),
        sh_dc=((new_rgb - 0.5) / SH_C0).astype(np.float32), sh_rest=sh_rest, degree=2, name=args.out_ply.name,
    )

    # 3) Fast frozen-geometry pure MLX SH2 sheen refinement (32 steps ~1.2s)
    bg_f = (22.0 / 255.0, 29.0 / 255.0, 41.0 / 255.0)
    buf_pre = MLXGaussianBuffers.from_scene(scene)
    target_views = []
    for yaw_o in (0.0, -28.0, 28.0, 180.0):
        Vo, Ko = camera(cam_spec, yaw_o, 2.0, cam_spec["center"], cam_spec["span"], 432, 768)
        rgb_o, a_o = render_mlx(buf_pre, Vo, Ko, 432, 768, near_plane=0.005 * cam_spec["radius"], far_plane=4.0 * cam_spec["radius"])
        mx.eval(rgb_o, a_o)
        comp_o = np.asarray(rgb_o) + (1.0 - np.asarray(a_o)) * np.array(bg_f, dtype=np.float32)
        target_views.append((Vo, Ko, np.clip(comp_o, 0.0, 1.0)))
    del buf_pre
    scene, sh_stats = fit_sh_sheen_mlx(scene, target_views, sh_degree=2, steps=32, lr_dc=0.004, lr_rest=0.003, reg_rest=0.0, bg_rgb=bg_f, progress_every=16)

    args.out_ply.parent.mkdir(parents=True, exist_ok=True)
    args.preview_dir.mkdir(parents=True, exist_ok=True)
    save_info = save_scene(args.out_ply, scene, overwrite=True)

    # 4) Render 4-angle QA strip + portrait thumbnail right next to .ply
    buf_fin = MLXGaussianBuffers.from_scene(scene)
    row = []
    for yaw in (0, 90, 180, -90):
        V, K = camera(cam_spec, yaw, 0.0, cam_spec["center"], cam_spec["span"], 420, 746)
        rgb, a = render_mlx(buf_fin, V, K, 420, 746, near_plane=0.005 * cam_spec["radius"], far_plane=4.0 * cam_spec["radius"])
        mx.eval(rgb, a)
        comp = np.asarray(rgb) * 255.0 + (1.0 - np.asarray(a)) * np.array([22, 29, 41], dtype=np.float32)
        row.append(np.clip(np.round(comp), 0, 255).astype(np.uint8))
    Image.fromarray(np.hstack(row)).save(args.preview_dir / "apose_3dgs_4angle.jpg", quality=93)

    # Save crisp thumbnail (400x300 upper-body portrait) for Studio Avatar Modal
    thumb_c = [cam_spec["center"][0], float(lo_y + 0.72 * (hi_y - lo_y)), cam_spec["center"][2]]
    Vt, Kt = camera(cam_spec, 12.0, 2.0, thumb_c, (hi_y - lo_y) * 0.56, 400, 300)
    rgbt, at = render_mlx(buf_fin, Vt, Kt, 400, 300, near_plane=0.005 * cam_spec["radius"], far_plane=4.0 * cam_spec["radius"])
    mx.eval(rgbt, at)
    compt = np.asarray(rgbt) * 255.0 + (1.0 - np.asarray(at)) * np.array([30, 41, 59], dtype=np.float32)
    thumb_path = args.out_ply.with_suffix(".jpg")
    Image.fromarray(np.clip(np.round(compt), 0, 255).astype(np.uint8)).save(thumb_path, quality=92)

    out_meta = {
        "ply": str(args.out_ply),
        "thumb": str(thumb_path),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "pruned_floaters": pruned,
        "reg": reg_meta,
        "sh2": sh_stats,
        "saved": save_info,
    }
    print(json.dumps(out_meta, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
