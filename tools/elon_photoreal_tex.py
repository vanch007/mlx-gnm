#!/usr/bin/env python3
"""Photorealistic iris generator, pinhole projection, and Lab stage-light delighter for Elon GNM Head."""

from __future__ import annotations

import cv2
import numpy as np

from mlx_gnm.shape import GNMShapeMLX
from tools.build_elon_suit_gnmhead import sstep


def build_elon_photoreal_iris(sz: int = 512) -> np.ndarray:
    """Authentic Elon Musk deep steel-blue-grey-hazel iris + dark limbal ring + upper-eyelid AO shadow."""
    yy, xx = np.mgrid[0:sz, 0:sz].astype(np.float32)
    u = (xx - 0.5 * (sz - 1)) / (0.5 * sz)
    v = (yy - 0.5 * (sz - 1)) / (0.5 * sz)  # negative v = TOP of eyeball
    r = np.sqrt(u * u + v * v)
    ang = np.arctan2(v, u)

    # Warm lifelike sclera with natural orbital shading (realistic depth at BOTH closeup AND full-body distance!)
    scl = np.zeros((sz, sz, 3), np.float32)
    scl[..., 0] = 188.0 - 24.0 * sstep(0.38, 0.96, r)
    scl[..., 1] = 179.0 - 28.0 * sstep(0.38, 0.96, r)
    scl[..., 2] = 173.0 - 30.0 * sstep(0.38, 0.96, r)
    canth = np.exp(-((v / 0.24) ** 2)) * sstep(0.54, 0.94, np.abs(u))
    scl[..., 0] += 13.0 * canth; scl[..., 1] -= 10.0 * canth; scl[..., 2] -= 12.0 * canth

    rng = np.random.default_rng(19)
    nf = 360
    f1 = rng.normal(0.0, 1.0, nf).astype(np.float32)
    f1 = np.convolve(np.pad(f1, 2, mode="wrap"), [0.14, 0.22, 0.28, 0.22, 0.14], mode="valid")
    ia = (((ang + np.pi) / (2.0 * np.pi)) * nf).astype(np.int32) % nf
    fib = f1[ia]

    r_iris = 0.415
    t_ir = np.clip(r / r_iris, 0.0, 1.0)
    c_mid = np.array([20.0, 32.0, 38.0], np.float32)
    c_hi = np.array([48.0, 64.0, 68.0], np.float32)
    c_haz = np.array([58.0, 48.0, 32.0], np.float32)
    c_limb = np.array([8.0, 11.0, 14.0], np.float32)

    iris = c_mid[None, None, :] + np.clip(0.5 + 0.36 * fib, 0.0, 1.0)[..., None] * (c_hi - c_mid)
    w_haz = np.exp(-(((t_ir - 0.52) / 0.14) ** 2)) * 0.46
    iris = iris * (1.0 - w_haz[..., None]) + c_haz * w_haz[..., None]
    w_limb = sstep(0.72, 0.95, t_ir)
    iris = iris * (1.0 - 0.88 * w_limb[..., None]) + c_limb * (0.88 * w_limb[..., None])
    iris += np.clip(v / r_iris, 0.0, 1.0)[..., None] * (1.0 - w_limb[..., None]) * np.array([10.0, 12.0, 12.0], np.float32)

    m_iris = 1.0 - sstep(r_iris - 0.020, r_iris + 0.015, r)
    img = scl * (1.0 - m_iris[..., None]) + iris * m_iris[..., None]

    # Natural human pupil ratio (`r < 0.212`) + strong realistic upper-eyelid ambient occlusion shadow
    m_pup = 1.0 - sstep(0.192, 0.215, r)
    img = img * (1.0 - m_pup[..., None]) + np.array([5.0, 6.0, 8.0], np.float32) * m_pup[..., None]
    lid_ao = 1.0 - 0.56 * sstep(0.04, -0.34, v)
    img *= lid_ao[..., None]
    return np.clip(img, 0, 255).astype(np.uint8)


def pinhole_project_np(pts: np.ndarray, fl: np.ndarray, pp: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    z = np.maximum(pts[:, 2], 1e-4)
    return fl[0] * (pts[:, 0] / z) + pp[0], fl[1] * (pts[:, 1] / z) + pp[1]


def reinhard_lab_match(
    src_rgb: np.ndarray,
    src_skin_m: np.ndarray,
    ref_med: np.ndarray,
    ref_std: np.ndarray,
    strength: float = 0.78,
) -> np.ndarray:
    """Color-match outdoor profile DSLR photos to neutral studio daylight white balance via skin-only Lab stats."""
    lab = cv2.cvtColor(np.clip(src_rgb, 0, 255).astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)
    s_vals = lab[src_skin_m]
    if len(s_vals) < 100:
        return src_rgb.astype(np.float32)
    s_med = np.median(s_vals, axis=0)
    s_std = np.maximum(np.std(s_vals, axis=0), 1.0)
    out = lab.copy()
    for c in range(3):
        sc = np.clip(ref_std[c] / s_std[c], 0.65, 1.40) * 0.55 + 0.45
        matched = (lab[..., c] - s_med[c]) * sc + ref_med[c]
        out[..., c] = lab[..., c] * (1.0 - strength) + matched * strength
    return cv2.cvtColor(np.clip(out, 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB).astype(np.float32)


def delight_stage_color_cast(
    rgb: np.ndarray,
    v_posed_k: np.ndarray,
    fl_k: np.ndarray,
    pp_k: np.ndarray,
    head_model: GNMShapeMLX,
    valid_m: np.ndarray,
    ref_med: np.ndarray,
    chroma_str: float = 0.94,
    luma_str: float = 0.48,
) -> np.ndarray:
    """Remove directional colored stage gels (purple/orange split) via normalized-conv Lab low-freq flat-fielding.

    Preserves 100% of high-frequency 4K DSLR skin pores, brows, wrinkles, stubble, and natural lip colors.
    """
    h, w = rgb.shape[:2]
    skin_m = np.asarray(head_model.vertex_group_mask("skin_exterior"), bool)
    ux_f, uy_f = pinhole_project_np(v_posed_k[skin_m], fl_k, pp_k)
    face_w = max(80.0, float(np.percentile(ux_f, 95) - np.percentile(ux_f, 5)))
    sig = max(20.0, face_w * 0.105)

    face_hull = np.zeros((h, w), np.uint8)
    pts_f = np.round(np.stack([ux_f, uy_f], 1)).astype(np.int32)
    if len(pts_f) >= 4:
        cv2.fillConvexPoly(face_hull, cv2.convexHull(pts_f), 255)

    def _hull_mask(vmask: np.ndarray) -> np.ndarray:
        m_out = np.zeros((h, w), np.uint8)
        px, py = pinhole_project_np(v_posed_k[vmask], fl_k, pp_k)
        p_pts = np.round(np.stack([px, py], 1)).astype(np.int32)
        if len(p_pts) >= 4:
            cv2.fillConvexPoly(m_out, cv2.convexHull(p_pts), 255)
        return m_out

    lip_u8 = _hull_mask(
        np.asarray(head_model.vertex_group_mask("upper_lip"), bool)
        | np.asarray(head_model.vertex_group_mask("lower_lip"), bool)
    )
    brow_u8 = _hull_mask(
        np.asarray(head_model.vertex_group_mask("left_brow_region"), bool)
        | np.asarray(head_model.vertex_group_mask("right_brow_region"), bool)
    )
    blur_r = max(4.0, face_w * 0.015)
    lip_f = cv2.GaussianBlur((lip_u8 > 0).astype(np.float32), (0, 0), blur_r)
    brow_f = cv2.GaussianBlur((brow_u8 > 0).astype(np.float32), (0, 0), blur_r)

    lum = rgb.mean(2)
    skin_w = ((face_hull > 0) & (valid_m > 0.65) & (lip_u8 == 0) & (brow_u8 == 0) & (lum > 76.0) & (lum < 238.0)).astype(np.float32)
    if skin_w.sum() < 500:
        return rgb.astype(np.float32)

    lab = cv2.cvtColor(np.clip(rgb, 0, 255).astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)
    dw, dh = max(32, w // 4), max(32, h // 4)
    sw_s = cv2.resize(skin_w, (dw, dh), interpolation=cv2.INTER_AREA)
    w_blur = np.maximum(cv2.GaussianBlur(sw_s, (0, 0), sig / 4.0), 1e-4)
    out = lab.copy()
    # Protect lips on L/a/b so natural lip tone stays vivid; protect brows on L only so purple gel around brow is removed!
    for c, str_c, lp_k, br_k, lim in (
        (0, luma_str, 0.72, 0.78, 34.0),
        (1, chroma_str, 0.68, 0.12, 28.0),
        (2, chroma_str, 0.58, 0.12, 28.0),
    ):
        ch_s = cv2.resize(lab[..., c] * skin_w, (dw, dh), interpolation=cv2.INTER_AREA)
        low_s = cv2.GaussianBlur(ch_s, (0, 0), sig / 4.0) / w_blur
        low_full = cv2.resize(low_s, (w, h), interpolation=cv2.INTER_LINEAR)
        delta = np.clip(ref_med[c] - low_full, -lim, lim)
        eff = str_c * np.clip(1.0 - lp_k * lip_f - br_k * brow_f, 0.0, 1.0)
        out[..., c] = np.clip(lab[..., c] + eff * delta, 0.0, 255.0)
    return cv2.cvtColor(out.astype(np.uint8), cv2.COLOR_LAB2RGB).astype(np.float32)


def prep_photo_clean(
    rgb: np.ndarray,
    v_posed_k: np.ndarray,
    fl_k: np.ndarray,
    pp_k: np.ndarray,
    head_model: GNMShapeMLX,
    is_profile: bool,
    has_open_teeth: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Clean real 4K DSLR photo for neutral-head UV projection (strict eye-slit inpaint, zero lip smudge!)."""
    h, w = rgb.shape[:2]
    out = rgb.astype(np.float32).copy()
    out = np.clip(out + 0.34 * (out - cv2.GaussianBlur(out, (0, 0), 1.2)), 0, 255)

    # 1) Inpaint STRICTLY inside open eye palpebral aperture (`eye_sockets`), keeping real brows & upper lids!
    eye_m = np.asarray(head_model.vertex_group_mask("eye_sockets"), bool)
    eye_mask = np.zeros((h, w), np.uint8)
    for side_m in (eye_m & (v_posed_k[:, 0] < np.median(v_posed_k[eye_m, 0])), eye_m & (v_posed_k[:, 0] >= np.median(v_posed_k[eye_m, 0]))):
        if side_m.sum() < 10:
            continue
        ux, uy = pinhole_project_np(v_posed_k[side_m], fl_k, pp_k)
        pts = np.round(np.stack([ux, uy], 1)).astype(np.int32)
        if len(pts) >= 4:
            cv2.fillConvexPoly(eye_mask, cv2.convexHull(pts), 255)
    eye_erode = cv2.erode(eye_mask, np.ones((5, 5), np.uint8), iterations=1) if not is_profile else eye_mask
    if eye_erode.any():
        out_bgr = cv2.inpaint(cv2.cvtColor(out.astype(np.uint8), cv2.COLOR_RGB2BGR), eye_erode, 4, cv2.INPAINT_TELEA)
        out = cv2.cvtColor(out_bgr, cv2.COLOR_BGR2RGB).astype(np.float32)

    # 2) Only inpaint teeth on open-smile photos; closed-mouth 2025 photos keep 100% REAL untouched Elon lips!
    if has_open_teeth and not is_profile:
        ms_m = np.asarray(head_model.vertex_group_mask("teeth"), bool)
        ux, uy = pinhole_project_np(v_posed_k[ms_m], fl_k, pp_k)
        x0, x1 = max(0, int(ux.min()) - 6), min(w - 1, int(ux.max()) + 6)
        y0, y1 = max(0, int(uy.min()) - 6), min(h - 1, int(uy.max()) + 6)
        if x1 > x0 + 4 and y1 > y0 + 4:
            roi = out[y0:y1, x0:x1]
            lum_r, sat_r = roi.mean(2), roi.max(2) - roi.min(2)
            is_tooth = ((lum_r > 135.0) & (sat_r < 42.0)) | (lum_r < 58.0)
            ms_hull = np.zeros((h, w), np.uint8)
            ms_pts = np.round(np.stack(pinhole_project_np(v_posed_k[np.asarray(head_model.vertex_group_mask("mouth_sock"), bool)], fl_k, pp_k), 1)).astype(np.int32)
            if len(ms_pts) >= 4:
                cv2.fillConvexPoly(ms_hull, cv2.convexHull(ms_pts), 255)
            tooth_m = np.zeros((h, w), np.uint8)
            tooth_m[y0:y1, x0:x1] = (is_tooth & (ms_hull[y0:y1, x0:x1] > 0)).astype(np.uint8) * 255
            tooth_m = cv2.dilate(tooth_m, np.ones((5, 5), np.uint8), iterations=1)
            if tooth_m.any():
                out_bgr = cv2.inpaint(cv2.cvtColor(out.astype(np.uint8), cv2.COLOR_RGB2BGR), tooth_m, 6, cv2.INPAINT_TELEA)
                out = cv2.cvtColor(out_bgr, cv2.COLOR_BGR2RGB).astype(np.float32)

    # 3) Clean soft photo validity mask (rejects backdrop, white shirt collar, blue sky, dark suit!)
    lum = out.mean(2)
    sat = out.max(2) - out.min(2)
    valid = np.ones((h, w), np.float32)
    if is_profile:
        sky = (out[..., 2] > out[..., 0] + 2.0) & (lum > 118.0)
        jkt = (lum < 82.0) & (out[..., 2] >= out[..., 0] - 4.0)
        valid[sky | jkt] = 0.0
    else:
        bg_shirt = (sat < 26.0) & (lum > 176.0)
        dark_jkt = (lum < 52.0) & (sat < 22.0)
        valid[bg_shirt | dark_jkt] = 0.0
    valid_bin = (valid > 0.5).astype(np.uint8)
    valid_bin = cv2.erode(valid_bin, np.ones((7 if is_profile else 5, 7 if is_profile else 5), np.uint8), iterations=1)
    valid = cv2.GaussianBlur(valid_bin.astype(np.float32), (11, 11), 3.0)
    return out, valid
