#!/usr/bin/env python3
"""Cinematic Lookdev Detail Engine for Elon GNM Head (Scheme B):
  1. True crack-free Loop subdivision (11.6K -> ~46K verts) with exact 36-morph & skinning propagation
     + sub-millimeter real-DSLR photometric micro-displacement.
  2. Native 4K (4096x4096) multi-scale pore/crease normal map + 4K ORM (Cavity/AO + Anatomical Roughness).
  3. Real-photo dynamic expression wrinkle normal maps (Smile crow's feet/nasolabial + Frown/forehead).
  4. 3D upper/lower curved eyelashes (`ElonEyelashes.glb`) + wet glossy tear-line meniscus (`ElonTearLine.glb`)
     morph-locked to all 36 native GNM eyelid expressions.
  5. Procedural 2K/4K tailored suit/shirt/tie woven fabric micro-normal & roughness maps (`SuitBody`).
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree

from tools.build_elon_suit_gnmhead import sstep, write_glb
from tools.elon_photoreal_hair import height_to_normal_rgb
from tools.elon_photoreal_tex import pinhole_project_np
from tools.elon_suit_mv4_baker import compute_normals, dilate_rgb, sample_view_bilinear


def loop_subdivide_head(
    pos: np.ndarray,
    uv: np.ndarray,
    tris: np.ndarray,
    skin_w: np.ndarray,
    dv_morphs: np.ndarray,
    pin_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact crack-free 1x Loop subdivision over 3D geometry while preserving UV seams, skinning & 36 morphs."""
    n_v, n_f = len(pos), len(tris)
    n_m = dv_morphs.shape[0]

    # Map UV-split vertices onto welded 3D geometric vertex IDs so UV seams never crack apart!
    q_pts = np.round(pos * 1e5).astype(np.int64)
    _, g_first, v_to_g = np.unique(q_pts, axis=0, return_index=True, return_inverse=True)
    n_g = len(g_first)
    g_pos = pos[g_first].astype(np.float64)
    g_dv = dv_morphs[:, g_first, :].astype(np.float32)  # (M, n_g, 3)
    g_pin = np.zeros(n_g, bool)
    np.logical_or.at(g_pin, v_to_g, pin_mask)

    # Collect 3D geometric edge adjacency -> opposite vertices for interior edges
    g_tris = v_to_g[tris]
    g_edge_opps: dict[tuple[int, int], list[int]] = {}
    g_nbs: list[set[int]] = [set() for _ in range(n_g)]
    for a, b, c in g_tris.tolist():
        g_nbs[a].update((b, c)); g_nbs[b].update((a, c)); g_nbs[c].update((a, b))
        for u, v, opp in ((a, b, c), (b, c, a), (c, a, b)):
            ek = (u, v) if u < v else (v, u)
            g_edge_opps.setdefault(ek, []).append(opp)

    g_bnd = np.zeros(n_g, bool)
    for (u, v), opps in g_edge_opps.items():
        if len(opps) != 2:
            g_bnd[u] = g_bnd[v] = True

    # 1) Loop update on original geometric vertices (pin boundary & mouth_sock so zero lip poke-through!)
    g_pos_new = g_pos.copy()
    g_dv_new = g_dv.copy()
    for gi in range(n_g):
        if g_bnd[gi] or g_pin[gi]:
            continue
        nbs = list(g_nbs[gi])
        k = len(nbs)
        if k < 3:
            continue
        beta = 0.1875 if k == 3 else 0.375 / k
        w0 = 1.0 - k * beta
        g_pos_new[gi] = w0 * g_pos[gi] + beta * g_pos[nbs].sum(axis=0)
        g_dv_new[:, gi, :] = w0 * g_dv[:, gi, :] + beta * g_dv[:, nbs, :].sum(axis=1)

    new_pos_list = [g_pos_new[v_to_g].astype(np.float32)]
    new_uv_list = [uv.astype(np.float32)]
    new_sw_list = [skin_w.astype(np.float32)]
    new_dv_list = [g_dv_new[:, v_to_g, :].astype(np.float32)]

    # 2) Edge midpoints (keyed per UV-vertex pair so UV seams remain exact, position computed from 3D geometric edge!)
    uv_edge_mid: dict[tuple[int, int], int] = {}
    mid_pos_buf: list[np.ndarray] = []
    mid_uv_buf: list[np.ndarray] = []
    mid_sw_buf: list[np.ndarray] = []
    mid_dv_buf: list[np.ndarray] = []

    def get_mid(vi: int, vj: int) -> int:
        ek_uv = (vi, vj) if vi < vj else (vj, vi)
        hit = uv_edge_mid.get(ek_uv)
        if hit is not None:
            return hit
        idx = n_v + len(mid_pos_buf)
        uv_edge_mid[ek_uv] = idx
        ga, gb = int(v_to_g[vi]), int(v_to_g[vj])
        ek_g = (ga, gb) if ga < gb else (gb, ga)
        opps = g_edge_opps.get(ek_g, [])
        if len(opps) == 2 and (not g_pin[ga]) and (not g_pin[gb]):
            o0, o1 = opps[0], opps[1]
            mp = 0.375 * (g_pos[ga] + g_pos[gb]) + 0.125 * (g_pos[o0] + g_pos[o1])
            mdv = 0.375 * (g_dv[:, ga, :] + g_dv[:, gb, :]) + 0.125 * (g_dv[:, o0, :] + g_dv[:, o1, :])
        else:
            mp = 0.5 * (g_pos[ga] + g_pos[gb])
            mdv = 0.5 * (g_dv[:, ga, :] + g_dv[:, gb, :])
        mid_pos_buf.append(mp.astype(np.float32))
        mid_uv_buf.append((0.5 * (uv[vi] + uv[vj])).astype(np.float32))
        sw_m = 0.5 * (skin_w[vi] + skin_w[vj])
        sw_m /= max(float(sw_m.sum()), 1e-6)
        mid_sw_buf.append(sw_m.astype(np.float32))
        mid_dv_buf.append(mdv.astype(np.float32))
        return idx

    new_tris = np.empty((n_f * 4, 3), dtype=np.uint32)
    for fi, (a, b, c) in enumerate(tris.tolist()):
        ab = get_mid(a, b)
        bc = get_mid(b, c)
        ca = get_mid(c, a)
        o = fi * 4
        new_tris[o] = (a, ab, ca)
        new_tris[o + 1] = (ab, b, bc)
        new_tris[o + 2] = (ca, bc, c)
        new_tris[o + 3] = (ab, bc, ca)

    new_pos_list.append(np.asarray(mid_pos_buf, np.float32))
    new_uv_list.append(np.asarray(mid_uv_buf, np.float32))
    new_sw_list.append(np.asarray(mid_sw_buf, np.float32))
    new_dv_list.append(np.stack(mid_dv_buf, axis=1).astype(np.float32))  # (M, n_e, 3)

    out_pos = np.vstack(new_pos_list)
    out_uv = np.vstack(new_uv_list)
    out_sw = np.vstack(new_sw_list)
    out_dv = np.concatenate(new_dv_list, axis=1)
    print(f"  Loop 1x Subdiv GNMFullHead: v {n_v} -> {len(out_pos)} | t {n_f} -> {len(new_tris)} | morphs={out_dv.shape}")
    return out_pos, out_uv, new_tris, out_sw, out_dv


def apply_photometric_micro_displacement(
    pos: np.ndarray,
    tris: np.ndarray,
    uv: np.ndarray,
    h_disp_4k: np.ndarray,
    max_disp_m: float = 0.00042,
) -> np.ndarray:
    """Sculpt sub-millimeter real-DSLR facial relief (brows, eye folds, nasolabial, ears) onto ~46K head mesh."""
    sz = h_disp_4k.shape[0]
    nrm = compute_normals(pos, tris)
    ux = np.clip(uv[:, 0] * (sz - 1), 0.0, sz - 1.001)
    uy = np.clip(uv[:, 1] * (sz - 1), 0.0, sz - 1.001)
    x0, y0 = ux.astype(np.int32), uy.astype(np.int32)
    fx, fy = ux - x0, uy - y0
    h00 = h_disp_4k[y0, x0]
    h10 = h_disp_4k[y0, x0 + 1]
    h01 = h_disp_4k[y0 + 1, x0]
    h11 = h_disp_4k[y0 + 1, x0 + 1]
    h_val = (1 - fx) * (1 - fy) * h00 + fx * (1 - fy) * h10 + (1 - fx) * fy * h01 + fx * fy * h11
    # Mask strictly front face + ears, ZERO on oral cavity UV corner, eye openings, lips border & neck!
    not_oral = ((uv[:, 0] > 0.05) | (uv[:, 1] > 0.05)).astype(np.float32)
    y = pos[:, 1]; z = pos[:, 2]; ax = np.abs(pos[:, 0])
    face_zone = sstep(1.622, 1.650, y) * sstep(1.805, 1.778, y) * sstep(-0.025, 0.035, z)
    not_lip_seam = 1.0 - np.exp(-(((y - 1.658) / 0.009) ** 2 + (ax / 0.032) ** 2))
    not_eye_slit = 1.0 - np.exp(-(((y - 1.733) / 0.009) ** 2 + ((ax - 0.032) / 0.015) ** 2))
    mask = not_oral * face_zone * not_lip_seam * not_eye_slit
    disp = np.clip(h_val * 0.0045, -max_disp_m, max_disp_m) * mask
    out = pos + nrm * disp[:, None]
    print(f"  Applied 4K photometric micro-displacement: p95={np.percentile(np.abs(disp)*1000, 95):.3f}mm max={np.abs(disp).max()*1000:.3f}mm")
    return out.astype(np.float32)


def multiscale_height_to_normal(
    h_field: np.ndarray,
    scales: tuple[tuple[int, float], ...] = ((1, 1.0), (2, 1.8), (4, 2.6), (8, 2.2)),
    gain: float = 1.0,
    target_p95: float | None = None,
    active_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Multi-scale pyramid Scharr gradient -> true film-grade OpenGL/glTF tangent-space normal map.

    Single-scale Scharr/32 on 4K images severely under-scales multi-pixel pores/wrinkles (~1-2 deg tilt,
    looking flat purple). Pyramid gradients across 1x/2x/4x/8x strides capture physical micro-to-meso slope!
    """
    h0, w0 = h_field.shape
    gx_tot = np.zeros((h0, w0), np.float32)
    gy_tot = np.zeros((h0, w0), np.float32)
    hf = h_field.astype(np.float32)
    for div, wt in scales:
        sub = hf if div == 1 else cv2.resize(hf, (max(8, w0 // div), max(8, h0 // div)), interpolation=cv2.INTER_AREA)
        gx = cv2.Scharr(sub, cv2.CV_32F, 1, 0) / 32.0
        gy = cv2.Scharr(sub, cv2.CV_32F, 0, 1) / 32.0
        if div > 1:
            gx = cv2.resize(gx, (w0, h0), interpolation=cv2.INTER_LINEAR)
            gy = cv2.resize(gy, (w0, h0), interpolation=cv2.INTER_LINEAR)
        gx_tot += gx * wt
        gy_tot += gy * wt
    if target_p95 is not None:
        mag = np.sqrt(gx_tot * gx_tot + gy_tot * gy_tot)
        m = (active_mask > 0.25) if active_mask is not None else (mag > 1e-4)
        if m.any():
            p95 = float(np.percentile(mag[m], 95))
            if p95 > 1e-6:
                gain = float(np.clip(target_p95 / p95, 0.5, 45.0))
    nx = np.clip(-gx_tot * gain, -2.2, 2.2)
    ny = np.clip(+gy_tot * gain, -2.2, 2.2)
    nz = np.ones_like(nx, np.float32)
    inv = 1.0 / np.maximum(np.sqrt(nx * nx + ny * ny + nz * nz), 1e-6)
    out = np.stack([nx * inv * 0.5 + 0.5, ny * inv * 0.5 + 0.5, nz * inv * 0.5 + 0.5], axis=-1)
    return np.clip(out * 255.0, 0, 255).astype(np.uint8)


def build_head_4k_pbr_maps(
    albedo_4k: np.ndarray,
    valid_4k: np.ndarray,
    yv: np.ndarray,
    xv: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    es_v: np.ndarray,
    ms_deep_w: np.ndarray,
    ul_v: np.ndarray,
    ll_v: np.ndarray,
    ear_v: np.ndarray,
    brow_v: np.ndarray,
    chin_v: np.ndarray,
    uh: np.ndarray,
    col: np.ndarray,
    out_dir: Path,
    scr_dir: Path,
    lum_override: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Bake TRUE 4K (4096x4096) film-grade Normal Map + 4K ORM (Cavity/AO + Anatomical Roughness) + relief."""
    sz = albedo_4k.shape[0]
    lum_4k = lum_override.astype(np.float32) if lum_override is not None else (0.299 * albedo_4k[..., 0] + 0.587 * albedo_4k[..., 1] + 0.114 * albedo_4k[..., 2]).astype(np.float32) / 255.0
    g_fine = cv2.GaussianBlur(lum_4k, (0, 0), 2.0)
    g_med = cv2.GaussianBlur(lum_4k, (0, 0), 8.5)
    g_broad = cv2.GaussianBlur(lum_4k, (0, 0), 22.0)
    hp_fine = lum_4k - g_fine
    hp_med = g_fine - g_med
    hp_broad = g_med - g_broad

    # Full exposed-skin coverage (face + ears + neck + lips; exclude ONLY deep oral cavity, eye sockets, under-hair scalp!)
    skin_cov = np.zeros((sz, sz), np.float32)
    face_front = sstep(-0.045, 0.035, z)
    neck_band = sstep(1.66, 1.59, y) * 0.65
    skin_w_v = np.clip(np.maximum(face_front, np.maximum(ear_v * 0.90, neck_band)), 0.40, 1.0)
    skin_w_v *= (1.0 - 0.85 * uh) * (1.0 - ms_deep_w) * (1.0 - sstep(0.28, 0.85, es_v))
    skin_cov[yv, xv] = skin_w_v
    fm_blur = cv2.GaussianBlur(skin_cov, (15, 15), 4.0)

    # Multi-scale real dermal micro-pores + vertical lip fissures + neck rings (anisotropic human skin relief!)
    rng_p = np.random.default_rng(314)
    pores_fine = cv2.GaussianBlur(rng_p.normal(0.0, 0.022, (sz, sz)).astype(np.float32), (3, 3), 0.9)
    pores_med = cv2.resize(
        cv2.GaussianBlur(rng_p.normal(0.0, 0.018, (sz // 2, sz // 2)).astype(np.float32), (5, 5), 1.3),
        (sz, sz),
        interpolation=cv2.INTER_LINEAR,
    )
    lip_detail = np.zeros((sz, sz), np.float32)
    lip_mask_v = np.clip(ul_v + ll_v, 0.0, 1.0) * (1.0 - ms_deep_w)
    lip_fissures = (0.60 * np.sin(x * 1650.0 + 1.8 * np.sin(y * 320.0)) + 0.40 * np.cos(x * 2650.0 - y * 180.0)) * 0.016 * lip_mask_v
    neck_rings = np.sin(y * 420.0 + 0.6 * np.sin(x * 45.0)) * 0.008 * sstep(1.645, 1.595, y) * sstep(-0.02, 0.06, z)
    lip_detail[yv, xv] = lip_fissures + neck_rings
    lip_detail = cv2.GaussianBlur(lip_detail, (3, 3), 0.7)

    # Calibrate to true AAA/MetaHuman film skin normal amplitude (p95 ~ 0.62 -> ~68/128 tangent deflection!)
    h_nrm_4k = (hp_fine * 1.40 + hp_med * 1.50 + hp_broad * 0.70 + pores_fine * 0.65 + pores_med * 0.45 + lip_detail) * fm_blur
    head_nrm_rgb = multiscale_height_to_normal(
        h_nrm_4k,
        scales=((1, 1.0), (2, 1.7), (4, 2.3), (8, 1.8)),
        target_p95=0.62,
        active_mask=fm_blur,
    )
    cv2.imwrite(str(out_dir / "GNMFullHead_normal.png"), cv2.cvtColor(head_nrm_rgb, cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(scr_dir / "photoreal_head_nrm_qa.jpg"), cv2.cvtColor(cv2.resize(head_nrm_rgb, (2048, 2048), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 92])

    # Medium-scale relief field for sub-mm geometric micro-displacement on 46K mesh
    h_disp_4k = (hp_med * 0.75 + hp_broad * 0.65) * fm_blur

    # === 4K Anatomical Cavity / Ambient Occlusion (R channel of ORM -> glTF occlusionTexture!) ===
    valleys = np.clip(-(hp_fine * 1.2 + hp_med * 1.8), 0.0, 0.14) / 0.14
    ao_4k = np.full((sz, sz), 255.0, np.float32)
    ao_4k -= (valleys * 58.0 * fm_blur)
    # Anatomical recess shading: nostrils, eyelid fold crease, lip parting seam, ear concha, hairline root AO
    ao_v = np.ones(len(yv), np.float32)
    ao_v -= 0.24 * sstep(0.10, 0.75, es_v)
    ao_v -= 0.18 * np.sqrt(np.clip(ul_v * ll_v * 4.0, 0.0, 1.0))
    ao_v -= 0.14 * ear_v * sstep(160.0, 95.0, col.mean(1))
    ao_v -= 0.18 * sstep(0.0, 0.55, uh) * sstep(1.0, 0.35, uh)
    ao_v -= 0.38 * ms_deep_w
    ao_4k[yv, xv] = np.clip(ao_4k[yv, xv] * np.clip(ao_v, 0.45, 1.0), 115.0, 255.0)
    ao_u8 = ao_4k.astype(np.uint8)

    # === 4K Anatomical Roughness (G channel of ORM: oily T-zone & wet lips, satin cheeks, matte brows/stubble) ===
    t_zone = np.exp(-(((x + 0.003) / 0.028) ** 2 + ((y - 1.718) / 0.064) ** 2)) * sstep(0.04, 0.10, z)
    nose_tip = np.exp(-(((x + 0.003) / 0.014) ** 2 + ((y - 1.695) / 0.016) ** 2)) * sstep(0.08, 0.12, z)
    lip_sh = np.clip(ul_v + ll_v, 0.0, 1.0)
    dark_hair_px = sstep(140.0, 90.0, col.mean(1)) * np.clip(brow_v + chin_v * 0.85 + uh, 0.0, 1.0)
    rgh = 138.0 - 34.0 * t_zone - 22.0 * nose_tip - 52.0 * lip_sh + 74.0 * dark_hair_px
    rgh_4k = np.full((sz, sz), 144, np.uint8)
    rgh_4k[yv, xv] = np.clip(rgh, 68, 228).astype(np.uint8)

    mr_4k = dilate_rgb(np.stack([ao_u8, rgh_4k, np.zeros_like(rgh_4k)], axis=-1), valid_4k, iters=16)
    cv2.imwrite(str(out_dir / "GNMFullHead_ao.png"), mr_4k[..., 0])
    return mr_4k, h_disp_4k, lum_4k


def bake_expression_wrinkle_normals(
    fit,
    head,
    head_tris: np.ndarray,
    yv: np.ndarray,
    xv: np.ndarray,
    tids: np.ndarray,
    b0: np.ndarray,
    b1: np.ndarray,
    b2: np.ndarray,
    ov_sk: np.ndarray,
    t_sk: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    es_v: np.ndarray,
    ul_v: np.ndarray,
    ll_v: np.ndarray,
    ms_v: np.ndarray,
    ear_v: np.ndarray,
    brow_v: np.ndarray,
    uh: np.ndarray,
    neutral_lum_4k: np.ndarray,
    static_dir: Path,
    scr_dir: Path,
) -> tuple[Path, Path]:
    """Bake visually verified real-DSLR Smile (crow's feet + nasolabial) & Frown (glabella + forehead) normal maps."""
    photo_tags = [str(s) for s in fit["photo_tags"]]
    photo_paths = [Path(str(s)) for s in fit["photo_paths"]]
    v_posed = list(fit["v_posed"].astype(np.float32))
    fl_all = list(fit["fl"].astype(np.float32))
    pp_all = list(fit["pp"].astype(np.float32))

    # Merge visually verified extra real-expression poses (`15_frown_forehead_2023`, `16_front_smile_2019`)
    extra_p = scr_dir / "wrinkle_extra_poses.npz"
    if extra_p.exists():
        ex = np.load(extra_p, allow_pickle=True)
        for t, p, vp, fl, pp in zip(ex["photo_tags"], ex["photo_paths"], ex["v_posed"], ex["fl"], ex["pp"]):
            photo_tags.append(str(t))
            photo_paths.append(Path(str(p)))
            v_posed.append(vp.astype(np.float32))
            fl_all.append(fl.astype(np.float32))
            pp_all.append(pp.astype(np.float32))

    tag_to_idx = {t: i for i, t in enumerate(photo_tags)}
    nose_idx = np.where(np.asarray(head.vertex_group_mask("nose_region"), bool))[0]
    vi0, vi1, vi2 = ov_sk[t_sk[tids, 0]], ov_sk[t_sk[tids, 1]], ov_sk[t_sk[tids, 2]]
    sz_4k = neutral_lum_4k.shape[0]
    neu_2k = cv2.resize(neutral_lum_4k, (2048, 2048), interpolation=cv2.INTER_AREA)
    neu_hp_2k = cv2.GaussianBlur(neu_2k, (0, 0), 1.4) - cv2.GaussianBlur(neu_2k, (0, 0), 14.0)

    def _project_expr_normal(
        weighted_tags: list[tuple[str, float]],
        region_w: np.ndarray,
        out_name: str,
        target_p95: float,
    ) -> Path:
        acc = np.zeros(len(yv), np.float32)
        wac = np.zeros(len(yv), np.float32)
        for tag, wt_photo in weighted_tags:
            if tag not in tag_to_idx:
                continue
            k = tag_to_idx[tag]
            bgr = cv2.imread(str(photo_paths[k]), cv2.IMREAD_COLOR)
            if bgr is None:
                continue
            lum = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
            nk_arr = compute_normals(v_posed[k], head_tris)
            vdir_n = -v_posed[k][nose_idx] / np.maximum(np.linalg.norm(v_posed[k][nose_idx], axis=1, keepdims=True), 1e-6)
            if float(np.median(np.sum(nk_arr[nose_idx] * vdir_n, axis=1))) < 0.0:
                nk_arr = -nk_arr
            pk = b0[:, None] * v_posed[k][vi0] + b1[:, None] * v_posed[k][vi1] + b2[:, None] * v_posed[k][vi2]
            nk = b0[:, None] * nk_arr[vi0] + b1[:, None] * nk_arr[vi1] + b2[:, None] * nk_arr[vi2]
            nk /= np.maximum(np.linalg.norm(nk, axis=1, keepdims=True), 1e-6)
            vdir = -pk / np.maximum(np.linalg.norm(pk, axis=1, keepdims=True), 1e-6)
            cos_k = np.maximum(0.0, np.sum(nk * vdir, axis=1))
            uk, vk = pinhole_project_np(pk, fl_all[k], pp_all[k])
            vm = np.ones_like(lum)
            ck, mk = sample_view_bilinear(np.repeat(lum[..., None], 3, axis=-1), vm, uk, vk)
            wk = (cos_k ** 2.0) * mk * float(wt_photo)
            acc += ck[:, 0] * wk
            wac += wk
        img_4k = np.zeros((sz_4k, sz_4k), np.float32)
        ok = wac > 0.05
        img_4k[yv[ok], xv[ok]] = acc[ok] / wac[ok]
        img_2k = cv2.resize(img_4k, (2048, 2048), interpolation=cv2.INTER_AREA)
        hp_2k = cv2.GaussianBlur(img_2k, (0, 0), 1.4) - cv2.GaussianBlur(img_2k, (0, 0), 14.0)

        m_4k = np.zeros((sz_4k, sz_4k), np.float32)
        m_4k[yv, xv] = region_w
        m_2k = cv2.GaussianBlur(cv2.resize(m_4k, (2048, 2048), interpolation=cv2.INTER_AREA), (15, 15), 4.0)

        # Delta isolates real NEW expression creases relative to neutral baseline, amplified to true AAA normal scale!
        h_wr = np.clip(hp_2k - 0.55 * neu_hp_2k, -0.22, 0.22) * m_2k
        nrm_rgb = multiscale_height_to_normal(
            h_wr,
            scales=((1, 0.9), (2, 1.8), (4, 2.8), (8, 2.2)),
            target_p95=target_p95,
            active_mask=m_2k,
        )
        # Hard-clean pixels strictly outside active wrinkle zone back to exact flat (128,128,255)
        fade = np.clip((m_2k - 0.03) / 0.14, 0.0, 1.0)[..., None]
        flat = np.array([128.0, 128.0, 255.0], np.float32)[None, None, :]
        nrm_clean = np.clip(flat * (1.0 - fade) + nrm_rgb.astype(np.float32) * fade, 0, 255).astype(np.uint8)
        out_p = static_dir / out_name
        cv2.imwrite(str(out_p), cv2.cvtColor(nrm_clean, cv2.COLOR_RGB2BGR))
        cv2.imwrite(str(scr_dir / out_name.replace(".png", "_qa.jpg")), cv2.cvtColor(nrm_clean, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 92])
        return out_p

    ax = np.abs(x + 0.003)
    # Strict exclusion masks so eyes, lip slit, ears, brows & hairline NEVER bleed into wrinkle normal maps!
    no_eye = 1.0 - sstep(0.02, 0.16, es_v)
    no_eye_wide = 1.0 - np.exp(-(((ax - 0.030) / 0.017) ** 2 + ((y - 1.727) / 0.011) ** 2))
    no_lip = 1.0 - np.clip(sstep(0.05, 0.25, ul_v + ll_v + ms_v), 0.0, 1.0)
    no_ear = 1.0 - sstep(0.05, 0.25, ear_v)
    no_hair = 1.0 - sstep(0.02, 0.20, uh)
    no_brow = 1.0 - sstep(0.03, 0.28, brow_v)

    # Smile zone: outer crow's feet + lower-lid squint puffs + deep nasolabial smile folds (ZERO eye/lip/ear bleed!)
    crows = np.exp(-(((ax - 0.056) / 0.017) ** 2 + ((y - 1.726) / 0.016) ** 2))
    under_eye = 0.75 * np.exp(-(((ax - 0.032) / 0.018) ** 2 + ((y - 1.711) / 0.009) ** 2))
    nasolab = np.exp(-(((ax - 0.037) / 0.019) ** 2 + ((y - 1.678) / 0.026) ** 2))
    smile_w = np.clip(crows + under_eye + nasolab, 0.0, 1.0) * sstep(0.030, 0.072, z) * no_eye * no_eye_wide * no_lip * no_ear * no_hair

    # Frown / brow-raise zone: glabella 11-lines + full horizontal forehead creases (strictly BELOW hairline & ABOVE brows!)
    glab = np.exp(-((ax / 0.023) ** 2 + ((y - 1.748) / 0.013) ** 2))
    fhead = np.exp(-((ax / 0.058) ** 2 + ((y - 1.771) / 0.016) ** 2))
    below_hl = sstep(1.790, 1.777, y)
    above_eye_bridge = sstep(1.737, 1.744, y)
    frown_w = np.clip(glab + 0.98 * fhead, 0.0, 1.0) * sstep(0.055, 0.095, z) * below_hl * above_eye_bridge * no_eye * no_brow * no_ear * no_hair

    # ONLY visually verified real-expression photos!
    smile_photos = [("12_usafa_laugh", 1.8), ("11_studio_smile", 1.2), ("16_front_smile_2019", 1.1)]
    frown_photos = [("15_frown_forehead_2023", 2.0), ("12_usafa_laugh", 0.9), ("16_front_smile_2019", 0.7)]
    p_smile = _project_expr_normal(smile_photos, smile_w, "elon_wrinkle_smile.png", target_p95=0.72)
    p_frown = _project_expr_normal(frown_photos, frown_w, "elon_wrinkle_frown.png", target_p95=0.72)
    print(f"  Baked verified real-DSLR dynamic wrinkle maps -> {p_smile.name}, {p_frown.name}")
    return p_smile, p_frown


def build_eyelashes_and_tearline(
    head,
    v_al: np.ndarray,
    tris_h: np.ndarray,
    dv_all: np.ndarray,
    out_dir: Path,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate morph-locked 3D curved eyelashes (`ElonEyelashes.glb`) & glossy lower tear-line (`ElonTearLine.glb`)."""
    es_m = np.asarray(head.vertex_group_mask("eye_sockets"), bool)
    ext_m = np.asarray(head.vertex_group_mask("skin_exterior"), bool)

    # Find exact boundary vertices where `eye_sockets` meets exterior eyelid skin!
    rim_v = np.zeros(len(v_al), bool)
    for a, b, c in tris_h.tolist():
        in_e = (es_m[a], es_m[b], es_m[c])
        in_s = (ext_m[a], ext_m[b], ext_m[c])
        if any(in_e) and any(in_s) and not all(in_e):
            for idx_v, fe in ((a, in_e[0]), (b, in_e[1]), (c, in_e[2])):
                if fe:
                    rim_v[idx_v] = True
    rim_idx = np.where(rim_v)[0]
    med_x = float(np.median(v_al[rim_idx, 0]))

    l_pos, l_uv, l_tri, l_anc = [], [], [], []
    t_pos, t_uv, t_tri, t_anc = [], [], [], []
    lv_off, tv_off = 0, 0
    rng = np.random.default_rng(707)

    for side_sgn in (1.0, -1.0):  # +X = Left eye, -X = Right eye
        s_idx = rim_idx[(v_al[rim_idx, 0] - med_x) * side_sgn > 0]
        if len(s_idx) < 12:
            continue
        pts = v_al[s_idx]
        xc, yc, zc = float(pts[:, 0].mean()), float(pts[:, 1].mean()), float(pts[:, 2].mean())
        x_lo, x_hi = float(pts[:, 0].min()), float(pts[:, 0].max())
        x_span = max(x_hi - x_lo, 0.015)

        # Split cleanly into upper & lower eyelid margin arcs sorted inner->outer canthus
        ang = np.arctan2(pts[:, 1] - yc, (pts[:, 0] - xc) * side_sgn)
        up_sel = s_idx[pts[:, 1] >= yc - 0.0010]
        lo_sel = s_idx[pts[:, 1] < yc + 0.0010]
        up_sel = up_sel[np.argsort((v_al[up_sel, 0] - xc) * side_sgn)]
        lo_sel = lo_sel[np.argsort((v_al[lo_sel, 0] - xc) * side_sgn)]
        void_ang = ang; del void_ang

        # 1) 3D Upper & Lower Eyelashes (delicate tapered curved hair ribbons anchored to eyelid rim vertices!)
        for is_up, arc_idx, n_lashes in ((True, up_sel, 46), (False, lo_sel, 24)):
            if len(arc_idx) < 4:
                continue
            ap = v_al[arc_idx]
            # Cumulative arc-length parameterization along eyelid margin
            seg_l = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(ap, axis=0), axis=1))])
            tot_l = max(float(seg_l[-1]), 1e-5)
            ts = np.linspace(0.08, 0.94, n_lashes)
            for t in ts:
                s_val = t * tot_l
                k = int(np.clip(np.searchsorted(seg_l, s_val) - 1, 0, len(arc_idx) - 2))
                frac = float((s_val - seg_l[k]) / max(seg_l[k + 1] - seg_l[k], 1e-6))
                root = ap[k] * (1.0 - frac) + ap[k + 1] * frac
                anc_vi = int(arc_idx[k if frac < 0.5 else k + 1])
                # Natural lash length envelope: shorter at inner tear duct, fullest toward outer third
                env = float(np.sin(np.pi * (t ** 0.78)))
                if is_up:
                    length = (0.0036 + 0.0024 * env) * float(rng.uniform(0.88, 1.12))
                    base_w = 0.00046
                    dir0 = np.array([side_sgn * (0.28 * (t - 0.35)), 0.12 + 0.25 * env, 0.92], np.float32)
                    curl_up = np.array([side_sgn * 0.08, 0.55, -0.18], np.float32)
                else:
                    length = (0.0018 + 0.0011 * env) * float(rng.uniform(0.85, 1.15))
                    base_w = 0.00034
                    dir0 = np.array([side_sgn * (0.20 * (t - 0.35)), -0.32, 0.88], np.float32)
                    curl_up = np.array([side_sgn * 0.05, -0.35, -0.10], np.float32)
                dir0 /= max(float(np.linalg.norm(dir0)), 1e-6)
                side_v = np.cross(dir0, np.array([0.0, 1.0, 0.0], np.float32))
                sn = float(np.linalg.norm(side_v))
                side_v = side_v / sn if sn > 1e-5 else np.array([1.0, 0.0, 0.0], np.float32)

                n_seg = 4
                for s in range(n_seg + 1):
                    u = s / n_seg
                    p_m = root + dir0 * (length * u) + curl_up * (length * 0.42 * (u ** 2))
                    hw = 0.5 * base_w * (1.0 - 0.82 * u)
                    l_pos.extend([p_m - side_v * hw, p_m + side_v * hw])
                    l_uv.extend([[0.0, u], [1.0, u]])
                    l_anc.extend([anc_vi, anc_vi])
                for s in range(n_seg):
                    b0 = lv_off + s * 2
                    l_tri.extend([(b0, b0 + 1, b0 + 2), (b0 + 1, b0 + 3, b0 + 2)])
                lv_off += (n_seg + 1) * 2

        # 2) Glossy Wet Tear-Line Meniscus Ribbon snug along lower palpebral margin!
        if len(lo_sel) >= 6:
            lp = v_al[lo_sel]
            n_t = len(lo_sel)
            for i in range(n_t):
                u = i / max(n_t - 1, 1)
                p0 = lp[i]
                # Taper cleanly at inner & outer canthus corners
                h_t = 0.0015 * float(np.sin(np.pi * u) ** 0.55)
                p_bot = p0 + np.array([0.0, -0.0002, -0.0004], np.float32)
                p_top = p0 + np.array([0.0, h_t, -0.0010], np.float32)
                t_pos.extend([p_bot, p_top])
                t_uv.extend([[u, 0.0], [u, 1.0]])
                t_anc.extend([int(lo_sel[i]), int(lo_sel[i])])
            for i in range(n_t - 1):
                b0 = tv_off + i * 2
                t_tri.extend([(b0, b0 + 2, b0 + 1), (b0 + 1, b0 + 2, b0 + 3)])
            tv_off += n_t * 2

    lp_arr = np.asarray(l_pos, np.float32)
    lt_arr = np.asarray(l_tri, np.uint32)
    luv_arr = np.asarray(l_uv, np.float32)
    lash_tex = np.full((64, 64, 3), np.array([18, 14, 12], np.uint8), np.uint8)
    write_glb(out_dir / "ElonEyelashes.glb", "ElonEyelashes", lp_arr, compute_normals(lp_arr, lt_arr), luv_arr, lt_arr, lash_tex, rough_factor=0.68, double_sided=True)

    tp_arr = np.asarray(t_pos, np.float32)
    tt_arr = np.asarray(t_tri, np.uint32)
    tuv_arr = np.asarray(t_uv, np.float32)
    write_glb(out_dir / "ElonTearLine.glb", "ElonTearLine", tp_arr, compute_normals(tp_arr, tt_arr), tuv_arr, tt_arr, base_factor=[0.96, 0.90, 0.90, 0.24], rough_factor=0.03, alpha_mode="BLEND", double_sided=True)

    l_anc_arr = np.asarray(l_anc, np.int32)
    t_anc_arr = np.asarray(t_anc, np.int32)
    print(f"  Built 3D Eyelashes (v={len(lp_arr)} t={len(lt_arr)}) + Wet TearLine (v={len(tp_arr)} t={len(tt_arr)})")
    return dv_all[:, l_anc_arr, :], dv_all[:, t_anc_arr, :]


def build_suit_fabric_pbr(suit_alb: np.ndarray, suit_mr: np.ndarray, out_dir: Path) -> np.ndarray:
    """Synthesize crisp 2K woven fabric micro-normal (worsted wool, cotton poplin shirt, silk twill tie) & ORM."""
    sz = 2048
    alb_hi = cv2.resize(suit_alb, (sz, sz), interpolation=cv2.INTER_AREA).astype(np.float32)
    lum = (0.299 * alb_hi[..., 0] + 0.587 * alb_hi[..., 1] + 0.114 * alb_hi[..., 2])
    sat = alb_hi.max(2) - alb_hi.min(2)

    is_shirt = sstep(152.0, 188.0, lum) * sstep(36.0, 18.0, sat)
    is_tie = sstep(115.0, 72.0, lum) * sstep(4.0, 14.0, alb_hi[..., 2] - alb_hi[..., 0]) * (1.0 - is_shirt)
    is_wool = np.clip(1.0 - is_shirt - is_tie, 0.0, 1.0)

    yy, xx = np.mgrid[0:sz, 0:sz].astype(np.float32)
    # 1) Fine worsted wool diagonal twill weave (~3.5 px pitch)
    wool_twill = 0.55 * np.sin((xx + yy) * (2.0 * np.pi / 3.8)) + 0.35 * np.sin((xx - yy) * (2.0 * np.pi / 7.6))
    # 2) Crisp fine cotton dress-shirt poplin cross-weave (~3.0 px pitch)
    shirt_weave = 0.50 * np.sin(xx * (2.0 * np.pi / 3.0)) + 0.50 * np.sin(yy * (2.0 * np.pi / 3.0))
    # 3) Distinct diagonal silk repp tie ribs (~5.2 px pitch)
    tie_rib = np.sin((xx * 0.85 + yy * 1.15) * (2.0 * np.pi / 5.2))

    # Macro cloth seam / lapel / wrinkle relief from real albedo luminance
    lum_n = lum / 255.0
    cloth_hp = (lum_n - cv2.GaussianBlur(lum_n, (0, 0), 6.0)) * 0.85
    h_fab = cloth_hp + (0.016 * wool_twill * is_wool + 0.010 * shirt_weave * is_shirt + 0.022 * tie_rib * is_tie)
    suit_nrm = height_to_normal_rgb(h_fab, strength=2.6)
    cv2.imwrite(str(out_dir / "SuitBody_normal.png"), cv2.cvtColor(suit_nrm, cv2.COLOR_RGB2BGR))

    # Material-specific roughness (silky tie ~0.34, crisp cotton shirt ~0.68, matte worsted wool ~0.78)
    rgh = (0.78 * is_wool + 0.68 * is_shirt + 0.34 * is_tie) * 255.0
    mr_base = cv2.resize(suit_mr, (sz, sz), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    out_mr = mr_base.copy()
    out_mr[..., 0] = np.clip(mr_base[..., 0] * (1.0 - 0.12 * np.clip(-cloth_hp * 5.0, 0.0, 1.0)), 140.0, 255.0)
    out_mr[..., 1] = np.clip(0.35 * mr_base[..., 1] + 0.65 * rgh, 72.0, 224.0)
    out_mr[..., 2] = 0.0
    print(f"  Baked 2K SuitBody woven fabric micro-normal + garment ORM ({sz}x{sz})")
    return out_mr.astype(np.uint8)
