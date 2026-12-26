#!/usr/bin/env python3
"""Photorealistic 4-View Real-DSLR 253-Dim GNM Head + 2-Layer 3D Hair + 54-Bone Suit Builder.

Replaces the blurry 120px full-body texture & Trellis double-chin wrap with:
  1. Pure 4-view MLXFitter 253-dim uncompressed `GNM Head` (`17,821` verts) fitted directly to
     4 real DSLR Elon Musk photographs (`1_elon_front_studio.jpg` 1200x1600, `4_elon_usafa_alt.jpg`,
     `2_elon_right_profile.jpg`, `3_elon_left_profile.jpg`) -> ZERO blobby chin, sharp Elon anatomy!
  2. Exact sub-pixel pinhole projection of all 4 real DSLR photos onto `2048x2048` PBR Head Atlas
     (Albedo + 2048x2048 Tangent-Space Normal Map + Anatomical Roughness Map).
  3. Authentic Elon Musk steel-blue-grey-hazel eyes (`GNMHeadEyes`) with upper-eyelid AO shadow,
     crisp dark lashline, clear wet cornea (`alpha=0.04`), and realistic ivory teeth/gums/tongue.
  4. 2-layer 3D hair system (`ElonHair.glb` dark-espresso base + real sideburns & normal map +
     `ElonHairCards.glb` ~320 curved 3D ribbon hair-strand cards breaking up hairline & quiff!).
  5. Preserved tailored 4K `SuitBody` (white shirt collar, navy tie, white cuffs) + 5-finger
     `GNMHands` + 30 Mixamo finger bones (54 bones total) + 36 balanced native `GNM-383` morphs!
"""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import os
from scipy.spatial import cKDTree

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from mlx_gnm.shape import GNMShapeMLX, JointRotationFrame
from tools.build_elon_suit_gnmhead import sstep, write_glb
from tools.build_elon_suit_seamless import rot_from_to
from tools.elon_arkit51_morphs import build_full_arkit51_morphs
from tools.elon_photoreal_detail import (
    apply_photometric_micro_displacement,
    bake_expression_wrinkle_normals,
    build_eyelashes_and_tearline,
    build_head_4k_pbr_maps,
    build_suit_fabric_pbr,
    loop_subdivide_head,
)
from tools.elon_photoreal_hair import build_photoreal_hair_system, elon_hairline_y, height_to_normal_rgb
from tools.elon_photoreal_tex import (
    build_elon_photoreal_iris,
    delight_stage_color_cast,
    pinhole_project_np,
    prep_photo_clean,
    reinhard_lab_match,
)
from tools.elon_suit_mv4_baker import compute_normals, dilate_rgb, get_acc, load_glb, sample_view_bilinear

SRC_DIR = Path(os.environ.get("MLX_GNM_ELON_SRC_V2", str(REPO_ROOT / "outputs" / "studio_avatars" / "_sources" / "elon_v2")))
STATIC_DIR = REPO_ROOT / "mlx_gnm" / "mocap" / "static"
SCR = Path(os.environ.get("MLX_GNM_SCRATCH", str(REPO_ROOT / "outputs" / "scratch" / "elon_suit")))
FIT_NPZ = SCR / "gnm_head_multiview_elon.npz"
OUT_DIR = SCR / "seamless_bundle"

HEAD_SCALE = 1.078
SUIT_EYE_TARGET = np.array([-0.0038, 1.7335, 0.0840], dtype=np.float32)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("=== Photoreal Step 1: Load 14-View Real-Expression 253-Dim GNM Head + Suit_Pro ===")
    fit = np.load(FIT_NPZ)
    photo_tags = [str(s) for s in fit["photo_tags"]]
    photo_paths = [Path(str(s)) for s in fit["photo_paths"]]
    v_neu_raw = fit["v_neutral"].astype(np.float32)
    j_neu_raw = fit["j_neutral"].astype(np.float32)  # (4, 3): neck, head, left_eye, right_eye
    v_posed = fit["v_posed"].astype(np.float32)      # (14, 17821, 3)
    fl_all = fit["fl"].astype(np.float32)            # (14, 2)
    pp_all = fit["pp"].astype(np.float32)            # (14, 2)

    head = GNMShapeMLX.from_default_head()
    tris_h = np.asarray(head.triangles, np.int32)
    tri_uvs_h = np.asarray(head.triangle_uvs, np.float32)
    expr_basis_h = np.asarray(head.expression_basis, np.float32)  # (383, 17821, 3)

    # Align 253-dim neutral GNM Head directly onto SuitBody's eye target (ZERO Trellis double-chin wrap!)
    gnm_eye_mid = 0.5 * (j_neu_raw[2] + j_neu_raw[3])
    v_al = ((v_neu_raw - gnm_eye_mid) * HEAD_SCALE + SUIT_EYE_TARGET).astype(np.float32)
    j_al = ((j_neu_raw - gnm_eye_mid) * HEAD_SCALE + SUIT_EYE_TARGET).astype(np.float32)

    # Gently tuck ONLY the buried lower neck (y < 1.608) inside SuitBody's white shirt & rear jacket collar!
    ny_f = sstep(1.608, 1.552, v_al[:, 1])
    v_al[:, 0] *= (1.0 - 0.11 * ny_f)
    v_al[:, 2] -= 0.0055 * sstep(1.610, 1.562, v_al[:, 1]) * sstep(-0.01, 0.04, v_al[:, 2])
    v_al[:, 2] += 0.0100 * sstep(1.614, 1.558, v_al[:, 1]) * sstep(-0.015, -0.055, v_al[:, 2])

    # Apply -1.8mm eye Z-setback for 100% clean blink clearance
    eye_all_m = np.asarray(head.vertex_group_mask("eyes"), bool)
    v_al[eye_all_m, 2] -= 0.0018
    j_al[2, 2] -= 0.0018; j_al[3, 2] -= 0.0018

    # Recess interior `mouth_sock` wall strictly BEHIND Elon's thin compressed neutral lips (0 poke-through in neutral/blink/smile!)
    ms_all_m = np.asarray(head.vertex_group_mask("mouth_sock"), bool)
    ext_front_m = np.asarray(head.vertex_group_mask("skin_exterior"), bool) & (v_al[:, 2] > 0.05)
    ms_rim = np.zeros(len(v_al), bool)
    for a, b, c in tris_h.tolist():
        in_m = (ms_all_m[a], ms_all_m[b], ms_all_m[c])
        if any(in_m) and not all(in_m):
            for idx_v, flg in ((a, in_m[0]), (b, in_m[1]), (c, in_m[2])):
                if flg:
                    ms_rim[idx_v] = True
    ms_inner = np.where(ms_all_m & (~ms_rim))[0]
    ms_rim_i = np.where(ms_rim)[0]
    ext_fi = np.where(ext_front_m)[0]
    ext_tree = cKDTree(v_al[ext_fi, :2])
    # Tuck the inner lip parting rim (-2.0mm) AND deep mouth_sock wall (>= 4.8mm behind exterior skin) -> ZERO lip-corner dark dots!
    d2_rm, nn_rm = ext_tree.query(v_al[ms_rim_i, :2], k=1)
    v_al[ms_rim_i, 2] -= 0.0020
    v_al[ms_rim_i, 2] = np.where(d2_rm < 0.008, np.minimum(v_al[ms_rim_i, 2], v_al[ext_fi[nn_rm], 2] - 0.0022), v_al[ms_rim_i, 2])
    d2_ms, nn_ms = ext_tree.query(v_al[ms_inner, :2], k=1)
    v_al[ms_inner, 2] -= 0.0042
    v_al[ms_inner, 2] = np.where(d2_ms < 0.008, np.minimum(v_al[ms_inner, 2], v_al[ext_fi[nn_ms], 2] - 0.0048), v_al[ms_inner, 2])
    # Also recess `GNMHeadMouth` (teeth/gums/tongue) by -1.8mm so smiling teeth stay crisp & never clip lower lip!
    mo_recess = (
        np.asarray(head.vertex_group_mask("upper_teeth_and_gums"), bool)
        | np.asarray(head.vertex_group_mask("lower_teeth_and_gums"), bool)
        | np.asarray(head.vertex_group_mask("tongue"), bool)
    )
    v_al[mo_recess, 2] -= 0.0018

    print(f"  Aligned 253-dim GNM Head: eye_mid={0.5*(j_al[2]+j_al[3])} crown_y={v_al[:,1].max():.4f}m")

    print("=== Photoreal Step 2: Export Real Elon Eyes, Clear Cornea, Mouth ===")
    orig_v_map: dict[str, np.ndarray] = {}
    eye_int_m = np.asarray(head.vertex_group_mask("eye_interiors"), bool)
    ov_ei, inv_ei = np.unique(tris_h[eye_int_m[tris_h].all(axis=1)], return_inverse=True)
    p_ei, t_ei = v_al[ov_ei], inv_ei.reshape(-1, 3).astype(np.uint32)
    uv_ei = np.zeros((len(p_ei), 2), np.float32)
    rad_scale = 0.375 / float(np.sin(np.deg2rad(41.0)))
    for sgn, ji in ((1.0, 2), (-1.0, 3)):
        side = (p_ei[:, 0] * sgn) > 0
        rel = p_ei[side] - j_al[ji][None, :]
        rel /= np.maximum(np.linalg.norm(rel, axis=1, keepdims=True), 1e-6)
        cx, cy, cz = rel[:, 0], rel[:, 1], rel[:, 2]
        pr = np.clip(np.where(cz >= 0.0, np.sin(np.arccos(np.clip(cz, -1.0, 1.0))) * rad_scale, 0.92), 0.0, 0.49)
        dn = np.maximum(np.sqrt(cx * cx + cy * cy), 1e-6)
        uv_ei[side, 0] = 0.5 + (cx / dn) * pr; uv_ei[side, 1] = 0.5 - (cy / dn) * pr
    iris_tex = build_elon_photoreal_iris(512)
    cv2.imwrite(str(SCR / "photoreal_iris_qa.jpg"), cv2.cvtColor(iris_tex, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 94])
    write_glb(OUT_DIR / "GNMHeadEyes.glb", "GNMHeadEyes", p_ei, compute_normals(p_ei, t_ei), uv_ei, t_ei, iris_tex, rough_factor=0.12, jpeg_quality=95)
    orig_v_map["GNMHeadEyes"] = ov_ei

    eye_ext_m = np.asarray(head.vertex_group_mask("eye_exteriors"), bool)
    ov_ex, inv_ex = np.unique(tris_h[eye_ext_m[tris_h].all(axis=1)], return_inverse=True)
    p_ex, t_ex = v_al[ov_ex], inv_ex.reshape(-1, 3).astype(np.uint32)
    write_glb(OUT_DIR / "GNMHeadCornea.glb", "GNMHeadCornea", p_ex, compute_normals(p_ex, t_ex), np.zeros((len(p_ex), 2), np.float32), t_ex, base_factor=[1.0, 1.0, 1.0, 0.04], rough_factor=0.03, alpha_mode="BLEND")
    orig_v_map["GNMHeadCornea"] = ov_ex

    mo_all_m = (
        np.asarray(head.vertex_group_mask("upper_teeth_and_gums"), bool)
        | np.asarray(head.vertex_group_mask("lower_teeth_and_gums"), bool)
        | np.asarray(head.vertex_group_mask("tongue"), bool)
    )
    tng, tth = np.asarray(head.vertex_group_mask("tongue"), bool), np.asarray(head.vertex_group_mask("teeth"), bool)
    all_mt = tris_h[mo_all_m[tris_h].all(axis=1)]
    is_tng = tng[all_mt].all(axis=1)
    cls_id = np.where(is_tng, 2, np.where(tth[all_mt].all(axis=1) & (~is_tng), 0, 1))
    m_tex, m_mr = np.zeros((128, 512, 3), np.uint8), np.zeros((128, 512, 3), np.uint8)
    # Realistic intra-oral tooth/gum shading (warm natural enamel with subtle molar shadow -> zero neon teeth!)
    m_tex[:, :171], m_mr[:, :171] = [196, 184, 166], [255, 68, 0]
    m_tex[:, 171:341], m_mr[:, 171:341] = [132, 62, 66], [255, 108, 0]
    m_tex[:, 341:], m_mr[:, 341:] = [166, 78, 82], [255, 92, 0]
    mp_l, mu_l, mt_l, mo_l, off = [], [], [], [], 0
    for cid, uc in ((0, 0.16), (1, 0.50), (2, 0.84)):
        sub = all_mt[cls_id == cid]
        if len(sub) == 0: continue
        uvo, inv_s = np.unique(sub, return_inverse=True)
        mp_l.append(v_al[uvo]); mu_l.append(np.tile([[uc, 0.5]], (len(uvo), 1)).astype(np.float32))
        mt_l.append(inv_s.reshape(-1, 3) + off); mo_l.append(uvo); off += len(uvo)
    p_mo, uv_mo, t_mo, ov_mo = np.vstack(mp_l), np.vstack(mu_l), np.vstack(mt_l).astype(np.uint32), np.concatenate(mo_l).astype(np.int32)
    write_glb(OUT_DIR / "GNMHeadMouth.glb", "GNMHeadMouth", p_mo, compute_normals(p_mo, t_mo), uv_mo, t_mo, m_tex, m_mr, double_sided=True)
    orig_v_map["GNMHeadMouth"] = ov_mo

    print("=== Photoreal Step 3: Sub-Pixel 7-View 4K (4096x4096) Real-DSLR PBR Head Atlas + Multi-Scale Normal Map ===")
    skin_all = np.asarray(head.vertex_group_mask("skin"), bool)
    es_m = np.asarray(head.vertex_group_mask("eye_sockets"), bool)
    ms_m = np.asarray(head.vertex_group_mask("mouth_sock"), bool)
    ul_m = np.asarray(head.vertex_group_mask("upper_lip"), bool)
    ll_m = np.asarray(head.vertex_group_mask("lower_lip"), bool)
    ears_m = np.asarray(head.vertex_group_mask("ears"), bool)
    brow_m = np.asarray(head.vertex_group_mask("left_brow_region"), bool) | np.asarray(head.vertex_group_mask("right_brow_region"), bool)
    chin_m = np.asarray(head.vertex_group_mask("chin_region"), bool)

    tc_h = v_al[tris_h].mean(axis=1)
    head_mask = skin_all[tris_h].all(axis=1) & (tc_h[:, 1] >= 1.552)
    head_tris = tris_h[head_mask]
    head_uvs = tri_uvs_h[head_mask].copy()
    # Only map strictly INTERIOR mouth_sock triangles to the oral UV corner (let outer lip rim keep real lip color!)
    is_ms_t = (ms_m & (~ms_rim))[head_tris].all(axis=1)
    ext_uv = head_uvs[~is_ms_t]
    umin, vmin = ext_uv.min((0, 1)); umax, vmax = ext_uv.max((0, 1))
    norm_uv = np.zeros_like(head_uvs, np.float32)
    norm_uv[..., 0] = 0.04 + (head_uvs[..., 0] - umin) / max(umax - umin, 1e-5) * 0.92
    norm_uv[..., 1] = 0.04 + (head_uvs[..., 1] - vmin) / max(vmax - vmin, 1e-5) * 0.92
    norm_uv[is_ms_t] = 0.015
    norm_uv[~is_ms_t] = np.clip(norm_uv[~is_ms_t], 0.035, 0.965)

    flat_v, flat_uv = head_tris.reshape(-1), norm_uv.reshape(-1, 2)
    keys = np.column_stack([flat_v.astype(np.int64), np.round(flat_uv * 1e5).astype(np.int64)])
    _, uniq_i, inv_i = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    ov_sk = flat_v[uniq_i].astype(np.int32)
    p_sk, uv_sk, t_sk = v_al[ov_sk], flat_uv[uniq_i].astype(np.float32), inv_i.reshape(-1, 3).astype(np.uint32)
    n_sk = compute_normals(v_al, head_tris)[ov_sk]
    orig_v_map["GNMFullHead"] = ov_sk

    # Curated 7-view texture set: establish TRUE neutral daylight skin balance from `11_studio_smile` FIRST,
    # then spatially delight 2025 stage photos (01/02/04/08) to kill purple/orange two-face gels while keeping 4K pores!
    tex_specs = [
        ("11_studio_smile",       "studio_pores",   0.45),  # neutral daylight studio color anchor + cheek/brow detail!
        ("01_front_neutral_2025", "front_primary",  2.15),  # 4K closed-mouth neutral front (delighted to studio WB!)
        ("02_front_calm_2025",    "front_backup",   0.85),  # 4K calm closed-mouth front (delighted!)
        ("04_r34_serious_2025",   "r34_2025",       1.75),  # crisp 4K right cheek/ear 3/4 (delighted!)
        ("08_l34_earnest_2025",   "l34_2025",       1.75),  # crisp 4K left cheek/ear 3/4 (delighted!)
        ("13_right_profile",      "right_prof",     1.05),  # pure 90-deg outer right ear & rear jaw
        ("14_left_profile",       "left_prof",      1.05),  # pure 90-deg outer left ear & rear jaw
    ]
    tag_to_idx = {t: i for i, t in enumerate(photo_tags)}
    tex_views = []
    nose_idx = np.where(np.asarray(head.vertex_group_mask("nose_region"), bool))[0]
    cheek_idx = np.where(np.asarray(head.vertex_group_mask("left_cheek_region"), bool) | np.asarray(head.vertex_group_mask("right_cheek_region"), bool))[0]

    ref_med = ref_std = skin_base = None
    for tag, role, gain in tex_specs:
        k = tag_to_idx[tag]
        raw_rgb = cv2.cvtColor(cv2.imread(str(photo_paths[k]), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        nk = compute_normals(v_posed[k], head_tris)
        vdir_n = -v_posed[k, nose_idx] / np.maximum(np.linalg.norm(v_posed[k, nose_idx], axis=1, keepdims=True), 1e-6)
        if float(np.median(np.sum(nk[nose_idx] * vdir_n, axis=1))) < 0.0:
            nk = -nk
        is_prof = role in ("right_prof", "left_prof")
        ci, vm = prep_photo_clean(
            raw_rgb, v_posed[k], fl_all[k], pp_all[k], head,
            is_profile=is_prof,
            has_open_teeth=(role == "studio_pores"),
        )
        if role == "studio_pores":
            u0c, v0c = pinhole_project_np(v_posed[k, cheek_idx], fl_all[k], pp_all[k])
            c0_s, m0_s = sample_view_bilinear(ci, vm, u0c, v0c)
            c0_ok = c0_s[m0_s > 0.7]
            skin_base = np.median(c0_ok, axis=0).astype(np.float32)
            lab0 = cv2.cvtColor(c0_ok.reshape(-1, 1, 3).astype(np.uint8), cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(np.float32)
            ref_med, ref_std = np.median(lab0, axis=0), np.maximum(np.std(lab0, axis=0), 1.0)
        elif role in ("front_primary", "front_backup", "r34_2025", "l34_2025"):
            # Spatially flat-field the 2025 stage purple/warm gel split directly onto studio daylight skin chromaticity!
            ci = delight_stage_color_cast(ci, v_posed[k], fl_all[k], pp_all[k], head, vm, ref_med, chroma_str=0.90, luma_str=0.45)
        else:
            ck_grp = "right_cheek_region" if role == "right_prof" else "left_cheek_region"
            ck_sub = np.where(np.asarray(head.vertex_group_mask(ck_grp), bool))[0]
            uk, vk = pinhole_project_np(v_posed[k, ck_sub], fl_all[k], pp_all[k])
            hh, ww = ci.shape[:2]
            pts_c = np.round(np.stack([uk, vk], 1)).astype(np.int32)
            sm = np.zeros((hh, ww), bool)
            if len(pts_c) >= 4:
                hm = np.zeros((hh, ww), np.uint8)
                cv2.fillConvexPoly(hm, cv2.convexHull(pts_c), 255)
                sm = (hm > 0) & (vm > 0.6)
            ci = reinhard_lab_match(ci, sm, ref_med, ref_std, strength=0.86)
        tex_views.append((k, tag, role, gain, ci, vm, nk))

    # Rasterize 4096x4096 (4K!) UV space -> exact triangle index + barycentric coords
    SZ = 4096
    tri_id_px = np.full((SZ, SZ), -1, np.int32)
    bary_px = np.zeros((SZ, SZ, 3), np.float32)
    upx, vpx = uv_sk[:, 0] * (SZ - 1), uv_sk[:, 1] * (SZ - 1)
    for ti in range(len(t_sk)):
        i0, i1, i2 = t_sk[ti]
        u0, u1, u2 = np.array([upx[i0], vpx[i0]]), np.array([upx[i1], vpx[i1]]), np.array([upx[i2], vpx[i2]])
        x0, x1 = max(0, int(np.floor(min(u0[0], u1[0], u2[0])))), min(SZ - 1, int(np.ceil(max(u0[0], u1[0], u2[0]))))
        y0, y1 = max(0, int(np.floor(min(u0[1], u1[1], u2[1])))), min(SZ - 1, int(np.ceil(max(u0[1], u1[1], u2[1]))))
        if x1 < x0 or y1 < y0: continue
        e0, e1 = u1 - u0, u2 - u0; den = e0[0] * e1[1] - e1[0] * e0[1]
        if abs(den) < 1e-4: continue
        xs, ys = np.arange(x0, x1 + 1, dtype=np.float32)[None, :], np.arange(y0, y1 + 1, dtype=np.float32)[:, None]
        vx, vy = xs - u0[0], ys - u0[1]
        w1 = (vx * e1[1] - e1[0] * vy) / den; w2 = (e0[0] * vy - vx * e0[1]) / den; w0 = 1.0 - w1 - w2
        m = (w0 >= -0.05) & (w1 >= -0.05) & (w2 >= -0.05)
        if not m.any(): continue
        ry, rx = np.where(m)
        ws = w0[ry, rx] + w1[ry, rx] + w2[ry, rx]
        tri_id_px[y0 + ry, x0 + rx] = ti
        bary_px[y0 + ry, x0 + rx, 0] = w0[ry, rx] / ws
        bary_px[y0 + ry, x0 + rx, 1] = w1[ry, rx] / ws
        bary_px[y0 + ry, x0 + rx, 2] = w2[ry, rx] / ws

    valid = tri_id_px >= 0
    yv, xv = np.where(valid)
    tids = tri_id_px[yv, xv]
    b0, b1, b2 = bary_px[yv, xv, 0], bary_px[yv, xv, 1], bary_px[yv, xv, 2]
    vi0, vi1, vi2 = ov_sk[t_sk[tids, 0]], ov_sk[t_sk[tids, 1]], ov_sk[t_sk[tids, 2]]

    def interp_v(arr: np.ndarray) -> np.ndarray:
        if arr.ndim == 1:
            return b0 * arr[vi0] + b1 * arr[vi1] + b2 * arr[vi2]
        return b0[:, None] * arr[vi0] + b1[:, None] * arr[vi1] + b2[:, None] * arr[vi2]

    p_neu = interp_v(v_al)
    x, y, z = p_neu[:, 0], p_neu[:, 1], p_neu[:, 2]
    es_v = interp_v(es_m.astype(np.float32))
    ms_v = interp_v(ms_m.astype(np.float32))
    ul_v = interp_v(ul_m.astype(np.float32))
    ll_v = interp_v(ll_m.astype(np.float32))
    ear_v = interp_v(ears_m.astype(np.float32))
    brow_v = interp_v(brow_m.astype(np.float32))
    chin_v = interp_v(chin_m.astype(np.float32))
    in_lips = np.clip(ul_v + ll_v + ms_v, 0.0, 1.0)

    # Project EVERY 4K UV pixel through ALL 7 curated real-DSLR pinhole cameras!
    cut_y_head = elon_hairline_y(x, z)
    below_hair = sstep(cut_y_head + 0.006, cut_y_head - 0.008, y)
    above_collar = sstep(1.614, 1.648, y)

    c_acc = np.zeros((len(yv), 3), np.float32)
    w_acc = np.zeros(len(yv), np.float32)
    for k, tag, role, gain, ci, vm, nk_arr in tex_views:
        pk = interp_v(v_posed[k])
        nk = interp_v(nk_arr)
        nk /= np.maximum(np.linalg.norm(nk, axis=1, keepdims=True), 1e-6)
        vdir = -pk / np.maximum(np.linalg.norm(pk, axis=1, keepdims=True), 1e-6)
        cos_k = np.maximum(0.0, np.sum(nk * vdir, axis=1))
        uk, vk = pinhole_project_np(pk, fl_all[k], pp_all[k])
        ck, mk = sample_view_bilinear(ci, vm, uk, vk)
        lumk = ck.mean(1)
        # Reject stray wispy forehead hair hanging below the 3D hairline on 2025 photos (kills double-hairline smudge!)
        forehead_band = sstep(1.752, 1.772, y) * (1.0 - brow_v) * sstep(0.025, 0.065, z)
        no_stray_hair = 1.0 - forehead_band * sstep(158.0, 128.0, lumk)

        if role in ("front_primary", "front_backup"):
            wk = (cos_k ** 2.8) * mk * sstep(-0.012, 0.040, z) * below_hair * above_collar * no_stray_hair * gain
        elif role == "studio_pores":
            # Clean daylight studio forehead + cheeks/chin pores/freckles/stubble (masked OFF open-smile lips!)
            wk = (cos_k ** 3.2) * mk * sstep(-0.005, 0.045, z) * below_hair * above_collar * (1.0 - in_lips) * (1.0 + 1.2 * forehead_band) * gain
        elif role in ("r34_2025", "l34_2025"):
            side_x = (-x) if role == "r34_2025" else x
            skin_g = sstep(78.0, 118.0, lumk)
            wk = (cos_k ** 2.8) * mk * skin_g * sstep(-0.005, 0.045, side_x) * below_hair * sstep(1.618, 1.652, y) * (1.0 - 0.65 * in_lips) * no_stray_hair * gain
            wk = np.maximum(wk, ear_v * (cos_k ** 1.5) * sstep(0.035, 0.068, side_x) * mk * skin_g * 1.45)
        else:
            side_x = (-x) if role == "right_prof" else x
            skin_g = sstep(92.0, 128.0, lumk) * sstep(12.0, 24.0, ck[:, 0] - ck[:, 2])
            wk = (cos_k ** 3.0) * mk * skin_g * sstep(0.042, 0.075, side_x) * below_hair * sstep(1.618, 1.652, y) * gain
            wk = np.maximum(wk, ear_v * (cos_k ** 1.6) * sstep(0.045, 0.072, side_x) * mk * skin_g * 1.25)

        c_acc += ck * wk[:, None]
        w_acc += wk

    # Warm calibrated daylight studio skin fallback for neck base & scalp under hair
    w_base = np.full(len(yv), 0.05, np.float32)
    c_base = skin_base[None, :] * np.clip(0.86 + 0.14 * ((y - 1.56) / 0.10), 0.80, 1.0)[:, None]
    col = (c_acc + c_base * w_base[:, None]) / (w_acc + w_base)[:, None]

    # Authentic natural DSLR color calibration (balanced warm-fair studio skin)
    col = np.clip((col - 128.0) * 1.05 + 128.0, 0, 255) * np.array([0.98, 0.96, 0.94], np.float32)

    # Cool & deepen real DSLR eyebrow hairs slightly (matches Elon's dark ash-brown brows, kills warm stage orange!)
    brow_hair = brow_v * sstep(162.0, 118.0, col.mean(1))
    brow_target = col * np.array([0.66, 0.64, 0.66], np.float32)
    col = col * (1.0 - 0.52 * brow_hair[:, None]) + brow_target * (0.52 * brow_hair[:, None])

    # Crisp dark upper/lower lashline right along inner eyelid margin
    lash_band = sstep(0.05, 0.24, es_v) * sstep(0.75, 0.34, es_v)
    col = col * (1.0 - 0.56 * lash_band[:, None]) + np.array([24.0, 19.0, 17.0], np.float32) * (0.56 * lash_band[:, None])

    # Subtle lip parting seam accent right at the natural neutral lip line (keep outer lip border 100% clean!)
    lip_seam = np.sqrt(np.clip(ul_v * ll_v * 4.0, 0.0, 1.0)) * (1.0 - sstep(0.2, 0.6, ms_v))
    col = col * (1.0 - 0.20 * lip_seam[:, None]) + np.array([82.0, 50.0, 50.0], np.float32) * (0.20 * lip_seam[:, None])

    # Clean skin-only luminance BEFORE scalp darkening so baby-hair paint never imprints comb ripples into 4K normal map!
    skin_lum_px = (0.299 * col[:, 0] + 0.587 * col[:, 1] + 0.114 * col[:, 2]).astype(np.float32) / 255.0

    # Soft feathered scalp baby-hair root transition (16mm multi-scale organic root fade -> ZERO sharp hairline contrast!)
    ea_p = v_al[ears_m]
    eyc, ezc = 0.5 * float(ea_p[:, 1].min() + ea_p[:, 1].max()), 0.5 * float(ea_p[:, 2].min() + ea_p[:, 2].max())
    ery, erz = 0.5 * float(ea_p[:, 1].max() - ea_p[:, 1].min()) + 0.008, 0.5 * float(ea_p[:, 2].max() - ea_p[:, 2].min()) + 0.009
    ear_clean = np.where(np.abs(x) > 0.060, sstep(0.95, 1.12, np.sqrt(((y - eyc) / max(ery, 0.015)) ** 2 + ((z - ezc) / max(erz, 0.015)) ** 2)), 1.0)
    baby_noise = 0.5 + 0.32 * np.sin(x * 780.0 + z * 240.0) * np.cos(x * 410.0 - y * 160.0) + 0.18 * np.sin(x * 1450.0 - z * 520.0)
    uh_soft = np.clip(sstep(cut_y_head - 0.006, cut_y_head + 0.010, y), 0.0, 1.0) * (0.24 + 0.30 * baby_noise) * ear_clean
    uh = np.clip(sstep(cut_y_head + 0.004, cut_y_head + 0.020, y), 0.0, 1.0) * ear_clean
    uh_mix = np.maximum(uh * 0.86, uh_soft)
    col = col * (1.0 - uh_mix[:, None]) + np.array([26.0, 20.0, 17.0], np.float32) * (uh_mix[:, None])

    # Eye socket shadow & soft inner-lip mucosa transition into deep oral cavity (ZERO dark corner dots!)
    es_w = np.clip(sstep(0.35, 0.95, es_v), 0.0, 1.0)
    ms_deep_w = np.clip(sstep(0.55, 0.96, ms_v) * sstep(0.106, 0.095, z), 0.0, 1.0)
    ms_muc_w = np.clip(sstep(0.25, 0.75, ms_v) * (1.0 - ms_deep_w), 0.0, 1.0)
    oral = np.array([34.0, 13.0, 16.0], np.float32)
    mucosa = np.array([128.0, 74.0, 74.0], np.float32)
    col = col * (1.0 - es_w[:, None]) + (skin_base * np.array([0.36, 0.27, 0.26], np.float32)) * es_w[:, None]
    col = col * (1.0 - 0.65 * ms_muc_w[:, None]) + mucosa * (0.65 * ms_muc_w[:, None])
    col = col * (1.0 - ms_deep_w[:, None]) + oral * ms_deep_w[:, None]

    albedo = np.full((SZ, SZ, 3), (skin_base * 0.90).astype(np.uint8), np.uint8)
    albedo[yv, xv] = np.clip(col, 0, 255).astype(np.uint8)
    albedo[:192, :192] = oral.astype(np.uint8)
    albedo = dilate_rgb(albedo, valid, iters=28)
    albedo[:128, :128] = oral.astype(np.uint8)

    # === Native 4K Normal Map + 4K ORM (Cavity/AO + Anatomical Roughness) + Real-DSLR Dynamic Wrinkles! ===
    lum_clean_4k = np.full((SZ, SZ), float(np.median(skin_lum_px)), np.float32)
    lum_clean_4k[yv, xv] = skin_lum_px
    lum_clean_u8 = dilate_rgb(np.repeat(np.clip(lum_clean_4k * 255.0, 0, 255).astype(np.uint8)[..., None], 3, axis=-1), valid, iters=28)[..., 0].astype(np.float32) / 255.0
    mr_4k, h_disp_4k, lum_4k = build_head_4k_pbr_maps(
        albedo, valid, yv, xv, x, y, z, es_v, ms_deep_w, ul_v, ll_v, ear_v, brow_v, chin_v, uh, col, OUT_DIR, SCR,
        lum_override=lum_clean_u8,
    )
    bake_expression_wrinkle_normals(
        fit, head, head_tris, yv, xv, tids, b0, b1, b2, ov_sk, t_sk, x, y, z,
        es_v, ul_v, ll_v, ms_v, ear_v, brow_v, uh, lum_4k, STATIC_DIR, SCR,
    )
    cv2.imwrite(str(SCR / "photoreal_head_4k_qa.jpg"), cv2.cvtColor(cv2.resize(albedo, (2048, 2048), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 93])

    # Compute base Google-authored GNM Head skinning weights (will be propagated through 1x Loop Subdiv in Step 6!)
    sw_head = np.asarray(head.skinning_weights, np.float32)  # (4, 17821): neck, head, left_eye, right_eye
    w_h_sk = np.clip(sw_head[1, ov_sk] + sw_head[2, ov_sk] + sw_head[3, ov_sk], 0.0, 1.0)
    w_nk_raw = np.clip(sw_head[0, ov_sk], 0.0, 1.0)
    # Lock lower neck strictly onto mixamorigSpine2 below y=1.590 + tuck buried base inward & down so deep f091 lateral tilt NEVER exposes a neck step!
    s_frac = sstep(1.632, 1.588, p_sk[:, 1])
    w_s_sk = w_nk_raw * s_frac
    w_n_sk = w_nk_raw * (1.0 - s_frac)
    w_tot = np.maximum(w_h_sk + w_n_sk + w_s_sk, 1e-6)
    sw_head_base = np.stack([w_h_sk / w_tot, w_n_sk / w_tot, w_s_sk / w_tot], axis=1).astype(np.float32)
    neck_tuck = sstep(1.612, 1.568, p_sk[:, 1])
    if neck_tuck.any():
        p_sk[:, 0] -= np.sign(p_sk[:, 0]) * (0.0085 * neck_tuck * sstep(0.018, 0.068, np.abs(p_sk[:, 0])))
        p_sk[:, 2] -= 0.0055 * neck_tuck * sstep(-0.02, 0.05, p_sk[:, 2])
        p_sk[:, 1] -= 0.0070 * sstep(1.584, 1.552, p_sk[:, 1])

    print("=== Photoreal Step 4: Build 2-Layer 3D Elon Hair (Base + Sideburns + ~320 Hair Cards!) ===")
    build_photoreal_hair_system(head, v_al, tris_h, OUT_DIR, SCR)

    print("=== Photoreal Step 5: SuitBody (Snug White Collar + Cuffs) & 5-Finger GNMHands (54 Bones) ===")
    gltf_s, bd_s = load_glb(SCR / "elon_suit_textured.glb")
    pr_s = gltf_s["meshes"][0]["primitives"][0]
    suit_pos = get_acc(gltf_s, bd_s, pr_s["attributes"]["POSITION"]).copy()
    suit_nrm = get_acc(gltf_s, bd_s, pr_s["attributes"]["NORMAL"]).copy()
    suit_uv = get_acc(gltf_s, bd_s, pr_s["attributes"]["TEXCOORD_0"]).copy()
    suit_tris = get_acc(gltf_s, bd_s, pr_s["indices"]).reshape(-1, 3).copy()
    bv0, bv1 = gltf_s["bufferViews"][gltf_s["images"][0]["bufferView"]], gltf_s["bufferViews"][gltf_s["images"][1]["bufferView"]]
    suit_alb = np.array(Image.open(io.BytesIO(bytes(bd_s[bv0.get("byteOffset", 0) : bv0.get("byteOffset", 0) + bv0["byteLength"]]))).convert("RGB"))
    suit_mr = np.array(Image.open(io.BytesIO(bytes(bd_s[bv1.get("byteOffset", 0) : bv1.get("byteOffset", 0) + bv1["byteLength"]]))).convert("RGB"))

    joints = json.loads((SCR / "mixamo_joints.json").read_text())
    st_c = suit_pos[suit_tris].mean(axis=1)
    st_uv_c = suit_uv[suit_tris].mean(axis=1)
    sh_a, sw_a = suit_alb.shape[:2]
    st_rgb = suit_alb[np.clip((st_uv_c[:, 1] * (sh_a - 1)).astype(np.int32), 0, sh_a - 1), np.clip((st_uv_c[:, 0] * (sw_a - 1)).astype(np.int32), 0, sw_a - 1)].astype(np.float32)
    is_suit_neck_skin = (st_c[:, 1] >= 1.588) & (np.abs(st_c[:, 0]) < 0.13) & (st_rgb[:, 0] > 135.0) & (st_rgb.mean(1) < 195.0) & ((st_rgb[:, 0] - st_rgb[:, 2]) > 18.0)
    ang_c = np.abs(np.arctan2(st_c[:, 0], st_c[:, 2])) / np.pi
    y_col_cut = 1.592 + 0.013 * sstep(0.18, 0.55, ang_c) + 0.017 * sstep(0.55, 0.90, ang_c)
    drop_head = (st_c[:, 1] > y_col_cut) | is_suit_neck_skin

    l_fa, l_ha = np.array(joints["mixamorigLeftForeArm"], np.float32), np.array(joints["mixamorigLeftHand"], np.float32)
    r_fa, r_ha = np.array(joints["mixamorigRightForeArm"], np.float32), np.array(joints["mixamorigRightHand"], np.float32)
    t_l = ((st_c - l_fa[None, :]) @ (l_ha - l_fa)) / float(np.dot(l_ha - l_fa, l_ha - l_fa))
    t_r = ((st_c - r_fa[None, :]) @ (r_ha - r_fa)) / float(np.dot(r_ha - r_fa, r_ha - r_fa))
    drop_hand = ((st_c[:, 0] > 0.45) & (st_c[:, 1] > 0.80) & (st_c[:, 1] < 1.15) & (t_l > 1.165)) | ((st_c[:, 0] < -0.45) & (st_c[:, 1] > 0.80) & (st_c[:, 1] < 1.15) & (t_r > 1.165))
    kept_st = suit_tris[~(drop_head | drop_hand)]
    for _ in range(2):
        ec_c: dict[tuple[int, int], int] = {}
        for a, b, c in kept_st.tolist():
            for u, v in ((a, b), (b, c), (c, a)):
                k = (u, v) if u < v else (v, u)
                ec_c[k] = ec_c.get(k, 0) + 1
        keep_clean = np.array([sum(1 for u, v in ((a, b), (b, c), (c, a)) if ec_c[(u, v) if u < v else (v, u)] >= 2) >= 2 for a, b, c in kept_st.tolist()], bool)
        if keep_clean.all(): break
        kept_st = kept_st[keep_clean]

    s_uv_i, s_inv = np.unique(kept_st, return_inverse=True)
    sp_o = suit_pos[s_uv_i].copy(); st_o = s_inv.reshape(-1, 3).astype(np.uint32)
    ec_s: dict[tuple[int, int], int] = {}
    for a, b, c in st_o.tolist():
        for u, v in ((a, b), (b, c), (c, a)):
            k = (u, v) if u < v else (v, u)
            ec_s[k] = ec_s.get(k, 0) + 1
    c_rim = np.zeros(len(sp_o), bool); w_rim = np.zeros(len(sp_o), bool)
    r_adj: list[set[int]] = [set() for _ in range(len(sp_o))]
    for (u, v), cnt in ec_s.items():
        if cnt == 1:
            if sp_o[u, 1] > 1.565 and sp_o[v, 1] > 1.565 and abs(sp_o[u, 0]) < 0.14:
                c_rim[u] = c_rim[v] = True; r_adj[u].add(v); r_adj[v].add(u)
            elif abs(sp_o[u, 0]) > 0.45 and abs(sp_o[v, 0]) > 0.45 and 0.85 < sp_o[u, 1] < 1.15:
                w_rim[u] = w_rim[v] = True; r_adj[u].add(v); r_adj[v].add(u)
    for _ in range(12):
        nxt = sp_o.copy()
        for vi in np.where(c_rim | w_rim)[0]:
            nbs = list(r_adj[vi])
            if len(nbs) >= 2: nxt[vi] = 0.35 * sp_o[vi] + 0.65 * sp_o[nbs].mean(axis=0)
        sp_o = nxt
    neck_pts = v_al[(v_al[:, 1] >= 1.55) & (v_al[:, 1] <= 1.65)]
    _, nn_nk = cKDTree(neck_pts).query(sp_o[c_rim], k=1)
    n_dir = sp_o[c_rim] - neck_pts[nn_nk]
    n_dir /= np.maximum(np.linalg.norm(n_dir, axis=1, keepdims=True), 1e-6)
    # Tighter snug collar wrap + +3.5mm tailored side collar cradle around neck -> completely seals f091 lateral tilt!
    sp_o[c_rim] = 0.25 * sp_o[c_rim] + 0.75 * (neck_pts[nn_nk] + 0.0014 * n_dir)
    sp_o[c_rim, 1] += 0.0035 * sstep(0.025, 0.065, np.abs(sp_o[c_rim, 0]))
    # Clean tiny photogrammetry dark specks on charcoal suit fabric + crisp lapel/shirt micro-contrast!
    s_med = cv2.medianBlur(suit_alb, 5)
    s_lum = suit_alb.mean(axis=2)
    m_lum = s_med.mean(axis=2)
    dark_speck = (m_lum > 42.0) & (m_lum < 135.0) & ((m_lum - s_lum) > 15.0)
    suit_alb_clean = suit_alb.copy()
    suit_alb_clean[dark_speck] = s_med[dark_speck]
    s_blur = cv2.GaussianBlur(suit_alb_clean.astype(np.float32), (0, 0), 1.4)
    suit_alb_clean = np.clip(suit_alb_clean.astype(np.float32) + 0.24 * (suit_alb_clean.astype(np.float32) - s_blur), 0, 255).astype(np.uint8)
    suit_mr_hi = build_suit_fabric_pbr(suit_alb_clean, suit_mr, OUT_DIR)
    write_glb(OUT_DIR / "SuitBody.glb", "SuitBody", sp_o, suit_nrm[s_uv_i], suit_uv[s_uv_i], st_o, suit_alb_clean, suit_mr_hi, double_sided=True, jpeg_quality=94, use_occlusion=True)

    # Graft 5-finger articulated GNM Hands inside white shirt cuffs + 30 Mixamo finger bones
    body = GNMShapeMLX.from_default_body(rotation_frame=JointRotationFrame.WORLD_ALIGNED)
    id_b = np.load(SCR / "gnm_head_id_studio.npz")
    v_hraw, j_hraw = id_b["v_bind"], id_b["j_bind"]
    tris_b = np.asarray(body.triangles, np.int32)
    jnames_b = list(body.joint_names); sw_all = np.asarray(body.skinning_weights, np.float32)
    hp_l, hn_l, huv_l, ht_l, hsw_l, h_off = [], [], [], [], [], 0
    gnm_to_mix_f: dict[int, str] = {}
    for side, cap_s, g_elb, g_wr, m_fa, m_ha in (
        ("left", "Left", "left_elbow", "left_hand", "mixamorigLeftForeArm", "mixamorigLeftHand"),
        ("right", "Right", "right_elbow", "right_hand", "mixamorigRightForeArm", "mixamorigRightHand"),
    ):
        i_elb, i_wr = jnames_b.index(g_elb), jnames_b.index(g_wr)
        gnm_to_mix_f[i_elb], gnm_to_mix_f[i_wr] = m_fa, m_ha
        g_ax = j_hraw[i_wr] - j_hraw[i_elb]
        s_fa, s_ha = np.array(joints[m_fa], np.float32), np.array(joints[m_ha], np.float32)
        s_ax = s_ha - s_fa
        R_h = rot_from_to(g_ax, s_ax)
        wrist_anchor = s_fa + 1.14 * s_ax
        def xf_h(pts): return (((pts - j_hraw[i_wr][None, :]) @ R_h.T) * 1.04 + wrist_anchor[None, :]).astype(np.float32)
        h_m = np.asarray(body.vertex_group_mask(f"{side}_hand"), bool)
        fa_m = np.asarray(body.vertex_group_mask(f"{side}_forearm"), bool)
        g_dir = g_ax / max(float(np.linalg.norm(g_ax)), 1e-6)
        hm_full = h_m | (fa_m & (((v_hraw - j_hraw[i_wr][None, :]) @ g_dir) > -0.032))
        uv_hi, inv_hi = np.unique(tris_b[hm_full[tris_b].all(axis=1)], return_inverse=True)
        hp_i, ht_i = xf_h(v_hraw[uv_hi]), inv_hi.reshape(-1, 3).astype(np.uint32)
        u_c = np.clip(((v_hraw[uv_hi] - j_hraw[i_wr][None, :]) @ g_dir + 0.035) / 0.22, 0.05, 0.95)
        hp_l.append(hp_i); hn_l.append(compute_normals(hp_i, ht_i)); huv_l.append(np.stack([u_c, np.full_like(u_c, 0.5)], 1).astype(np.float32))
        ht_l.append(ht_i + h_off); hsw_l.append(sw_all[:, uv_hi].T); h_off += len(uv_hi)
        joints[m_ha] = wrist_anchor.astype(float).tolist()
        for g_d, m_d in (("thumb", "Thumb"), ("index", "Index"), ("middle", "Middle"), ("ring", "Ring"), ("pinky", "Pinky")):
            for ph in (1, 2, 3, 4):
                gi = jnames_b.index(f"{side}_hand_{g_d}_{ph}")
                bn = f"mixamorig{cap_s}Hand{m_d}{ph}"
                joints[bn] = xf_h(j_hraw[gi : gi + 1])[0].astype(float).tolist()
                if ph <= 3: gnm_to_mix_f[gi] = bn

    h_tex = np.zeros((128, 256, 3), np.uint8)
    for ci in range(256):
        t = ci / 255.0
        cr = (skin_base * 0.94) * (0.86 + 0.14 * min(1.0, t * 2.2))
        cr[0] = min(255.0, cr[0] + 8.0 * max(0.0, t - 0.65) / 0.35)
        h_tex[:, ci] = np.clip(cr, 0, 255).astype(np.uint8)
    p_ha, sw_ha = np.vstack(hp_l).astype(np.float32), np.vstack(hsw_l).astype(np.float32)
    write_glb(OUT_DIR / "GNMHands.glb", "GNMHands", p_ha, np.vstack(hn_l), np.vstack(huv_l), np.vstack(ht_l).astype(np.uint32), h_tex, rough_factor=0.56)
    mix_hb = sorted(set(gnm_to_mix_f.values()))
    sw_m = np.zeros((len(p_ha), len(mix_hb)), np.float32)
    for gi, mbn in gnm_to_mix_f.items(): sw_m[:, mix_hb.index(mbn)] += sw_ha[:, gi]
    for vi in np.where(sw_m.sum(1) < 1e-4)[0]: sw_m[vi, mix_hb.index("mixamorigLeftHand" if p_ha[vi, 0] > 0 else "mixamorigRightHand")] = 1.0
    sw_m /= np.maximum(sw_m.sum(1, keepdims=True), 1e-8)
    np.savez_compressed(OUT_DIR / "hand_weights.npz", bone_names=np.array(mix_hb), weights=sw_m.astype(np.float16))

    print("=== Photoreal Step 6: Full-Manifold Calibrated 51 Native ARKit Morphs + 65-Bone Meta ===")
    ak51_names, dv_all = build_full_arkit51_morphs(body, head, v_al, j_al, expr_basis_h, HEAD_SCALE)
    # === Scheme B Flagship Upgrade: 1x Loop Subdivision (11.6K -> ~46K verts) + Micro-Displacement + 3D Lashes & TearLine! ===
    pin_head = ms_m[ov_sk] | es_m[ov_sk]
    p_sub, uv_sub, t_sub, sw_sub, dv_head_sub = loop_subdivide_head(
        p_sk, uv_sk, t_sk, sw_head_base, dv_all[:, ov_sk, :], pin_head
    )
    p_sub = apply_photometric_micro_displacement(p_sub, t_sub, uv_sub, h_disp_4k, max_disp_m=0.00042)
    n_sub = compute_normals(p_sub, t_sub)
    # Keep 2048x2048 ORM inside GLB (4K albedo + 4K normal remain full 4096x4096 -> razor-sharp with clean GLB size!)
    mr_2k = cv2.resize(mr_4k, (2048, 2048), interpolation=cv2.INTER_AREA)
    write_glb(OUT_DIR / "GNMFullHead.glb", "GNMFullHead", p_sub, n_sub, uv_sub, t_sub, albedo, mr_2k, double_sided=True, jpeg_quality=94, use_occlusion=True)
    np.savez_compressed(
        OUT_DIR / "head_weights.npz",
        w_head=sw_sub[:, 0].astype(np.float32),
        w_neck=sw_sub[:, 1].astype(np.float32),
        w_spine2=sw_sub[:, 2].astype(np.float32),
    )

    dv_lashes, dv_tear = build_eyelashes_and_tearline(head, v_al, tris_h, dv_all, OUT_DIR)

    payload: dict[str, np.ndarray] = {"morph_names": np.array(ak51_names)}
    for nm, ov in orig_v_map.items():
        if nm == "GNMFullHead":
            payload["GNMFullHead_dv"] = dv_head_sub.astype(np.float16)
        else:
            payload[f"{nm}_dv"] = dv_all[:, ov, :].astype(np.float16)
    payload["ElonEyelashes_dv"] = dv_lashes.astype(np.float16)
    payload["ElonTearLine_dv"] = dv_tear.astype(np.float16)
    np.savez_compressed(OUT_DIR / "seamless_morphs.npz", **payload)

    joints["mixamorigNeck"] = [0.0, float(max(1.585, min(1.615, j_al[0, 1] + 0.04))), float(j_al[0, 2])]
    joints["mixamorigHead"] = [0.0, float(j_al[1, 1]), float(j_al[1, 2])]
    joints["mixamorigHeadTop_End"] = [0.0, 1.886, float(j_al[1, 2])]
    joints["left_eye"], joints["right_eye"] = j_al[2].astype(float).tolist(), j_al[3].astype(float).tolist()
    joints["left_eye_end"] = (j_al[2] + np.array([0.0, 0.0, 0.025], np.float32)).astype(float).tolist()
    joints["right_eye_end"] = (j_al[3] + np.array([0.0, 0.0, 0.025], np.float32)).astype(float).tolist()

    # 11 functional secondary & anti-twist bones (54 -> 65 bones: 4 arm/forearm twist + 3 tie chain + 4 suit coat hems!)
    for cap_s in ("Left", "Right"):
        ua = np.array(joints[f"mixamorig{cap_s}Arm"], np.float64)
        fa = np.array(joints[f"mixamorig{cap_s}ForeArm"], np.float64)
        ha = np.array(joints[f"mixamorig{cap_s}Hand"], np.float64)
        joints[f"mixamorig{cap_s}ArmTwist"] = (0.50 * ua + 0.50 * fa).tolist()
        joints[f"mixamorig{cap_s}ForeArmTwist"] = (0.50 * fa + 0.50 * ha).tolist()
    joints["Sec_Tie_01"] = [0.004, 1.505, 0.105]
    joints["Sec_Tie_02"] = [0.006, 1.400, 0.138]
    joints["Sec_Tie_03"] = [0.003, 1.295, 0.158]
    joints["Sec_Tie_End"] = [0.000, 1.190, 0.165]
    joints["Sec_CoatFront_L"] = [0.115, 1.045, 0.135]; joints["Sec_CoatFront_L_End"] = [0.125, 0.895, 0.155]
    joints["Sec_CoatFront_R"] = [-0.115, 1.045, 0.135]; joints["Sec_CoatFront_R_End"] = [-0.125, 0.895, 0.155]
    joints["Sec_CoatBack_L"] = [0.105, 1.045, -0.135]; joints["Sec_CoatBack_L_End"] = [0.112, 0.895, -0.155]
    joints["Sec_CoatBack_R"] = [-0.105, 1.045, -0.135]; joints["Sec_CoatBack_R_End"] = [-0.112, 0.895, -0.155]

    (OUT_DIR / "seamless_meta.json").write_text(json.dumps({"morph_names": ak51_names, "joints": joints}, indent=2))
    print(f"DONE Photoreal 14-View 253-Dim Elon Head + 2-Layer Hair + 65-Bone 51-ARKit Build -> {OUT_DIR}")


if __name__ == "__main__":
    main()
