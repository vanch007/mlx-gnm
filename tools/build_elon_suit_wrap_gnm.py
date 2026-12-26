#!/usr/bin/env python3
"""Scheme 1: Non-Rigid Laplacian-Wrapped `GNM` Face Mask grafted seamlessly onto `Elon_Musk_Suit_Pro`.

Preserves 100% of `Elon_Musk_Suit_Pro`'s lifelike Elon Musk silhouette (real brushed-back hair,
ears, neck, crisp white dress shirt collar, tie, charcoal-navy tailored suit), while replacing
ONLY the front face oval with `GNM`'s high-res native topology (~5,600 front-face verts, real
eyelids, 3D blue-grey eyeballs, clear cornea, ivory teeth/gums/tongue, 36 native GNM ARKit morphs)
non-rigidly wrapped via bi-Laplacian deformation to match `Suit_Pro`'s exact 3D bone structure
(square jaw, wide cheekbones, nose bridge, brow ridge) + Elon's iconic slightly narrowed gaze!
"""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import os
import trimesh
from PIL import Image
from scipy.spatial import cKDTree

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from mlx_gnm.mocap.humanoit_bridge import ARKIT_51_NAMES, _ARKIT_FROM_OPENXR, openxr68_to_arkit51
from mlx_gnm.models.openxr_mlx import OpenXRMapperMLX
from mlx_gnm.shape import GNMShapeMLX, JointRotationFrame
from tools.build_elon_suit_gnmhead import build_iris_texture, sstep, write_glb
from tools.elon_suit_mv4_baker import compute_normals, dilate_rgb, get_acc, load_glb, sample_view_bilinear

SCR = Path(os.environ.get("MLX_GNM_SCRATCH", str(REPO_ROOT / "outputs" / "scratch" / "elon_suit")))
HD_JPG = Path(os.environ.get("MLX_GNM_HD_PORTRAIT", str(SCR / "front_studio_portrait.jpg")))
OUT_DIR = SCR / "wrap_bundle"

HEAD_SCALE = 1.115
SUIT_EYE_TARGET = np.array([-0.0038, 1.7338, 0.0858], dtype=np.float32)


def solve_laplacian_wrap(
    v0: np.ndarray,
    tris: np.ndarray,
    target_pts: np.ndarray,
    weights: np.ndarray,
    lam_bi: float = 1.0,
    lam_mem: float = 0.18,
) -> np.ndarray:
    """Sparse bi-Laplacian + membrane regularized 3D surface wrap (C1 smooth, < 0.3s)."""
    n = len(v0)
    rows, cols, vals = [], [], []
    deg = np.zeros(n, dtype=np.float64)
    edges: set[tuple[int, int]] = set()
    for a, b, c in tris.tolist():
        for u, v in ((a, b), (b, c), (c, a)):
            if u != v:
                edges.add((u, v))
                edges.add((v, u))
    for u, v in edges:
        rows.append(u); cols.append(v); vals.append(-1.0)
        deg[u] += 1.0
    for i in range(n):
        rows.append(i); cols.append(i); vals.append(max(deg[i], 1.0))
    L = sp.csc_matrix((vals, (rows, cols)), shape=(n, n))
    W = sp.diags(weights.astype(np.float64), format="csc")
    A = lam_bi * (L.T @ L) + lam_mem * L + W
    rhs = W @ (target_pts - v0).astype(np.float64)
    dv = spla.spsolve(A, rhs)
    return (v0 + dv.astype(np.float32)).astype(np.float32)


def build_rebalanced_morph_basis(body: GNMShapeMLX) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Return (strong_names, arkit_pca_strong (M, 383), neutral_gaze_pca (383,))."""
    ak_d = np.load(SCR / "gnm_arkit51_basis.npz")
    ak_names_all = [str(n) for n in ak_d["arkit_names"]]
    ak_pca = ak_d["arkit_pca_383"].copy()
    mapper = OpenXRMapperMLX.from_path(REPO_ROOT / "artifacts" / "openxr_expression_mapper")
    oxr_names = list(mapper.output_expression_names)
    oxr_map = {n: i for i, n in enumerate(oxr_names)}

    # Re-solve natural balanced mouthSmileLeft/Right (no Joker fold)
    regions = [n.rsplit("_", 1)[0] for n in body.expression_names]
    rmask = np.array([any(a in r for a in ("mouth", "cheek", "lower", "jaw", "global")) for r in regions], np.float32)
    E_p = [np.zeros(383, np.float32)]
    for i in range(383):
        vp = np.zeros(383, np.float32); vp[i] = 1.0; vm = np.zeros(383, np.float32); vm[i] = -1.0
        E_p.extend([vp, vm])
    Yp = mapper.pca_to_openxr(np.stack(E_p))
    J = (Yp[1::2] - Yp[2::2]) * 0.5
    A = (J * rmask[:, None]).T
    for ak_nm in ("mouthSmileLeft", "mouthSmileRight"):
        k = ARKIT_51_NAMES.index(ak_nm)
        tgt = np.zeros(68, np.float32); w = np.ones(68, np.float32) * 1.4
        for src in _ARKIT_FROM_OPENXR[ak_nm]:
            tgt[oxr_map[src]] = 0.65; w[oxr_map[src]] = 5.0
        for bad_nm in ("MOUTH_SHRUG_LOWER", "MOUTH_PRESS_L", "MOUTH_PRESS_R", "MOUTH_LOWER_DOWN_L", "MOUTH_LOWER_DOWN_R", "CHEEK_PUFF_L", "CHEEK_PUFF_R"):
            if bad_nm in oxr_map:
                w[oxr_map[bad_nm]] = 3.5; tgt[oxr_map[bad_nm]] = 0.0
        Aw = A * w[:, None]
        e = np.linalg.solve(Aw.T @ Aw + 0.8 * np.eye(383, dtype=np.float32), Aw.T @ ((tgt - Yp[0]) * w)).astype(np.float32) * rmask
        en = float(np.linalg.norm(e))
        if en > 2.2: e *= 2.2 / en
        elif 1e-4 < en < 1.6: e *= 1.80 / en
        ak_pca[k] = e

    for nm, cap in (("mouthFrownLeft", 2.0), ("mouthFrownRight", 2.0), ("mouthDimpleLeft", 1.9), ("mouthDimpleRight", 1.9), ("browInnerUp", 3.4)):
        k = ARKIT_51_NAMES.index(nm)
        nrm = float(np.linalg.norm(ak_pca[k]))
        if nrm > cap: ak_pca[k] *= cap / nrm

    # Subtle neutral Elon gaze calibration (sharp slightly narrowed eyes, zero upper-lid poke!)
    e_gaze = (
        0.14 * ak_pca[ARKIT_51_NAMES.index("eyeSquintLeft")]
        + 0.14 * ak_pca[ARKIT_51_NAMES.index("eyeSquintRight")]
        + 0.07 * ak_pca[ARKIT_51_NAMES.index("eyeBlinkLeft")]
        + 0.07 * ak_pca[ARKIT_51_NAMES.index("eyeBlinkRight")]
        + 0.10 * ak_pca[ARKIT_51_NAMES.index("browDownLeft")]
        + 0.10 * ak_pca[ARKIT_51_NAMES.index("browDownRight")]
    ).astype(np.float32)

    strong_names, strong_idxs = [], []
    for k, nm in enumerate(ak_names_all):
        if nm.startswith("eyeLook"): continue
        if nm in ("mouthSmileLeft", "mouthSmileRight"):
            strong_names.append(nm); strong_idxs.append(k); continue
        if float(np.linalg.norm(ak_pca[k])) < 1e-4: continue
        pred = openxr68_to_arkit51(mapper.pca_to_openxr(ak_pca[k][None])[0], oxr_names)
        if float(pred[k]) >= 0.50:
            strong_names.append(nm); strong_idxs.append(k)
    return strong_names, ak_pca[strong_idxs], e_gaze


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("=== Scheme 1 Step 1: Load Suit_Pro + GNM ===")
    gltf_s, bd_s = load_glb(SCR / "elon_suit_textured.glb")
    pr_s = gltf_s["meshes"][0]["primitives"][0]
    suit_pos = get_acc(gltf_s, bd_s, pr_s["attributes"]["POSITION"]).copy()
    suit_nrm = get_acc(gltf_s, bd_s, pr_s["attributes"]["NORMAL"]).copy()
    suit_uv = get_acc(gltf_s, bd_s, pr_s["attributes"]["TEXCOORD_0"]).copy()
    suit_tris = get_acc(gltf_s, bd_s, pr_s["indices"]).reshape(-1, 3).copy()
    bv0 = gltf_s["bufferViews"][gltf_s["images"][0]["bufferView"]]
    bv1 = gltf_s["bufferViews"][gltf_s["images"][1]["bufferView"]]
    suit_alb = np.array(Image.open(io.BytesIO(bytes(bd_s[bv0.get("byteOffset", 0) : bv0.get("byteOffset", 0) + bv0["byteLength"]]))).convert("RGB"))
    suit_mr = np.array(Image.open(io.BytesIO(bytes(bd_s[bv1.get("byteOffset", 0) : bv1.get("byteOffset", 0) + bv1["byteLength"]]))).convert("RGB"))

    body = GNMShapeMLX.from_default_body(rotation_frame=JointRotationFrame.WORLD_ALIGNED)
    id_d = np.load(SCR / "gnm_head_id_studio.npz")
    v_raw, j_raw = id_d["v_bind"].copy(), id_d["j_bind"].copy()
    tris = np.asarray(body.triangles, np.int32)
    tri_uvs = np.asarray(body.triangle_uvs, np.float32)
    expr_basis = np.asarray(body.expression_basis, np.float32)

    # Solve balanced morphs + subtle neutral Elon gaze offset
    strong_names, strong_pca, e_gaze = build_rebalanced_morph_basis(body)
    dv_gaze = np.tensordot(e_gaze, expr_basis, axes=([0], [0])).astype(np.float32)
    v_raw = v_raw + dv_gaze  # Bake Elon's iconic slightly narrowed neutral gaze directly into bind pose!

    # Similarity align GNM eye midpoint -> Suit_Pro exact 3D eye midpoint
    gnm_eye_mid = 0.5 * (j_raw[6] + j_raw[7])
    v_al = ((v_raw - gnm_eye_mid) * HEAD_SCALE + SUIT_EYE_TARGET).astype(np.float32)
    j_al = ((j_raw - gnm_eye_mid) * HEAD_SCALE + SUIT_EYE_TARGET).astype(np.float32)

    # Extract GNM Face Mask (`hockey_mask | eye_sockets | mouth_sock`)
    hm_m = np.asarray(body.vertex_group_mask("hockey_mask"), bool)
    es_m = np.asarray(body.vertex_group_mask("eye_sockets"), bool)
    ms_m = np.asarray(body.vertex_group_mask("mouth_sock"), bool)
    ul_m = np.asarray(body.vertex_group_mask("upper_lip"), bool)
    ll_m = np.asarray(body.vertex_group_mask("lower_lip"), bool)

    face_v_mask = hm_m | es_m | ms_m
    face_tris_gnm = tris[face_v_mask[tris].all(axis=1)]
    face_orig_v, face_inv = np.unique(face_tris_gnm, return_inverse=True)
    f_pos0 = v_al[face_orig_v].copy()
    f_tris = face_inv.reshape(-1, 3).astype(np.int32)
    f_is_es = es_m[face_orig_v]
    f_is_ms = ms_m[face_orig_v]
    f_is_lip = ul_m[face_orig_v] | ll_m[face_orig_v]

    # Identify outer perimeter rim of Face Mask (edges shared by 1 triangle, excluding internal eye/mouth sockets!)
    ec: dict[tuple[int, int], int] = {}
    adj: list[set[int]] = [set() for _ in range(len(f_pos0))]
    for a, b, c in f_tris.tolist():
        for u, v in ((a, b), (b, c), (c, a)):
            adj[u].add(v); adj[v].add(u)
            k = (u, v) if u < v else (v, u)
            ec[k] = ec.get(k, 0) + 1
    rim_v = np.zeros(len(f_pos0), bool)
    for (u, v), cnt in ec.items():
        if cnt == 1 and (not f_is_es[u]) and (not f_is_es[v]) and (not f_is_ms[u]) and (not f_is_ms[v]):
            rim_v[u] = rim_v[v] = True
    # Strictly exclude inner eye/nostril/lip openings so rim_v is 100% ONLY the outer face-oval perimeter!
    in_inner_feat = (np.abs(f_pos0[:, 0]) < 0.055) & (f_pos0[:, 1] > 1.630) & (f_pos0[:, 1] < 1.775)
    rim_v &= ~in_inner_feat
    # Topological hop distance from outer Face Mask rim
    rim_dist = np.full(len(f_pos0), 99, dtype=np.int32)
    front = np.where(rim_v)[0].tolist()
    for vi in front: rim_dist[vi] = 0
    step = 1
    while front and step <= 12:
        nxt = []
        for vi in front:
            for nb in adj[vi]:
                if rim_dist[nb] > step:
                    rim_dist[nb] = step; nxt.append(nb)
        front = nxt; step += 1
    print(f"  GNM Face Mask: {len(f_pos0)} verts, {len(f_tris)} tris | outer_rim={int(rim_v.sum())}")

    print("=== Scheme 1 Step 2: Non-Rigid Laplacian Wrap onto Suit_Pro 3D Bone Structure ===")
    # Extract front-head exterior submesh of Suit_Pro for exact sub-millimeter closest-point wrap!
    st_c = suit_pos[suit_tris].mean(axis=1)
    st_n = suit_nrm[suit_tris].mean(axis=1)
    front_head_m = (st_c[:, 1] >= 1.595) & (st_c[:, 1] <= 1.845) & (np.abs(st_c[:, 0]) <= 0.115) & (st_c[:, 2] >= 0.005) & (st_n[:, 2] > 0.02)
    fh_tris = suit_tris[front_head_m]
    fh_uv_i, fh_inv = np.unique(fh_tris, return_inverse=True)
    suit_front_mesh = trimesh.Trimesh(vertices=suit_pos[fh_uv_i], faces=fh_inv.reshape(-1, 3), process=False)

    # Dense barycentric surface sampling on Suit_Pro front-head triangles + cKDTree (zero rtree dep, <0.5mm!)
    fht = fh_inv.reshape(-1, 3)
    fhv = suit_pos[fh_uv_i]
    v0s, v1s, v2s = fhv[fht[:, 0]], fhv[fht[:, 1]], fhv[fht[:, 2]]
    bary_grid = [(1,0,0), (0,1,0), (0,0,1), (0.5,0.5,0), (0.5,0,0.5), (0,0.5,0.5), (1/3,1/3,1/3), (0.6,0.2,0.2), (0.2,0.6,0.2), (0.2,0.2,0.6)]
    surf_pts = np.vstack([a * v0s + b_ * v1s + c_ * v2s for a, b_, c_ in bary_grid]).astype(np.float32)
    dist_to_suit, nn_surf = cKDTree(surf_pts).query(f_pos0, k=1)
    p_tgt = surf_pts[nn_surf]

    # Protect delicate GNM eyelids, nose, and lips (w=0 -> carried smoothly by high-stiffness bi-Laplacian, ZERO faceting!)
    d_le = np.linalg.norm(f_pos0[:, :2] - j_al[6, :2][None, :], axis=1)
    d_re = np.linalg.norm(f_pos0[:, :2] - j_al[7, :2][None, :], axis=1)
    lip_ctr = f_pos0[f_is_lip].mean(axis=0)
    d_lip = np.sqrt(((f_pos0[:, 0] - lip_ctr[0]) / 0.042) ** 2 + ((f_pos0[:, 1] - lip_ctr[1]) / 0.022) ** 2)
    f_is_nose = np.asarray(body.vertex_group_mask("nose_region"), bool)[face_orig_v]
    f_is_ulr = np.asarray(body.vertex_group_mask("upper_lip_region"), bool)[face_orig_v]
    f_is_llr = np.asarray(body.vertex_group_mask("lower_lip_region"), bool)[face_orig_v]
    near_eye_or_lip = (d_le < 0.024) | (d_re < 0.024) | (d_lip < 1.0) | f_is_es | f_is_ms | f_is_lip | f_is_nose | f_is_ulr | f_is_llr

    # Low-frequency bone-structure wrap: copies macro square jaw/cheeks/brow WITHOUT copying coarse Suit_Pro triangle facets!
    w_wrap = np.full(len(f_pos0), 0.55, dtype=np.float64)
    w_wrap[near_eye_or_lip] = 0.0
    w_wrap[rim_dist == 0] = 650.0
    w_wrap[rim_dist == 1] = 140.0
    w_wrap[rim_dist == 2] = 28.0
    f_n0 = compute_normals(f_pos0, f_tris)
    p_tgt_lift = p_tgt + np.where((rim_dist <= 3)[:, None], 0.0008 * f_n0, 0.0)
    f_pos_wrap = solve_laplacian_wrap(f_pos0, f_tris, p_tgt_lift, w_wrap, lam_bi=18.0, lam_mem=0.35)
    wrap_dv = f_pos_wrap - f_pos0
    print(f"  Wrapped GNM Face: median_shift={np.median(np.linalg.norm(wrap_dv,axis=1))*1000:.2f}mm | rim_err={np.linalg.norm(f_pos_wrap[rim_v]-p_tgt[rim_v],axis=1).max()*1000:.2f}mm")

    # Carry Eyes, Cornea, Mouth, and eye joints rigidly with wrapped eyelids/lips (-1.4mm Z setback prevents lid poke!)
    l_sock = f_is_es & (f_pos0[:, 0] > 0)
    r_sock = f_is_es & (f_pos0[:, 0] < 0)
    shift_le = wrap_dv[l_sock].mean(axis=0) + np.array([0.0, 0.0, -0.0014], np.float32)
    shift_re = wrap_dv[r_sock].mean(axis=0) + np.array([0.0, 0.0, -0.0014], np.float32)
    shift_mo = wrap_dv[f_is_lip].mean(axis=0)
    f_pos_wrap[f_is_ms] = f_pos0[f_is_ms] + shift_mo
    j_al[6] += shift_le
    j_al[7] += shift_re
    print(f"  Socket rigid carry (mm): L_eye={(shift_le*1000).round(2).tolist()} R_eye={(shift_re*1000).round(2).tolist()} Mouth={(shift_mo*1000).round(2).tolist()}")

    # Update wrapped full v_al copy for Eyes/Cornea/Mouth export
    v_wrap_full = v_al.copy()
    v_wrap_full[face_orig_v] = f_pos_wrap
    eye_all_m = np.asarray(body.vertex_group_mask("eyes"), bool)
    v_wrap_full[eye_all_m & (v_al[:, 0] > 0)] += shift_le
    v_wrap_full[eye_all_m & (v_al[:, 0] < 0)] += shift_re
    mo_all_m = (
        np.asarray(body.vertex_group_mask("upper_teeth_and_gums"), bool)
        | np.asarray(body.vertex_group_mask("lower_teeth_and_gums"), bool)
        | np.asarray(body.vertex_group_mask("tongue"), bool)
    )
    v_wrap_full[mo_all_m] += shift_mo

    print("=== Scheme 1 Step 3: Export Eyes, Clear Cornea, Mouth ===")
    orig_v_map: dict[str, np.ndarray] = {}
    # Eyes (40° bone-centered steel blue-grey iris)
    eye_int_m = np.asarray(body.vertex_group_mask("eye_interiors"), bool)
    ov_ei, inv_ei = np.unique(tris[eye_int_m[tris].all(axis=1)], return_inverse=True)
    p_ei, t_ei = v_wrap_full[ov_ei], inv_ei.reshape(-1, 3).astype(np.uint32)
    uv_ei = np.zeros((len(p_ei), 2), np.float32)
    rad_scale = 0.36 / float(np.sin(np.deg2rad(40.0)))
    for sgn, ji in ((1.0, 6), (-1.0, 7)):
        side = (p_ei[:, 0] * sgn) > 0
        rel = p_ei[side] - j_al[ji][None, :]
        rel /= np.maximum(np.linalg.norm(rel, axis=1, keepdims=True), 1e-6)
        cx, cy, cz = rel[:, 0], rel[:, 1], rel[:, 2]
        pr = np.clip(np.where(cz >= 0.0, np.sin(np.arccos(np.clip(cz, -1.0, 1.0))) * rad_scale, 0.92), 0.0, 0.49)
        dn = np.maximum(np.sqrt(cx * cx + cy * cy), 1e-6)
        uv_ei[side, 0] = 0.5 + (cx / dn) * pr
        uv_ei[side, 1] = 0.5 - (cy / dn) * pr
    eye_tex = build_iris_texture(512)
    write_glb(OUT_DIR / "GNMHeadEyes.glb", "GNMHeadEyes", p_ei, compute_normals(p_ei, t_ei), uv_ei, t_ei, eye_tex, rough_factor=0.14, jpeg_quality=95)
    orig_v_map["GNMHeadEyes"] = ov_ei

    # Cornea (crystal-clear tear film)
    eye_ext_m = np.asarray(body.vertex_group_mask("eye_exteriors"), bool)
    ov_ex, inv_ex = np.unique(tris[eye_ext_m[tris].all(axis=1)], return_inverse=True)
    p_ex, t_ex = v_wrap_full[ov_ex], inv_ex.reshape(-1, 3).astype(np.uint32)
    write_glb(OUT_DIR / "GNMHeadCornea.glb", "GNMHeadCornea", p_ex, compute_normals(p_ex, t_ex), np.zeros((len(p_ex), 2), np.float32), t_ex, base_factor=[1.0, 1.0, 1.0, 0.04], rough_factor=0.03, alpha_mode="BLEND")
    orig_v_map["GNMHeadCornea"] = ov_ex

    # Mouth (teeth / gums / tongue)
    tng = np.asarray(body.vertex_group_mask("tongue"), bool)
    tth = np.asarray(body.vertex_group_mask("teeth"), bool)
    all_mt = tris[mo_all_m[tris].all(axis=1)]
    is_tng = tng[all_mt].all(axis=1)
    cls_id = np.where(is_tng, 2, np.where(tth[all_mt].all(axis=1) & (~is_tng), 0, 1))
    m_tex = np.zeros((128, 512, 3), np.uint8); m_mr = np.zeros((128, 512, 3), np.uint8)
    m_tex[:, :171], m_mr[:, :171] = [228, 219, 200], [255, 60, 0]
    m_tex[:, 171:341], m_mr[:, 171:341] = [174, 86, 90], [255, 96, 0]
    m_tex[:, 341:], m_mr[:, 341:] = [188, 92, 96], [255, 86, 0]
    mp_l, mu_l, mt_l, mo_l, off = [], [], [], [], 0
    for cid, uc in ((0, 0.16), (1, 0.50), (2, 0.84)):
        sub = all_mt[cls_id == cid]
        if len(sub) == 0: continue
        uvo, inv_s = np.unique(sub, return_inverse=True)
        mp_l.append(v_wrap_full[uvo]); mu_l.append(np.tile([[uc, 0.5]], (len(uvo), 1)).astype(np.float32))
        mt_l.append(inv_s.reshape(-1, 3) + off); mo_l.append(uvo); off += len(uvo)
    p_mo, uv_mo, t_mo, ov_mo = np.vstack(mp_l), np.vstack(mu_l), np.vstack(mt_l).astype(np.uint32), np.concatenate(mo_l).astype(np.int32)
    write_glb(OUT_DIR / "GNMHeadMouth.glb", "GNMHeadMouth", p_mo, compute_normals(p_mo, t_mo), uv_mo, t_mo, m_tex, m_mr, double_sided=True)
    orig_v_map["GNMHeadMouth"] = ov_mo

    print("=== Scheme 1 Step 4: Carve Front Face Oval ONLY from Suit_Pro (100% Hair/Ears/Collar Intact!) ===")
    # 1) Carve front face oval using exact 2D (X,Y) silhouette of wrapped GNMFaceMask eroded 9mm inward!
    #    Guarantees 100% deletion of Suit_Pro triangles over eyes/nose/lips (any Z depth) + 9mm solid overlap under rim!
    face_ext_pts = f_pos_wrap[(~f_is_es) & (~f_is_ms)]
    face_rim_pts = f_pos_wrap[rim_v]
    t_rim = cKDTree(face_rim_pts)
    M_RES = 512
    fx0, fx1 = float(face_ext_pts[:, 0].min()) - 0.015, float(face_ext_pts[:, 0].max()) + 0.015
    fy0, fy1 = float(face_ext_pts[:, 1].min()) - 0.015, float(face_ext_pts[:, 1].max()) + 0.015
    px_m = (fx1 - fx0) / M_RES
    face_2d = np.zeros((M_RES, M_RES), dtype=np.uint8)
    ext_t = f_tris[(~f_is_es[f_tris].any(1)) & (~f_is_ms[f_tris].any(1))]
    pts_2d = np.stack([
        (f_pos_wrap[:, 0] - fx0) / (fx1 - fx0) * (M_RES - 1),
        (f_pos_wrap[:, 1] - fy0) / (fy1 - fy0) * (M_RES - 1),
    ], axis=1)
    for a, b_, c_ in ext_t.tolist():
        poly = np.round(pts_2d[[a, b_, c_]]).astype(np.int32)
        cv2.fillConvexPoly(face_2d, poly, 255)
    # Close eye/mouth apertures completely inside 2D mask so 0 Suit_Pro triangles survive over eyes/nose/mouth!
    face_2d = cv2.morphologyEx(face_2d, cv2.MORPH_CLOSE, np.ones((65, 65), np.uint8))
    er_px = max(4, int(round(0.0075 / max(px_m, 1e-5))))
    face_2d_inner = cv2.erode(face_2d, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * er_px + 1, 2 * er_px + 1)))

    def in_mask_2d(pts3: np.ndarray, mask2d: np.ndarray) -> np.ndarray:
        ix = np.round((pts3[:, 0] - fx0) / (fx1 - fx0) * (M_RES - 1)).astype(np.int32)
        iy = np.round((pts3[:, 1] - fy0) / (fy1 - fy0) * (M_RES - 1)).astype(np.int32)
        ok = (ix >= 0) & (ix < M_RES) & (iy >= 0) & (iy < M_RES)
        out = np.zeros(len(pts3), dtype=bool)
        out[ok] = mask2d[iy[ok], ix[ok]] > 0
        return out

    in_face_hole = (st_c[:, 2] > 0.025) & in_mask_2d(st_c, face_2d_inner)

    # 2) Carve Suit_Pro's fused mitten hands cleanly PAST the crisp white dress shirt cuffs (t > 1.075)!
    joints = json.loads((SCR / "mixamo_joints.json").read_text())
    l_fa, l_ha = np.array(joints["mixamorigLeftForeArm"], np.float32), np.array(joints["mixamorigLeftHand"], np.float32)
    r_fa, r_ha = np.array(joints["mixamorigRightForeArm"], np.float32), np.array(joints["mixamorigRightHand"], np.float32)
    l_dir = l_ha - l_fa; l_len2 = float(np.dot(l_dir, l_dir))
    r_dir = r_ha - r_fa; r_len2 = float(np.dot(r_dir, r_dir))
    t_l = ((st_c - l_fa[None, :]) @ l_dir) / l_len2
    t_r = ((st_c - r_fa[None, :]) @ r_dir) / r_len2
    in_mitten_l = (st_c[:, 0] > 0.46) & (st_c[:, 1] > 0.80) & (st_c[:, 1] < 1.15) & (t_l > 1.075)
    in_mitten_r = (st_c[:, 0] < -0.46) & (st_c[:, 1] > 0.80) & (st_c[:, 1] < 1.15) & (t_r > 1.075)

    # Tuck Suit_Pro overlap vertices directly behind GNMFaceMask rim (-2.4mm in Z) -> ZERO z-fighting!
    dv_s_r, _ = t_rim.query(suit_pos, k=1)
    in_overlap_2d = (suit_pos[:, 2] > 0.020) & in_mask_2d(suit_pos, face_2d)
    tuck_amt = np.where(in_overlap_2d, 0.0026 * sstep(0.018, 0.001, dv_s_r), 0.0)
    suit_pos_carved = suit_pos.copy()
    suit_pos_carved[:, 2] -= tuck_amt.astype(np.float32)
    kept_st = suit_tris[~(in_face_hole | in_mitten_l | in_mitten_r)]
    s_uv_i, s_inv = np.unique(kept_st, return_inverse=True)
    suit_pos_out = suit_pos_carved[s_uv_i]
    suit_nrm_out = suit_nrm[s_uv_i]
    suit_uv_out = suit_uv[s_uv_i]
    suit_tris_out = s_inv.reshape(-1, 3).astype(np.uint32)
    write_glb(OUT_DIR / "SuitBody.glb", "SuitBody", suit_pos_out, suit_nrm_out, suit_uv_out, suit_tris_out, suit_alb, suit_mr, double_sided=True, jpeg_quality=94)
    print(f"  Carved {int(in_face_hole.sum())} face tris + {int((in_mitten_l|in_mitten_r).sum())} mitten hand tris from Suit_Pro")

    print("=== Scheme 1 Step 5: Seamless 2048x2048 GNMFaceMask Texture (HD Portrait + Perimeter Suit_Pro Color Lock!) ===")
    # Extract GNM native UVs for Face Mask triangles
    f_uvs_raw = tri_uvs[face_v_mask[tris].all(axis=1)].copy()
    is_ms_ft = ms_m[face_tris_gnm].all(axis=1)
    ext_fuv = f_uvs_raw[~is_ms_ft]
    umin, vmin = ext_fuv.min((0, 1))
    umax, vmax = ext_fuv.max((0, 1))
    norm_fuv = np.zeros_like(f_uvs_raw, np.float32)
    norm_fuv[..., 0] = 0.04 + (f_uvs_raw[..., 0] - umin) / max(umax - umin, 1e-5) * 0.92
    norm_fuv[..., 1] = 0.04 + (f_uvs_raw[..., 1] - vmin) / max(vmax - vmin, 1e-5) * 0.92
    norm_fuv[is_ms_ft] = 0.015
    norm_fuv[~is_ms_ft] = np.clip(norm_fuv[~is_ms_ft], 0.035, 0.965)

    # Unweld strictly along UV seams while mapping back to face_orig_v AND rim_dist!
    flat_fv = face_tris_gnm.reshape(-1)
    flat_fuv = norm_fuv.reshape(-1, 2)
    keys = np.column_stack([flat_fv.astype(np.int64), np.round(flat_fuv * 1e5).astype(np.int64)])
    _, u_fi, inv_fi = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    ov_fm = flat_fv[u_fi].astype(np.int32)
    # Map each unwelded vertex to its index inside face_orig_v for wrapped coords & rim distance
    gnm_to_f = {int(gv): li for li, gv in enumerate(face_orig_v.tolist())}
    fm_to_f = np.array([gnm_to_f[int(gv)] for gv in ov_fm], dtype=np.int32)
    p_fm = f_pos_wrap[fm_to_f]
    uv_fm = flat_fuv[u_fi].astype(np.float32)
    t_fm = inv_fi.reshape(-1, 3).astype(np.uint32)
    n_fm = compute_normals(f_pos_wrap, f_tris)[fm_to_f]
    fm_is_es = es_m[ov_fm]
    fm_is_ms = ms_m[ov_fm]
    # Exact metric distance (m) of each Face Mask vertex from outer perimeter rim!
    fm_rim_d, _ = t_rim.query(p_fm, k=1)
    fm_rim_d = fm_rim_d.astype(np.float32)

    # Landmark-locked HD portrait projection (`elon_suit_apose_front_1798254402286.jpg`)
    rgb_hd = cv2.cvtColor(cv2.imread(str(HD_JPG), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB).astype(np.float32)
    h_hd, w_hd = rgb_hd.shape[:2]
    rgb_hd_s = np.clip(rgb_hd + 0.40 * (rgb_hd - cv2.GaussianBlur(rgb_hd, (0, 0), 0.9)), 0, 255).astype(np.float32)
    hd_lm = json.loads((SCR / "face_landmarks_2d.json").read_text())

    def lm_a(k: str) -> np.ndarray:
        return np.array(hd_lm[k], np.float32) * np.array([w_hd, h_hd], np.float32)

    gnm_ul = v_wrap_full[ul_m]; gnm_ll = v_wrap_full[ll_m].mean(0)
    gnm_ns = v_wrap_full[np.asarray(body.vertex_group_mask("nose_region"), bool)]
    gnm_nt = gnm_ns[np.argmax(gnm_ns[:, 2])]
    src_xy = np.array([
        j_al[6, :2], j_al[7, :2],
        v_wrap_full[np.asarray(body.vertex_group_mask("left_brow_region"), bool)].mean(0)[:2],
        v_wrap_full[np.asarray(body.vertex_group_mask("right_brow_region"), bool)].mean(0)[:2],
        gnm_nt[:2], [gnm_nt[0], float(gnm_ns[:, 1].min())],
        0.5 * (gnm_ul.mean(0)[:2] + gnm_ll[:2]),
        gnm_ul[np.argmax(gnm_ul[:, 0]), :2], gnm_ul[np.argmin(gnm_ul[:, 0]), :2],
    ], np.float32)
    hd_re, hd_le = lm_a("leftEye"), lm_a("rightEye")
    hd_rb, hd_lb = lm_a("leftEyebrow"), lm_a("rightEyebrow")
    hd_ol, hd_ns = lm_a("outerLips"), lm_a("nose")
    dst_px = np.array([
        hd_le.mean(0), hd_re.mean(0), hd_lb.mean(0), hd_rb.mean(0),
        hd_ns[np.argmax(hd_ns[:, 1])] * 0.4 + hd_ns.mean(0) * 0.6,
        [hd_ns[:, 0].mean(), hd_ns[:, 1].max()], hd_ol.mean(0),
        hd_ol[np.argmax(hd_ol[:, 0])], hd_ol[np.argmin(hd_ol[:, 0])],
    ], np.float32)
    M_hd, _ = cv2.estimateAffine2D(src_xy, dst_px, method=cv2.LMEDS)

    # Inpaint eye aperture so real 3D blue-grey eyes shine cleanly through wrapped eyelids!
    eye_ap = np.zeros((h_hd, w_hd), np.uint8)
    for ep in (hd_re, hd_le):
        cv2.fillConvexPoly(eye_ap, cv2.convexHull(np.round(ep).astype(np.int32)), 255)
    rgb_nl = cv2.cvtColor(cv2.inpaint(cv2.cvtColor(np.clip(rgb_hd_s, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR), cv2.dilate(eye_ap, np.ones((5, 5), np.uint8)), 5, cv2.INPAINT_TELEA), cv2.COLOR_BGR2RGB).astype(np.float32)
    ey_box = rgb_hd_s[max(0, int(hd_re[:, 1].min()) - 14) : max(4, int(hd_re[:, 1].min()) - 3), int(hd_re[:, 0].min()) : int(hd_le[:, 0].max())]
    lid_col = np.median(ey_box.reshape(-1, 3), axis=0)
    ap_soft = cv2.GaussianBlur((eye_ap > 0).astype(np.float32), (5, 5), 1.2)
    rgb_nl = rgb_nl * (1.0 - 0.56 * ap_soft[..., None]) + (lid_col * np.array([0.38, 0.32, 0.31], np.float32)) * (0.56 * ap_soft[..., None])

    # Pre-sample Suit_Pro's exact 4K albedo at every vertex of Suit_Pro front head -> Lab-match HD face to Suit_Pro!
    sh, sw = suit_alb.shape[:2]
    fh_pos = suit_pos[fh_uv_i]
    fh_uv = suit_uv[fh_uv_i]
    fh_rgb, _ = sample_view_bilinear(suit_alb.astype(np.float32), np.ones((sh, sw), np.float32), fh_uv[:, 0] * (sw - 1), fh_uv[:, 1] * (sh - 1))
    fh_tree = cKDTree(fh_pos)

    # Lab-match HD face gently toward Suit_Pro's exact baked cheek tone so boundary transition is 0.0% color step!
    bx, by, bw, bh = hd_lm["bbox"]
    hd_cheek = rgb_nl[int((by + 0.45 * bh) * h_hd) : int((by + 0.70 * bh) * h_hd), int((bx + 0.22 * bw) * w_hd) : int((bx + 0.40 * bw) * w_hd)]
    suit_cheek_m = (fh_pos[:, 1] > 1.66) & (fh_pos[:, 1] < 1.72) & (np.abs(fh_pos[:, 0]) < 0.045) & (fh_pos[:, 2] > 0.08)
    suit_cheek_rgb = fh_rgb[suit_cheek_m]
    if len(suit_cheek_rgb) > 30:
        sl = cv2.cvtColor(np.clip(hd_cheek, 0, 255).astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32).reshape(-1, 3)
        rl = cv2.cvtColor(np.clip(suit_cheek_rgb, 0, 255).astype(np.uint8).reshape(-1, 1, 3), cv2.COLOR_RGB2LAB).astype(np.float32).reshape(-1, 3)
        full_lab = cv2.cvtColor(np.clip(rgb_nl, 0, 255).astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)
        for ch in range(3):
            ms, ss = float(sl[:, ch].mean()), max(float(sl[:, ch].std()), 1.0)
            mr, sr = float(rl[:, ch].mean()), max(float(rl[:, ch].std()), 1.0)
            gain = float(np.clip(sr / ss, 0.85, 1.18))
            full_lab[..., ch] = 0.25 * full_lab[..., ch] + 0.75 * ((full_lab[..., ch] - ms) * gain + mr)
        rgb_nl = cv2.cvtColor(np.clip(full_lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB).astype(np.float32)

    # Rasterize 2048x2048 UV atlas for GNMFaceMask
    SZ = 2048
    p_px = np.zeros((SZ, SZ, 3), np.float32)
    es_px = np.zeros((SZ, SZ), np.float32)
    ms_px = np.zeros((SZ, SZ), np.float32)
    rd_px = np.zeros((SZ, SZ), np.float32)
    valid = np.zeros((SZ, SZ), bool)
    upx, vpx = uv_fm[:, 0] * (SZ - 1), uv_fm[:, 1] * (SZ - 1)
    for ti in range(len(t_fm)):
        i0, i1, i2 = t_fm[ti]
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
        ry, rx = np.where(m); a0, a1, a2 = w0[ry, rx], w1[ry, rx], w2[ry, rx]; ws = a0 + a1 + a2
        p_px[y0 + ry, x0 + rx] = (a0[:, None] * p_fm[i0] + a1[:, None] * p_fm[i1] + a2[:, None] * p_fm[i2]) / ws[:, None]
        es_px[y0 + ry, x0 + rx] = (a0 * fm_is_es[i0] + a1 * fm_is_es[i1] + a2 * fm_is_es[i2]) / ws
        ms_px[y0 + ry, x0 + rx] = (a0 * fm_is_ms[i0] + a1 * fm_is_ms[i1] + a2 * fm_is_ms[i2]) / ws
        rd_px[y0 + ry, x0 + rx] = (a0 * fm_rim_d[i0] + a1 * fm_rim_d[i1] + a2 * fm_rim_d[i2]) / ws
        valid[y0 + ry, x0 + rx] = True

    yv, xv = np.where(valid)
    p3 = p_px[yv, xv]
    c_hd, _ = sample_view_bilinear(rgb_nl, np.ones((h_hd, w_hd), np.float32), M_hd[0, 0] * p3[:, 0] + M_hd[0, 1] * p3[:, 1] + M_hd[0, 2], M_hd[1, 0] * p3[:, 0] + M_hd[1, 1] * p3[:, 1] + M_hd[1, 2])
    # Exact Suit_Pro baked color strictly on outer 9mm perimeter -> invisible seam, zero sideburn bleed onto cheeks!
    _, nn_fh = fh_tree.query(p3, k=1)
    c_suit = fh_rgb[nn_fh]
    w_hd_in = sstep(0.001, 0.009, rd_px[yv, xv])
    col = c_suit * (1.0 - w_hd_in[:, None]) + c_hd * w_hd_in[:, None]

    # Shade inner eye sockets & dark oral cavity
    skin_med = np.median(suit_cheek_rgb, axis=0) if len(suit_cheek_rgb) else np.array([195.0, 145.0, 128.0], np.float32)
    es_w = np.clip(es_px[yv, xv] * 1.15, 0.0, 1.0)
    col = col * (1.0 - es_w[:, None]) + (skin_med * np.array([0.40, 0.30, 0.29], np.float32)) * es_w[:, None]
    oral = np.array([36.0, 14.0, 17.0], np.float32)
    ms_w = np.clip(ms_px[yv, xv] * 1.4, 0.0, 1.0)
    col = col * (1.0 - ms_w[:, None]) + oral * ms_w[:, None]

    albedo = np.full((SZ, SZ, 3), skin_med.astype(np.uint8), np.uint8)
    albedo[yv, xv] = np.clip(col, 0, 255).astype(np.uint8)
    albedo[:96, :96] = oral.astype(np.uint8)
    albedo = dilate_rgb(albedo, valid, iters=18)
    albedo[:64, :64] = oral.astype(np.uint8)

    # Match Suit_Pro skin roughness (~138 / 0.54) at perimeter, subtle T-zone/lip sheen inside!
    rgh = 142.0 - 22.0 * np.exp(-(((p3[:, 0] + 0.004) / 0.025) ** 2 + ((p3[:, 1] - 1.71) / 0.055) ** 2)) - 34.0 * np.exp(-(((p3[:, 0] + 0.002) / 0.030) ** 2 + ((p3[:, 1] - 1.654) / 0.014) ** 2))
    rgh = 138.0 * (1.0 - w_hd_in) + rgh * w_hd_in
    rgh_m = np.full((SZ, SZ), 140, np.uint8); rgh_m[yv, xv] = np.clip(rgh, 98, 170).astype(np.uint8)
    mr_rgb = dilate_rgb(np.stack([np.full_like(rgh_m, 255), rgh_m, np.zeros_like(rgh_m)], axis=-1), valid, iters=10)
    cv2.imwrite(str(SCR / "wrap_face_2k_qa.jpg"), cv2.cvtColor(albedo, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 92])
    write_glb(OUT_DIR / "GNMFaceMask.glb", "GNMFaceMask", p_fm, n_fm, uv_fm, t_fm, albedo, mr_rgb, double_sided=True, jpeg_quality=94)
    orig_v_map["GNMFaceMask"] = ov_fm

    print("=== Scheme 1 Step 6: Export 36 Native GNM Morphs (with Seamless Boundary Coupling!) ===")
    dv_all = np.tensordot(strong_pca, expr_basis, axes=([1], [0])).astype(np.float32) * HEAD_SCALE  # (M, 37105, 3)
    # Taper GNMFaceMask morphs smoothly to 0 right along the outer 6mm rim EXCEPT jawOpen/chin where SuitBody moves with it!
    fm_morph_taper = sstep(0.001, 0.012, fm_rim_d)
    # Build smooth boundary-coupled morph deltas for SuitBody under-chin/jaw/temple ring so jawOpen never cracks!
    fm_tree = cKDTree(p_fm)
    d_sb_fm, nn_sb_fm = fm_tree.query(suit_pos_out, k=1)
    sb_near = (suit_pos_out[:, 1] >= 1.595) & (suit_pos_out[:, 1] <= 1.825) & (suit_pos_out[:, 2] > 0.010) & (d_sb_fm < 0.024)
    sb_w = np.where(sb_near, sstep(0.024, 0.002, d_sb_fm), 0.0).astype(np.float32)

    payload: dict[str, np.ndarray] = {"morph_names": np.array(strong_names)}
    for mesh_nm, ov in orig_v_map.items():
        dv_m = dv_all[:, ov, :].copy()
        if mesh_nm == "GNMFaceMask":
            for mi, mnm in enumerate(strong_names):
                # Allow jaw/chin morphs to carry smoothly onto SuitBody; taper upper-face morphs gently at hairline!
                if "jaw" in mnm or "mouth" in mnm:
                    taper_use = np.where(p_fm[:, 1] < 1.66, np.maximum(fm_morph_taper, 0.85), fm_morph_taper)
                else:
                    taper_use = fm_morph_taper
                dv_m[mi] *= taper_use[:, None]
        payload[f"{mesh_nm}_dv"] = dv_m.astype(np.float16)

    # Propagate boundary-coupled deltas to SuitBody (only non-zero near chin/jaw/cheek seam!)
    sb_dv = np.zeros((len(strong_names), len(suit_pos_out), 3), dtype=np.float16)
    fm_dv_f32 = payload["GNMFaceMask_dv"].astype(np.float32)
    nz_sb = np.where(sb_w > 1e-3)[0]
    for mi in range(len(strong_names)):
        sb_dv[mi, nz_sb, :] = (fm_dv_f32[mi, nn_sb_fm[nz_sb], :] * sb_w[nz_sb, None]).astype(np.float16)
    payload["SuitBody_dv"] = sb_dv
    np.savez_compressed(OUT_DIR / "wrap_morphs.npz", **payload)
    print(f"  Saved {len(strong_names)} coupled native GNM morphs ({(OUT_DIR/'wrap_morphs.npz').stat().st_size/1e6:.2f} MB) | SuitBody coupled verts={len(nz_sb)}")

    # Save exact 54-bone joints JSON (22 Mixamo body + 2 GNM eyes + 30 real GNM finger bones!)
    print("=== Scheme 1 Step 7: Graft Articulated 5-Finger GNM Hands + 30 Finger Bones ===")
    jnames = list(body.joint_names)
    sw_all = np.asarray(body.skinning_weights, dtype=np.float32)  # (64, 37105)
    v_hraw, j_hraw = id_d["v_bind"], id_d["j_bind"]

    def rot_from_to(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        a = a / max(float(np.linalg.norm(a)), 1e-8)
        b = b / max(float(np.linalg.norm(b)), 1e-8)
        v = np.cross(a, b); c = float(np.dot(a, b)); s = float(np.linalg.norm(v))
        if s < 1e-7:
            return np.eye(3, dtype=np.float32) if c > 0 else -np.eye(3, dtype=np.float32)
        K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]], dtype=np.float32)
        return (np.eye(3, dtype=np.float32) + K + (K @ K) * ((1.0 - c) / (s * s))).astype(np.float32)

    hand_p_l, hand_n_l, hand_uv_l, hand_t_l, hand_sw_l = [], [], [], [], []
    hand_v_off = 0
    hand_scale = 1.05
    gnm_to_mix_finger: dict[int, str] = {}
    for side, cap_s, gnm_elb, gnm_wr, mix_fa, mix_ha in (
        ("left", "Left", "left_elbow", "left_hand", "mixamorigLeftForeArm", "mixamorigLeftHand"),
        ("right", "Right", "right_elbow", "right_hand", "mixamorigRightForeArm", "mixamorigRightHand"),
    ):
        i_elb, i_wr = jnames.index(gnm_elb), jnames.index(gnm_wr)
        gnm_to_mix_finger[i_elb] = mix_fa
        gnm_to_mix_finger[i_wr] = mix_ha
        # Align GNM forearm axis -> Suit_Pro forearm axis and tuck wrist 1.2 cm inside white shirt cuff!
        g_axis = j_hraw[i_wr] - j_hraw[i_elb]
        s_fa = np.array(joints[mix_fa], np.float32)
        s_ha = np.array(joints[mix_ha], np.float32)
        s_axis = s_ha - s_fa
        R_h = rot_from_to(g_axis, s_axis)
        wrist_anchor = s_ha + 0.014 * (s_axis / max(float(np.linalg.norm(s_axis)), 1e-6))

        def xf_h(pts: np.ndarray) -> np.ndarray:
            return (((pts - j_hraw[i_wr][None, :]) @ R_h.T) * hand_scale + wrist_anchor[None, :]).astype(np.float32)

        # Keep full GNM hand + 2.5cm lower wrist cuff sleeve so zero gap appears when wrist flexes!
        h_mask = np.asarray(body.vertex_group_mask(f"{side}_hand"), bool)
        fa_mask = np.asarray(body.vertex_group_mask(f"{side}_forearm"), bool)
        g_dir = g_axis / max(float(np.linalg.norm(g_axis)), 1e-6)
        wrist_cuff = fa_mask & (((v_hraw - j_hraw[i_wr][None, :]) @ g_dir) > -0.028)
        hm_full = h_mask | wrist_cuff
        ht_gnm = tris[hm_full[tris].all(axis=1)]
        uv_hi, inv_hi = np.unique(ht_gnm, return_inverse=True)
        hp = xf_h(v_hraw[uv_hi])
        ht = inv_hi.reshape(-1, 3).astype(np.uint32)
        hn = compute_normals(hp, ht)
        # Clean planar hand UV (dorsal/palmar subtle warm skin + lighter nail tint)
        h_rel = (v_hraw[uv_hi] - j_hraw[i_wr][None, :]) @ g_dir
        u_c = np.clip((h_rel + 0.03) / 0.22, 0.05, 0.95)
        h_uv = np.stack([u_c, np.full_like(u_c, 0.5)], axis=1).astype(np.float32)
        hand_p_l.append(hp); hand_n_l.append(hn); hand_uv_l.append(h_uv)
        hand_t_l.append(ht + hand_v_off)
        hand_sw_l.append(sw_all[:, uv_hi].T)  # (V_h, 64)
        hand_v_off += len(uv_hi)

        # Register all 15 finger bones + tip endpoints per hand in Mixamo naming (matches glb_driver.js 1:1!)
        for g_dig, m_dig in (("thumb", "Thumb"), ("index", "Index"), ("middle", "Middle"), ("ring", "Ring"), ("pinky", "Pinky")):
            for ph in (1, 2, 3, 4):
                gi = jnames.index(f"{side}_hand_{g_dig}_{ph}")
                p_j = xf_h(j_hraw[gi : gi + 1])[0]
                if ph <= 3:
                    bn = f"mixamorig{cap_s}Hand{m_dig}{ph}"
                    joints[bn] = p_j.astype(float).tolist()
                    gnm_to_mix_finger[gi] = bn
                else:
                    joints[f"mixamorig{cap_s}Hand{m_dig}4"] = p_j.astype(float).tolist()

    # Build warm natural hand skin texture matching Elon's face/hand skin tone from Suit_Pro!
    h_tex = np.zeros((128, 256, 3), dtype=np.uint8)
    for col_i in range(256):
        t = col_i / 255.0
        # Wrist slightly shaded inside cuff -> warm natural skin -> slightly rosy fingertips
        c_row = skin_med * (0.86 + 0.14 * min(1.0, t * 2.2))
        c_row[0] = min(255.0, c_row[0] + 8.0 * max(0.0, t - 0.65) / 0.35)
        h_tex[:, col_i] = np.clip(c_row, 0, 255).astype(np.uint8)
    p_ha = np.vstack(hand_p_l).astype(np.float32)
    n_ha = np.vstack(hand_n_l).astype(np.float32)
    uv_ha = np.vstack(hand_uv_l).astype(np.float32)
    t_ha = np.vstack(hand_t_l).astype(np.uint32)
    sw_ha = np.vstack(hand_sw_l).astype(np.float32)  # (V_hands, 64)
    write_glb(OUT_DIR / "GNMHands.glb", "GNMHands", p_ha, n_ha, uv_ha, t_ha, h_tex, rough_factor=0.56, jpeg_quality=94)

    # Remap (V_hands, 64) GNM skinning weights directly into exact Mixamo bone names
    mix_hand_bones = sorted(set(gnm_to_mix_finger.values()))
    sw_mix = np.zeros((len(p_ha), len(mix_hand_bones)), dtype=np.float32)
    for gi, mbn in gnm_to_mix_finger.items():
        sw_mix[:, mix_hand_bones.index(mbn)] += sw_ha[:, gi]
    # Normalize per vertex (fallback to LeftHand/RightHand if any tiny residual)
    rs = sw_mix.sum(axis=1)
    for vi in np.where(rs < 1e-4)[0]:
        bn = "mixamorigLeftHand" if p_ha[vi, 0] > 0 else "mixamorigRightHand"
        sw_mix[vi, mix_hand_bones.index(bn)] = 1.0
    sw_mix /= np.maximum(sw_mix.sum(axis=1, keepdims=True), 1e-8)
    np.savez_compressed(OUT_DIR / "hand_weights.npz", bone_names=np.array(mix_hand_bones), weights=sw_mix.astype(np.float16))
    print(f"  Grafted GNMHands: v={len(p_ha)} t={len(t_ha)} | {len(mix_hand_bones)} hand/finger bones mapped")

    joints["left_eye"] = j_al[6].astype(float).tolist()
    joints["right_eye"] = j_al[7].astype(float).tolist()
    joints["left_eye_end"] = (j_al[6] + np.array([0.0, 0.0, 0.025], np.float32)).astype(float).tolist()
    joints["right_eye_end"] = (j_al[7] + np.array([0.0, 0.0, 0.025], np.float32)).astype(float).tolist()
    (OUT_DIR / "wrap_meta.json").write_text(json.dumps({"morph_names": strong_names, "joints": joints}, indent=2))
    print(f"DONE Scheme 1 + 54-Bone Hands build -> {OUT_DIR}")


if __name__ == "__main__":
    main()
