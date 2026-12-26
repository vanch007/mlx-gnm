#!/usr/bin/env python3
"""Seamless Zero-Patch Full-Head Wrapped GNM + 1-Island Sculpted Hair + 54-Bone Suit Builder.

Components: GNMFullHead (11.7K continuous wrapped head+ears+neck, 2K UV), GNMHeadEyes (40° iris),
GNMHeadCornea (alpha=0.04), GNMHeadMouth (teeth/gums/tongue), ElonHair (17K 1-island polar UV,
C-infinity hairline alpha), SuitBody (4K tailored collar/cuffs), GNMHands (5-finger + 30 bones).
"""

from __future__ import annotations

import io, json, os, sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from mlx_gnm.shape import GNMShapeMLX, JointRotationFrame
from tools.build_elon_suit_gnmhead import build_iris_texture, lab_match, sstep, write_glb
from tools.build_elon_suit_wrap_gnm import build_rebalanced_morph_basis, solve_laplacian_wrap
from tools.elon_suit_mv4_baker import compute_normals, dilate_rgb, get_acc, hole_free_studio_view, load_glb, sample_view_bilinear

SCR = Path(os.environ.get("MLX_GNM_SCRATCH", str(REPO_ROOT / "outputs" / "scratch" / "elon_suit")))
HD_JPG = Path(os.environ.get("MLX_GNM_HD_PORTRAIT", str(SCR / "front_studio_portrait.jpg")))
OUT_DIR = SCR / "seamless_bundle"

HEAD_SCALE = 1.112
SUIT_EYE_TARGET = np.array([-0.0038, 1.7338, 0.0858], dtype=np.float32)


def taubin_smooth(pos: np.ndarray, tris: np.ndarray, iters: int = 8, pin_mask: np.ndarray | None = None) -> np.ndarray:
    """Volume-preserving Taubin smoothing (removes low-res triangular faceting without shrinking bone structure)."""
    p = pos.astype(np.float64).copy()
    n = len(p)
    u = np.concatenate([tris[:, 0], tris[:, 1], tris[:, 2], tris[:, 1], tris[:, 2], tris[:, 0]])
    v = np.concatenate([tris[:, 1], tris[:, 2], tris[:, 0], tris[:, 0], tris[:, 1], tris[:, 2]])
    deg = np.bincount(u, minlength=n).astype(np.float64)
    inv_deg = np.where(deg > 0, 1.0 / np.maximum(deg, 1.0), 0.0)
    free = np.ones(n, dtype=bool) if pin_mask is None else (~pin_mask)
    for _ in range(iters):
        for lam in (0.48, -0.45):
            avg = np.zeros_like(p)
            np.add.at(avg, u, p[v])
            avg *= inv_deg[:, None]
            p[free] = p[free] + lam * (avg[free] - p[free])
    return p.astype(np.float32)


def subdivide_midpoint(pos: np.ndarray, tris: np.ndarray, scalar: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """1x exact 1->4 midpoint triangle subdivision (4x smoother silhouette & curves!)."""
    edge_mid: dict[tuple[int, int], int] = {}
    new_pos = list(pos)
    new_sc = list(scalar)

    def get_mid(a: int, b: int) -> int:
        k = (a, b) if a < b else (b, a)
        mi = edge_mid.get(k)
        if mi is None:
            mi = len(new_pos)
            new_pos.append(0.5 * (pos[a] + pos[b]))
            new_sc.append(0.5 * (scalar[a] + scalar[b]))
            edge_mid[k] = mi
        return mi

    new_tris = []
    for a, b, c in tris.tolist():
        ab, bc, ca = get_mid(a, b), get_mid(b, c), get_mid(c, a)
        new_tris.append((a, ab, ca))
        new_tris.append((ab, b, bc))
        new_tris.append((ca, bc, c))
        new_tris.append((ab, bc, ca))
    return np.array(new_pos, np.float32), np.array(new_tris, np.uint32), np.array(new_sc, np.float32)


def rot_from_to(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = a / max(float(np.linalg.norm(a)), 1e-8)
    b = b / max(float(np.linalg.norm(b)), 1e-8)
    v = np.cross(a, b); c = float(np.dot(a, b)); s = float(np.linalg.norm(v))
    if s < 1e-7:
        return np.eye(3, dtype=np.float32) if c > 0 else -np.eye(3, dtype=np.float32)
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]], dtype=np.float32)
    return (np.eye(3, dtype=np.float32) + K + (K @ K) * ((1.0 - c) / (s * s))).astype(np.float32)


def build_seamless_hair(
    body: GNMShapeMLX,
    v_wrap: np.ndarray,
    tris: np.ndarray,
    suit_head_pts: np.ndarray,
    views: dict,
    suit_span: tuple[float, ...],
) -> None:
    """1x subdivided (~16K tris) smooth-rim hair cap with ONE continuous crown-polar UV + organic combed strands!"""
    mx0, mx1, my0, my1, mz0, mz1, cx_m, cz_m = suit_span
    span_y = my1 - my0

    # Spherical outer silhouette envelope from Suit_Pro's real sculpted Elon hair
    ctr = np.array([-0.002, 1.732, -0.006], np.float32)
    def to_sph(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        d = pts - ctr[None, :]
        r = np.maximum(np.linalg.norm(d, axis=1), 1e-6)
        return np.arctan2(d[:, 0], d[:, 2]), np.arcsin(np.clip(d[:, 1] / r, -1.0, 1.0)), r

    NA, NE = 72, 36
    w_az, w_el, w_r = to_sph(suit_head_pts)
    rmap = np.zeros((NE, NA), np.float32)
    ia = np.clip(((w_az + np.pi) / (2.0 * np.pi) * NA).astype(np.int32), 0, NA - 1)
    ie = np.clip(((w_el + 0.5 * np.pi) / np.pi * NE).astype(np.int32), 0, NE - 1)
    np.maximum.at(rmap, (ie, ia), w_r)
    rmap = np.where(rmap > 0.06, rmap, np.median(w_r))
    rmap_s = cv2.GaussianBlur(rmap, (7, 7), 1.4)

    skin_ext = np.asarray(body.vertex_group_mask("skin_exterior"), bool)
    ears_m = np.asarray(body.vertex_group_mask("ears"), bool)
    ea_p = v_wrap[ears_m]
    x, y, z = v_wrap[:, 0], v_wrap[:, 1], v_wrap[:, 2]
    ax = np.abs(x - (-0.003))

    # Expand hair mesh 12mm BELOW the visible analytic hairline everywhere so the C-infinity alpha curve
    # trims cleanly inside the mesh at 1024x1024 pixel resolution -> ZERO polygon stair-steps anywhere!
    h_arch_vis = 1.792 + 0.009 * np.exp(-(((ax - 0.036) / 0.022) ** 2)) - 0.088 * (np.clip((ax - 0.056) / 0.044, 0.0, 1.0) ** 1.45) * sstep(0.068, 0.010, z)
    nape_vis = 1.668 + 0.016 * (np.clip(ax / 0.068, 0.0, 1.0) ** 1.8)
    cut_y_v = sstep(-0.028, 0.022, z) * h_arch_vis + (1.0 - sstep(-0.028, 0.022, z)) * nape_vis
    ear_yc, ear_zc = 0.5 * float(ea_p[:, 1].min() + ea_p[:, 1].max()), 0.5 * float(ea_p[:, 2].min() + ea_p[:, 2].max())
    ear_ry = 0.5 * float(ea_p[:, 1].max() - ea_p[:, 1].min()) + 0.008
    ear_rz = 0.5 * float(ea_p[:, 2].max() - ea_p[:, 2].min()) + 0.009
    ear_ell_v = np.sqrt(((y - ear_yc) / max(ear_ry, 0.015)) ** 2 + ((z - ear_zc) / max(ear_rz, 0.015)) ** 2)
    in_hair = skin_ext & (~ears_m) & (y >= cut_y_v - 0.013)
    in_hair &= ~((ax > 0.064) & (ear_ell_v < 0.88))
    in_hair &= ~((ax > 0.070) & (z > ear_zc + 0.014) & (y < 1.692))

    ht = tris[in_hair[tris].all(axis=1)]
    for _ in range(3):
        ec_p: dict[tuple[int, int], int] = {}
        for a, b, c in ht.tolist():
            for u, v in ((a, b), (b, c), (c, a)):
                k = (u, v) if u < v else (v, u)
                ec_p[k] = ec_p.get(k, 0) + 1
        good = np.array([sum(1 for u, v in ((a, b), (b, c), (c, a)) if ec_p[(u, v) if u < v else (v, u)] >= 2) >= 2 for a, b, c in ht.tolist()], bool)
        if good.all() or good.sum() < 100: break
        ht = ht[good]
    uv_h, inv_h = np.unique(ht, return_inverse=True)
    hp0 = v_wrap[uv_h].copy()
    ht0 = inv_h.reshape(-1, 3).astype(np.uint32)

    # Compute exact hop distance from hairline rim BEFORE 1x subdivision!
    ec: dict[tuple[int, int], int] = {}
    adj: list[set[int]] = [set() for _ in range(len(hp0))]
    for a, b, c in ht0.tolist():
        for u, v in ((a, b), (b, c), (c, a)):
            adj[u].add(v); adj[v].add(u)
            k = (u, v) if u < v else (v, u)
            ec[k] = ec.get(k, 0) + 1
    rim_d0 = np.full(len(hp0), 99.0, np.float32)
    q = list({vi for (u, v), cnt in ec.items() if cnt == 1 for vi in (u, v)})
    for vi in q: rim_d0[vi] = 0.0
    front, st = q, 1.0
    while front and st <= 10.0:
        nf = []
        for vi in front:
            for nb in adj[vi]:
                if rim_d0[nb] > st: rim_d0[nb] = st; nf.append(nb)
        front, st = nf, st + 1.0

    # 1x Midpoint subdivision -> ~16,000 smooth triangles (~2mm edge length, silky silhouette!)
    hp, ht, rim_d = subdivide_midpoint(hp0, ht0, rim_d0)

    # Smooth boundary rim curve (14 passes -> completely eliminates polygon sawtooth along hairline/temples/nape!)
    ec2: dict[tuple[int, int], int] = {}
    for a, b, c in ht.tolist():
        for u, v in ((a, b), (b, c), (c, a)):
            k = (u, v) if u < v else (v, u)
            ec2[k] = ec2.get(k, 0) + 1
    rim_adj2: list[set[int]] = [set() for _ in range(len(hp))]
    rim_mask = np.zeros(len(hp), bool)
    for (u, v), cnt in ec2.items():
        if cnt == 1:
            rim_mask[u] = rim_mask[v] = True
            rim_adj2[u].add(v); rim_adj2[v].add(u)
    for _ in range(14):
        nxt = hp.copy()
        for vi in np.where(rim_mask)[0]:
            nbs = list(rim_adj2[vi])
            if len(nbs) >= 2: nxt[vi] = 0.35 * hp[vi] + 0.65 * hp[nbs].mean(axis=0)
        hp = nxt

    # Re-project smoothed rim flush onto wrapped GNM scalp so hairline NEVER floats off skin!
    scalp_tree = cKDTree(v_wrap[skin_ext])
    _, nn_rim = scalp_tree.query(hp[rim_mask], k=1)
    hp[rim_mask] = v_wrap[skin_ext][nn_rim]

    # Compute SMOOTH EUCLIDEAN distance (mm) from the 14-pass smoothed rim curve (replaces jagged integer hops!)
    rim_tree_m = cKDTree(hp[rim_mask])
    rim_dist_m, _ = rim_tree_m.query(hp, k=1)
    rim_dist_m = rim_dist_m.astype(np.float32)

    # Sculpt sleek, natural brushed-back Elon haircut (tapered short sides + smooth crown sweep, ZERO helmet shelf!)
    ax_hp = np.abs(hp[:, 0] + 0.003)
    h_arch_hp = 1.792 + 0.009 * np.exp(-(((ax_hp - 0.036) / 0.022) ** 2)) - 0.088 * (np.clip((ax_hp - 0.056) / 0.044, 0.0, 1.0) ** 1.45) * sstep(0.068, 0.010, hp[:, 2])
    nape_hp = 1.668 + 0.016 * (np.clip(ax_hp / 0.068, 0.0, 1.0) ** 1.8)
    w_fr_hp = sstep(-0.028, 0.022, hp[:, 2])
    d_vis_hp = np.maximum(0.0, hp[:, 1] - (w_fr_hp * h_arch_hp + (1.0 - w_fr_hp) * nape_hp))
    # Gradual 55mm sweep from hairline to crown eliminates the horizontal forehead highlight crease!
    taper = sstep(0.000, 0.055, d_vis_hp) * sstep(0.000, 0.018, rim_dist_m)
    ha, he, hr = to_sph(hp)
    hia = np.clip(((ha + np.pi) / (2.0 * np.pi) * NA).astype(np.int32), 0, NA - 1)
    hie = np.clip(((he + 0.5 * np.pi) / np.pi * NE).astype(np.int32), 0, NE - 1)
    r_suit = rmap_s[hie, hia]
    quiff_lift = 0.008 * np.exp(-(((hp[:, 0] + 0.004) / 0.056) ** 2 + ((hp[:, 2] - 0.015) / 0.055) ** 2)) * sstep(1.805, 1.855, hp[:, 1])
    thick = np.clip(r_suit - hr, 0.005, 0.017) + quiff_lift
    # Smoothly ease front-brow thickness so top-front hair sweeps back with ZERO horizontal highlight crease!
    thick *= (1.0 - 0.32 * sstep(0.035, 0.085, hp[:, 2]) * sstep(1.845, 1.795, hp[:, 1]))
    # Sleek executive tapered sides (short near temples/ears, fuller on top -> kills mushroom-cap silhouette!)
    side_trim = 1.0 - 0.52 * sstep(0.058, 0.092, np.abs(hp[:, 0])) * sstep(1.825, 1.725, hp[:, 1])
    rdir = (hp - ctr[None, :]) / hr[:, None]
    hp += rdir * (0.0004 + taper * thick * side_trim)[:, None]
    # 20-pass Taubin smoothing (interior only, rim locked flush onto scalp -> silky specular flow!)
    hp = taubin_smooth(hp, ht, iters=20, pin_mask=rim_mask)
    hn = compute_normals(hp, ht)
    rim_dist_m, _ = cKDTree(hp[rim_mask]).query(hp, k=1)
    rim_dist_m = rim_dist_m.astype(np.float32)

    # ONE SINGLE CONTINUOUS CROWN-POLAR UV MAP (ZERO 4-view island seams on top of the head!!)
    # Crown top -> center (0.5, 0.5); hair radiates seamlessly outward to hairline rim (radius <= 0.47)!
    crown_ctr = np.array([-0.002, 1.738, -0.008], np.float32)
    rel = hp - crown_ctr[None, :]
    rel /= np.maximum(np.linalg.norm(rel, axis=1, keepdims=True), 1e-6)
    # Polar angle from +Y crown zenith (0 at top -> up to 2.75 rad at nape so nape NEVER clamps/overlaps!)
    theta_top = np.arccos(np.clip(rel[:, 1], -1.0, 1.0))
    phi_az = np.arctan2(rel[:, 0], rel[:, 2])
    r_uv = np.clip(theta_top / 2.75, 0.0, 1.0) * 0.46
    h_uv = np.stack([0.5 + r_uv * np.sin(phi_az), 0.5 - r_uv * np.cos(phi_az)], axis=1).astype(np.float32)

    # Rasterize 1024x1024 continuous single-island hair albedo + organic combed hair fibers + matte roughness!
    SZ = 1024
    p_px = np.zeros((SZ, SZ, 3), np.float32)
    n_px = np.zeros((SZ, SZ, 3), np.float32)
    rd_px = np.zeros((SZ, SZ), np.float32)
    valid = np.zeros((SZ, SZ), bool)
    upx, vpx = h_uv[:, 0] * (SZ - 1), h_uv[:, 1] * (SZ - 1)
    for ti in range(len(ht)):
        i0, i1, i2 = ht[ti]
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
        p_px[y0 + ry, x0 + rx] = (a0[:, None] * hp[i0] + a1[:, None] * hp[i1] + a2[:, None] * hp[i2]) / ws[:, None]
        n3 = (a0[:, None] * hn[i0] + a1[:, None] * hn[i1] + a2[:, None] * hn[i2]) / ws[:, None]
        n_px[y0 + ry, x0 + rx] = n3 / np.maximum(np.linalg.norm(n3, axis=1, keepdims=True), 1e-8)
        rd_px[y0 + ry, x0 + rx] = (a0 * rim_dist_m[i0] + a1 * rim_dist_m[i1] + a2 * rim_dist_m[i2]) / ws
        valid[y0 + ry, x0 + rx] = True

    # Project 4-view real DSLR hair luminance -> seamless rich espresso brown + organic combed fiber texture!
    yv, xv = np.where(valid)
    p3, n3 = p_px[yv, xv], n_px[yv, xv]
    xh, yh, zh = p3[:, 0], p3[:, 1], p3[:, 2]
    nxh, _, nzh = n3[:, 0], n3[:, 1], n3[:, 2]

    def sfb(nm, fx):
        v = views[nm]; bx0, by0, bx1, by1 = v["bbox"]; sc = (by1 - by0) / span_y
        return sample_view_bilinear(v["rgb"], v["msk"], 0.5 * (bx0 + bx1) + (-(xh - cx_m) if fx else (xh - cx_m)) * sc, by0 + (my1 - yh) * sc)
    def ssd(nm, nl):
        v = views[nm]; bx0, by0, bx1, by1 = v["bbox"]; sc = (by1 - by0) / span_y
        return sample_view_bilinear(v["rgb"], v["msk"], 0.5 * (bx0 + bx1) + (-3.3 if nl else 0.8) + (-(zh - cz_m) if nl else (zh - cz_m)) * sc, by0 + (my1 - yh) * sc)

    cF, mF = sfb("front", False); cB, mB = sfb("back", True); cL, mL = ssd("left_prof", True); cR, mR = ssd("right_prof", False)
    wF, wB = (np.maximum(0, nzh) ** 3) * (mF + 0.08), (np.maximum(0, -nzh) ** 3) * (mB + 0.08)
    wL, wR = (np.maximum(0, nxh) ** 3) * (mL + 0.08), (np.maximum(0, -nxh) ** 3) * (mR + 0.08)
    raw = (cF * wF[:, None] + cB * wB[:, None] + cL * wL[:, None] + cR * wR[:, None]) / np.maximum(wF + wB + wL + wR, 1e-6)[:, None]
    lum = (0.299 * raw[:, 0] + 0.587 * raw[:, 1] + 0.114 * raw[:, 2]) / 255.0
    lum_h = np.where(lum < 0.42, lum, 0.42 - 0.16 * np.tanh((lum - 0.42) * 4.5))

    # Seamless radial combed hair fibers (blurred strictly along radial flow -> ZERO horizontal crown ring!)
    rng = np.random.default_rng(108)
    n_ang, n_rad = 900, 128
    noise_pol = rng.normal(0.0, 1.0, (n_rad, n_ang)).astype(np.float32)
    noise_pol = cv2.GaussianBlur(noise_pol, (3, 41), 0.0)
    dx_p = (xv.astype(np.float32) - 0.5 * (SZ - 1)) / (0.5 * SZ)
    dy_p = (yv.astype(np.float32) - 0.5 * (SZ - 1)) / (0.5 * SZ)
    ang_p = np.arctan2(dx_p, -dy_p)
    rad_p = np.clip(np.sqrt(dx_p * dx_p + dy_p * dy_p) / 0.47, 0.0, 0.999)
    ia_p = (((ang_p + np.pi) / (2.0 * np.pi)) * n_ang).astype(np.int32) % n_ang
    ir_p = (rad_p * (n_rad - 1)).astype(np.int32)
    # Gently fade radial strand contrast right at the crown whorl pole (rad < 0.12)
    fibers = noise_pol[ir_p, ia_p] * sstep(0.02, 0.16, rad_p)

    t = np.clip((lum_h - 0.09) / 0.34 + 0.14 * fibers, 0.0, 1.0)
    # Subtle darker roots near smooth hairline rim (`0..12 mm`) for organic depth
    root_shade = 0.80 + 0.20 * sstep(0.000, 0.012, rd_px[yv, xv])
    c_sh, c_hi = np.array([26.0, 19.0, 14.0], np.float32), np.array([82.0, 62.0, 47.0], np.float32)
    hcol = (c_sh + t[:, None] * (c_hi - c_sh)) * root_shade[:, None]

    albedo = np.full((SZ, SZ, 3), np.array([42, 31, 23], np.uint8), np.uint8)
    albedo[yv, xv] = np.clip(hcol, 0, 255).astype(np.uint8)
    albedo = dilate_rgb(albedo, valid, iters=16)

    # C-infinity analytic smooth hairline + ear-arch alpha-trim at 1024x1024 pixel resolution!
    # CRITICAL: initialize alpha=0 outside valid (NEVER 255 -> eliminates floating nape bar & forehead dotted line!)
    ax_p = np.abs(xh + 0.003)
    h_arch_px = 1.792 + 0.009 * np.exp(-(((ax_p - 0.036) / 0.022) ** 2)) - 0.088 * (np.clip((ax_p - 0.056) / 0.044, 0.0, 1.0) ** 1.45) * sstep(0.068, 0.010, zh)
    nape_px = 1.668 + 0.016 * (np.clip(ax_p / 0.068, 0.0, 1.0) ** 1.8)
    w_fr = sstep(-0.028, 0.022, zh)
    cut_y_px = w_fr * h_arch_px + (1.0 - w_fr) * nape_px
    # Ultra-fine subtle strand modulation (±0.45mm -> silky organic hairline, ZERO jagged paper-tear!)
    d_curve = (yh - cut_y_px) + 0.00045 * fibers
    a_curve = sstep(-0.0008, 0.0014, d_curve)
    # Smooth C-infinity ear cutout arch (replaces jagged ear polygon rim!)
    ear_ell_px = np.sqrt(((yh - ear_yc) / max(ear_ry, 0.015)) ** 2 + ((zh - ear_zc) / max(ear_rz, 0.015)) ** 2)
    a_ear = np.where(ax_p > 0.062, sstep(0.96, 1.08, ear_ell_px), 1.0)
    # Sideburn crisp taper in front of ear
    a_sb = 1.0 - sstep(0.068, 0.078, ax_p) * sstep(ear_zc + 0.010, ear_zc + 0.022, zh) * sstep(1.706, 1.694, yh)
    alpha = np.zeros((SZ, SZ), np.uint8)
    alpha[yv, xv] = np.clip(np.minimum(np.minimum(a_curve, a_ear), a_sb) * 255.0, 0, 255).astype(np.uint8)
    rgba = np.dstack([albedo, alpha])

    # Matte dry natural hair roughness (0.83..0.92 -> kills plastic forehead highlight band!)
    rgh_m = np.full((SZ, SZ), 222, np.uint8)
    rgh_m[yv, xv] = np.clip(224.0 - 16.0 * fibers, 210, 236).astype(np.uint8)
    mr_rgb = dilate_rgb(np.stack([np.full_like(rgh_m, 255), rgh_m, np.zeros_like(rgh_m)], axis=-1), valid, iters=12)

    cv2.imwrite(str(SCR / "seamless_hair_qa.jpg"), cv2.cvtColor(albedo, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 92])
    write_glb(OUT_DIR / "ElonHair.glb", "ElonHair", hp, hn, h_uv, ht, rgba, mr_rgb, rough_factor=1.0, alpha_mode="MASK", alpha_cutoff=0.50, double_sided=True)
    print(f"  Seamless 1-island ElonHair built: v={len(hp)} t={len(ht)} max_y={hp[:,1].max():.4f}m")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("=== Seamless Step 1: Load Suit_Pro + Taubin-Smoothed 3D Bone Reference ===")
    gltf_s, bd_s = load_glb(SCR / "elon_suit_textured.glb")
    pr_s = gltf_s["meshes"][0]["primitives"][0]
    suit_pos = get_acc(gltf_s, bd_s, pr_s["attributes"]["POSITION"]).copy()
    suit_nrm = get_acc(gltf_s, bd_s, pr_s["attributes"]["NORMAL"]).copy()
    suit_uv = get_acc(gltf_s, bd_s, pr_s["attributes"]["TEXCOORD_0"]).copy()
    suit_tris = get_acc(gltf_s, bd_s, pr_s["indices"]).reshape(-1, 3).copy()
    suit_span = (
        float(suit_pos[:, 0].min()), float(suit_pos[:, 0].max()),
        float(suit_pos[:, 1].min()), float(suit_pos[:, 1].max()),
        float(suit_pos[:, 2].min()), float(suit_pos[:, 2].max()),
        0.5 * float(suit_pos[:, 0].min() + suit_pos[:, 0].max()),
        0.5 * float(suit_pos[:, 2].min() + suit_pos[:, 2].max()),
    )
    bv0, bv1 = gltf_s["bufferViews"][gltf_s["images"][0]["bufferView"]], gltf_s["bufferViews"][gltf_s["images"][1]["bufferView"]]
    suit_alb = np.array(Image.open(io.BytesIO(bytes(bd_s[bv0.get("byteOffset", 0) : bv0.get("byteOffset", 0) + bv0["byteLength"]]))).convert("RGB"))
    suit_mr = np.array(Image.open(io.BytesIO(bytes(bd_s[bv1.get("byteOffset", 0) : bv1.get("byteOffset", 0) + bv1["byteLength"]]))).convert("RGB"))

    # Taubin-smooth a copy of Suit_Pro's head (`elon_suit_watertight.glb`) so bone-structure wrap has ZERO faceting!
    gltf_w, bd_w = load_glb(SCR / "elon_suit_watertight.glb")
    pr_w = gltf_w["meshes"][0]["primitives"][0]
    wt_pos = get_acc(gltf_w, bd_w, pr_w["attributes"]["POSITION"]).copy()
    wt_tris = get_acc(gltf_w, bd_w, pr_w["indices"]).reshape(-1, 3)
    wt_pos[:, 1] -= wt_pos[:, 1].min()
    wt_head_m = wt_pos[wt_tris].mean(1)[:, 1] >= 1.56
    wt_uv_i, wt_inv = np.unique(wt_tris[wt_head_m], return_inverse=True)
    wt_hp = taubin_smooth(wt_pos[wt_uv_i], wt_inv.reshape(-1, 3), iters=10)
    wt_ht = wt_inv.reshape(-1, 3)

    body = GNMShapeMLX.from_default_body(rotation_frame=JointRotationFrame.WORLD_ALIGNED)
    id_d = np.load(SCR / "gnm_head_id_studio.npz")
    v_raw, j_raw = id_d["v_bind"].copy(), id_d["j_bind"].copy()
    tris, tri_uvs = np.asarray(body.triangles, np.int32), np.asarray(body.triangle_uvs, np.float32)
    expr_basis = np.asarray(body.expression_basis, np.float32)

    strong_names, strong_pca, e_gaze = build_rebalanced_morph_basis(body)
    # Bake Elon's iconic narrowed sharp neutral gaze cleanly into bind pose
    v_raw = v_raw + np.tensordot(e_gaze, expr_basis, axes=([0], [0])).astype(np.float32)
    gnm_eye_mid = 0.5 * (j_raw[6] + j_raw[7])
    v_al = ((v_raw - gnm_eye_mid) * HEAD_SCALE + SUIT_EYE_TARGET).astype(np.float32)
    j_al = ((j_raw - gnm_eye_mid) * HEAD_SCALE + SUIT_EYE_TARGET).astype(np.float32)

    print("=== Seamless Step 2: Full-Head Continuous Bi-Laplacian Bone-Structure Wrap (ZERO Patch!) ===")
    skin_all = np.asarray(body.vertex_group_mask("skin"), bool)
    es_m = np.asarray(body.vertex_group_mask("eye_sockets"), bool)
    ms_m = np.asarray(body.vertex_group_mask("mouth_sock"), bool)
    ul_m = np.asarray(body.vertex_group_mask("upper_lip"), bool)
    ll_m = np.asarray(body.vertex_group_mask("lower_lip"), bool)
    ears_m = np.asarray(body.vertex_group_mask("ears"), bool)
    nose_m = np.asarray(body.vertex_group_mask("nose_region"), bool)
    ulr_m = np.asarray(body.vertex_group_mask("upper_lip_region"), bool)
    llr_m = np.asarray(body.vertex_group_mask("lower_lip_region"), bool)

    tc_g = v_al[tris].mean(axis=1)
    head_mask = skin_all[tris].all(axis=1) & (tc_g[:, 1] >= 1.552)
    head_tris_gnm = tris[head_mask]
    head_orig_v, head_inv = np.unique(head_tris_gnm, return_inverse=True)
    h_pos0 = v_al[head_orig_v].copy()
    h_tris = head_inv.reshape(-1, 3).astype(np.int32)

    # Dense surface points of Taubin-smoothed Suit_Pro skin/jaw/cheek/brow/chin/neck (exclude hair puff above y=1.80 on front!)
    # Keep Suit_Pro's real 3D jawline, chin, cheeks, brow width, temples, and neck!
    v0w, v1w, v2w = wt_hp[wt_ht[:, 0]], wt_hp[wt_ht[:, 1]], wt_hp[wt_ht[:, 2]]
    surf_w = np.vstack([a * v0w + b_ * v1w + c_ * v2w for a, b_, c_ in ((1,0,0), (0,1,0), (0,0,1), (1/3,1/3,1/3), (0.5,0.5,0), (0.5,0,0.5), (0,0.5,0.5))]).astype(np.float32)
    # Exclude Suit_Pro's thick outer hair dome (y>1.79 or z<-0.02 & y>1.68) so bald GNM skull doesn't inflate into hair!
    skin_surf_m = ~((surf_w[:, 1] > 1.795) | ((surf_w[:, 2] < -0.020) & (surf_w[:, 1] > 1.670)))
    _, nn_w = cKDTree(surf_w[skin_surf_m]).query(h_pos0, k=1)
    p_tgt = surf_w[skin_surf_m][nn_w]

    # Protect delicate GNM eyelids, nostrils, lips, ears, and back cranium; wrap jaw/chin/cheeks/forehead/brow/neck!
    h_es, h_ms = es_m[head_orig_v], ms_m[head_orig_v]
    h_lip = ul_m[head_orig_v] | ll_m[head_orig_v]
    d_le = np.linalg.norm(h_pos0[:, :2] - j_al[6, :2][None, :], axis=1)
    d_re = np.linalg.norm(h_pos0[:, :2] - j_al[7, :2][None, :], axis=1)
    lip_ctr = h_pos0[h_lip].mean(axis=0)
    d_lip = np.sqrt(((h_pos0[:, 0] - lip_ctr[0]) / 0.044) ** 2 + ((h_pos0[:, 1] - lip_ctr[1]) / 0.022) ** 2)
    protect = (
        (d_le < 0.024) | (d_re < 0.024) | (d_lip < 1.0)
        | h_es | h_ms | h_lip | ears_m[head_orig_v] | nose_m[head_orig_v] | ulr_m[head_orig_v] | llr_m[head_orig_v]
        | (h_pos0[:, 1] > 1.795) | ((h_pos0[:, 2] < -0.015) & (h_pos0[:, 1] > 1.665))
    )
    w_wrap = np.where(protect, 0.0, 1.4).astype(np.float64)
    # Stronger jaw/chin/cheekbone wrap -> unmistakably Elon Musk's square jaw & wide cheeks!
    jaw_cheek = (~protect) & (h_pos0[:, 1] >= 1.605) & (h_pos0[:, 1] <= 1.745) & (h_pos0[:, 2] > 0.00)
    w_wrap[jaw_cheek] = 2.6
    # Anchor neck base (y < 1.56) cleanly inside shirt collar
    neck_low = h_pos0[:, 1] < 1.595
    w_wrap[neck_low] = 0.8

    h_pos_wrap = solve_laplacian_wrap(h_pos0, h_tris, p_tgt, w_wrap, lam_bi=16.0, lam_mem=0.35)
    # Gently tuck lower neck cleanly inside collar (front, sides & rear) -> ZERO clipping through jacket back!
    ny_f = sstep(1.595, 1.552, h_pos_wrap[:, 1])
    h_pos_wrap[:, 0] *= (1.0 - 0.07 * ny_f)
    h_pos_wrap[:, 2] -= 0.0040 * sstep(1.602, 1.562, h_pos_wrap[:, 1]) * sstep(-0.01, 0.04, h_pos_wrap[:, 2])
    h_pos_wrap[:, 2] += 0.0085 * sstep(1.612, 1.558, h_pos_wrap[:, 1]) * sstep(-0.015, -0.055, h_pos_wrap[:, 2])
    wrap_dv = h_pos_wrap - h_pos0
    print(f"  Full-Head Wrapped GNM: {len(h_pos_wrap)} verts | median_shift={np.median(np.linalg.norm(wrap_dv,axis=1))*1000:.2f}mm")

    # Carry Eyes, Cornea, Mouth, and eye joints rigidly with wrapped sockets/lips (-2.1mm eye setback -> 100% clean blink!)
    shift_le = wrap_dv[h_es & (h_pos0[:, 0] > 0)].mean(axis=0) + np.array([0.0, 0.0, -0.0021], np.float32)
    shift_re = wrap_dv[h_es & (h_pos0[:, 0] < 0)].mean(axis=0) + np.array([0.0, 0.0, -0.0021], np.float32)
    shift_mo = wrap_dv[h_lip].mean(axis=0)
    h_pos_wrap[h_ms] = h_pos0[h_ms] + shift_mo
    j_al[6] += shift_le; j_al[7] += shift_re

    v_wrap_full = v_al.copy()
    v_wrap_full[head_orig_v] = h_pos_wrap
    eye_all_m = np.asarray(body.vertex_group_mask("eyes"), bool)
    v_wrap_full[eye_all_m & (v_al[:, 0] > 0)] += shift_le
    v_wrap_full[eye_all_m & (v_al[:, 0] < 0)] += shift_re
    mo_all_m = (
        np.asarray(body.vertex_group_mask("upper_teeth_and_gums"), bool)
        | np.asarray(body.vertex_group_mask("lower_teeth_and_gums"), bool)
        | np.asarray(body.vertex_group_mask("tongue"), bool)
    )
    v_wrap_full[mo_all_m] += shift_mo

    print("=== Seamless Step 3: Export Eyes, Clear Cornea, Mouth ===")
    orig_v_map: dict[str, np.ndarray] = {}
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
        uv_ei[side, 0] = 0.5 + (cx / dn) * pr; uv_ei[side, 1] = 0.5 - (cy / dn) * pr
    write_glb(OUT_DIR / "GNMHeadEyes.glb", "GNMHeadEyes", p_ei, compute_normals(p_ei, t_ei), uv_ei, t_ei, build_iris_texture(512), rough_factor=0.14, jpeg_quality=95)
    orig_v_map["GNMHeadEyes"] = ov_ei

    eye_ext_m = np.asarray(body.vertex_group_mask("eye_exteriors"), bool)
    ov_ex, inv_ex = np.unique(tris[eye_ext_m[tris].all(axis=1)], return_inverse=True)
    p_ex, t_ex = v_wrap_full[ov_ex], inv_ex.reshape(-1, 3).astype(np.uint32)
    write_glb(OUT_DIR / "GNMHeadCornea.glb", "GNMHeadCornea", p_ex, compute_normals(p_ex, t_ex), np.zeros((len(p_ex), 2), np.float32), t_ex, base_factor=[1.0, 1.0, 1.0, 0.04], rough_factor=0.03, alpha_mode="BLEND")
    orig_v_map["GNMHeadCornea"] = ov_ex

    tng, tth = np.asarray(body.vertex_group_mask("tongue"), bool), np.asarray(body.vertex_group_mask("teeth"), bool)
    all_mt = tris[mo_all_m[tris].all(axis=1)]
    is_tng = tng[all_mt].all(axis=1)
    cls_id = np.where(is_tng, 2, np.where(tth[all_mt].all(axis=1) & (~is_tng), 0, 1))
    m_tex, m_mr = np.zeros((128, 512, 3), np.uint8), np.zeros((128, 512, 3), np.uint8)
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

    print("=== Seamless Step 4: ONE Continuous 2048x2048 Full-Head Skin Atlas (ZERO Cheek/Jaw Seam!) ===")
    views = {nm: dict(zip(("rgb", "msk", "bbox"), hole_free_studio_view(SCR / "mv4" / f"{nm}_raw.png", None))) for nm in ("front", "left_prof", "back", "right_prof")}
    head_uvs = tri_uvs[head_mask].copy()
    is_ms_t = ms_m[head_tris_gnm].all(axis=1)
    ext_uv = head_uvs[~is_ms_t]
    umin, vmin = ext_uv.min((0, 1)); umax, vmax = ext_uv.max((0, 1))
    norm_uv = np.zeros_like(head_uvs, np.float32)
    norm_uv[..., 0] = 0.04 + (head_uvs[..., 0] - umin) / max(umax - umin, 1e-5) * 0.92
    norm_uv[..., 1] = 0.04 + (head_uvs[..., 1] - vmin) / max(vmax - vmin, 1e-5) * 0.92
    norm_uv[is_ms_t] = 0.015
    norm_uv[~is_ms_t] = np.clip(norm_uv[~is_ms_t], 0.035, 0.965)

    flat_v, flat_uv = head_tris_gnm.reshape(-1), norm_uv.reshape(-1, 2)
    keys = np.column_stack([flat_v.astype(np.int64), np.round(flat_uv * 1e5).astype(np.int64)])
    _, uniq_i, inv_i = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    ov_sk = flat_v[uniq_i].astype(np.int32)
    p_sk, uv_sk, t_sk = v_wrap_full[ov_sk], flat_uv[uniq_i].astype(np.float32), inv_i.reshape(-1, 3).astype(np.uint32)
    n_sk = compute_normals(v_wrap_full, head_tris_gnm)[ov_sk]
    v_is_es, v_is_ms = es_m[ov_sk], ms_m[ov_sk]
    orig_v_map["GNMFullHead"] = ov_sk

    # Landmark-locked HD portrait + clean Lab-matched side profiles (skin-only mask -> zero dark cheek smear!)
    rgb_hd = cv2.cvtColor(cv2.imread(str(HD_JPG), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB).astype(np.float32)
    h_hd, w_hd = rgb_hd.shape[:2]
    rgb_hd_s = np.clip(rgb_hd + 0.40 * (rgb_hd - cv2.GaussianBlur(rgb_hd, (0, 0), 0.9)), 0, 255).astype(np.float32)
    hd_lm = json.loads((SCR / "face_landmarks_2d.json").read_text())
    def lm_a(k): return np.array(hd_lm[k], np.float32) * np.array([w_hd, h_hd], np.float32)

    gnm_ul = v_wrap_full[ul_m]; gnm_ll = v_wrap_full[ll_m].mean(0)
    gnm_ns = v_wrap_full[nose_m]; gnm_nt = gnm_ns[np.argmax(gnm_ns[:, 2])]
    src_xy = np.array([
        j_al[6, :2], j_al[7, :2],
        v_wrap_full[np.asarray(body.vertex_group_mask("left_brow_region"), bool)].mean(0)[:2],
        v_wrap_full[np.asarray(body.vertex_group_mask("right_brow_region"), bool)].mean(0)[:2],
        gnm_nt[:2], [gnm_nt[0], float(gnm_ns[:, 1].min())],
        0.5 * (gnm_ul.mean(0)[:2] + gnm_ll[:2]),
        gnm_ul[np.argmax(gnm_ul[:, 0]), :2], gnm_ul[np.argmin(gnm_ul[:, 0]), :2],
    ], np.float32)
    hd_re, hd_le, hd_rb, hd_lb = lm_a("leftEye"), lm_a("rightEye"), lm_a("leftEyebrow"), lm_a("rightEyebrow")
    hd_ol, hd_ns = lm_a("outerLips"), lm_a("nose")
    dst_px = np.array([
        hd_le.mean(0), hd_re.mean(0), hd_lb.mean(0), hd_rb.mean(0),
        hd_ns[np.argmax(hd_ns[:, 1])] * 0.4 + hd_ns.mean(0) * 0.6,
        [hd_ns[:, 0].mean(), hd_ns[:, 1].max()], hd_ol.mean(0),
        hd_ol[np.argmax(hd_ol[:, 0])], hd_ol[np.argmin(hd_ol[:, 0])],
    ], np.float32)
    M_hd, _ = cv2.estimateAffine2D(src_xy, dst_px, method=cv2.LMEDS)

    eye_ap = np.zeros((h_hd, w_hd), np.uint8)
    for ep in (hd_re, hd_le): cv2.fillConvexPoly(eye_ap, cv2.convexHull(np.round(ep).astype(np.int32)), 255)
    rgb_nl = cv2.cvtColor(cv2.inpaint(cv2.cvtColor(np.clip(rgb_hd_s, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR), cv2.dilate(eye_ap, np.ones((5, 5), np.uint8)), 5, cv2.INPAINT_TELEA), cv2.COLOR_BGR2RGB).astype(np.float32)
    ey_box = rgb_hd_s[max(0, int(hd_re[:, 1].min()) - 14) : max(4, int(hd_re[:, 1].min()) - 3), int(hd_re[:, 0].min()) : int(hd_le[:, 0].max())]
    lid_col = np.median(ey_box.reshape(-1, 3), axis=0)
    ap_soft = cv2.GaussianBlur((eye_ap > 0).astype(np.float32), (5, 5), 1.2)
    rgb_nl = rgb_nl * (1.0 - 0.56 * ap_soft[..., None]) + (lid_col * np.array([0.38, 0.32, 0.31], np.float32)) * (0.56 * ap_soft[..., None])

    bx, by, bw, bh = hd_lm["bbox"]
    yy_h, xx_h = np.mgrid[0:h_hd, 0:w_hd].astype(np.float32)
    nd = np.sqrt(((xx_h - (bx + 0.50 * bw) * w_hd) / (0.54 * bw * w_hd)) ** 2 + ((yy_h - (by + 0.44 * bh) * h_hd) / (0.64 * bh * h_hd)) ** 2)
    hd_valid = np.clip((1.08 - nd) / 0.25, 0.0, 1.0)
    lum_h, sat_h = rgb_nl.mean(2), rgb_nl.max(2) - rgb_nl.min(2)
    # Mask out top hair & white shirt collar strictly, THEN Gaussian-blur mask -> ZERO rectangular temple/neck steps!
    hd_valid[((yy_h < (by + 0.14 * bh) * h_hd) & (lum_h < 95.0)) | ((sat_h < 18.0) & (lum_h > 210.0))] = 0.0
    hd_valid = cv2.GaussianBlur(hd_valid, (31, 31), 9.0)
    hd_ref = rgb_nl[int((by + 0.46 * bh) * h_hd) : int((by + 0.68 * bh) * h_hd), int((bx + 0.22 * bw) * w_hd) : int((bx + 0.40 * bw) * w_hd)]
    skin_base = np.median(hd_ref.reshape(-1, 3), axis=0).astype(np.float32)
    hd_dil = dilate_rgb(np.clip(rgb_nl, 0, 255).astype(np.uint8), hd_valid > 0.22, iters=26).astype(np.float32)

    side_rgb = {}
    for nm in ("left_prof", "right_prof"):
        rv = views[nm]["rgb"].copy()
        ma = lab_match(rv.reshape(-1, 3), hd_ref.reshape(-1, 3), strength=0.45).reshape(rv.shape)
        side_rgb[nm] = np.where(((rv[..., 0] > 125) & (rv[..., 0] > rv[..., 2] + 15))[..., None], ma, rv).astype(np.float32)

    SZ = 2048
    p_px, n_px = np.zeros((SZ, SZ, 3), np.float32), np.zeros((SZ, SZ, 3), np.float32)
    es_px, ms_px, valid = np.zeros((SZ, SZ), np.float32), np.zeros((SZ, SZ), np.float32), np.zeros((SZ, SZ), bool)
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
        ry, rx = np.where(m); a0, a1, a2 = w0[ry, rx], w1[ry, rx], w2[ry, rx]; ws = a0 + a1 + a2
        p_px[y0 + ry, x0 + rx] = (a0[:, None] * p_sk[i0] + a1[:, None] * p_sk[i1] + a2[:, None] * p_sk[i2]) / ws[:, None]
        n3 = (a0[:, None] * n_sk[i0] + a1[:, None] * n_sk[i1] + a2[:, None] * n_sk[i2]) / ws[:, None]
        n_px[y0 + ry, x0 + rx] = n3 / np.maximum(np.linalg.norm(n3, axis=1, keepdims=True), 1e-8)
        es_px[y0 + ry, x0 + rx] = (a0 * v_is_es[i0] + a1 * v_is_es[i1] + a2 * v_is_es[i2]) / ws
        ms_px[y0 + ry, x0 + rx] = (a0 * v_is_ms[i0] + a1 * v_is_ms[i1] + a2 * v_is_ms[i2]) / ws
        valid[y0 + ry, x0 + rx] = True

    yv, xv = np.where(valid)
    p3, n3 = p_px[yv, xv], n_px[yv, xv]
    x, y, z = p3[:, 0], p3[:, 1], p3[:, 2]; nx, _, nz = n3[:, 0], n3[:, 1], n3[:, 2]
    cHD, mHD = sample_view_bilinear(hd_dil, hd_valid, M_hd[0, 0] * x + M_hd[0, 1] * y + M_hd[0, 2], M_hd[1, 0] * x + M_hd[1, 1] * y + M_hd[1, 2])
    my1, span_y, cz_m = suit_span[3], suit_span[3] - suit_span[2], suit_span[7]
    def pside(nm, nl):
        v = views[nm]; bx0, by0, bx1, by1 = v["bbox"]; sc = (by1 - by0) / span_y
        return sample_view_bilinear(side_rgb[nm], v["msk"], 0.5 * (bx0 + bx1) + (-3.3 if nl else 0.8) + (-(z - cz_m) if nl else (z - cz_m)) * sc, by0 + (my1 - y) * sc)
    cL, mL = pside("left_prof", True); cR, mR = pside("right_prof", False)
    # Soft continuous skin-probability gate (rejects dark ear-top hair shadow AND white shirt collar fringes!)
    for ca, ma in ((cL, mL), (cR, mR)):
        lum, sat = ca.mean(1), ca.max(1) - ca.min(1)
        g_warm = sstep(112.0, 146.0, lum) * sstep(10.0, 22.0, ca[:, 0] - ca[:, 2]) * (1.0 - sstep(170.0, 198.0, lum) * sstep(26.0, 14.0, sat))
        ma *= g_warm

    # Smoothly fade HD/side projections off on lower neck -> ZERO white-shirt collar stripe painted onto neck skin!
    wHD = (np.maximum(0.0, nz) ** 2.6) * mHD * sstep(-0.015, 0.045, z) * sstep(1.592, 1.628, y)
    wL = (np.maximum(0.0, nx) ** 4.0) * mL * sstep(0.045, 0.075, np.abs(x)) * sstep(1.76, 1.71, y) * sstep(1.622, 1.652, y)
    wR = (np.maximum(0.0, -nx) ** 4.0) * mR * sstep(0.045, 0.075, np.abs(x)) * sstep(1.76, 1.71, y) * sstep(1.622, 1.652, y)
    in_ear = sstep(0.078, 0.092, np.abs(x)) * sstep(1.65, 1.68, y) * sstep(1.76, 1.72, y)
    wL = np.maximum(wL, in_ear * np.clip(mL, 0, 1) * (nx > -0.1))
    wR = np.maximum(wR, in_ear * np.clip(mR, 0, 1) * (nx < 0.1))
    wBase = np.full(len(p3), 0.12, np.float32)
    cBase = skin_base[None, :] * np.clip(0.86 + 0.14 * ((y - 1.54) / 0.12), 0.80, 1.0)[:, None]
    col = (cHD * wHD[:, None] + cL * wL[:, None] + cR * wR[:, None] + cBase * wBase[:, None]) / (wHD + wL + wR + wBase)[:, None]

    # Natural DSLR contrast + warm tone calibration (matches Suit_Pro hands/neck!)
    col = np.clip((col - 128.0) * 1.07 + 128.0, 0, 255) * np.array([0.94, 0.91, 0.89], np.float32)
    # Soft scalp root shadow nestled cleanly 2..16mm inside the visible analytic hairline (NEVER paint onto ears!)
    ax_p = np.abs(x + 0.003)
    h_arch_p = 1.792 + 0.009 * np.exp(-(((ax_p - 0.036) / 0.022) ** 2)) - 0.088 * (np.clip((ax_p - 0.056) / 0.044, 0.0, 1.0) ** 1.45) * sstep(0.068, 0.010, z)
    nape_p = 1.668 + 0.016 * (np.clip(ax_p / 0.068, 0.0, 1.0) ** 1.8)
    cut_p = sstep(-0.028, 0.022, z) * h_arch_p + (1.0 - sstep(-0.028, 0.022, z)) * nape_p
    ea_px = v_wrap_full[ears_m]
    eyc, ezc = 0.5 * float(ea_px[:, 1].min() + ea_px[:, 1].max()), 0.5 * float(ea_px[:, 2].min() + ea_px[:, 2].max())
    ery, erz = 0.5 * float(ea_px[:, 1].max() - ea_px[:, 1].min()) + 0.008, 0.5 * float(ea_px[:, 2].max() - ea_px[:, 2].min()) + 0.009
    ear_clean = np.where(ax_p > 0.062, sstep(0.95, 1.12, np.sqrt(((y - eyc) / max(ery, 0.015)) ** 2 + ((z - ezc) / max(erz, 0.015)) ** 2)), 1.0)
    uh = np.clip(sstep(cut_p + 0.002, cut_p + 0.018, y), 0.0, 1.0) * ear_clean
    col = col * (1.0 - 0.72 * uh[:, None]) + np.array([46.0, 35.0, 27.0], np.float32) * (0.72 * uh[:, None])
    # Eye socket shadow & dark oral cavity
    es_w = np.clip(es_px[yv, xv] * 1.15, 0, 1); ms_w = np.clip(ms_px[yv, xv] * 1.4, 0, 1)
    oral = np.array([36.0, 14.0, 17.0], np.float32)
    col = col * (1.0 - es_w[:, None]) + (skin_base * np.array([0.40, 0.30, 0.29], np.float32)) * es_w[:, None]
    col = col * (1.0 - ms_w[:, None]) + oral * ms_w[:, None]

    albedo = np.full((SZ, SZ, 3), (skin_base * 0.90).astype(np.uint8), np.uint8)
    albedo[yv, xv] = np.clip(col, 0, 255).astype(np.uint8)
    albedo[:96, :96] = oral.astype(np.uint8)
    albedo = dilate_rgb(albedo, valid, iters=18)
    albedo[:64, :64] = oral.astype(np.uint8)

    rgh = 152.0 - 26.0 * np.exp(-(((x + 0.004) / 0.025) ** 2 + ((y - 1.71) / 0.055) ** 2)) * sstep(0.04, 0.10, z) - 38.0 * np.exp(-(((x + 0.002) / 0.030) ** 2 + ((y - 1.654) / 0.014) ** 2)) * sstep(0.06, 0.11, z) + 26.0 * uh
    rgh_m = np.full((SZ, SZ), 156, np.uint8); rgh_m[yv, xv] = np.clip(rgh, 102, 195).astype(np.uint8)
    mr_rgb = dilate_rgb(np.stack([np.full_like(rgh_m, 255), rgh_m, np.zeros_like(rgh_m)], axis=-1), valid, iters=10)
    cv2.imwrite(str(SCR / "seamless_head_2k_qa.jpg"), cv2.cvtColor(albedo, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 92])
    write_glb(OUT_DIR / "GNMFullHead.glb", "GNMFullHead", p_sk, n_sk, uv_sk, t_sk, albedo, mr_rgb, double_sided=True, jpeg_quality=94)

    print("=== Seamless Step 5: High-Res 1-Island Sculpted ElonHair ===")
    build_seamless_hair(body, v_wrap_full, tris, wt_pos[wt_pos[:, 1] >= 1.64], views, suit_span)

    print("=== Seamless Step 6: SuitBody (Snug Tailored White Collar + Preserved White Cuffs!) ===")
    joints = json.loads((SCR / "mixamo_joints.json").read_text())
    st_c = suit_pos[suit_tris].mean(axis=1)
    # 1) Keep 100% solid white dress shirt collar & tie knot (NEVER bite into front collar below 1.588!),
    #    and only strip strictly warm neck-skin triangles sticking above the standing collar (>= 1.588)!
    st_uv_c = suit_uv[suit_tris].mean(axis=1)
    sh_a, sw_a = suit_alb.shape[:2]
    st_rgb = suit_alb[np.clip((st_uv_c[:, 1] * (sh_a - 1)).astype(np.int32), 0, sh_a - 1), np.clip((st_uv_c[:, 0] * (sw_a - 1)).astype(np.int32), 0, sw_a - 1)].astype(np.float32)
    is_suit_neck_skin = (st_c[:, 1] >= 1.588) & (np.abs(st_c[:, 0]) < 0.13) & (st_rgb[:, 0] > 135.0) & (st_rgb.mean(1) < 195.0) & ((st_rgb[:, 0] - st_rgb[:, 2]) > 18.0)
    ang_c = np.abs(np.arctan2(st_c[:, 0], st_c[:, 2])) / np.pi  # 0=front, 0.5=side, 1.0=back
    y_col_cut = 1.592 + 0.013 * sstep(0.18, 0.55, ang_c) + 0.017 * sstep(0.55, 0.90, ang_c)
    drop_head = (st_c[:, 1] > y_col_cut) | is_suit_neck_skin
    # 2) Preserve crisp white dress shirt cuffs (measured white cuff t=[1.00..1.24], hand skin starts t=1.17!)
    l_fa, l_ha = np.array(joints["mixamorigLeftForeArm"], np.float32), np.array(joints["mixamorigLeftHand"], np.float32)
    r_fa, r_ha = np.array(joints["mixamorigRightForeArm"], np.float32), np.array(joints["mixamorigRightHand"], np.float32)
    t_l = ((st_c - l_fa[None, :]) @ (l_ha - l_fa)) / float(np.dot(l_ha - l_fa, l_ha - l_fa))
    t_r = ((st_c - r_fa[None, :]) @ (r_ha - r_fa)) / float(np.dot(r_ha - r_fa, r_ha - r_fa))
    drop_hand = ((st_c[:, 0] > 0.45) & (st_c[:, 1] > 0.80) & (st_c[:, 1] < 1.15) & (t_l > 1.165)) | ((st_c[:, 0] < -0.45) & (st_c[:, 1] > 0.80) & (st_c[:, 1] < 1.15) & (t_r > 1.165))

    kept_st = suit_tris[~(drop_head | drop_hand)]
    # Remove any 1-triangle jagged boundary teeth along collar/cuff cuts (2 passes)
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
    # Smooth BOTH collar rim AND white wrist cuff rims (12 passes -> razor-clean tailored collar & cuffs!)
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
    both_rim = c_rim | w_rim
    for _ in range(12):
        nxt = sp_o.copy()
        for vi in np.where(both_rim)[0]:
            nbs = list(r_adj[vi])
            if len(nbs) >= 2: nxt[vi] = 0.35 * sp_o[vi] + 0.65 * sp_o[nbs].mean(axis=0)
        sp_o = nxt
    neck_pts = h_pos_wrap[(h_pos_wrap[:, 1] >= 1.54) & (h_pos_wrap[:, 1] <= 1.65)]
    _, nn_nk = cKDTree(neck_pts).query(sp_o[c_rim], k=1)
    # Keep white collar neatly 2mm outside GNM skin neck so skin never pokes through white shirt front!
    n_dir = sp_o[c_rim] - neck_pts[nn_nk]
    n_dir /= np.maximum(np.linalg.norm(n_dir, axis=1, keepdims=True), 1e-6)
    sp_o[c_rim] = 0.55 * sp_o[c_rim] + 0.45 * (neck_pts[nn_nk] + 0.0025 * n_dir)
    write_glb(OUT_DIR / "SuitBody.glb", "SuitBody", sp_o, suit_nrm[s_uv_i], suit_uv[s_uv_i], st_o, suit_alb, suit_mr, double_sided=True, jpeg_quality=94)

    print("=== Seamless Step 7: Graft 5-Finger GNM Hands inside White Cuffs + 30 Finger Bones ===")
    jnames = list(body.joint_names); sw_all = np.asarray(body.skinning_weights, np.float32)
    v_hraw, j_hraw = id_d["v_bind"], id_d["j_bind"]
    hp_l, hn_l, huv_l, ht_l, hsw_l, h_off = [], [], [], [], [], 0
    gnm_to_mix_f: dict[int, str] = {}
    for side, cap_s, g_elb, g_wr, m_fa, m_ha in (
        ("left", "Left", "left_elbow", "left_hand", "mixamorigLeftForeArm", "mixamorigLeftHand"),
        ("right", "Right", "right_elbow", "right_hand", "mixamorigRightForeArm", "mixamorigRightHand"),
    ):
        i_elb, i_wr = jnames.index(g_elb), jnames.index(g_wr)
        gnm_to_mix_f[i_elb], gnm_to_mix_f[i_wr] = m_fa, m_ha
        g_ax = j_hraw[i_wr] - j_hraw[i_elb]
        s_fa, s_ha = np.array(joints[m_fa], np.float32), np.array(joints[m_ha], np.float32)
        s_ax = s_ha - s_fa; s_dir = s_ax / max(float(np.linalg.norm(s_ax)), 1e-6)
        R_h = rot_from_to(g_ax, s_ax)
        # Anchor wrist cleanly at end of preserved white shirt cuff (t≈1.15)!
        wrist_anchor = s_fa + 1.14 * s_ax
        def xf_h(pts): return (((pts - j_hraw[i_wr][None, :]) @ R_h.T) * 1.04 + wrist_anchor[None, :]).astype(np.float32)
        h_m = np.asarray(body.vertex_group_mask(f"{side}_hand"), bool)
        fa_m = np.asarray(body.vertex_group_mask(f"{side}_forearm"), bool)
        g_dir = g_ax / max(float(np.linalg.norm(g_ax)), 1e-6)
        hm_full = h_m | (fa_m & (((v_hraw - j_hraw[i_wr][None, :]) @ g_dir) > -0.032))
        uv_hi, inv_hi = np.unique(tris[hm_full[tris].all(axis=1)], return_inverse=True)
        hp_i, ht_i = xf_h(v_hraw[uv_hi]), inv_hi.reshape(-1, 3).astype(np.uint32)
        u_c = np.clip(((v_hraw[uv_hi] - j_hraw[i_wr][None, :]) @ g_dir + 0.035) / 0.22, 0.05, 0.95)
        hp_l.append(hp_i); hn_l.append(compute_normals(hp_i, ht_i)); huv_l.append(np.stack([u_c, np.full_like(u_c, 0.5)], 1).astype(np.float32))
        ht_l.append(ht_i + h_off); hsw_l.append(sw_all[:, uv_hi].T); h_off += len(uv_hi)
        # Update Hand joint to exact cuff-wrist pivot so wrist bends right at the white cuff!
        joints[m_ha] = wrist_anchor.astype(float).tolist()
        for g_d, m_d in (("thumb", "Thumb"), ("index", "Index"), ("middle", "Middle"), ("ring", "Ring"), ("pinky", "Pinky")):
            for ph in (1, 2, 3, 4):
                gi = jnames.index(f"{side}_hand_{g_d}_{ph}")
                pj = xf_h(j_hraw[gi : gi + 1])[0]
                bn = f"mixamorig{cap_s}Hand{m_d}{ph}"
                joints[bn] = pj.astype(float).tolist()
                if ph <= 3: gnm_to_mix_f[gi] = bn

    h_tex = np.zeros((128, 256, 3), np.uint8)
    for ci in range(256):
        t = ci / 255.0
        cr = (skin_base * 0.92) * (0.86 + 0.14 * min(1.0, t * 2.2))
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

    print("=== Seamless Step 8: Export 36 Native GNM Morphs + 54-Bone Meta ===")
    dv_all = np.tensordot(strong_pca, expr_basis, axes=([1], [0])).astype(np.float32) * HEAD_SCALE
    payload: dict[str, np.ndarray] = {"morph_names": np.array(strong_names)}
    for nm, ov in orig_v_map.items():
        payload[f"{nm}_dv"] = dv_all[:, ov, :].astype(np.float16)
    np.savez_compressed(OUT_DIR / "seamless_morphs.npz", **payload)

    joints["mixamorigNeck"] = [0.0, float(max(1.585, min(1.615, j_al[4, 1] + 0.04))), float(j_al[4, 2])]
    joints["mixamorigHead"] = [0.0, float(j_al[5, 1]), float(j_al[5, 2])]
    joints["mixamorigHeadTop_End"] = [0.0, 1.886, float(j_al[5, 2])]
    joints["left_eye"], joints["right_eye"] = j_al[6].astype(float).tolist(), j_al[7].astype(float).tolist()
    joints["left_eye_end"] = (j_al[6] + np.array([0.0, 0.0, 0.025], np.float32)).astype(float).tolist()
    joints["right_eye_end"] = (j_al[7] + np.array([0.0, 0.0, 0.025], np.float32)).astype(float).tolist()
    (OUT_DIR / "seamless_meta.json").write_text(json.dumps({"morph_names": strong_names, "joints": joints}, indent=2))
    print(f"DONE Seamless Zero-Patch Full-Head + 54-Bone Build -> {OUT_DIR}")


if __name__ == "__main__":
    main()
